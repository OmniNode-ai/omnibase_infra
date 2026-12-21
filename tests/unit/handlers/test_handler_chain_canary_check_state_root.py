# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C15 check runs the canary skill with a writable state root, off the loop (OMN-28023).

On the lab dev bus the consumer's pod has a read-only root filesystem. The
``chain_canary`` skill writes capture files under ``--state-root``, which defaults
to ``.onex_state`` in the working directory, so every tick failed with
``Read-only file system`` and the check read ``could_not_run``. These tests hold
that the live run names a per-run state root under the system temp directory, that
the directory is gone after the run, and that the run does not block the loop.

Ticket: OMN-28023
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from omnibase_infra.handlers import handler_chain_canary_check as module
from omnibase_infra.handlers.handler_chain_canary_check import (
    HandlerChainCanaryCheck,
)
from omnibase_infra.models.model_chain_canary_check_request import (
    ModelChainCanaryCheckRequest,
)

pytestmark = pytest.mark.unit

_GREEN = {
    "result": {
        "verdict": "green",
        "success": True,
        "detail": "terminal on the bus",
        "links_proven": 5,
        "links_total": 5,
    }
}


class _Recorder:
    """A stand-in for ``subprocess.run`` that records the argv and the state root."""

    def __init__(self, stdout: str, delay: float = 0.0) -> None:
        self.stdout = stdout
        self.delay = delay
        self.argv: list[str] = []
        self.state_root_existed = False

    def __call__(
        self, argv: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        self.argv = list(argv)
        root = Path(argv[argv.index("--state-root") + 1])
        self.state_root_existed = root.is_dir()
        if self.delay:
            time.sleep(self.delay)
        return subprocess.CompletedProcess(argv, 0, self.stdout, "")


def _request() -> ModelChainCanaryCheckRequest:
    return ModelChainCanaryCheckRequest(
        probe_url="http://probe.example:1", timeout_seconds=30.0
    )


def test_live_run_names_a_per_run_state_root_under_the_temp_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder(json.dumps(_GREEN))
    monkeypatch.setattr(module.subprocess, "run", recorder)

    result = asyncio.run(HandlerChainCanaryCheck().handle(_request()))

    assert result.outcome == "pass"
    root = Path(recorder.argv[recorder.argv.index("--state-root") + 1])
    assert root.parent == Path(tempfile.gettempdir())
    assert recorder.state_root_existed
    assert not root.exists(), "the state root must not outlive the run"
    # The skill's own options come before its flags, and the flags still follow.
    assert recorder.argv.index("--state-root") < recorder.argv.index("--probe-url")


def test_state_root_is_never_the_working_directory_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder(json.dumps(_GREEN))
    monkeypatch.setattr(module.subprocess, "run", recorder)

    asyncio.run(HandlerChainCanaryCheck().handle(_request()))

    root = recorder.argv[recorder.argv.index("--state-root") + 1]
    assert Path(root).is_absolute()
    assert Path(root).name != ".onex_state"


def test_a_running_canary_does_not_block_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder(json.dumps(_GREEN), delay=0.5)
    monkeypatch.setattr(module.subprocess, "run", recorder)

    async def scenario() -> int:
        ticks = 0

        async def heartbeat() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        beat = asyncio.create_task(heartbeat())
        await HandlerChainCanaryCheck().handle(_request())
        beat.cancel()
        return ticks

    # A blocked loop would let the heartbeat run once at most while the canary ran.
    assert asyncio.run(scenario()) >= 5


def test_an_unreadable_receipt_is_could_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module.subprocess, "run", _Recorder(""))

    result = asyncio.run(HandlerChainCanaryCheck().handle(_request()))

    assert result.outcome == "could_not_run"
