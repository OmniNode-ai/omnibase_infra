# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26105: a refused organization runner registry read says why, with token values stripped.

The roll and the pool retire kept only ``gh``'s exit code, so every refusal read ``gh exit 1`` and nothing said what
``gh`` had answered. A stub ``gh`` on ``PATH`` runs through the handlers' real subprocess seam.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
    RunnerRollError,
)
from omnibase_infra.handlers.handler_runner_pool_retire import (
    HandlerRunnerPoolRetire,
    RunnerRetireError,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]

# Assembled at run time so no token-shaped literal sits in the tree.
PAT = "ghp" + "_" + "A1b2C3d4E5" * 3 + "F6g7H8"
FINE_GRAINED = "github" + "_pat_" + "11ABCDEFG0" * 4
OPAQUE = "AABF3JGZ" + "DX3P5PMEXLND6TS6FCWO6"


def _stub_gh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stderr: str, stdout: str = ""
) -> None:
    (tmp_path / "stderr.txt").write_text(stderr)
    (tmp_path / "stdout.txt").write_text(stdout)
    stub = tmp_path / "gh"
    stub.write_text(
        f"#!/bin/sh\ncat '{tmp_path}/stdout.txt'\ncat '{tmp_path}/stderr.txt' >&2\nexit 1\n"
    )
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


async def _roll_refusal() -> str:
    request = ModelRunnerImageRollRequest(
        host="h053",
        prefix="hp053-ci-runner",
        repo_root=ROOT,
        fleet_config=ROOT / "config/runner_fleet.yaml",
    )
    with pytest.raises(RunnerRollError) as caught:
        await HandlerRunnerImageRoll()._registry(
            "OmniNode-ai", "hp053-ci-runner-1", request
        )
    return str(caught.value)


async def _retire_refusal() -> str:
    with pytest.raises(RunnerRetireError) as caught:
        await HandlerRunnerPoolRetire()._registry("OmniNode-ai", "hp053-ci-runner-1")
    return str(caught.value)


@pytest.fixture(params=[_roll_refusal, _retire_refusal], ids=["roll", "retire"])
def refusal(request: pytest.FixtureRequest) -> Callable[[], Awaitable[str]]:
    return cast("Callable[[], Awaitable[str]]", request.param)


@pytest.mark.asyncio
async def test_refusal_carries_the_first_line_of_the_error_text(
    refusal: Callable[[], Awaitable[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_gh(
        tmp_path,
        monkeypatch,
        "\ngh: Bad credentials (HTTP 401)\nsecond line never shown\n",
        stdout='{"message": "stdout body never shown"}\n',
    )
    assert await refusal() == (
        "Could not read the organization runner registry "
        "(gh exit 1): gh: Bad credentials (HTTP 401)"
    )


@pytest.mark.asyncio
async def test_words_about_tokens_survive_so_the_cause_stays_readable(
    refusal: Callable[[], Awaitable[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    line = "gh: To use GitHub CLI in automation, set the GH_TOKEN environment variable."
    _stub_gh(tmp_path, monkeypatch, line + "\n")
    assert (await refusal()).endswith(line)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("line", "secret"),
    [
        (f"error: token {PAT} was rejected", PAT),
        (f"error for {FINE_GRAINED}", FINE_GRAINED),
        ("error: GH_TOKEN=short-value-1 rejected", "short-value-1"),
        ("Authorization: token abc123def456 refused", "abc123def456"),
        ("Authorization: Bearer abcdefghijklmnopqrstuv refused", "abcdefghijklmnop"),
        ("Get https://x-access:hunter2pw@api.github.com/orgs: EOF", "hunter2pw"),
        (f"registration {OPAQUE} expired", OPAQUE),
    ],
)
async def test_token_and_secret_values_are_stripped(
    refusal: Callable[[], Awaitable[str]],
    line: str,
    secret: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_gh(tmp_path, monkeypatch, line + "\n")
    message = await refusal()
    assert secret not in message
    assert "<redacted>" in message


@pytest.mark.asyncio
async def test_silent_failure_says_there_was_no_error_text(
    refusal: Callable[[], Awaitable[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_gh(tmp_path, monkeypatch, "", stdout='{"message": "body"}\n')
    assert (await refusal()).endswith("(gh exit 1): no error text")
