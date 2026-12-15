# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A boot that died because the bus did not answer is not counted toward the bound (OMN-27556).

The bounded restart (OMN-18550) counted a bus-unreachable boot (Errno 101,
heartbeat_publish_failed) like a bad contract and parked for good after five. The bus coming
back never re-armed it. Such a boot now waits with backoff, writes nothing to the ledger and
exits so the restart policy relaunches it; a build that fails for another cause still counts.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_boot_bus_wait import HandlerBootBusWait
from omnibase_infra.handlers.handler_boot_failure_ledger import (
    HandlerBootFailureLedger,
)
from omnibase_infra.models.health.model_boot_bus_wait_request import (
    ModelBootBusWaitRequest,
)
from omnibase_infra.models.health.model_boot_bus_wait_result import (
    ModelBootBusWaitResult,
)
from omnibase_infra.models.health.model_boot_identity import ModelBootIdentity
from omnibase_infra.models.health.model_runtime_boot_failed_event import (
    ModelRuntimeBootFailedEvent,
)
from omnibase_infra.runtime import entrypoint_preflight

pytestmark = [pytest.mark.unit]

_KERNEL_LOGGER = "omnibase_infra.runtime.service_kernel"
_BUS_CAUSE = "[Errno 101] Connect call failed ('bus.invalid', 19092)"


@pytest.fixture
def boot_env(tmp_path: Path) -> dict[str, str]:
    return {
        "ONEX_STATE_DIR": str(tmp_path),
        "ONEX_GROUP_ID": "onex-runtime-main",
        "RUNTIME_SOURCE_HASH": "abc123",
        "HOSTNAME": "c1",
        "ONEX_BOOT_FAILURE_MAX_CONSECUTIVE": "2",
        "KAFKA_BOOTSTRAP_SERVERS": "bus.invalid:19092",
    }


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    seen: list[object] = []
    monkeypatch.setattr(
        entrypoint_preflight, "_publish_boot_failed", lambda e, _env: seen.append(e)
    )
    return seen


def _failing_kernel(monkeypatch: pytest.MonkeyPatch, message: str) -> None:
    monkeypatch.setattr(entrypoint_preflight, "run_preflight", lambda _env: 0)

    def handoff(_argv: list[str]) -> int:
        try:
            raise OSError(message)
        except OSError:
            logging.getLogger(_KERNEL_LOGGER).exception("ONEX runtime failed")
        raise SystemExit(1)

    monkeypatch.setattr(entrypoint_preflight, "handoff", handoff)


def _scripted(
    sleep: Callable[[float], None], probe: Callable[[str, int, float], bool]
) -> HandlerBootBusWait:
    handler = HandlerBootBusWait()
    handler.sleep = sleep
    handler.probe = probe
    return handler


def _bus(monkeypatch: pytest.MonkeyPatch, answers: list[bool]) -> list[float]:
    """Script the bus's answers and record each backoff sleep."""
    sleeps: list[float] = []
    replies = iter(answers)
    monkeypatch.setattr(
        entrypoint_preflight,
        "HandlerBootBusWait",
        lambda: _scripted(sleeps.append, lambda _h, _p, _t: next(replies)),
    )
    return sleeps


def _ledger_event(env: dict[str, str]) -> ModelRuntimeBootFailedEvent | None:
    ledger = HandlerBootFailureLedger()
    return ledger.exhausted_event(
        ModelBootIdentity(
            state_dir=env["ONEX_STATE_DIR"],
            service="onex-runtime-main",
            container_ref="c1",
            runtime_source_hash="abc123",
            max_consecutive_failures=2,
        )
    )


def test_entrypoint_preflight_bus_unreachable_boots_never_park(
    monkeypatch: pytest.MonkeyPatch,
    boot_env: dict[str, str],
    published: list[object],
    tmp_path: Path,
) -> None:
    _failing_kernel(monkeypatch, _BUS_CAUSE)
    _bus(monkeypatch, [True] * 6)

    codes = [
        entrypoint_preflight._supervised_start(["onex-runtime"], boot_env)
        for _ in range(6)
    ]

    assert codes == [1] * 6
    assert published == []
    assert _ledger_event(boot_env) is None
    assert not (tmp_path / "boot_failures" / "events.jsonl").exists()


def test_entrypoint_preflight_bus_unreachable_waits_with_backoff_until_it_answers(
    monkeypatch: pytest.MonkeyPatch,
    boot_env: dict[str, str],
    published: list[object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _failing_kernel(monkeypatch, _BUS_CAUSE)
    sleeps = _bus(monkeypatch, [False, False, False, True])

    rc = entrypoint_preflight._supervised_start(["onex-runtime"], boot_env)

    assert rc == 1
    assert sleeps == [2.0, 4.0, 8.0, 16.0]
    assert "BOOT FAILED" not in capsys.readouterr().err


def test_entrypoint_preflight_bus_unreachable_backoff_is_capped() -> None:
    sleeps: list[float] = []
    replies = iter([False] * 8 + [True])
    result = _scripted(sleeps.append, lambda _h, _p, _t: next(replies)).handle(
        ModelBootBusWaitRequest(cause=_BUS_CAUSE, bootstrap_servers="bus.invalid:19092")
    )

    assert result == ModelBootBusWaitResult(bus_unreachable=True, probes=9)
    assert sleeps[:6] == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0]
    assert max(sleeps) == 60.0


def test_entrypoint_preflight_bus_unreachable_other_cause_does_not_wait() -> None:
    sleeps: list[float] = []
    handler = HandlerBootBusWait()
    handler.sleep = sleeps.append
    result = handler.handle(
        ModelBootBusWaitRequest(cause="bad contract", bootstrap_servers="b:1")
    )

    assert result.bus_unreachable is False
    assert sleeps == []


def test_entrypoint_preflight_bus_unreachable_no_bootstrap_waits_one_step() -> None:
    sleeps: list[float] = []
    handler = HandlerBootBusWait()
    handler.sleep = sleeps.append
    result = handler.handle(ModelBootBusWaitRequest(cause=_BUS_CAUSE))

    assert result == ModelBootBusWaitResult(bus_unreachable=True, probes=0)
    assert sleeps == [2.0]


def test_entrypoint_preflight_bus_unreachable_heartbeat_cause_is_not_counted(
    monkeypatch: pytest.MonkeyPatch, boot_env: dict[str, str], published: list[object]
) -> None:
    _failing_kernel(monkeypatch, "heartbeat_publish_failed")
    _bus(monkeypatch, [True])

    assert entrypoint_preflight._supervised_start(["onex-runtime"], boot_env) == 1
    assert published == []


def test_entrypoint_preflight_bus_unreachable_control_other_failures_still_count(
    monkeypatch: pytest.MonkeyPatch,
    boot_env: dict[str, str],
    published: list[object],
) -> None:
    """Positive control: the same path with another cause is counted and parks."""
    _failing_kernel(monkeypatch, "Duplicate local ingress route alias a.b.c")
    sleeps = _bus(monkeypatch, [])

    assert entrypoint_preflight._supervised_start(["onex-runtime"], boot_env) == 1
    assert len(published) == 1
    assert sleeps == []
