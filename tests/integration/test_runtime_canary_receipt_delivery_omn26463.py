# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26463 -- a receipt a canary run wrote crosses the bus and the dev roll's gate reads it."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.handlers.handler_runtime_canary import (
    RuntimeCanaryRefusedError,
    judge_candidate,
    require_for_roll,
)
from omnibase_infra.handlers.handler_runtime_canary_receipt_delivery import (
    HandlerRuntimeCanaryReceiptPublish,
    HandlerRuntimeCanaryReceiptRecord,
)
from omnibase_infra.models.model_runtime_canary_candidate import (
    ModelRuntimeCanaryCandidate,
)
from omnibase_infra.models.model_runtime_canary_receipt_event import (
    ModelRuntimeCanaryReceiptEvent,
)
from omnibase_infra.models.model_runtime_canary_receipt_publish_request import (
    ModelRuntimeCanaryReceiptPublishRequest,
)
from omnibase_infra.models.model_runtime_canary_request import (
    ModelRuntimeCanaryRequest,
)
from omnibase_infra.protocols.protocol_runtime_canary_probe import (
    ProtocolRuntimeCanaryProbe,
)
from omnibase_infra.protocols.protocol_runtime_canary_receipt_directory import (
    ProtocolRuntimeCanaryReceiptDirectory,
)

pytestmark = pytest.mark.integration

_MARKET = "b" * 12
_CORE = "c" * 12
_CANDIDATE = ModelRuntimeCanaryCandidate(
    infra_ref="a" * 40, omnimarket_ref=_MARKET, core_ref=_CORE, overlay_rev="d" * 40
)
_TAGS = {
    "omnimarket": f"dev-20261122165900-{_MARKET}",
    "omnibase_core": f"dev-20261122165800-{_CORE}",
}


class _Probe(ProtocolRuntimeCanaryProbe):
    def __init__(self, *, heartbeat: bool) -> None:
        self.now = 0.0
        self._heartbeat = heartbeat

    def ready(self) -> bool:
        return True

    def dormant_contracts(self) -> tuple[str, ...]:
        return ("node_a",)

    def wake(self, contract: str) -> bool:
        return True

    def heartbeat_ok(self) -> bool:
        return self._heartbeat

    def log_text(self) -> str:
        return "TypeError: consumer_group_handover" if not self._heartbeat else ""


class _StateDir(ProtocolRuntimeCanaryReceiptDirectory):
    def __init__(self, path: Path) -> None:
        self._path = path

    def state_dir(self) -> Path:
        return self._path


class _Container:
    def __init__(self, path: Path) -> None:
        self._binding = _StateDir(path)

    def get_service(self, key: type[object]) -> object:
        assert key is ProtocolRuntimeCanaryReceiptDirectory
        return self._binding


def _deliver(canary_dir: Path, agent_dir: Path, *, heartbeat: bool) -> None:
    """Run the canary on its host, publish its receipt, record it on the agent."""
    probe = _Probe(heartbeat=heartbeat)

    def sleep(seconds: float) -> None:
        probe.now += seconds

    judge_candidate(
        ModelRuntimeCanaryRequest(
            candidate=_CANDIDATE,
            receipt_dir=canary_dir,
            heartbeat_hold_seconds=30,
            poll_seconds=5,
        ),
        probe,
        clock=lambda: probe.now,
        sleep=sleep,
    )
    event = HandlerRuntimeCanaryReceiptPublish().handle(
        ModelRuntimeCanaryReceiptPublishRequest(
            candidate=_CANDIDATE, receipt_dir=canary_dir
        )
    )
    wire = event.model_dump_json()  # what crosses the bus
    HandlerRuntimeCanaryReceiptRecord(
        cast("ModelONEXContainer", _Container(agent_dir))
    ).handle(ModelRuntimeCanaryReceiptEvent.model_validate_json(wire))


def _roll(agent_dir: Path) -> Path | None:
    return require_for_roll(
        {
            "git_ref": _CANDIDATE.infra_ref,
            "sibling_tags": _TAGS,
            "overlay_ref": _CANDIDATE.overlay_rev,
        },
        agent_dir,
    )


def test_pass_receipt_delivered_to_the_agent_admits_the_roll(tmp_path: Path) -> None:
    canary, agent = tmp_path / "canary", tmp_path / "agent"
    canary.mkdir()
    agent.mkdir()
    _deliver(canary, agent, heartbeat=True)
    assert _roll(agent) is not None


def test_fail_receipt_delivered_to_the_agent_refuses_the_roll(tmp_path: Path) -> None:
    canary, agent = tmp_path / "canary", tmp_path / "agent"
    canary.mkdir()
    agent.mkdir()
    _deliver(canary, agent, heartbeat=False)
    with pytest.raises(RuntimeCanaryRefusedError, match="FAIL"):
        _roll(agent)
