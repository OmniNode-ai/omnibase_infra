# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read back the unhealthy-image recreate guard built from the checkout's rendered policy (OMN-27442).

The gate comes from the node's host composition root (``recreate_gate_at``) over the real
``docker/runtime-policy.env``; the observer's state file is a real file under ``tmp_path``.
Nothing shared is touched.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from omnibase_infra.enums.enum_dev_recreate_reason import EnumDevRecreateReason
from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_roll_events import (
    record_unhealthy_image_revision,
    recreate_gate_at,
    unhealthy_image_revisions,
)

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[2]
BAD = "13055300000000000000000000000000000000aa"
GOOD = "16300000000000000000000000000000000000bb"


def test_gate_from_rendered_policy_holds_a_recreate_onto_an_unhealthy_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("KAFKA_SECURITY_PROTOCOL", "PLAINTEXT")
    record_unhealthy_image_revision(tmp_path, BAD)
    gate = recreate_gate_at(_ROOT, None)
    gate.unhealthy_image_revisions = unhealthy_image_revisions(tmp_path)
    assert gate.unhealthy_image_revisions == (BAD,)
    assert gate.allow("gha/omnibase_infra/pr-1", datetime.now(UTC), BAD) is False
    assert gate.last_decision is not None
    assert gate.last_decision.reason is EnumDevRecreateReason.IMAGE_UNHEALTHY
    gate.allow("gha/omnibase_infra/pr-1", datetime.now(UTC), GOOD)
    assert gate.last_decision is not None
    assert gate.last_decision.reason is not EnumDevRecreateReason.IMAGE_UNHEALTHY


def test_gate_refuses_a_command_on_an_unhealthy_revision_with_a_terminal_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-27442: image_unhealthy is REFUSE (terminal), where a time wait stays DEFER."""
    from types import SimpleNamespace

    from deploy_agent.load_gate import EnumLoadGateVerdict

    from omnibase_infra.nodes.node_dev_roll_events_effect import (
        runtime_dev_roll_events as roll,
    )

    recorded: list[tuple[object, ...]] = []
    store = SimpleNamespace(
        accept=lambda cid, payload: recorded.append(("accept", cid)),
        complete=lambda cid, status, errors: recorded.append((status, cid, errors)),
    )
    agent = SimpleNamespace(job_store=store)
    gate = roll.LaneBuildWindowGate(agent, None)
    cmd = SimpleNamespace(
        requested_by="gha/omnibase_infra/ci",
        correlation_id="c-1",
        model_dump=lambda mode: {},
    )
    monkeypatch.setattr(roll, "is_lane_build", lambda c: True)
    monkeypatch.setattr(roll, "_target_revision_of", lambda c: "bad")
    now = datetime(2026, 12, 13, 21, 0, tzinfo=UTC)

    def hold(reason: str):
        decision = SimpleNamespace(
            reason=SimpleNamespace(value=reason), next_recreate_at=now
        )
        agent.__dict__["_recreate_gate"] = SimpleNamespace(last_decision=decision)
        monkeypatch.setattr(roll, "window_admits", lambda *a: False)

    hold("image_unhealthy")
    assert gate.check(cmd).verdict is EnumLoadGateVerdict.REFUSE
    assert [r[0] for r in recorded] == ["accept", "failed"], "a terminal job record"
    recorded.clear()
    hold("window_spent")
    assert gate.check(cmd).verdict is EnumLoadGateVerdict.DEFER
    assert recorded == [], "a wait that time clears writes no terminal record"
