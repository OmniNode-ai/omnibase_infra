# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev runtime is not recreated onto a build it already came up unhealthy on (OMN-27442).

On 2026-12-11 the dev runtime was recreated at 15:32Z, 15:59Z and 16:24Z, all on the same
13:05:53Z build, each boot unhealthy. The window gate admitted every one: it counted time, not
which build the recreate would run. The guard refuses a recreate whose target image revision is
one the observer recorded as unhealthy, for every requester, and admits a different revision.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from omnibase_infra.enums.enum_dev_recreate_reason import EnumDevRecreateReason
from omnibase_infra.enums.enum_dev_recreate_verdict import EnumDevRecreateVerdict
from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    DevRecreateWindowGate,
    HandlerDevRecreateWindow,
    window_start,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.models.model_dev_recreate_request import ModelDevRecreateRequest
from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_roll_events import (
    record_unhealthy_image_revision,
    unhealthy_image_revisions,
)

pytestmark = pytest.mark.unit

POLICY_ENV = Path(__file__).parents[3] / "docker" / "runtime-policy.env"
BAD = "13055300000000000000000000000000000000aa"
GOOD = "16300000000000000000000000000000000000bb"


def _policy() -> ModelDevRecreatePolicy:
    env: dict[str, str] = {}
    for line in POLICY_ENV.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return ModelDevRecreatePolicy.from_env(env)


_OPEN = window_start(_policy(), datetime(2026, 12, 11, 15, 32, tzinfo=UTC))
FIRST = _OPEN + timedelta(seconds=5)  # inside the start grace of one window
SECOND = FIRST + timedelta(seconds=_policy().window_seconds)  # the next window


def _ask(requested_by: str, now: datetime, target: str, bad: tuple[str, ...]):
    return HandlerDevRecreateWindow().handle(
        ModelDevRecreateRequest(
            policy=_policy(),
            now=now,
            requested_by=requested_by,
            target_image_revision=target,
            unhealthy_image_revisions=bad,
        )
    )


def test_unhealthy_image_second_recreate_is_refused_for_every_requester() -> None:
    policy = _policy()
    requesters = (
        "agent/overdue-dev-merge-build",
        *(p + "x" for p in policy.pinned_fix_requester_prefixes),
        "gha/omnibase_infra/ci",
    )
    for requester in requesters:
        decision = _ask(requester, SECOND, BAD, (BAD,))
        assert decision.verdict is EnumDevRecreateVerdict.HOLD, requester
        assert decision.reason is EnumDevRecreateReason.IMAGE_UNHEALTHY, requester
        assert decision.next_recreate_at > SECOND


def test_unhealthy_image_another_revision_is_not_refused() -> None:
    decision = _ask("gha/omnibase_infra/ci", SECOND, GOOD, (BAD,))
    assert decision.reason is not EnumDevRecreateReason.IMAGE_UNHEALTHY


def test_unhealthy_image_known_bad_with_no_target_is_not_refused() -> None:
    # A recreate that names no target build (the idle restore) is the window's alone.
    decision = _ask("gha/omnibase_infra/ci", SECOND, "", (BAD,))
    assert decision.reason is not EnumDevRecreateReason.IMAGE_UNHEALTHY


def test_unhealthy_image_second_recreate_onto_the_same_digest_is_refused(
    tmp_path: Path,
) -> None:
    """The gate end to end: recreate onto BAD, the observer records it unhealthy, the next is refused."""
    now = [FIRST]
    announced: list[object] = []
    gate = DevRecreateWindowGate(
        _policy(), lambda a: announced.append(a) or True, clock=lambda: now[0]
    )
    requester = "gha/omnibase_infra/ci"
    gate.unhealthy_image_revisions = unhealthy_image_revisions(tmp_path)
    assert gate.allow(requester, None, BAD) is True  # first recreate onto BAD

    record_unhealthy_image_revision(tmp_path, BAD)  # the observer read it unhealthy
    assert unhealthy_image_revisions(tmp_path) == (BAD,)

    now[0] = SECOND  # the next window opens
    gate.unhealthy_image_revisions = unhealthy_image_revisions(tmp_path)
    assert gate.allow(requester, None, BAD) is False
    assert gate.last_decision is not None
    assert gate.last_decision.reason is EnumDevRecreateReason.IMAGE_UNHEALTHY
    assert gate.allow(requester, None, GOOD) is True  # a new build still recreates


def test_unhealthy_image_record_is_idempotent_and_ignores_empty(tmp_path: Path) -> None:
    record_unhealthy_image_revision(tmp_path, "")
    record_unhealthy_image_revision(tmp_path, BAD)
    record_unhealthy_image_revision(tmp_path, BAD)
    assert unhealthy_image_revisions(tmp_path) == (BAD,)


def test_unhealthy_then_healthy_reading_on_one_revision_leaves_the_file_without_it(
    tmp_path: Path,
) -> None:
    from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_roll_events import (
        observe_image_health,
    )

    t0 = datetime(2026, 12, 13, 20, 0, tzinfo=UTC)
    observe_image_health(tmp_path, BAD, "unhealthy", t0, 180)
    assert unhealthy_image_revisions(tmp_path) == (), "one reading condemns nothing"
    observe_image_health(tmp_path, BAD, "unhealthy", t0 + timedelta(seconds=60), 180)
    assert unhealthy_image_revisions(tmp_path) == (), "inside the boot window"
    observe_image_health(tmp_path, BAD, "unhealthy", t0 + timedelta(seconds=200), 180)
    assert unhealthy_image_revisions(tmp_path) == (BAD,)

    observe_image_health(tmp_path, BAD, "healthy", t0 + timedelta(hours=4), 180)
    assert unhealthy_image_revisions(tmp_path) == ()


def test_a_healthy_reading_forgets_a_pending_first_unhealthy_reading(
    tmp_path: Path,
) -> None:
    from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_roll_events import (
        observe_image_health,
    )

    t0 = datetime(2026, 12, 13, 20, 0, tzinfo=UTC)
    observe_image_health(tmp_path, BAD, "unhealthy", t0, 180)
    observe_image_health(tmp_path, BAD, "healthy", t0 + timedelta(seconds=30), 180)
    observe_image_health(tmp_path, BAD, "unhealthy", t0 + timedelta(seconds=400), 180)
    assert unhealthy_image_revisions(tmp_path) == (), "the clock restarted"
