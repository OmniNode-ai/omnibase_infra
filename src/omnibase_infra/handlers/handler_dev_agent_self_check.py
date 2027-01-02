# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run every idle tick of a candidate deploy agent once, dry (OMN-26494).

The entry ``runtime_dev_agent_self_check`` loads this file from the candidate checkout and calls
it in its own process. Nothing is imported from ``deploy_agent`` until ``handle`` runs.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from operator import methodcaller
from types import SimpleNamespace

from omnibase_infra.models.model_dev_agent_self_check_request import (
    ModelDevAgentSelfCheckRequest,
)
from omnibase_infra.models.model_dev_agent_self_check_result import (
    ModelDevAgentSelfCheckResult,
)

logger = logging.getLogger(__name__)

#: The fake clock: a window start, so the real policy's verdict is RECREATE and the tick goes on
#: to its job path. The date is fixed, never today's.
FAKE_NOW = datetime(2026, 1, 5, 0, 0, 0, tzinfo=UTC)
_NEW = "3" * 40
#: One entry per tick of the poll loop's idle branch, in its order: the name a failure is
#: reported under, and the agent attribute the loop offloads.
TICKS = (
    ("self_update_idle", "_maybe_self_update_idle"),
    ("branch_installs", "_maybe_reapply_branch_installs"),
    ("idle_converge", "_maybe_idle_converge"),
    ("post_failure", "_post_failure.check"),
    ("forward_migration", "_maybe_converge_forward_migration"),
)


@contextmanager
def _swapped(target: object, name: str, value: object) -> Iterator[None]:
    """``target.name`` is ``value`` inside the block, and what it was after it."""
    before = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, before)


def _last_ran_images(lane: object) -> dict[str, str]:
    return {"omninode-runtime": "sha256:" + "0" * 64}


class HandlerDevAgentSelfCheck:
    """Each idle tick of the request's agent, once, against stand-ins for what it touches."""

    def handle(
        self, request: ModelDevAgentSelfCheckRequest
    ) -> ModelDevAgentSelfCheckResult:
        """No failures is a pass. Everything replaced for the call is restored after it."""
        from deploy_agent import agent as agent_mod
        from deploy_agent.events import EnumRuntimeLane
        from deploy_agent.executor import load_dev_boot_guard

        agent, repo_root = request.agent, request.repo_root
        from deploy_agent.idle_converge import (
            EnumIdleConvergeVerdict,
            EnumRuntimePresence,
            ModelDevTag,
            ModelIdleConvergeDecision,
        )
        from deploy_agent.lane_policy import parse_allowed_lanes
        from deploy_agent.load_gate import EnumLoadGateVerdict
        from deploy_agent.routing import ModelLaneFlags

        roll = load_dev_boot_guard(agent_mod.DEV_ROLL_EVENTS)
        announced: list[str] = []

        def announce(event: object) -> bool:
            announced.append(str(getattr(event, "requested_by", "")))
            return True

        def fresh_gate() -> object:
            # One gate per tick: a tick that recreates spends the window, and the next tick's
            # ask would then be held without reaching the request the window model validates.
            return roll.recreate_gate_at(
                repo_root, None, announce=announce, clock=lambda: FAKE_NOW
            )

        commands: list[object] = []
        tag = ModelDevTag(
            name="dev-20260105000000-" + _NEW[:12], sha=_NEW, cut_at=FAKE_NOW
        )
        presence = {"value": (EnumRuntimePresence.DOWN, "self-check: runtime down")}
        failures: dict[str, str] = {}
        effects: list[str] = []

        def self_update(boundary: object, where: str) -> None:
            effects.append(f"self_update:{getattr(boundary, 'value', boundary)}")

        def branch_install(
            argv: list[str], timeout: int, env: dict[str, str]
        ) -> subprocess.CompletedProcess[str]:
            command = argv[2]
            effects.append(f"branch_installs:{command}")
            # A check that reads "not whole" takes the tick on to its apply.
            code = agent_mod.BRANCH_INSTALL_EXIT_NOT_WHOLE if command == "check" else 0
            return subprocess.CompletedProcess(argv, code, "", "")

        def migrate(*, lane: EnumRuntimeLane) -> str:
            effects.append(f"forward_migration:{lane.value}")
            return _NEW

        post_failure = vars(agent)["_post_failure"]
        post_failure_mod = sys.modules[type(post_failure).__module__]

        def post_failure_decision(inputs: object) -> object:
            return post_failure_mod.ModelPostFailureDecision(
                verdict=post_failure_mod.EnumPostFailureVerdict.CONVERGE,
                detail="self-check",
            )

        store = vars(agent)["job_store"]
        decision = ModelIdleConvergeDecision(
            verdict=EnumIdleConvergeVerdict.CONVERGE, head_ref=_NEW, detail="self-check"
        )
        overrides: list[tuple[object, str, object]] = [
            (agent_mod, "publish_result", lambda payload, cfg: False),
            (agent_mod, "publish_dev_tag_heartbeat", lambda payload, cfg: True),
            (agent, "_execute_command", commands.append),
            (agent, "_job_reading", lambda *args: None),
            (agent, "_idle_converge_now", lambda: FAKE_NOW),
            (agent, "_idle_converge_started_at", FAKE_NOW - timedelta(days=1)),
            (agent, "_lane_flags", ModelLaneFlags()),
            (
                agent,
                "_allowed_lanes",
                # The dev lane alone: a fence that also holds the integration lane pins
                # the dev lane (OMN-27238), and a pinned agent runs no converge to check.
                parse_allowed_lanes(EnumRuntimeLane.DEV.value),
            ),
            (agent, "_idle_read_runtime_presence", lambda: presence["value"]),
            (agent, "_idle_probe_blocker", lambda now: None),
            (agent, "_idle_read_running_ref", lambda repo: _NEW),
            (agent, "_idle_read_head_ref", lambda repo: _NEW),
            (agent, "_idle_read_dev_tags", lambda repo: [tag]),
            (agent, "_idle_running_contains", lambda *args: False),
            # A tick's accepted job stays accepted (nothing runs it), so none counts as in flight.
            (store, "has_active_job", lambda: False),
            (agent, "_decide_idle_converge", lambda repository, now: decision),
            # The restore starts the images the lane last ran; a host with none
            # recorded would end the tick before the window.
            (load_dev_boot_guard(), "read_last_ran_images", _last_ran_images),
            (agent, "_self_update_guarded", self_update),
            (agent, "_last_idle_self_update", None),
            (store, "get_pending_publish", list),
            (agent_mod, "_declared_branch_install_repos", lambda: ["omnibase_infra"]),
            (agent_mod, "lane_lock", lambda *args, **kwargs: nullcontext()),
            (agent, "_branch_install_exec", branch_install),
            (agent, "_branch_installs_last_check", None),
            (post_failure_mod, "decide", post_failure_decision),
            (post_failure, "last_check", None),
            (agent_mod, "read_checkout_migration_fingerprint", lambda: _NEW),
            (
                agent_mod,
                "read_applied_migration_fingerprint",
                lambda state_dir, lane: None,
            ),
            (vars(agent)["executor"], "converge_forward_migration", migrate),
            (agent, "_migration_converge_last_check", None),
            (agent, "_migration_converge_attempted", set()),
        ]
        if (load_gate := getattr(agent, "_load_gate", None)) is not None:

            def read_then_open() -> SimpleNamespace:
                load_gate.check()
                return SimpleNamespace(verdict=EnumLoadGateVerdict.OPEN)

            overrides.append(
                (agent, "_load_gate", SimpleNamespace(check=read_then_open))
            )

        def fresh_window() -> None:
            vars(agent)["_recreate_gate"] = fresh_gate()

        def converge() -> None:
            # The loop's converge calls the restore first; a lane that is down and one
            # that runs take different paths, so each gets its own pass and window.
            presence["value"] = (EnumRuntimePresence.DOWN, "self-check: runtime down")
            methodcaller("_maybe_idle_restore", FAKE_NOW)(agent)
            fresh_window()
            presence["value"] = (EnumRuntimePresence.RUNNING, "self-check: running")
            vars(agent)["_idle_converge_last_check"] = None
            methodcaller("_maybe_idle_converge")(agent)

        runs: dict[str, Callable[[object], object]] = {
            attribute: methodcaller(attribute)
            for _, attribute in TICKS
            if "." not in attribute
        }
        runs["_maybe_idle_converge"] = lambda _agent: converge()
        runs["_post_failure.check"] = lambda _agent: post_failure.check()
        with ExitStack() as stack:
            for target, name, value in overrides:
                stack.enter_context(_swapped(target, name, value))
            for name, attribute in TICKS:
                fresh_window()
                try:
                    runs[attribute](agent)
                except Exception:
                    logger.exception("self-check: tick %s raised", name)
                    failures[name] = traceback.format_exc()
            vars(agent).pop("_recreate_gate", None)
        return ModelDevAgentSelfCheckResult(
            failures=failures,
            exit_code=1 if failures else 0,
            announced=tuple(announced),
            dispatched=len(commands),
            effects=tuple(effects),
        )
