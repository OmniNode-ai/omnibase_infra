# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run the end-to-end chain canary and report its verdict (OMN-26963).

The canary is the ``chain_canary`` skill the chain-canary workflow runs, so the
scheduled node and the workflow read one receipt. Only a green verdict reads
success; a disabled canary, a missing or unreadable receipt is ``could_not_run``,
never a pass.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_chain_canary_check_request import (
    ModelChainCanaryCheckRequest,
)
from omnibase_infra.models.model_chain_canary_check_result import (
    ModelChainCanaryCheckResult,
)

_VERDICT_GREEN = "green"
_VERDICT_DISABLED = "skipped_disabled"

_FLAGS = (
    ("probe_url", "--probe-url"),
    ("tenant", "--tenant-id"),
    ("task_type", "--task-type"),
    ("budget_ms", "--budget-ms"),
    ("terminal_bootstrap_servers", "--terminal-bootstrap-servers"),
    ("quarantine_bootstrap_servers", "--quarantine-bootstrap-servers"),
    ("projection_dsn_env", "--projection-dsn-env"),
    ("ledger_dsn_env", "--ledger-dsn-env"),
    ("expected_ledger_hops", "--expected-ledger-hops"),
    ("deploy_agent_url", "--deploy-agent-url"),
    ("deploy_wait_seconds", "--deploy-wait-seconds"),
)


def _skill_argv(request: ModelChainCanaryCheckRequest, state_root: str) -> list[str]:
    argv = [
        sys.executable,
        "-m",
        "omnibase_core.cli.cli_commands",
        "skill",
        "chain_canary",
        "--state-root",
        state_root,
    ]
    for field, flag in _FLAGS:
        value = getattr(request, field)
        if value not in ("", 0):
            argv += [flag, str(value)]
    return argv


def _could_not_run(reason: str) -> ModelChainCanaryCheckResult:
    return ModelChainCanaryCheckResult(
        success=False, outcome="could_not_run", error_message=reason
    )


def _receipt_text(request: ModelChainCanaryCheckRequest) -> str:
    if request.replay_path:
        with open(request.replay_path, encoding="utf-8") as handle:
            return handle.read()
    # OMN-28023: the skill writes its capture files under a state root that defaults to
    # ``.onex_state`` in the working directory, which is read-only in a runtime pod. A per-run
    # directory under the system temp directory (the pod's writable volume) is its own and is
    # removed with the run, so no state outlives a tick.
    with tempfile.TemporaryDirectory(prefix="chain-canary-") as state_root:
        done = subprocess.run(
            _skill_argv(request, state_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=request.timeout_seconds,
        )
    return done.stdout


class HandlerChainCanaryCheck:
    """Run or replay the chain canary; only a green chain reads success."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelChainCanaryCheckRequest
    ) -> ModelChainCanaryCheckResult:
        try:
            # The canary runs for up to the request's timeout; off the loop, so the runtime's
            # health probe and every other node keep running while it does (OMN-28023).
            envelope = json.loads(await asyncio.to_thread(_receipt_text, request))
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            return _could_not_run(f"chain canary left no readable receipt: {exc}")
        result = envelope.get("result") if isinstance(envelope, dict) else None
        if not isinstance(result, dict):
            return _could_not_run("chain canary receipt carries no result object")
        verdict = str(result.get("verdict", ""))
        detail = str(result.get("detail", ""))
        if not verdict or verdict == _VERDICT_DISABLED:
            return _could_not_run(
                detail or f"chain canary verdict {verdict or 'unknown'}"
            )
        passed = verdict == _VERDICT_GREEN and result.get("success") is True
        return ModelChainCanaryCheckResult(
            success=passed,
            outcome="pass" if passed else "fail",
            verdict=verdict,
            detail=detail,
            links_proven=int(result.get("links_proven", 0)),
            links_total=int(result.get("links_total", 0)),
            error_message=None if passed else detail or f"verdict {verdict}",
        )
