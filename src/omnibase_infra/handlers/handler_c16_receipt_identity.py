# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run the C16 receipt-identity probe and report its verdict (OMN-26963).

The probe is the one the chain-canary C16 workflow runs, so the scheduled node
and the workflow grade identically. Its exit code is the verdict: 0 pass, 1 a
finding, anything else could not run. The probe's own record carries the
per-probe outcomes; a missing or unreadable record is never a pass.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.handlers._canary_gateway_setting import unset_message
from omnibase_infra.models.model_c16_receipt_identity_request import (
    ModelC16ReceiptIdentityRequest,
)
from omnibase_infra.models.model_c16_receipt_identity_result import (
    ModelC16ReceiptIdentityResult,
)

_EXIT_PASS = 0
_EXIT_FINDINGS = 1


def _probe_argv(request: ModelC16ReceiptIdentityRequest, record: Path) -> list[str]:
    argv = [sys.executable, request.probe_script, "--record", str(record)]
    if request.replay_path:
        return [*argv, "--replay", request.replay_path]
    return [
        *argv,
        "--base-url",
        request.base_url,
        "--credential-env",
        request.credential_ref,
        "--terminal-topic",
        request.terminal_topic,
        "--runner-identity",
        request.runner_identity,
        "--budget-seconds",
        str(request.budget_seconds),
    ]


class HandlerC16ReceiptIdentity:
    """Grade C16 by running its probe; only a pass reads success."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelC16ReceiptIdentityRequest
    ) -> ModelC16ReceiptIdentityResult:
        with tempfile.TemporaryDirectory() as scratch:
            record_path = (
                Path(request.record_path)
                if request.record_path
                else Path(scratch) / "c16-receipt-identity.json"
            )
            if not request.replay_path and not request.base_url:
                return self._could_not_run(unset_message("C16"))
            try:
                done = subprocess.run(
                    _probe_argv(request, record_path),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=request.timeout_seconds,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                return self._could_not_run(f"C16 probe did not finish: {exc}")
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                return self._could_not_run(
                    f"C16 probe exit {done.returncode} left no readable record: "
                    f"{exc}; stderr: {done.stderr.strip()[-400:]}"
                )
        probes = tuple(
            dict(item) for item in record.get("probes", []) if isinstance(item, dict)
        )
        verdict = str(record.get("verdict", "could_not_run"))
        detail = str(record.get("detail", ""))
        if done.returncode not in (_EXIT_PASS, _EXIT_FINDINGS):
            return self._could_not_run(detail or f"probe exit {done.returncode}")
        passed = done.returncode == _EXIT_PASS and verdict == "pass"
        return ModelC16ReceiptIdentityResult(
            success=passed,
            outcome="pass" if passed else "fail",
            detail=detail,
            probes=probes,
            error_message=None if passed else detail or f"verdict {verdict}",
        )

    @staticmethod
    def _could_not_run(message: str) -> ModelC16ReceiptIdentityResult:
        return ModelC16ReceiptIdentityResult(
            success=False, outcome="could_not_run", error_message=message
        )
