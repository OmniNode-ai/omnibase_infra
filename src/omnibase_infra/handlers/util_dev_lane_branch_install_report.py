# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The detector and summary log lines of the dev-lane branch installer (OMN-15920)."""

from __future__ import annotations

import logging

from omnibase_infra.enums.enum_dev_lane_branch_install_state import (
    EnumDevLaneBranchInstallState,
)
from omnibase_infra.handlers.service_dev_lane_container_io import WHOLE_FILE_STATES
from omnibase_infra.models.model_dev_lane_branch_install_readback import (
    ModelDevLaneBranchInstallReadback,
)
from omnibase_infra.models.model_dev_lane_branch_install_receipt import (
    ModelDevLaneBranchInstallReceipt,
)

logger = logging.getLogger(__name__)


def _short(sha: str) -> str:
    return sha[:12] if sha else "absent"


def report_one(readback: ModelDevLaneBranchInstallReadback) -> None:
    """The detector line for each file of an install that is not whole."""
    for row in readback.files:
        if row.state in WHOLE_FILE_STATES:
            continue
        logger.error(
            "BRANCH-INSTALL-MISSING: id=%s repo=%s pr=%s head=%s ticket=%s service=%s "
            "container=%s file=%s state=%s expected_sha256=%s observed_sha256=%s "
            "detail=%s friction_type=branch_install_missing",
            readback.install_key,
            readback.repo,
            readback.pr_text,
            readback.head[:12],
            readback.ticket,
            row.service,
            row.container[:12] or "none",
            row.path,
            row.state.value,
            _short(row.expected_sha256),
            _short(row.observed_sha256),
            row.detail or "-",
        )


def report(receipt: ModelDevLaneBranchInstallReceipt) -> None:
    """One summary line, and the detector line for every file that is not whole."""
    for readback in receipt.readbacks:
        if readback.state is EnumDevLaneBranchInstallState.PRESENT:
            continue
        if readback.state is EnumDevLaneBranchInstallState.REAPPLIED:
            logger.warning(
                "branch install REAPPLIED: id=%s repo=%s pr=%s head=%s files=%s "
                "readback=sha256-match restarted=%s",
                readback.install_key,
                readback.repo,
                readback.pr_text,
                readback.head[:12],
                len(readback.files),
                ",".join(c[:12] for c in receipt.restarted) or "none",
            )
        else:
            report_one(readback)
    states = [r.state for r in receipt.readbacks]
    logger.info(
        "branch installs: declared=%s present=%s reapplied=%s missing=%s released=%s",
        len(states),
        states.count(EnumDevLaneBranchInstallState.PRESENT),
        states.count(EnumDevLaneBranchInstallState.REAPPLIED),
        len(receipt.missing),
        len(receipt.released),
    )


__all__ = ["report", "report_one"]
