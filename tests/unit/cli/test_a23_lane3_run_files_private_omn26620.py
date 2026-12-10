# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26620 Amendment 23, item 8 (AC120): run files are private.

A fresh home with umask 022 used to leave ``~/.onex_state`` at 755, run folders
at 755 and run files at 644 (664 under umask 002). Prompts and answers sit in
those files, so the state root and the run folders are 700 and the files 600.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest

from omnibase_core.enums.enum_skill_result_status import EnumSkillResultStatus
from omnibase_core.models.dispatch.model_skill_result import ModelSkillResult
from omnibase_infra.cli.cli_delegate import _write_local_run_files
from omnibase_infra.cli.model_delegate_run_addressing import ModelDelegateRunAddressing
from omnibase_infra.enums.enum_delegate_locus import EnumDelegateLocus
from omnibase_infra.runtime_identity import collect_runtime_identity

pytestmark = pytest.mark.unit

_MODEL = (
    "omnimarket.models.delegation.wire."
    "model_delegate_skill_response.ModelDelegateSkillCompleted"
)


@pytest.fixture
def loose_umask() -> Iterator[None]:
    before = os.umask(0o002)  # the 664 / 775 of the report
    try:
        yield
    finally:
        os.umask(before)


def _receipt(*, accepted: bool) -> ModelSkillResult[dict[str, object]]:
    attempt = {
        "tier": "local",
        "backend_id": "local-coder",
        "model_id": "example-local-model-27b",
        "quality_gate_passed": accepted,
        "quality_score": 1.0 if accepted else 0.1,
        "cost_usd": 0.0,
        "failure_class": None if accepted else "quality_bar_missed",
        "error_message": "",
        "acceptance_decision": "accept" if accepted else "climb",
        "acceptance_reason": "quality_bar_met" if accepted else "below_bar",
    }
    return ModelSkillResult(
        skill_name="node_delegate_skill_orchestrator",
        node_name="node_delegate_skill_orchestrator",
        status=(
            EnumSkillResultStatus.SUCCESS if accepted else EnumSkillResultStatus.FAILED
        ),
        correlation_id=uuid4(),
        run_id=uuid4(),
        exit_code=0 if accepted else 1,
        duration_ms=10,
        result={
            "status": "completed" if accepted else "failed",
            "task_type": "summarization",
            "model_name": "example-local-model-27b",
            "provider": "local",
            "response": "OK" if accepted else "",
            "attempts": [attempt],
            "terminal_failure_cause": None if accepted else "quality_bar_missed",
        },
        result_model=_MODEL,
        runtime_identity=collect_runtime_identity(config_source="test"),
    )


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.parametrize("accepted", [True, False], ids=["answered", "failed"])
def test_a_fresh_state_root_and_its_run_files_are_private(
    tmp_path: Path, loose_umask: None, accepted: bool
) -> None:
    state_root = tmp_path / ".onex_state"  # a fresh home: nothing there yet
    receipt = _receipt(accepted=accepted)
    _write_local_run_files(
        receipt=receipt,
        state_root=state_root,
        prompt="Reply with exactly: OK",
        task_type="summarization",
        task_type_resolution="explicit",
        addressing=ModelDelegateRunAddressing(
            locus=EnumDelegateLocus.IN_PROCESS, bus="inmemory"
        ),
    )
    run_dir = state_root / "runs" / str(receipt.run_id)
    files = sorted(p for p in run_dir.iterdir())
    assert {p.name for p in files} >= {"result.txt", "receipt.json", "run.json"}
    assert _mode(state_root) == 0o700
    assert _mode(state_root / "runs") == 0o700
    assert _mode(run_dir) == 0o700
    assert {p.name: _mode(p) for p in files} == {p.name: 0o600 for p in files}
