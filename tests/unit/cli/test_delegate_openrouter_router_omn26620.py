# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OpenRouter's routers answer from the model they pick (OMN-26620 AC111).

An id under ``openrouter/`` (``openrouter/free``, ``openrouter/auto`` and the
others OpenRouter lists) is a router: OpenRouter hands the task to a model of
its choosing, so the accepted attempt always names another model. Failure
modes this file catches:

* a router asked for and answered by the model it picked is refused, so a
  customer's router can never pass a test or run a task (seen 2026-12-05:
  ``openrouter/free`` answered by ``example-vendor/example-model-550b:free``);
* the router exemption leaks to ordinary models, so an answer from a model the
  customer did not choose is accepted (OMN-20844 MODEL-OR-REFUSE weakened);
* a look-alike id (``openrouterx/free``, ``vendor/openrouter/free``) is taken for
  a router;
* the receipt hides which model answered a router's run.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from omnibase_core.enums.enum_skill_result_status import EnumSkillResultStatus
from omnibase_core.models.dispatch.model_skill_result import ModelSkillResult
from omnibase_infra.cli.cli_delegate import (
    _delegate_receipt_evidence_error,
    _write_local_run_files,
    is_openrouter_router,
)
from omnibase_infra.cli.model_delegate_run_addressing import ModelDelegateRunAddressing
from omnibase_infra.enums.enum_delegate_locus import EnumDelegateLocus
from omnibase_infra.runtime_identity import collect_runtime_identity

pytestmark = pytest.mark.unit

_RESULT_MODEL = (
    "omnimarket.models.delegation.wire."
    "model_delegate_skill_response.ModelDelegateSkillCompleted"
)
_IN_PROCESS = ModelDelegateRunAddressing(
    locus=EnumDelegateLocus.IN_PROCESS, bus="inmemory"
)
_BYOK = "byok-openrouter"
_ROUTER = "openrouter/free"
_PICKED = "example-vendor/example-model-550b:free"


def _receipt(model_id: str) -> ModelSkillResult[dict[str, object]]:
    return ModelSkillResult(
        skill_name="node_delegate_skill_orchestrator",
        node_name="node_delegate_skill_orchestrator",
        status=EnumSkillResultStatus.SUCCESS,
        correlation_id=uuid4(),
        run_id=uuid4(),
        exit_code=0,
        duration_ms=1200,
        result={
            "status": "completed",
            "task_type": "document",
            "model_name": model_id,
            "provider": "cheap_cloud",
            "response": "OK",
            "attempts": [
                {
                    "tier": "cheap_cloud",
                    "backend_id": _BYOK,
                    "model_id": model_id,
                    "quality_gate_passed": True,
                    "quality_score": 1.0,
                    "cost_usd": 0.0,
                    "failure_class": None,
                    "error_message": "",
                    "acceptance_decision": "accept",
                    "acceptance_reason": "quality_bar_met",
                    "substituted_from_backend_id": None,
                }
            ],
            "terminal_failure_cause": None,
        },
        result_model=_RESULT_MODEL,
        runtime_identity=collect_runtime_identity(config_source="test"),
    )


def _written(tmp_path: Path, model_id: str, requested_model: str) -> dict[str, object]:
    receipt = _receipt(model_id)
    _write_local_run_files(
        receipt=receipt,
        state_root=tmp_path,
        prompt="Reply with exactly: OK",
        task_type="document",
        task_type_resolution="explicit",
        addressing=_IN_PROCESS,
        requested_backend_id=_BYOK,
        requested_model=requested_model,
    )
    run_dir = tmp_path / "runs" / str(receipt.run_id)
    return json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))


class TestWhatIsARouter:
    @pytest.mark.parametrize(
        "model_id",
        [
            "openrouter/free",
            "openrouter/auto",
            "openrouter/auto-beta",
            "openrouter/pareto-code",
        ],
    )
    def test_ids_under_openrouter_are_routers(self, model_id: str) -> None:
        assert is_openrouter_router(model_id)

    @pytest.mark.parametrize(
        "model_id",
        [
            "example-vendor/example-model-550b:free",
            "openrouterx/free",
            "vendor/openrouter/free",
            "openrouter",
            "openrouter/",
            "",
        ],
    )
    def test_other_ids_are_not(self, model_id: str) -> None:
        assert not is_openrouter_router(model_id)


class TestARouterAnswersFromThePickedModel:
    def test_a_router_answered_by_the_model_it_picked_is_accepted(self) -> None:
        assert (
            _delegate_receipt_evidence_error(
                _receipt(_PICKED), requested_backend_id=_BYOK, requested_model=_ROUTER
            )
            is None
        )

    def test_a_router_answered_by_itself_is_accepted(self) -> None:
        assert (
            _delegate_receipt_evidence_error(
                _receipt(_ROUTER), requested_backend_id=_BYOK, requested_model=_ROUTER
            )
            is None
        )

    def test_an_ordinary_model_answered_by_another_is_still_refused(self) -> None:
        defect = _delegate_receipt_evidence_error(
            _receipt(_PICKED),
            requested_backend_id=_BYOK,
            requested_model="google/gemma-4-31b-it:free",
        )
        assert defect is not None
        assert "google/gemma-4-31b-it:free" in defect and _PICKED in defect

    def test_a_look_alike_router_id_answered_by_another_is_refused(self) -> None:
        defect = _delegate_receipt_evidence_error(
            _receipt(_PICKED),
            requested_backend_id=_BYOK,
            requested_model="openrouterx/free",
        )
        assert defect is not None


class TestTheReceiptNamesWhoAnswered:
    def test_the_receipt_names_the_router_and_the_model_that_answered(
        self, tmp_path: Path
    ) -> None:
        written = _written(tmp_path, _PICKED, _ROUTER)
        assert written["requested_model"] == _ROUTER
        assert written["model_choice_honoured"] is True
        assert written["router_answered_by"] == _PICKED

    def test_an_ordinary_model_names_no_router_answer(self, tmp_path: Path) -> None:
        written = _written(tmp_path, _PICKED, _PICKED)
        assert written["router_answered_by"] is None
