# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration: the ephemeral runtime node's contract on disk routes both operations (OMN-27241).

Loads the shipped ``contract.yaml``, resolves the ``ephemeral_runtime.plan`` and
``ephemeral_runtime.receipt`` handlers and their input models by the module paths the
contract declares, and builds a request from the contract's own ``config`` block. A
contract that names a handler or model that does not import fails here, not at runtime
boot; a plan for a stable lane host is refused through the routed handler.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

import omnibase_infra.nodes.node_ephemeral_runtime_plan_compute as node_pkg
from omnibase_infra.lab_proof.model_lab_proof_plan import ModelLabProofPlan
from omnibase_infra.lab_proof.model_lab_proof_subject import ModelLabProofSubject
from omnibase_infra.models.prepr_pool import PreprPoolTargetRefusedError

pytestmark = pytest.mark.integration

SHA = "a" * 40
DIGEST = "sha256:" + "b" * 64


def _resolve(module: str, name: str) -> type:
    return getattr(importlib.import_module(module), name)


def _contract() -> dict:
    path = Path(node_pkg.__file__).parent / "contract.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _route(contract: dict, operation: str) -> dict:
    matches = [
        h
        for h in contract["handler_routing"]["handlers"]
        if h["operation"] == operation
    ]
    assert len(matches) == 1
    return matches[0]


def _request(contract: dict, proof_slug: str, host: str) -> object:
    route = _route(contract, "ephemeral_runtime.plan")
    request_cls = _resolve(route["input_model"]["module"], route["input_model"]["name"])
    return request_cls(
        proof_slug=proof_slug,
        host=host,
        candidate_digest=DIGEST,
        subject=ModelLabProofSubject(
            repo="OmniNode-ai/omnibase_infra",
            pr_number=6700,
            head_sha=SHA,
            base_sha="c" * 40,
            proved_sha=SHA,
            fetch_ref="refs/pull/6700/head",
        ),
        infra_sha=SHA,
        workdir_root="/var/ephemeral-runtimes",
        compose_file="docker/docker-compose.e2e.yml",
        **contract["config"],
    )


@pytest.mark.parametrize(
    ("operation", "handler_name", "request_name"),
    [
        (
            "ephemeral_runtime.plan",
            "HandlerEphemeralRuntimePlan",
            "ModelEphemeralRuntimeRequest",
        ),
        (
            "ephemeral_runtime.receipt",
            "HandlerEphemeralRuntimeReceipt",
            "ModelEphemeralRuntimeReceiptRequest",
        ),
    ],
)
def test_contract_declared_handler_and_models_import(
    operation: str, handler_name: str, request_name: str
) -> None:
    route = _route(_contract(), operation)
    handler_cls = _resolve(route["handler"]["module"], route["handler"]["name"])
    request_cls = _resolve(route["input_model"]["module"], route["input_model"]["name"])
    assert handler_cls.__name__ == handler_name
    assert request_cls.__name__ == request_name


def test_contract_routed_plan_gives_two_proofs_two_projects() -> None:
    contract = _contract()
    route = _route(contract, "ephemeral_runtime.plan")
    handler = _resolve(route["handler"]["module"], route["handler"]["name"])()
    plans = [
        handler.handle(_request(contract, slug, "lab-host-a"))
        for slug in ("pr-1-head", "pr-2-head")
    ]
    assert all(isinstance(p, ModelLabProofPlan) for p in plans)
    assert plans[0].run_key != plans[1].run_key


def test_contract_routed_plan_refuses_a_stable_lane_host() -> None:
    contract = _contract()
    route = _route(contract, "ephemeral_runtime.plan")
    handler = _resolve(route["handler"]["module"], route["handler"]["name"])()
    with pytest.raises(PreprPoolTargetRefusedError):
        handler.handle(_request(contract, "pr-3-head", "omnibase-infra-prod"))
