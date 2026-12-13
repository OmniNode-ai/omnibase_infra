# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One isolated runtime per proof: its plan, its teardown and its receipt (OMN-27241).

Plan section 10.8 first slice: start one runtime from its own broker, database
and cache, prove it is up, tear it down, and record a receipt naming the
candidate digest. These tests pin the plan's isolation and the receipt's
verdict; the host work between them is node_lab_proof_run_effect.
"""

from __future__ import annotations

import pytest

from omnibase_infra.lab_proof.enum_lab_proof_step_id import EnumLabProofStepId
from omnibase_infra.lab_proof.enum_lab_proof_step_phase import EnumLabProofStepPhase
from omnibase_infra.lab_proof.model_lab_proof_observation import (
    ModelLabProofObservation,
)
from omnibase_infra.lab_proof.model_lab_proof_plan import ModelLabProofPlan
from omnibase_infra.lab_proof.model_lab_proof_run_report import (
    ModelLabProofRunReport,
)
from omnibase_infra.lab_proof.model_lab_proof_subject import ModelLabProofSubject
from omnibase_infra.models.ephemeral_runtime.enum_ephemeral_runtime_verdict import (
    EnumEphemeralRuntimeVerdict,
)
from omnibase_infra.models.ephemeral_runtime.model_ephemeral_runtime_receipt import (
    ModelEphemeralRuntimeReceipt,
)
from omnibase_infra.models.ephemeral_runtime.model_ephemeral_runtime_receipt_request import (
    ModelEphemeralRuntimeReceiptRequest,
)
from omnibase_infra.models.ephemeral_runtime.model_ephemeral_runtime_request import (
    ModelEphemeralRuntimeRequest,
)
from omnibase_infra.models.prepr_pool import PreprPoolTargetRefusedError
from omnibase_infra.nodes.node_ephemeral_runtime_plan_compute.handler_ephemeral_runtime_plan import (
    HandlerEphemeralRuntimePlan,
)
from omnibase_infra.nodes.node_ephemeral_runtime_plan_compute.handler_ephemeral_runtime_receipt import (
    HandlerEphemeralRuntimeReceipt,
)

pytestmark = pytest.mark.unit

_ID = EnumLabProofStepId
_P = EnumLabProofStepPhase
SHA = "a" * 40
DIGEST = "sha256:" + "b" * 64
E2E_DEFAULTS = ("omnibase-infra-e2e", "omnibase-infra-network")


def _request(
    proof_slug: str = "pr-6700-head", host: str = "lab-host-a"
) -> ModelEphemeralRuntimeRequest:
    return ModelEphemeralRuntimeRequest(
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
        port_min=41000,
        port_max=58999,
        up_timeout_seconds=600,
        step_timeout_seconds=60,
    )


def _plan(request: ModelEphemeralRuntimeRequest | None = None) -> ModelLabProofPlan:
    return HandlerEphemeralRuntimePlan().handle(request or _request())


def _all_text(plan: ModelLabProofPlan) -> str:
    parts: list[str] = []
    for step in plan.steps:
        parts.extend(step.argv)
        parts.extend(step.env.values())
    return "\n".join(parts)


def test_every_compose_step_runs_in_the_proof_own_project() -> None:
    plan = _plan()
    compose = [s for s in plan.steps if s.argv[:2] == ("docker", "compose")]
    assert {s.step_id for s in compose} >= {_ID.UP, _ID.DOWN}
    projects = {s.argv[s.argv.index("-p") + 1] for s in compose}
    assert len(projects) == 1
    (project,) = projects
    assert project.startswith("onex-eph-")


def test_nothing_in_the_plan_names_the_e2e_defaults_or_a_stable_lane() -> None:
    text = _all_text(_plan())
    for forbidden in E2E_DEFAULTS:
        assert forbidden not in text
    assert "omnibase-infra-prod" not in text


def test_two_proofs_share_no_container_network_volume_or_port() -> None:
    a = _plan(_request("pr-1-head"))
    b = _plan(_request("pr-2-head"))
    up_a = next(s for s in a.steps if s.step_id is _ID.UP)
    up_b = next(s for s in b.steps if s.step_id is _ID.UP)
    shared = {
        k
        for k, v in up_a.env.items()
        if up_b.env.get(k) == v and k != "ONEX_CANDIDATE_DIGEST"
    }
    assert shared == set(), shared


def test_the_runtime_has_its_own_database_broker_and_cache() -> None:
    up = next(s for s in _plan().steps if s.step_id is _ID.UP)
    for key in (
        "OMNIBASE_INFRA_POSTGRES_CONTAINER",
        "OMNIBASE_INFRA_REDPANDA_CONTAINER",
        "OMNIBASE_INFRA_VALKEY_CONTAINER",
        "OMNIBASE_INFRA_NETWORK",
        "OMNIBASE_INFRA_POSTGRES_VOLUME",
        "OMNIBASE_INFRA_REDPANDA_VOLUME",
        "OMNIBASE_INFRA_VALKEY_VOLUME",
        "POSTGRES_PORT",
        "KAFKA_PORT",
        "VALKEY_PORT",
    ):
        assert up.env[key], key
        assert "e2e" not in up.env[key]


def test_phases_run_setup_prove_teardown_then_residue() -> None:
    phases = [s.phase for s in _plan().steps]
    assert phases == sorted(phases, key=list(_P).index)
    assert {_P.SETUP, _P.PROVE, _P.TEARDOWN, _P.RESIDUE} <= set(phases)


def test_teardown_removes_volumes_and_residue_is_read_by_project_label() -> None:
    plan = _plan()
    down = next(s for s in plan.steps if s.step_id is _ID.DOWN)
    assert "-v" in down.argv
    for step_id in (_ID.RESIDUE_CONTAINERS, _ID.RESIDUE_VOLUMES, _ID.RESIDUE_NETWORKS):
        step = next(s for s in plan.steps if s.step_id is step_id)
        assert step.expect_stdout_empty
        assert any("com.docker.compose.project=onex-eph-" in a for a in step.argv)


def test_a_positive_control_lists_the_runtime_while_it_is_up() -> None:
    plan = _plan()
    order = [s.step_id for s in plan.steps]
    control = next(s for s in plan.steps if s.step_id is _ID.HEALTH_RUNTIME_MAIN)
    assert control.expect_stdout_nonempty
    assert order.index(_ID.HEALTH_RUNTIME_MAIN) < order.index(_ID.DOWN)
    assert any("com.docker.compose.project=onex-eph-" in a for a in control.argv)


def test_the_candidate_digest_rides_the_up_step() -> None:
    up = next(s for s in _plan().steps if s.step_id is _ID.UP)
    assert up.env["ONEX_CANDIDATE_DIGEST"] == DIGEST


@pytest.mark.parametrize("host", ["omnibase-infra", "omnibase-infra-prod"])
def test_a_stable_host_is_refused(host: str) -> None:
    with pytest.raises(PreprPoolTargetRefusedError):
        _plan(_request(host=host))


def test_a_digest_that_is_not_sha256_is_refused() -> None:
    with pytest.raises(ValueError):
        ModelEphemeralRuntimeRequest.model_validate(
            {**_request().model_dump(), "candidate_digest": "latest"}
        )


def _report(
    plan: ModelLabProofPlan, *, bad: frozenset[_ID] = frozenset()
) -> ModelLabProofRunReport:
    obs = tuple(
        ModelLabProofObservation(
            step_id=s.step_id,
            phase=s.phase,
            attribution=s.attribution,
            ran=True,
            exit_code=0 if s.step_id not in bad else 1,
            expectation_met=s.step_id not in bad,
            ok=s.step_id not in bad,
        )
        for s in plan.steps
    )
    return ModelLabProofRunReport(
        run_key=plan.run_key,
        host=plan.host,
        started_at="2026-12-13T00:00:00Z",
        finished_at="2026-12-13T00:01:00Z",
        aborted_at=next((o.step_id for o in obs if not o.ok), None),
        observations=obs,
    )


def _receipt(bad: frozenset[_ID] = frozenset()) -> ModelEphemeralRuntimeReceipt:
    request = _request()
    plan = _plan(request)
    return HandlerEphemeralRuntimeReceipt().handle(
        ModelEphemeralRuntimeReceiptRequest(
            request=request, plan=plan, report=_report(plan, bad=bad)
        )
    )


def test_a_clean_run_records_a_pass_receipt_naming_the_digest() -> None:
    receipt = _receipt()
    assert receipt.verdict is EnumEphemeralRuntimeVerdict.PASS
    assert receipt.candidate_digest == DIGEST
    assert receipt.torn_down and receipt.residue_empty
    assert receipt.compose_project.startswith("onex-eph-")


@pytest.mark.parametrize(
    "bad",
    [
        {_ID.UP},
        {_ID.HEALTH_RUNTIME_MAIN},
        {_ID.DOWN},
        {_ID.RESIDUE_CONTAINERS},
        {_ID.RESIDUE_VOLUMES},
        {_ID.RESIDUE_NETWORKS},
    ],
)
def test_any_failed_step_is_not_a_pass(bad: set[_ID]) -> None:
    receipt = _receipt(frozenset(bad))
    assert receipt.verdict is EnumEphemeralRuntimeVerdict.FAIL
    assert receipt.candidate_digest == DIGEST


def test_residue_left_behind_is_named_in_the_receipt() -> None:
    receipt = _receipt(frozenset({_ID.RESIDUE_VOLUMES}))
    assert not receipt.residue_empty


def test_the_contract_routes_both_handlers() -> None:
    from pathlib import Path

    import yaml

    path = (
        Path(__file__).resolve().parents[4]
        / "src/omnibase_infra/nodes/node_ephemeral_runtime_plan_compute/contract.yaml"
    )
    contract = yaml.safe_load(path.read_text(encoding="utf-8"))
    routed = {
        h["operation"]: h["handler"]["name"]
        for h in contract["handler_routing"]["handlers"]
    }
    assert routed == {
        "ephemeral_runtime.plan": "HandlerEphemeralRuntimePlan",
        "ephemeral_runtime.receipt": "HandlerEphemeralRuntimeReceipt",
    }


def test_teardown_carries_the_same_names_as_the_start() -> None:
    """A down without the names resolves the e2e defaults and would remove that stack."""
    plan = _plan()
    up = next(s for s in plan.steps if s.step_id is _ID.UP)
    down = next(s for s in plan.steps if s.step_id is _ID.DOWN)
    assert down.env == up.env


PORT_KEYS = (
    "POSTGRES_PORT",
    "KAFKA_PORT",
    "VALKEY_PORT",
    "REDPANDA_ADMIN_PORT",
    "REDPANDA_SCHEMA_REGISTRY_PORT",
    "REDPANDA_PANDAPROXY_PORT",
)


@pytest.mark.parametrize("proof_slug", [f"pr-{n}-head" for n in range(40)])
def test_every_published_port_is_set_distinct_and_in_range(proof_slug: str) -> None:
    """A port left to the compose default collides: the broker admin port did on the lab."""
    up = next(s for s in _plan(_request(proof_slug)).steps if s.step_id is _ID.UP)
    ports = [int(up.env[key]) for key in PORT_KEYS]
    assert len(set(ports)) == len(PORT_KEYS)
    assert all(41000 <= p <= 58999 for p in ports)
