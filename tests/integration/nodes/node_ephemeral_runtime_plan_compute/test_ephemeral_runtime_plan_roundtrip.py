# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Plan then receipt for one ephemeral runtime, through the real handlers (OMN-27241)."""

from __future__ import annotations

import pytest

from omnibase_infra.lab_proof.model_lab_proof_subject import ModelLabProofSubject
from omnibase_infra.models.ephemeral_runtime.model_ephemeral_runtime_request import (
    ModelEphemeralRuntimeRequest,
)
from omnibase_infra.nodes.node_ephemeral_runtime_plan_compute.handler_ephemeral_runtime_plan import (
    HandlerEphemeralRuntimePlan,
)

pytestmark = pytest.mark.integration

SHA = "a" * 40


def _request(slug: str) -> ModelEphemeralRuntimeRequest:
    return ModelEphemeralRuntimeRequest(
        proof_slug=slug,
        host="lab-host-a",
        candidate_digest="sha256:" + "b" * 64,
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


def test_same_slug_plans_identically_and_distinct_slugs_never_collide() -> None:
    handler = HandlerEphemeralRuntimePlan()
    first = handler.handle(_request("pr-1-head"))
    again = handler.handle(_request("pr-1-head"))
    other = handler.handle(_request("pr-2-head"))
    assert first == again
    assert first.run_key != other.run_key
