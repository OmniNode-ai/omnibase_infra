# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27397 -- a failed roll that replaced the runtime says which revision it applied.

Job 0e027ae3 replaced the runtime with 713ce720 and ended failed on the work-ledger
proof; the result named no revision, so readers took dev as not rolled. The verdict
stays failed. ``applied_revision`` and ``proof`` carry the second fact on the
deploy-result event and on the agent's ``/health`` ``last_result``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from aiohttp.test_utils import TestClient, TestServer
from deploy_agent.events import EnumRuntimeLane, ModelRebuildCompleted
from deploy_agent.health import create_health_app
from deploy_agent.job_state import JobStore
from deploy_agent.publisher import build_completion_payload

pytestmark = pytest.mark.unit

JOB = UUID("0e027ae3-6d1c-4f0e-9a39-0c5a5b2b9a10")
NEW_REVISION = "713ce7200" + "0" * 31


def _failed_job(store: JobStore, **kept: Any) -> None:
    store.accept(JOB, {"runtime_lane": "dev", "requested_by": "agent/x"})
    store.complete(
        JOB, status="failed", errors=["work ledger: no answer within 30s"], **kept
    )


def test_failed_job_publishes_the_applied_revision_and_proof(tmp_path: Path) -> None:
    store = JobStore(state_dir=tmp_path / "state")
    _failed_job(store, applied_revision=NEW_REVISION, proof="ledger_unproven")
    job = store.load(JOB)
    assert job is not None

    payload = build_completion_payload(job, NEW_REVISION)

    assert payload["applied_revision"] == NEW_REVISION
    assert payload["proof"] == "ledger_unproven"
    assert "applied_revision" in ModelRebuildCompleted.model_fields
    assert payload["runtime_lane"] == EnumRuntimeLane.DEV.value


def test_a_job_that_applied_nothing_says_so(tmp_path: Path) -> None:
    store = JobStore(state_dir=tmp_path / "state")
    _failed_job(store)
    job = store.load(JOB)
    assert job is not None

    payload = build_completion_payload(job, NEW_REVISION)

    assert payload["applied_revision"] == ""
    assert payload["proof"] is None


async def test_health_last_result_carries_the_applied_revision(tmp_path: Path) -> None:
    store = JobStore(state_dir=tmp_path / "state")
    _failed_job(store, applied_revision=NEW_REVISION, proof="ledger_unproven")
    client = TestClient(TestServer(create_health_app(store, lambda: "idle")))
    await client.start_server()
    try:
        body: dict[str, Any] = await (await client.get("/health")).json()
    finally:
        await client.close()

    last = body["last_result"]
    assert last["status"] == "failed"
    assert last["applied_revision"] == NEW_REVISION
    assert last["proof"] == "ledger_unproven"
