# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration coverage: persistent contract reconciliation recovers (OMN-27237).

Boots a real on-disk contract through the real discovery loader and
``wire_from_manifest`` against a bus that is down for boot and every bounded
retry, then asserts the persistent reconciliation loop attaches it once the
bus returns and reports the outcome to the readiness hook.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from omnibase_infra.event_bus.enum_contract_attach_status import (
    EnumContractAttachStatus,
)
from omnibase_infra.event_bus.model_topic_readiness_config import (
    ModelTopicReadinessConfig,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    run_not_ready_reconciliation_loop,
)
from tests.unit.runtime.auto_wiring.test_failed_attach_reconciliation_omn18110 import (
    CONTRACT_NAME,
    TOPICS,
    AlwaysReadyProvisioner,
    _boot_with_timeout,
)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_persistent_loop_attaches_after_bus_returns(tmp_path: Path) -> None:
    assert (
        inspect.signature(run_not_ready_reconciliation_loop)
        .parameters["persist_until_attached"]
        .default
        is True
    )
    max_attempts = 2
    manifest, engine, bus, attach_out = await _boot_with_timeout(
        tmp_path, fail_first_n_calls=len(TOPICS) * (max_attempts + 1)
    )
    folded: list[object] = []

    async def _sleep(seconds: float) -> None:
        return None

    results = await run_not_ready_reconciliation_loop(
        manifest,
        attach_out,
        engine,
        bus,
        "test",
        provisioner=AlwaysReadyProvisioner(),
        readiness_config=ModelTopicReadinessConfig(),
        max_attempts=max_attempts,
        on_attempt=lambda _subscribed, rows: folded.append(rows),
        sleep=_sleep,
    )
    by_name = {r.contract_name: r for r in results}
    assert by_name[CONTRACT_NAME].status is EnumContractAttachStatus.ATTACHED
    assert len(folded) == max_attempts + 1
