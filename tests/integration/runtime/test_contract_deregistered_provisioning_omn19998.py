# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: the kernel provisions the mixin's deregistration topic before it subscribes.

The topic has four segments, so the contract-first provisioner skips it; without
an explicit create the consumer start times out and the runtime crash-loops.
"""

from __future__ import annotations

import inspect
from uuid import UUID, uuid4

import pytest

from omnibase_core.models.events.contract_registration import (
    CONTRACT_DEREGISTERED_EVENT,
)
from omnibase_infra.handlers.deregistered_topic import provision_deregistered_topic
from omnibase_infra.runtime import service_kernel
from omnibase_infra.tools.contract_topic_extractor import ContractTopicExtractor

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_topic_is_created_and_returned() -> None:
    created: list[str] = []

    class _Provisioner:
        async def ensure_topic_exists(
            self, topic_name: str, *, correlation_id: UUID | None = None
        ) -> bool:
            created.append(topic_name)
            return True

    topic = await provision_deregistered_topic(_Provisioner(), uuid4())
    assert topic == CONTRACT_DEREGISTERED_EVENT
    assert created == [CONTRACT_DEREGISTERED_EVENT]
    assert await provision_deregistered_topic(None, uuid4()) == topic


def test_kernel_provisions_before_subscribing() -> None:
    source = inspect.getsource(service_kernel.bootstrap)
    provision = source.index("await provision_deregistered_topic(")
    subscribe = source.index("topic=contract_deregistered_topic", provision)
    assert provision < subscribe


def test_extractor_cannot_provision_four_segment_topics(tmp_path) -> None:
    (tmp_path / "topics.yaml").write_text(
        "topics:\n  - onex.evt.contract-deregistered.v1\n", encoding="utf-8"
    )
    assert ContractTopicExtractor().extract_from_skill_manifests(tmp_path) == []
