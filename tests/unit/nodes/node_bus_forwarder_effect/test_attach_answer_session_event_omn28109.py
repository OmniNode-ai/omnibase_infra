# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28109: the client parses the attach answer the gateway really sends.

The answer carries ``session_event`` beside ``session``,
``heartbeat_interval_seconds`` and ``renewal``. The node emits it with
``served_models``; the cloud edge (onex-api) re-serialises it through its own
wire model, which has no ``served_models``. Both shapes must parse, and any
other unknown key must still be refused.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from omnibase_infra.gateway.models.model_gateway_attachment import (
    ModelGatewayAttachment,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models import (
    EnumGatewayRenewalMode,
    EnumGatewaySessionEventType,
    EnumGatewaySessionStatus,
    ModelGatewayAttachResponse,
    ModelGatewayRenewalDirective,
    ModelGatewaySession,
    ModelGatewaySessionEvent,
)

pytestmark = pytest.mark.unit


def _node_answer() -> dict[str, object]:
    """The attach answer exactly as the gateway node serialises it."""
    now = datetime(2026, 12, 22, tzinfo=UTC)
    expires = now + timedelta(hours=1)
    session_id, tenant_id = uuid4(), uuid4()
    response = ModelGatewayAttachResponse(
        session=ModelGatewaySession(
            session_id=session_id,
            tenant_id=tenant_id,
            tenant_slug="acme",
            principal_id="t-acme",
            keycloak_client_id="ga-acme",
            edge_instance_id="runtime-a",
            status=EnumGatewaySessionStatus.ACTIVE,
            attached_at=now,
            last_heartbeat_at=now,
            expires_at=expires,
        ),
        heartbeat_interval_seconds=30,
        renewal=ModelGatewayRenewalDirective(
            mode=EnumGatewayRenewalMode.RE_ATTACH,
            session_expires_at=expires,
            renew_not_before=expires - timedelta(seconds=360),
            renew_at=expires - timedelta(seconds=300),
            margin_seconds=300,
            jitter_seconds=60,
        ),
        session_event=ModelGatewaySessionEvent(
            event_type=EnumGatewaySessionEventType.ATTACHED,
            session_id=session_id,
            tenant_id=tenant_id,
            tenant_slug="acme",
            principal_id="t-acme",
            edge_instance_id="runtime-a",
            emitted_at=now,
            served_models=("model-a",),
        ),
    )
    answer: dict[str, object] = json.loads(response.model_dump_json())
    return answer


def _edge_answer() -> dict[str, object]:
    """The same answer as the cloud edge re-serialises it: no ``served_models``."""
    answer = _node_answer()
    event = answer["session_event"]
    assert isinstance(event, dict)
    del event["served_models"]
    return answer


def test_the_node_answer_parses_with_its_session_event() -> None:
    attachment = ModelGatewayAttachment.model_validate_json(json.dumps(_node_answer()))
    assert attachment.session_event is not None
    assert attachment.session_event.event_type is EnumGatewaySessionEventType.ATTACHED
    assert attachment.session_event.served_models == ("model-a",)


def test_the_edge_answer_parses_without_served_models() -> None:
    attachment = ModelGatewayAttachment.model_validate_json(json.dumps(_edge_answer()))
    assert attachment.session_event is not None
    assert attachment.session_event.served_models == ()


@pytest.mark.parametrize("where", [None, "session_event"])
def test_an_unknown_key_is_still_refused(where: str | None) -> None:
    answer = _edge_answer()
    target = answer if where is None else answer[where]
    assert isinstance(target, dict)
    target["not_in_the_contract"] = True
    with pytest.raises(ValidationError) as refused:
        ModelGatewayAttachment.model_validate_json(json.dumps(answer))
    assert [error["type"] for error in refused.value.errors()] == ["extra_forbidden"]
    assert refused.value.errors()[0]["loc"][-1] == "not_in_the_contract"
