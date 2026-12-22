# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""An HTTPS gateway edge for tests: its config, and the cloud entrance it calls (OMN-27600)."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import yaml

from omnibase_core.models.contracts.model_ingest_contract import compute_event_id
from omnibase_core.models.core.model_envelope_metadata import ModelEnvelopeMetadata
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.nodes.node_bus_forwarder_effect.models import (
    ModelGatewayForwarderRuntimeConfig,
)
from omnibase_infra.runtime.gateway_forwarder import (
    load_gateway_forwarder_runtime_config,
)

TENANT_ID = UUID("79afa726-3852-464f-b7a4-d4b8b9c75ee7")
TENANT_SLUG = "beta-gateway-canary-79afa7263852"
PRINCIPAL_ID = "t-79afa7263852464fb7a4d4b8b9c75ee7"
RUNTIME_ID = "runtime-a"
TOKEN = "fixture-token"
COMMAND_TOPIC = "onex.cmd.omnibase-infra.delegation-inference-request.v1"
RESPONSE_TOPIC = "onex.evt.omnibase-infra.inference-response.v1"
PULL_URL = "https://cloud.example.test/v1/gateway/batch-pull"
INGEST_URL = "https://cloud.example.test/v1/gateway/batch-ingest"
ATTACH_PATH = "/v1/gateway/attach"
HEARTBEAT_PATH = "/v1/gateway/heartbeat"
DETACH_PATH = "/v1/gateway/detach"
HEARTBEAT_INTERVAL_SECONDS = 1
SESSION_TTL_SECONDS = 3600

KAFKA_LOCAL_BUS: dict[str, object] = {
    "bootstrap_servers": "redpanda:9092",
    "environment": "edge-local",
    "enable_auto_commit": False,
    "auto_offset_reset": "earliest",
}


def edge_config(
    tmp_path: Path,
    *,
    local_bus: dict[str, object] | None = None,
    pull_url: str = PULL_URL,
    **forwarder: object,
) -> ModelGatewayForwarderRuntimeConfig:
    """Load the shipped contract through the real loader, opted in to HTTPS both ways."""
    overlay = {
        "forwarder": {
            "tenant_identity": {
                "tenant_id": str(TENANT_ID),
                "tenant_slug": TENANT_SLUG,
                "principal_id": PRINCIPAL_ID,
            },
            "local_transport_flavor": "containerized",
            "mirror_topic_set": "node_bus_forwarder_effect",
            "https_ingest_set": "node_bus_forwarder_effect",
            "https_inbound_set": "node_bus_forwarder_effect",
            "runtime_id": RUNTIME_ID,
            "dedupe_store_path": str(tmp_path / "delivery.sqlite3"),
            **forwarder,
        },
        "local_bus": local_bus or {"source": "container"},
    }
    config_path = tmp_path / "gateway-forwarder.yaml"
    config_path.write_text(yaml.safe_dump(overlay), encoding="utf-8")
    ref_map_path = tmp_path / "ref-map.yaml"
    ref_map_path.write_text(
        yaml.safe_dump(
            {
                "gateway.cloud.https.ingest_url": INGEST_URL,
                "gateway.cloud.https.pull_url": pull_url,
            }
        ),
        encoding="utf-8",
    )
    return load_gateway_forwarder_runtime_config(
        config_path, broker_ref_map_path=ref_map_path
    )


async def resolve_token(_reference: str = "") -> str | None:
    return TOKEN


def command_record(
    *,
    topic: str = COMMAND_TOPIC,
    tenant_id: UUID = TENANT_ID,
    prompt: str = "hello",
) -> tuple[ModelEventEnvelope[dict[str, object]], dict[str, object]]:
    """One cloud command and the wire record the pull route serves for it."""
    envelope = ModelEventEnvelope[dict[str, object]](
        payload={"prompt": prompt},
        correlation_id=uuid4(),
        event_type="omnibase-infra.delegation-inference-request",
        metadata=ModelEnvelopeMetadata(
            tags={
                "source_tenant_id": str(tenant_id),
                "source_tenant_principal_id": PRINCIPAL_ID,
            }
        ),
    )
    return envelope, wire_record(topic, envelope.model_dump_json().encode("utf-8"))


def wire_record(topic: str, value: bytes) -> dict[str, object]:
    headers = {"destination": RUNTIME_ID, "schema_version": "1.0.0"}
    key = b"k"
    return {
        "event_id": compute_event_id(
            topic, key, value, {n: t.encode("utf-8") for n, t in headers.items()}
        ),
        "topic": topic,
        "key": base64.b64encode(key).decode("ascii"),
        "value": base64.b64encode(value).decode("ascii"),
        "headers": headers,
    }


class FakeCloud:
    """The cloud's one HTTPS entrance: batch-pull from a cursor, and batch-ingest.

    The cursor is a position in ``commands``, so asking again with an old cursor
    answers the same records, as the real route does.
    """

    def __init__(
        self,
        *commands: dict[str, object],
        answer: Callable[[httpx.Request], Awaitable[httpx.Response]] | None = None,
        require_attach: bool = True,
    ) -> None:
        self._pull_answer = answer or self._answer
        self.commands = list(commands)
        self.cursors_seen: list[str | None] = []
        self.pulls: list[httpx.Request] = []
        self.ingested: list[dict[str, object]] = []
        self.fail_next: list[int | httpx.HTTPError] = []
        # The cloud admits a pull only for a runtime whose session is attached
        # for the token's tenant. ``require_attach=False`` is the cloud as it
        # stood before OMN-27599's attach leg, for the tests of the pull alone.
        self._expires_at = datetime.now(UTC)
        self.require_attach = require_attach
        self.session_id: UUID | None = None
        self.attached_runtimes: set[str] = set()
        self.attach_calls: list[dict[str, object]] = []
        self.heartbeats: list[str] = []
        self.detaches: list[str] = []
        self.refuse_heartbeat: int | None = None
        self.pull_statuses: list[int] = []
        # Bearers a token exchange minted (OMN-27802): the outbound leg sends one
        # of these instead of the static ``TOKEN``; the list is the realm's own.
        self.minted_bearers: list[str] = []

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._route))

    async def _route(self, request: httpx.Request) -> httpx.Response:
        """The session routes are always the cloud's own; a test's ``answer`` serves the rest."""
        if request.url.path == ATTACH_PATH:
            return self._attach(request)
        if request.url.path == HEARTBEAT_PATH:
            return self._heartbeat(request)
        if request.url.path == DETACH_PATH:
            return self._detach(request)
        return await self._pull_answer(request)

    async def _answer(self, request: httpx.Request) -> httpx.Response:
        bearer = request.headers["authorization"].removeprefix("Bearer ")
        if bearer != TOKEN and bearer not in self.minted_bearers:
            return httpx.Response(401, json={"error": "token-invalid"})
        if request.url.path.endswith("/batch-ingest"):
            self.ingested.extend(json.loads(request.content)["records"])
            return httpx.Response(200, json={})
        self.pulls.append(request)
        if (
            self.require_attach
            and request.url.params.get("runtime_id") not in self.attached_runtimes
        ):
            self.pull_statuses.append(403)
            return httpx.Response(403, json={"error": "runtime-not-in-tenant"})
        if self.fail_next:
            failure = self.fail_next.pop(0)
            if isinstance(failure, int):
                return httpx.Response(failure, json={"error": "runtime-not-in-tenant"})
            raise failure
        cursor = request.url.params.get("cursor")
        self.cursors_seen.append(cursor)
        start = int(cursor or 0)
        end = min(start + int(request.url.params["max_records"]), len(self.commands))
        if start == end:
            await asyncio.sleep(0.02)
            self.pull_statuses.append(204)
            return httpx.Response(204)
        self.pull_statuses.append(200)
        return httpx.Response(
            200,
            json={"records": self.commands[start:end], "next_cursor": str(end)},
        )

    def _session(self) -> dict[str, object]:
        now = datetime.now(UTC)
        return {
            "session_id": str(self.session_id),
            "tenant_id": str(TENANT_ID),
            "tenant_slug": TENANT_SLUG,
            "principal_id": PRINCIPAL_ID,
            "keycloak_client_id": "ga-test",
            "edge_instance_id": RUNTIME_ID,
            "status": "ACTIVE",
            "attached_at": now.isoformat(),
            "last_heartbeat_at": now.isoformat(),
            "expires_at": self._expires_at.isoformat(),
        }

    def _attach(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.attach_calls.append(body)
        now = datetime.now(UTC)
        self._expires_at = now + timedelta(seconds=SESSION_TTL_SECONDS)
        self.session_id = uuid4()
        self.attached_runtimes.add(str(body["edge_instance_id"]))
        margin = 300
        return httpx.Response(
            200,
            json={
                "session": self._session(),
                "heartbeat_interval_seconds": HEARTBEAT_INTERVAL_SECONDS,
                "renewal": {
                    "mode": "RE_ATTACH",
                    "session_expires_at": self._expires_at.isoformat(),
                    "renew_not_before": (
                        self._expires_at - timedelta(seconds=margin + 30)
                    ).isoformat(),
                    "renew_at": (
                        self._expires_at - timedelta(seconds=margin)
                    ).isoformat(),
                    "margin_seconds": margin,
                    "jitter_seconds": 30,
                },
                # The edge's wire model of the node's session event (OMN-28109).
                "session_event": {
                    "event_type": "ATTACHED",
                    "session_id": str(self.session_id),
                    "tenant_id": str(TENANT_ID),
                    "tenant_slug": TENANT_SLUG,
                    "principal_id": PRINCIPAL_ID,
                    "edge_instance_id": RUNTIME_ID,
                    "emitted_at": now.isoformat(),
                },
            },
        )

    def _heartbeat(self, request: httpx.Request) -> httpx.Response:
        if self.refuse_heartbeat is not None:
            return httpx.Response(self.refuse_heartbeat, json={"error": "session-lost"})
        session_id = json.loads(request.content)["session_id"]
        if session_id != str(self.session_id):
            return httpx.Response(404, json={"error": "session-not-found"})
        self.heartbeats.append(session_id)
        return httpx.Response(200, json={"session": self._session()})

    def _detach(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.detaches.append(str(body["reason"]))
        self.attached_runtimes.clear()
        return httpx.Response(200, json={})


__all__ = [
    "ATTACH_PATH",
    "DETACH_PATH",
    "HEARTBEAT_INTERVAL_SECONDS",
    "HEARTBEAT_PATH",
    "COMMAND_TOPIC",
    "INGEST_URL",
    "KAFKA_LOCAL_BUS",
    "PRINCIPAL_ID",
    "PULL_URL",
    "RESPONSE_TOPIC",
    "RUNTIME_ID",
    "TENANT_ID",
    "TENANT_SLUG",
    "TOKEN",
    "FakeCloud",
    "command_record",
    "edge_config",
    "resolve_token",
    "wire_record",
]
