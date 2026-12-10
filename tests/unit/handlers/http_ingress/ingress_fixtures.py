# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handlers the ingress tests bind by contract (OMN-21288).

``HandlerWebhook`` mirrors the GitHub webhook route: HMAC over the raw body,
header fields mapped into the request model. ``HandlerTenantRead`` mirrors a
tenant-scoped GET read. Neither imports a web framework.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelWebhookRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event: str
    delivery_id: str
    body: bytes


class ModelHttpAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status_code: int
    body: dict[str, str]


class HandlerWebhook:
    def __init__(self) -> None:
        self.seen: list[ModelWebhookRequest] = []
        self.started = False
        self.stopped = False

    async def startup(self) -> None:
        self.started = True

    async def shutdown(self) -> None:
        self.stopped = True

    async def handle(self, request: ModelWebhookRequest) -> ModelHttpAnswer:
        self.seen.append(request)
        return ModelHttpAnswer(
            status_code=202,
            body={"event": request.event, "delivery": request.delivery_id},
        )


class ModelTenantReadRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    limit: int = 5


class HandlerTenantRead:
    async def handle(self, request: ModelTenantReadRequest) -> ModelHttpAnswer:
        return ModelHttpAnswer(
            status_code=200,
            body={"tenant": request.tenant_id, "limit": str(request.limit)},
        )


class HandlerFailingStartup:
    async def startup(self) -> None:
        raise RuntimeError("pool unreachable")

    async def shutdown(self) -> None:
        return None

    async def handle(self, request: ModelTenantReadRequest) -> ModelHttpAnswer:
        return ModelHttpAnswer(status_code=200, body={})


class HandlerUntyped:
    async def handle(self, request):
        return None


class HandlerNeedsConstructorArgs:
    def __init__(self, store: object) -> None:
        self.store = store

    async def handle(self, request: ModelTenantReadRequest) -> ModelHttpAnswer:
        return ModelHttpAnswer(status_code=200, body={})
