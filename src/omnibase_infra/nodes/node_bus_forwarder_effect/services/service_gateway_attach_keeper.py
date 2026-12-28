# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Keeps this machine's runtime attached to the cloud gateway (OMN-27599).

The cloud's pull route answers a runtime id only while the gateway's session
events show it attached for the token's tenant, so a forwarder that pulls must
also attach. This keeper does it over the same injected HTTPS client and the same
bearer token as the pull: attach, then a heartbeat every interval the cloud
named, then a fresh attach when a heartbeat is refused or the renewal instant the
cloud declared has come. The attach alone carries a newly minted token, because
the cloud ends a session with its token (OMN-28210). On close it detaches, and a machine that dies without
closing stops heartbeating, so its session lapses on the cloud's own clock.

The attach response is read through the gateway client's own model
(``ModelGatewayAttachment``), so the wire shape is the one ``GatewaySessionKeeper``
already parses. With a ``model_endpoint_url`` configured, the attach also names the
models that endpoint lists (OMN-28106): the list is read from this machine before
every attach, and a machine whose endpoint does not answer, or does not list a
model the deployment named, does not attach. This class differs from it only in the credential: the forwarder
holds a bearer token, not a client credential to exchange for one.

Named ``Node*`` for the reason ``NodeGatewayHttpsInboundSource`` is.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Final

import httpx
from pydantic import ValidationError

from omnibase_infra.errors import (
    InfraAuthenticationError,
    InfraTimeoutError,
    InfraUnavailableError,
    SecretResolutionError,
)
from omnibase_infra.gateway.models.model_gateway_attachment import (
    ModelGatewayAttachment,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_https_inbound_config import (
    ModelGatewayHttpsInboundConfig,
)

logger = logging.getLogger(__name__)

_ATTACH: Final[str] = "attach"
_HEARTBEAT: Final[str] = "heartbeat"
_DETACH: Final[str] = "detach"
_RETRY_SECONDS: Final[float] = 1.0
_RETRY_MAX_SECONDS: Final[float] = 30.0
_DETACH_REASON: Final[str] = "forwarder stopped"
_TRANSIENT_RESOLVE_ERRORS: Final[tuple[type[Exception], ...]] = (
    SecretResolutionError,
    InfraAuthenticationError,
    InfraTimeoutError,
    InfraUnavailableError,
)


class NodeGatewayAttachKeeper:
    """Attach, heartbeat, re-attach and detach for one runtime id."""

    def __init__(
        self,
        *,
        config: ModelGatewayHttpsInboundConfig,
        resolve_token: Callable[[], Awaitable[str | None]],
        resolve_attach_token: Callable[[], Awaitable[str | None]],
        client_factory: Callable[[], httpx.AsyncClient],
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config = config
        self._resolve_token = resolve_token
        self._resolve_attach_token = resolve_attach_token
        self._client_factory = client_factory
        self._clock = clock
        self._client: httpx.AsyncClient | None = None
        self._task: asyncio.Task[None] | None = None
        self._attached: asyncio.Event | None = None
        self._attachment: ModelGatewayAttachment | None = None

    async def start(self) -> None:
        """Open the client and start keeping the attach; the first attach is async."""
        if self._task is not None:
            return
        self._client = self._client_factory()
        self._attached = asyncio.Event()
        self._task = asyncio.create_task(self._keep(), name="gateway-attach-keeper")

    async def wait_attached(self, timeout: float) -> bool:
        """True once a session is held; False when none is within ``timeout``."""
        attached = self._attached
        if attached is None:
            return False
        try:
            await asyncio.wait_for(attached.wait(), timeout)
        except TimeoutError:
            return False
        return True

    async def close(self) -> None:
        """Stop heartbeating and detach, so the cloud drops the session at once."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        attachment, self._attachment = self._attachment, None
        if self._attached is not None:
            self._attached.clear()
        client, self._client = self._client, None
        if client is None:
            return
        try:
            if attachment is not None:
                await self._detach(client, attachment)
        finally:
            await client.aclose()

    async def _keep(self) -> None:
        client, attached = self._client, self._attached
        if client is None or attached is None:
            raise RuntimeError("the attach keeper is not started")
        delay = _RETRY_SECONDS
        while True:
            try:
                attachment = await self._attach(client)
                self._attachment = attachment
                attached.set()
                if attachment.renewal.renew_at > self._clock():
                    delay = _RETRY_SECONDS
                    await self._heartbeat_until_renewal(client, attachment)
                    continue
                # The session is held, but attaching again at once could be
                # answered the same way for as long as the gateway says so.
                logger.warning(
                    "gateway attach named a renewal instant that is not later than "
                    "now; attaching again in %.0fs",
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, _RETRY_MAX_SECONDS)
            except _TRANSIENT_RESOLVE_ERRORS as exc:
                # Not attached any more as far as this machine can tell: the
                # source holds its pulls until the next attach succeeds.
                attached.clear()
                logger.warning(
                    "gateway attach not held: %s; retrying in %.0fs", exc, delay
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, _RETRY_MAX_SECONDS)

    async def _heartbeat_until_renewal(
        self, client: httpx.AsyncClient, attachment: ModelGatewayAttachment
    ) -> None:
        """Return when a re-attach is due; raise when the cloud refuses the session."""
        while self._clock() < attachment.renewal.renew_at:
            await asyncio.sleep(attachment.heartbeat_interval_seconds)
            await self._post(
                client,
                _HEARTBEAT,
                {"session_id": str(attachment.session.session_id)},
                resolve=self._resolve_token,
            )

    async def _attach(self, client: httpx.AsyncClient) -> ModelGatewayAttachment:
        body: dict[str, object] = {"edge_instance_id": self._config.edge_instance}
        url = self._config.model_list_url
        if url is not None:
            body["served_models"] = await self._served_models(client, url)
        response = await self._post(
            client, _ATTACH, body, resolve=self._resolve_attach_token
        )
        try:
            return ModelGatewayAttachment.model_validate_json(response.content)
        except ValidationError as exc:
            faults = "; ".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in exc.errors(include_input=False, include_url=False)[:3]
            )
            raise InfraUnavailableError(
                f"gateway attach answer breaks the wire contract ({faults})"
            ) from None

    async def _served_models(self, client: httpx.AsyncClient, url: str) -> list[str]:
        """The models to announce, each one listed by this machine's own endpoint."""
        try:
            # No bearer header: the credential this keeper holds is the cloud's.
            response = await client.get(
                url, timeout=self._config.request_timeout_seconds
            )
        except httpx.HTTPError as exc:
            raise InfraUnavailableError(
                f"model endpoint unreachable: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200:
            raise InfraUnavailableError(
                f"model endpoint answered {response.status_code}"
            )
        try:
            listed = {str(entry["id"]) for entry in response.json()["data"]}
        except (ValueError, KeyError, TypeError) as exc:
            raise InfraUnavailableError(
                f"model endpoint answered no model list: {type(exc).__name__}"
            ) from None
        named = set(self._config.served_models)
        missing = sorted(named - listed)
        if missing:
            raise InfraUnavailableError(
                f"model endpoint does not serve {', '.join(missing)}"
            )
        return sorted(named or listed)

    async def _detach(
        self, client: httpx.AsyncClient, attachment: ModelGatewayAttachment
    ) -> None:
        try:
            await self._post(
                client,
                _DETACH,
                {
                    "session_id": str(attachment.session.session_id),
                    "reason": _DETACH_REASON,
                },
                resolve=self._resolve_token,
            )
        except _TRANSIENT_RESOLVE_ERRORS as exc:
            # The session still lapses when heartbeats stop; say so, do not hide it.
            logger.warning("gateway detach not confirmed: %s", exc)

    async def _post(
        self,
        client: httpx.AsyncClient,
        route: str,
        body: dict[str, object],
        *,
        resolve: Callable[[], Awaitable[str | None]],
    ) -> httpx.Response:
        # Resolved per call: the bearer token expires. ``resolve`` is the cached
        # token, or a newly minted one for the attach call.
        token = await resolve()
        if not token:
            raise InfraUnavailableError("gateway session credential did not resolve")
        try:
            response = await client.post(
                self._config.session_url(route),
                json=body,
                headers={"authorization": f"Bearer {token}"},
                timeout=self._config.request_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise InfraUnavailableError(
                f"gateway {route} route unreachable: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200:
            raise InfraUnavailableError(
                f"gateway {route} route answered {response.status_code}"
            )
        return response


__all__ = ["NodeGatewayAttachKeeper"]
