# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One runtime-owned HTTP ingress for every contract-declared route (OMN-21288).

``HttpIngress`` reads each loaded contract's ``http_route`` / ``http_routes``
block into an exact (method, path) table and dispatches a request to the
handler the route binds: typed request model in, typed result model out. A
node ships no web framework code; it declares a route and a handler.

Per request, in this order: table lookup (a miss falls through to the
runtime's own routes), CORS preflight, body cap (400 for a malformed
Content-Length, 413 over the cap, counting streamed bytes), authentication
(anonymous, tenant identity, bearer token, HMAC over the raw body), request
model validation (400), the handler, the result.

A route a contract-declared ``http_mount`` covers is left to that mount
(OMN-24293): the mount middleware runs first, so the request never reaches
this table, and a node that serves its routes through its own mount lists them
in ``http_routes`` as the mount's route table, with the auth and the
constructor arguments that mount supplies. Only routes no mount covers are
bound here.

Secrets resolve on first use, never at build time: an unset secret answers
503, never an open route. Handlers that own a pool or a publisher expose
``startup`` / ``shutdown`` (``ProtocolHttpIngressLifespan``); a startup that
raises takes the ingress out of service (every routed request answers 503).
"""

from __future__ import annotations

import hashlib
import hmac
import importlib
import inspect
import json
import logging
import re
import typing
from collections.abc import Awaitable, Callable, Iterable, Mapping
from pathlib import Path
from uuid import uuid4

import yaml
from aiohttp import hdrs, web
from pydantic import BaseModel, ValidationError

from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.enums.enum_http_ingress_auth import EnumHttpIngressAuth
from omnibase_infra.errors import ModelInfraErrorContext, RuntimeHostError
from omnibase_infra.models.http_ingress.model_http_ingress_request import (
    ModelHttpIngressRequest,
)
from omnibase_infra.models.http_ingress.model_http_ingress_route import (
    ModelHttpIngressRoute,
)
from omnibase_infra.models.model_http_mount import ModelHttpMount
from omnibase_infra.protocols.protocol_http_ingress_identity import (
    ProtocolHttpIngressIdentity,
)
from omnibase_infra.protocols.protocol_http_ingress_lifespan import (
    ProtocolHttpIngressLifespan,
)
from omnibase_infra.protocols.protocol_http_ingress_secrets import (
    ProtocolHttpIngressSecrets,
)
from omnibase_infra.runtime.auto_wiring.discovery import read_contract_yaml
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)

logger = logging.getLogger(__name__)

_PARAM = re.compile(r"^\{([a-z_][a-z0-9_]*)\}$")
_CARRIER_FIELDS = frozenset(ModelHttpIngressRequest.model_fields)

HandlerFactory = Callable[[type], object]


def _fail(reason: str) -> RuntimeHostError:
    return RuntimeHostError(
        f"http ingress: {reason}",
        context=ModelInfraErrorContext.with_correlation(
            transport_type=EnumInfraTransportType.HTTP,
            operation="http_ingress",
        ),
    )


def routes_from_contract(
    data: Mapping[str, object],
    *,
    mounted: Callable[[str], bool] | None = None,
) -> tuple[ModelHttpIngressRoute, ...]:
    """The routes of one contract's ``http_route`` and ``http_routes`` blocks.

    A route without its own ``handler`` takes the contract's ``handler`` block.
    A route the one model refuses is logged and left out: a contract this
    ingress cannot serve never stops the runtime booting. A route whose path
    ``mounted`` answers True for is served by that mount and is left out
    before it is read.
    """
    blocks: list[object] = []
    single = data.get("http_route")
    if single is not None:
        blocks.append(single)
    many = data.get("http_routes")
    if isinstance(many, list):
        blocks.extend(many)
    elif many is not None:
        logger.warning("http ingress: skipping http_routes, not a list of mappings")
    contract_handler = data.get("handler")
    found: list[ModelHttpIngressRoute] = []
    for block in blocks:
        where = block.get("path") if isinstance(block, dict) else None
        if mounted is not None and isinstance(where, str) and mounted(where):
            logger.debug("http ingress: %s is served by its http_mount", where)
            continue
        if (
            isinstance(block, dict)
            and "handler" not in block
            and isinstance(contract_handler, dict)
        ):
            block = {**block, "handler": contract_handler}
        try:
            found.append(ModelHttpIngressRoute.model_validate(block))
        except ValidationError as exc:
            logger.warning(
                "http ingress: skipping route %s: %s",
                where,
                "; ".join(
                    ".".join(str(part) for part in e["loc"]) + ": " + str(e["msg"])
                    for e in exc.errors()
                ),
            )
    return tuple(found)


def _segments(path: str) -> tuple[str, ...]:
    return tuple(part for part in path.split("/") if part)


def _shape(path: str) -> tuple[str, ...]:
    return tuple("{}" if _PARAM.match(part) else part for part in _segments(path))


class IngressRefusalError(Exception):
    """A request the ingress refuses; carries the response to send."""

    def __init__(self, response: web.Response) -> None:
        super().__init__(response.text or "")
        self.response = response


class IngressBinding:
    """A route with its built handler and request model."""

    def __init__(
        self,
        route: ModelHttpIngressRoute,
        handler: object,
        handle: Callable[[BaseModel], Awaitable[object]],
        request_model: type[BaseModel],
    ) -> None:
        self.route = route
        self.handler = handler
        self.handle = handle
        self.request_model = request_model
        matches = (_PARAM.match(part) for part in _segments(route.path))
        self.names = tuple(m.group(1) for m in matches if m is not None)


class HttpIngress:
    """The (method, path) table, its handlers and the aiohttp middleware."""

    def __init__(
        self,
        *,
        secrets: ProtocolHttpIngressSecrets | None = None,
        identity: ProtocolHttpIngressIdentity | None = None,
        handler_factory: HandlerFactory | None = None,
    ) -> None:
        self._secrets = secrets
        self._identity = identity
        self._factory: HandlerFactory = handler_factory or (lambda cls: cls())
        self._table: dict[tuple[str, tuple[str, ...]], IngressBinding] = {}
        self._shapes: set[tuple[str, ...]] = set()
        self._started: list[ProtocolHttpIngressLifespan] = []
        self._secret_cache: dict[str, str] = {}
        self.failure: str = ""

    def bind_secrets(self, secrets: ProtocolHttpIngressSecrets) -> None:
        """Bind the lazy secret source; until then secret routes answer 503."""
        self._secrets = secrets

    def bind_identity(self, identity: ProtocolHttpIngressIdentity) -> None:
        """Bind the tenant identity resolver; until then identity routes answer 503."""
        self._identity = identity

    # ------------------------------------------------------------------ build

    @staticmethod
    def declared(
        contracts: Iterable[ModelDiscoveredContract],
        *,
        mounts: Iterable[tuple[Path, ModelHttpMount]] = (),
    ) -> tuple[ModelHttpIngressRoute, ...]:
        """Every route the given contracts declare that no mount serves.

        Args:
            contracts: The loaded contracts.
            mounts: Each declared ``http_mount`` with the contract that declares
                it. A route under a mount's ``path_prefix`` is that mount's, and
                every route of a contract whose mount prefix resolves later is
                its own mount's.

        Unreadable contracts are skipped.
        """
        mounts = tuple(mounts)
        prefixed = tuple(m for _, m in mounts if m.path_prefix is not None)
        deferred = {p for p, m in mounts if m.path_prefix is None}
        routes: list[ModelHttpIngressRoute] = []
        for contract in contracts:
            path: Path = contract.contract_path
            text = path.read_text(encoding="utf-8")
            if "http_route" not in text:
                continue
            try:
                data = typing.cast("dict[str, object]", read_contract_yaml(path))
            except (OSError, ValueError, yaml.YAMLError) as exc:
                logger.warning("http ingress: skipping %s, unreadable: %s", path, exc)
                continue
            if isinstance(data, dict):
                own = path in deferred

                def mounted(route_path: str, own: bool = own) -> bool:
                    return own or any(m.covers(route_path) for m in prefixed)

                routes.extend(routes_from_contract(data, mounted=mounted))
        return tuple(routes)

    def build(self, routes: Iterable[ModelHttpIngressRoute]) -> bool:
        """Build the table and a handler per route; a route it cannot serve is skipped.

        A duplicate method and path, a handler that cannot be imported or built
        (one that needs constructor arguments the factory cannot give), or a
        ``handle`` that does not take one typed request model is logged and
        left out; the runtime keeps booting and the other routes are served.

        Returns:
            True when at least one route is served.
        """
        table: dict[tuple[str, tuple[str, ...]], IngressBinding] = {}
        built: dict[tuple[str, str], IngressBinding] = {}
        for route in routes:
            key = (route.handler.module, route.handler.name)
            bound_key = (route.handler.module + "." + route.handler.name, route.path)
            try:
                bound = built.get(bound_key) or self._bind(route)
            except RuntimeHostError as exc:
                logger.warning("http ingress: skipping %s: %s", route.path, exc)
                continue
            built[bound_key] = bound
            for method in route.methods:
                slot = (method, _shape(route.path))
                if slot in table:
                    logger.warning(
                        "http ingress: skipping duplicate route %s %s (%s and %s)",
                        method,
                        route.path,
                        key[1],
                        table[slot].route.handler.name,
                    )
                    continue
                table[slot] = bound
        self._table = table
        self._shapes = {shape for _, shape in table}
        return bool(table)

    def _bind(self, route: ModelHttpIngressRoute) -> IngressBinding:
        ref = route.handler
        try:
            cls = getattr(importlib.import_module(ref.module), ref.name)
        except Exception as exc:
            raise _fail(f"handler {ref.module}.{ref.name} is not importable") from exc
        try:
            handler = self._factory(cls)
        except Exception as exc:
            raise _fail(f"handler {ref.name} could not be built: {exc}") from exc
        handle = getattr(handler, "handle", None)
        if not inspect.iscoroutinefunction(handle):
            raise _fail(f"handler {ref.name}.handle must be an async function")
        params = list(inspect.signature(handle).parameters.values())
        if len(params) != 1:
            raise _fail(
                f"handler {ref.name}.handle must take exactly one request model"
            )
        try:
            hints = typing.get_type_hints(handle)
        except Exception as exc:
            raise _fail(f"handler {ref.name}.handle hints unresolved: {exc}") from exc
        model = hints.get(params[0].name)
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise _fail(f"handler {ref.name}.handle request is not a typed model")
        return IngressBinding(
            route,
            handler,
            typing.cast("Callable[[BaseModel], Awaitable[object]]", handle),
            model,
        )

    # -------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        """Run each handler's ``startup``, or take the ingress out of service."""
        seen: set[int] = set()
        for bound in self._table.values():
            if id(bound) in seen or not isinstance(
                bound.handler, ProtocolHttpIngressLifespan
            ):
                continue
            seen.add(id(bound))
            try:
                await bound.handler.startup()
            except Exception as exc:
                self.failure = f"startup of {bound.route.handler.name} failed: {exc}"
                logger.critical("http ingress: %s", self.failure)
                await self.stop()
                raise _fail(self.failure) from exc
            self._started.append(bound.handler)

    async def stop(self) -> None:
        """Shut down every started handler, last first."""
        while self._started:
            await self._started.pop().shutdown()

    # ---------------------------------------------------------------- serving

    def _match(
        self, method: str, path: str
    ) -> tuple[IngressBinding, dict[str, str]] | None:
        parts = _segments(path)
        for shape in self._shapes:
            if len(shape) != len(parts) or any(
                s != "{}" and s != p for s, p in zip(shape, parts, strict=True)
            ):
                continue
            bound = self._table.get((method, shape))
            if bound is not None:
                values = [p for s, p in zip(shape, parts, strict=True) if s == "{}"]
                return bound, dict(zip(bound.names, values, strict=True))
        return None

    def _allowed(self, path: str) -> list[str]:
        parts = _segments(path)
        return sorted(
            {
                m
                for (m, shape) in self._table
                if len(shape) == len(parts)
                and all(s == "{}" or s == p for s, p in zip(shape, parts, strict=True))
            }
        )

    @web.middleware
    async def middleware(
        self,
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        """Serve a request the table routes, or pass it to the runtime's routes."""
        allowed = self._allowed(request.path) if self._table else []
        if not allowed:
            return await handler(request)
        if self.failure:
            return web.json_response({"detail": "ingress_unavailable"}, status=503)
        if request.method == hdrs.METH_OPTIONS:
            return _preflight(self._cors_route(request, allowed), request)
        matched = self._match(request.method, request.path)
        if matched is None:
            return web.json_response(
                {"detail": "method_not_allowed"},
                status=405,
                headers={"Allow": ", ".join(allowed)},
            )
        bound, path_params = matched
        response = await self._serve(bound, path_params, request)
        _apply_cors(bound.route, request, response)
        return response

    def _cors_route(
        self, request: web.Request, allowed: list[str]
    ) -> IngressBinding | None:
        for method in allowed:
            found = self._match(method, request.path)
            if found and found[0].route.cors is not None:
                return found[0]
        return None

    async def _secret(self, name: str) -> str | None:
        if name in self._secret_cache:
            return self._secret_cache[name]
        if self._secrets is None:
            return None
        try:
            value = await self._secrets.resolve(name)
        except (RuntimeHostError, OSError, TimeoutError, ValueError):
            logger.warning("http ingress: secret resolver failed for a route secret")
            return None
        if value:
            self._secret_cache[name] = value
        return value or None

    async def _authenticate(
        self, route: ModelHttpIngressRoute, request: web.Request, body: bytes
    ) -> str:
        """The tenant id ('' when the mode has none), or raises IngressRefusalError."""
        mode = route.auth
        if mode is EnumHttpIngressAuth.ANONYMOUS:
            return ""
        if mode is EnumHttpIngressAuth.TENANT_IDENTITY:
            if self._identity is None:
                raise IngressRefusalError(_refusal(503, "identity_not_configured"))
            try:
                tenant = await self._identity.resolve(dict(request.headers))
            except (RuntimeHostError, OSError, TimeoutError, ValueError):
                logger.warning("http ingress: identity resolver failed")
                raise IngressRefusalError(_refusal(503, "identity_not_configured"))
            if not tenant:
                raise IngressRefusalError(_refusal(401, "unauthenticated"))
            return tenant
        secret = await self._secret(route.auth_secret)
        if secret is None:
            raise IngressRefusalError(_refusal(503, "secret_not_configured"))
        if mode is EnumHttpIngressAuth.BEARER_TOKEN:
            scheme, _, token = request.headers.get(hdrs.AUTHORIZATION, "").partition(
                " "
            )
            if scheme.lower() == "bearer" and hmac.compare_digest(
                token.strip().encode(), secret.encode()
            ):
                return ""
            raise IngressRefusalError(_refusal(401, "unauthenticated"))
        expected = (
            "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        )
        given = request.headers.get(route.signature_header, "").strip()
        if hmac.compare_digest(given.encode(), expected.encode()):
            return ""
        raise IngressRefusalError(_refusal(401, "invalid_signature"))

    async def _serve(
        self, bound: IngressBinding, path_params: dict[str, str], request: web.Request
    ) -> web.StreamResponse:
        route = bound.route
        try:
            body = await _read_body(request, route.max_body_bytes)
            tenant = await self._authenticate(route, request, body)
        except IngressRefusalError as refusal:
            return refusal.response
        try:
            model = _build_request(bound, request, path_params, body, tenant)
        except ValidationError:
            return _refusal(400, "invalid_request")
        try:
            result = await bound.handle(model)
        except Exception:
            logger.exception("http ingress: handler %s raised", route.handler.name)
            return _refusal(500, "handler_error")
        return _result_response(result)


def _preflight(
    bound: IngressBinding | None, request: web.Request
) -> web.StreamResponse:
    origin = request.headers.get(hdrs.ORIGIN, "")
    if bound is None or bound.route.cors is None or not _origin_ok(bound.route, origin):
        return web.Response(status=404)
    cors = bound.route.cors
    return web.Response(
        status=204,
        headers={
            hdrs.ACCESS_CONTROL_ALLOW_ORIGIN: origin
            if "*" not in cors.allow_origins
            else "*",
            hdrs.ACCESS_CONTROL_ALLOW_METHODS: ", ".join(bound.route.methods),
            hdrs.ACCESS_CONTROL_ALLOW_HEADERS: ", ".join(cors.allow_headers),
            hdrs.ACCESS_CONTROL_MAX_AGE: str(cors.max_age_seconds),
            hdrs.VARY: "Origin",
        },
    )


def _origin_ok(route: ModelHttpIngressRoute, origin: str) -> bool:
    cors = route.cors
    return bool(
        cors and origin and ("*" in cors.allow_origins or origin in cors.allow_origins)
    )


def _apply_cors(
    route: ModelHttpIngressRoute,
    request: web.Request,
    response: web.StreamResponse,
) -> None:
    origin = request.headers.get(hdrs.ORIGIN, "")
    if _origin_ok(route, origin):
        response.headers[hdrs.ACCESS_CONTROL_ALLOW_ORIGIN] = (
            "*" if route.cors and "*" in route.cors.allow_origins else origin
        )
        response.headers[hdrs.VARY] = "Origin"


async def _read_body(request: web.Request, limit: int) -> bytes:
    if request.headers.get(hdrs.CONTENT_ENCODING, "identity").lower() != "identity":
        raise IngressRefusalError(_refusal(415, "unsupported_content_encoding"))
    declared = request.headers.get(hdrs.CONTENT_LENGTH)
    if declared is not None:
        if not declared.isdigit():
            raise IngressRefusalError(_refusal(400, "malformed_content_length"))
        if int(declared) > limit:
            raise IngressRefusalError(_refusal(413, "body_too_large"))
    body = bytearray()
    async for chunk in request.content.iter_chunked(65536):
        body.extend(chunk)
        if len(body) > limit:
            raise IngressRefusalError(_refusal(413, "body_too_large"))
    return bytes(body)


def _build_request(
    bound: IngressBinding,
    request: web.Request,
    path_params: dict[str, str],
    body: bytes,
    tenant: str,
) -> BaseModel:
    fields = set(bound.request_model.model_fields)
    values: dict[str, object] = {}
    sources: list[Mapping[str, object]] = []
    sources.append(_json_object(body) if body and fields - _CARRIER_FIELDS else {})
    sources.append(dict(request.query))
    sources.append(path_params)
    headers = {k.lower(): v for k, v in request.headers.items()}
    sources.append(
        {
            field: headers.get(header, "").strip()
            for field, header in bound.route.request_headers.items()
        }
    )
    sources.append(
        {
            "method": request.method,
            "path": request.path,
            "path_params": path_params,
            "query": dict(request.query),
            "headers": headers,
            "body": body,
            "tenant_id": tenant,
            "correlation_id": headers.get("x-correlation-id") or str(uuid4()),
        }
    )
    for source in sources:  # later sources win
        values.update({k: v for k, v in source.items() if k in fields})
    return bound.request_model.model_validate(values)


def _json_object(body: bytes) -> dict[str, object]:
    try:
        loaded = json.loads(body)
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _refusal(status: int, detail: str) -> web.Response:
    return web.json_response({"detail": detail}, status=status)


def _result_response(result: object) -> web.Response:
    if not isinstance(result, BaseModel):
        return _refusal(500, "handler_error")
    status = getattr(result, "status_code", 200)
    if hasattr(result, "body"):
        content = result.body
    else:
        content = result.model_dump(mode="json")
    return web.json_response(content, status=int(status))


__all__: list[str] = ["HttpIngress", "routes_from_contract"]
