# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""aiohttp-to-ASGI bridge for contract-declared HTTP mounts (OMN-21288).

``AsgiMounts`` builds each declared ASGI application from its factory,
runs its lifespan, and exposes an aiohttp middleware that hands every request
under a mount's prefix to that application. Everything else falls through to the
runtime's own routes, so the runtime's port and its own endpoints do not change.

All or nothing: ``prepare`` raises at once for a declaration, prefix or factory
that cannot be served, and a lifespan that does not start shuts every mount down and
its prefix answers 503 (OMN-26448); the runtime's own routes keep answering.

Nothing here knows a prefix, a factory or an application: all three arrive as
``ModelHttpMount`` values read from a contract.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    MutableMapping,
)
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from aiohttp import hdrs, web

from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.errors import ModelInfraErrorContext, RuntimeHostError
from omnibase_infra.handlers.http_ingress import HttpIngress
from omnibase_infra.handlers.http_mount.bounded_body import (
    BodyTooLargeError,
    BoundedInflater,
    MalformedBodyError,
    UnsupportedCodingError,
    content_coding,
    decoded_chunks,
    replay,
)
from omnibase_infra.handlers.lazy_start_boot_split import (
    StoreLazyStartDormant,
    StoreLazyStartWaker,
)
from omnibase_infra.models.model_http_mount import ModelHttpMount
from omnibase_infra.protocols.protocol_http_mount_prefix_resolver import (
    ProtocolHttpMountPrefixResolver,
)
from omnibase_infra.runtime.auto_wiring.discovery import read_contract_yaml
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.utils.util_error_sanitization import sanitize_error_message

if TYPE_CHECKING:
    from omnibase_core.container import ModelONEXContainer
    from omnibase_infra.models.runtime.model_resolved_dependencies import (
        ModelResolvedDependencies,
    )

logger = logging.getLogger(__name__)

_AsgiScope = MutableMapping[str, Any]
_AsgiMessage = MutableMapping[str, Any]
_AsgiReceive = Callable[[], Awaitable[_AsgiMessage]]
_AsgiSend = Callable[[_AsgiMessage], Awaitable[None]]
_AsgiApp = Callable[[_AsgiScope, _AsgiReceive, _AsgiSend], Awaitable[None]]

_SKIPPED_RESPONSE_HEADERS = frozenset({"transfer-encoding", "connection"})


def listener_runner(
    app: web.Application, *, shutdown_timeout: float | None = None
) -> web.AppRunner:
    """The runner for an application that carries mounts (OMN-26085).

    ``auto_decompress=False`` leaves a request body as it came off the socket, so
    the bridge decodes it under the mount's cap; aiohttp's parser would expand up
    to a read buffer of it ahead of any check. ``lingering_time=0`` stops aiohttp
    from reading and discarding the rest of a refused body before it closes.
    """
    if shutdown_timeout is None:
        return web.AppRunner(app, auto_decompress=False, lingering_time=0)
    return web.AppRunner(
        app,
        auto_decompress=False,
        lingering_time=0,
        shutdown_timeout=shutdown_timeout,
    )


def _refuse(status: type[web.HTTPClientError], reason: str) -> web.HTTPClientError:
    error = status(text=reason)
    error.force_close()
    return error


class LifespanDriver:
    """Drives one application's ASGI lifespan protocol."""

    def __init__(self, app: _AsgiApp) -> None:
        self._app = app
        self._inbox: asyncio.Queue[_AsgiMessage] = asyncio.Queue()
        self._outbox: asyncio.Queue[_AsgiMessage] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    async def _run(self) -> None:
        scope: _AsgiScope = {
            "type": "lifespan",
            "asgi": {"version": "3.0", "spec_version": "2.0"},
            "state": {},
        }
        await self._app(scope, self._inbox.get, self._outbox.put)

    async def _next(self, expected: str) -> _AsgiMessage:
        assert self._task is not None
        reply = asyncio.ensure_future(self._outbox.get())
        await asyncio.wait({reply, self._task}, return_when=asyncio.FIRST_COMPLETED)
        if reply.done():
            return reply.result()
        reply.cancel()
        # The task ended without answering: surface its own error, or say so.
        self._task.result()
        raise RuntimeError(f"application ended its lifespan before {expected}")

    async def startup(self) -> None:
        """Send lifespan.startup and require lifespan.startup.complete."""
        self._task = asyncio.create_task(self._run(), name="asgi-mount-lifespan")
        await self._inbox.put({"type": "lifespan.startup"})
        reply = await self._next("lifespan.startup.complete")
        if reply["type"] != "lifespan.startup.complete":
            detail = reply.get("message", "")
            raise RuntimeError(f"lifespan startup failed: {detail}")

    async def shutdown(self) -> None:
        """Send lifespan.shutdown and wait for the application to finish."""
        if self._task is None:
            return
        if not self._task.done():
            await self._inbox.put({"type": "lifespan.shutdown"})
            with contextlib.suppress(Exception):
                await self._next("lifespan.shutdown.complete")
        with contextlib.suppress(Exception):
            await self._task
        self._task = None


def _names_http_mount(contract_path: Path) -> bool:
    """Whether the contract text names ``http_mount`` (OMN-26430).

    The kernel's manifest attach runs on the event loop thread, and parsing every
    discovered contract there held the loop for 10.3 s on a 0.5 CPU boot. A
    contract whose text never names the key cannot declare the block.
    """
    return "http_mount" in contract_path.read_text(encoding="utf-8")


def _declared_mounts(
    contracts: Iterable[ModelDiscoveredContract],
) -> Iterable[tuple[Path, ModelHttpMount]]:
    for contract in contracts:
        path = contract.contract_path
        if not _names_http_mount(path):
            continue
        mount = ModelHttpMount.from_contract_block(
            cast("dict[str, object]", read_contract_yaml(path)).get("http_mount")
        )
        if mount is not None:
            yield path, mount


class AsgiMounts:
    """The set of ASGI applications a runtime serves for its contracts."""

    def __init__(self, container: ModelONEXContainer | None = None) -> None:
        self._container = container
        self.ingress = HttpIngress()
        self._ingress_task: asyncio.Task[None] | None = None
        self._resolved_mounts: dict[Path, ModelHttpMount] = {}
        self._resolved_dependencies: dict[Path, ModelResolvedDependencies] = {}
        self._mounts: list[tuple[ModelHttpMount, _AsgiApp, LifespanDriver]] = []
        self._started = False
        self._attached = False
        self._reserved: list[str] = []
        self._dormant: dict[str, tuple[Path, ModelHttpMount]] = {}
        """Dormant contract name to the mount it declares, served once it wakes (OMN-26316)."""
        self._dormant_locks: dict[str, asyncio.Lock] = {}
        self._dormant_index_task: asyncio.Task[None] | None = None
        self.failure = ""
        """Why mount preparation failed; empty while none has. Answers 503 everywhere."""
        self._failed: list[tuple[ModelHttpMount, str]] = []

    @property
    def failed_mounts(self) -> tuple[tuple[str, str], ...]:
        """Each mount whose lifespan failed, as ``(path_prefix, reason)`` (OMN-26448)."""
        return tuple((m.resolved_path_prefix, reason) for m, reason in self._failed)

    @staticmethod
    def _failure(mount: ModelHttpMount, reason: str) -> RuntimeHostError:
        target = mount.path_prefix or mount.path_prefix_dependency or mount.factory
        context = ModelInfraErrorContext.with_correlation(
            transport_type=EnumInfraTransportType.HTTP,
            operation="mount_http_app",
            target_name=target,
        )
        return RuntimeHostError(
            f"HTTP mount {target} ({mount.factory}) failed: {reason}", context=context
        )

    def _build(self, mount: ModelHttpMount, contract_path: Path) -> _AsgiApp:
        module_name, _, attribute = mount.factory.partition(":")
        try:
            factory = getattr(importlib.import_module(module_name), attribute)
            if mount.inject_dependencies:
                return self._bind_factory(factory, contract_path)
            app = factory()
        except Exception as exc:
            raise self._failure(mount, f"factory raised {exc!r}") from exc
        if not callable(app):
            raise self._failure(mount, "factory did not return an ASGI app")
        return cast("_AsgiApp", app)

    def _bind_factory(
        self,
        factory: Callable[[ModelResolvedDependencies], _AsgiApp],
        contract_path: Path,
    ) -> _AsgiApp:
        from omnibase_infra.runtime.contract_dependency_resolver import (
            ContractDependencyResolver,
        )

        if self._container is None:
            raise ValueError(
                "http_mount dependency injection requires a runtime container"
            )
        resolver = ContractDependencyResolver(self._container)
        app: _AsgiApp | None = None

        async def serve(
            scope: _AsgiScope, receive: _AsgiReceive, send: _AsgiSend
        ) -> None:
            nonlocal app
            if app is None:
                if scope["type"] != "lifespan":
                    raise RuntimeError("http_mount dependencies have not been resolved")
                dependencies = self._resolved_dependencies.get(contract_path)
                if dependencies is None:
                    dependencies = await resolver.resolve_from_path(contract_path)
                app = factory(dependencies)
                if not callable(app):
                    raise TypeError("factory did not return an ASGI app")
            await app(scope, receive, send)

        return serve

    @staticmethod
    def declared(
        contracts: Iterable[ModelDiscoveredContract],
    ) -> tuple[ModelHttpMount, ...]:
        """The ``http_mount`` blocks of the given contracts' ``contract.yaml`` files.

        Raises:
            ValueError: A contract declares a malformed ``http_mount`` block.
        """
        return tuple(block for _, block in _declared_mounts(contracts))

    @staticmethod
    def declared_with_paths(
        contracts: Iterable[ModelDiscoveredContract],
    ) -> tuple[tuple[Path, ModelHttpMount], ...]:
        """Each declared ``http_mount`` with the path of the contract declaring it.

        Raises:
            ValueError: A contract declares a malformed ``http_mount`` block.
        """
        return tuple(_declared_mounts(contracts))

    def prepare(
        self, contracts: Iterable[ModelDiscoveredContract], router: web.UrlDispatcher
    ) -> bool:
        """Validate and build every declared mount; start nothing.

        Args:
            contracts: Contracts whose ``contract.yaml`` may declare a mount.
            router: The runtime's own router; a mount that equals or contains one
                of its routes is refused rather than shadowing it.

        Returns:
            True when at least one mount is declared and `start` must run.

        Raises:
            RuntimeHostError: A declaration is malformed, a prefix overlaps
                another mount or a runtime route, or a factory fails.
        """
        try:
            declared = tuple(
                (path, self._resolved_mounts.get(path, mount))
                for path, mount in _declared_mounts(contracts)
            )
        except ValueError as exc:
            raise RuntimeHostError(
                f"malformed http_mount declaration: {exc}",
                context=ModelInfraErrorContext.with_correlation(
                    transport_type=EnumInfraTransportType.HTTP,
                    operation="mount_http_app",
                ),
            ) from exc
        self._failed = []
        self._reserved = [resource.canonical for resource in router.resources()]
        self._validate_mounts(declared, router)
        prepared: list[tuple[ModelHttpMount, _AsgiApp, LifespanDriver]] = []
        for path, mount in declared:
            app = self._build(mount, path)
            prepared.append((mount, app, LifespanDriver(app)))
        self._mounts = prepared
        return bool(declared)

    def _validate_mounts(
        self,
        declared: tuple[tuple[Path, ModelHttpMount], ...],
        router: web.UrlDispatcher,
    ) -> None:
        """Validate the complete effective route set before constructing any app."""
        reserved = [resource.canonical for resource in router.resources()]
        for index, (_, mount) in enumerate(declared):
            for _, other in declared[index + 1 :]:
                if mount.covers(other.resolved_path_prefix) or other.covers(
                    mount.resolved_path_prefix
                ):
                    raise self._failure(
                        mount, f"overlaps mount {other.resolved_path_prefix}"
                    )
            for route_path in reserved:
                if mount.covers(route_path):
                    raise self._failure(
                        mount, f"would shadow runtime route {route_path}"
                    )

    async def _resolve_mount(self, path: Path, mount: ModelHttpMount) -> ModelHttpMount:
        if mount.path_prefix_dependency is None:
            self._resolved_mounts[path] = mount
            return mount
        from omnibase_infra.runtime.contract_dependency_resolver import (
            ContractDependencyResolver,
        )

        try:
            if self._container is None:
                raise ValueError("prefix dependency requires a runtime container")
            dependencies = await ContractDependencyResolver(
                self._container
            ).resolve_from_path(path)
            reader = dependencies.get(mount.path_prefix_dependency)
            if not isinstance(reader, ProtocolHttpMountPrefixResolver):
                raise TypeError(
                    "prefix dependency does not implement its declared protocol"
                )
            prefix = await reader.resolve_path_prefix(path)
            effective = ModelHttpMount.model_validate(
                {
                    **mount.model_dump(mode="json"),
                    "path_prefix": prefix,
                    "path_prefix_dependency": None,
                }
            )
        except Exception as exc:
            raise self._failure(mount, f"prefix dependency: {exc}") from exc
        self._resolved_mounts[path] = effective
        self._resolved_dependencies[path] = dependencies
        return effective

    async def _prepare_resolved(
        self,
        contracts: tuple[ModelDiscoveredContract, ...],
        dormant: Mapping[str, ModelDiscoveredContract],
        router: web.UrlDispatcher,
    ) -> None:
        """Resolve settings for both active and dormant mounts before publishing routes."""
        try:
            declarations = list(_declared_mounts(contracts))
            for contract in dormant.values():
                try:
                    declarations.extend(_declared_mounts((contract,)))
                except (OSError, ValueError):
                    # Keep the existing dormant policy for malformed declarations:
                    # index_dormant reports them and never routes them.
                    logger.exception("Dormant HTTP mount declaration cannot be read")
            resolved = tuple(
                [
                    (path, await self._resolve_mount(path, mount))
                    for path, mount in declarations
                ]
            )
            self._validate_mounts(resolved, router)
            declared = self.prepare(contracts, router)
            if dormant:
                self.index_dormant(dormant)
            if declared:
                await self.start()
            else:
                self._started = True
        except Exception as exc:
            error = (
                exc
                if isinstance(exc, RuntimeHostError)
                else RuntimeHostError(
                    f"HTTP mount preparation failed: {exc}",
                    context=ModelInfraErrorContext.with_correlation(
                        transport_type=EnumInfraTransportType.HTTP,
                        operation="mount_http_app",
                    ),
                )
            )
            self.failure = str(error)
            await self.stop()
            if error is exc:
                raise
            raise error from exc

    def attach(
        self, contracts: Iterable[ModelDiscoveredContract], router: web.UrlDispatcher
    ) -> asyncio.Task[None] | None:
        """`prepare` once, then start the lifespans in a background task.

        Returns:
            The start task; None when no mount is declared or when the mounts
            were already attached.
        """
        if self._attached:
            return None
        contracts = tuple(contracts)
        dormant = StoreLazyStartDormant.contracts()
        try:
            mounts = self.declared_with_paths((*contracts, *dormant.values()))
        except ValueError:
            mounts = ()  # `prepare` refuses the malformed block below
        if self.ingress.build(self.ingress.declared(contracts, mounts=mounts)):
            self._ingress_task = asyncio.get_running_loop().create_task(
                self.ingress.start(), name="http-ingress-start"
            )
        needs_resolution = any(
            "path_prefix_dependency" in c.contract_path.read_text(encoding="utf-8")
            for c in (*contracts, *dormant.values())
        )
        if needs_resolution:
            self._attached = True
            return asyncio.get_running_loop().create_task(
                self._prepare_resolved(contracts, dormant, router),
                name="asgi-mounts-resolve-prefixes",
            )
        declared = self.prepare(contracts, router)
        self._attached = True
        if dormant:
            self._dormant_index_task = asyncio.get_running_loop().create_task(
                asyncio.to_thread(self.index_dormant, dormant),
                name="asgi-mounts-index-dormant",
            )
        if not declared:
            # Nothing of the boot set to start; a dormant mount may still wake.
            self._started = True
            return None
        return asyncio.get_running_loop().create_task(self.start())

    def index_dormant(self, contracts: Mapping[str, ModelDiscoveredContract]) -> None:
        """Remember the mounts that dormant contracts declare (OMN-26316).

        A lazy-start lane leaves a contract out of the boot manifest, so its
        ``http_mount`` is not served and a request under its prefix would answer
        404 without ever reaching the front door. The request that names such a
        prefix wakes the contract and mounts it (`_wake_and_mount`). A
        declaration that is malformed, or whose prefix overlaps a mount of the
        boot set, another dormant mount or a runtime route, is dropped and
        logged: it can never be served, and one contract's bad block never
        takes a boot down.
        """
        indexed: dict[str, tuple[Path, ModelHttpMount]] = {}
        for name, contract in contracts.items():
            try:
                if not _names_http_mount(contract.contract_path):
                    continue
                block = ModelHttpMount.from_contract_block(
                    cast(
                        "dict[str, object]", read_contract_yaml(contract.contract_path)
                    ).get("http_mount")
                )
            except (OSError, ValueError):
                logger.exception(
                    "Dormant contract '%s' declares an http_mount that cannot be "
                    "read; it will not wake on a request (OMN-26316)",
                    name,
                )
                continue
            if block is None:
                continue
            block = self._resolved_mounts.get(contract.contract_path, block)
            if block.path_prefix is None:
                logger.error(
                    "Dormant HTTP mount prefix is unresolved; refusing its route"
                )
                continue
            taken = [m for m, _, _ in self._mounts] + [m for _, m in indexed.values()]
            if any(
                block.covers(m.resolved_path_prefix)
                or m.covers(block.resolved_path_prefix)
                for m in taken
            ) or any(block.covers(path) for path in self._reserved):
                logger.error(
                    "Dormant contract '%s' http_mount %s overlaps a mount or a "
                    "runtime route; it will not wake on a request (OMN-26316)",
                    name,
                    block.resolved_path_prefix,
                )
                continue
            indexed[name] = (contract.contract_path, block)
        self._dormant = indexed
        logger.info(
            "HTTP mounts: %d dormant contract(s) declare a mount that wakes on its "
            "first request (OMN-26316)",
            len(indexed),
        )

    async def _wake_and_mount(
        self, name: str, path: Path, mount: ModelHttpMount
    ) -> _AsgiApp:
        """Wake the dormant contract that declares ``mount``, then serve its app.

        One wake and one lifespan start per mount: concurrent requests wait on
        the first. A failure leaves the mount dormant and unmounted, so the next
        request wakes it again; it never sets `failure`, which takes the whole
        server out of service.
        """
        async with self._dormant_locks.setdefault(name, asyncio.Lock()):
            for live, app, _ in self._mounts:
                if live.resolved_path_prefix == mount.resolved_path_prefix:
                    return app
            waker = StoreLazyStartWaker.waker()
            if waker is None:
                raise self._failure(mount, "the lazy-start ingress is not wired")
            await waker(name)
            app = self._build(mount, path)
            lifespan = LifespanDriver(app)
            try:
                await lifespan.startup()
            except Exception as exc:
                await lifespan.shutdown()
                raise self._failure(mount, f"lifespan startup: {exc}") from exc
            self._mounts.append((mount, app, lifespan))
            logger.info(
                "HTTP mount started on its first request: %s -> %s (contract %s) "
                "(OMN-26316)",
                mount.resolved_path_prefix,
                mount.factory,
                name,
            )
            return app

    async def _serve_dormant(
        self, name: str, path: Path, mount: ModelHttpMount, request: web.Request
    ) -> web.StreamResponse:
        """Answer a request under a dormant contract's mount: wake, mount, serve."""
        try:
            app = await self._wake_and_mount(name, path, mount)
        except TimeoutError:
            return web.json_response(
                {"status": "starting", "detail": f"contract {name} is starting"},
                status=503,
            )
        except Exception as exc:
            logger.exception(
                "Dormant contract '%s' did not wake for a request on %s (OMN-26316)",
                name,
                mount.resolved_path_prefix,
            )
            return web.json_response(
                {"status": "unavailable", "detail": sanitize_error_message(exc)},
                status=503,
            )
        return await self._serve(app, request, mount.max_body_bytes)

    async def start(self) -> None:
        """Run every prepared mount's lifespan startup, or none.

        Raises:
            RuntimeHostError: A lifespan did not start. Mounts already started
                are shut down, `failed_mounts` says why, and the middleware
                answers 503 for requests under the failed mount's prefix only.
        """
        for mount, _, lifespan in self._mounts:
            try:
                await lifespan.startup()
            except Exception as exc:
                error = self._failure(mount, f"lifespan startup: {exc}")
                self._failed.append((mount, str(error)))
                logger.critical("%s", error)
                await self.stop()
                raise error from exc
            logger.info(
                "HTTP mount started: %s -> %s",
                mount.resolved_path_prefix,
                mount.factory,
            )
        self._started = True

    async def stop(self) -> None:
        """Shut down every started mount, last first."""
        self._started = False
        self._attached = False
        await self.ingress.stop()
        while self._mounts:
            _, _, lifespan = self._mounts.pop()
            await lifespan.shutdown()
        self._resolved_mounts.clear()
        self._resolved_dependencies.clear()

    @web.middleware
    async def middleware(
        self,
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        """Serve the request from its mount, or pass it to the runtime's routes."""
        if self.failure:
            return web.json_response(
                {"status": "unavailable", "detail": self.failure}, status=503
            )
        for failed, reason in self._failed:
            if failed.covers(request.path):
                return web.json_response(
                    {"status": "unavailable", "detail": reason}, status=503
                )
        for mount, app, _ in self._mounts:
            if mount.covers(request.path):
                if not self._started:
                    return web.json_response({"status": "starting"}, status=503)
                return await self._serve(app, request, mount.max_body_bytes)
        if self._started:
            for name, (path, mount) in self._dormant.items():
                if mount.covers(request.path):
                    return await self._serve_dormant(name, path, mount, request)
        try:
            coding = content_coding(request.headers.get(hdrs.CONTENT_ENCODING))
        except UnsupportedCodingError as exc:
            raise _refuse(web.HTTPUnsupportedMediaType, str(exc)) from exc
        if coding is not None:
            # The listener does not decode bodies; only a mount's bridge does.
            raise _refuse(web.HTTPUnsupportedMediaType, f"content-encoding {coding}")
        return await handler(request)

    @staticmethod
    async def _serve(
        app: _AsgiApp, request: web.Request, max_body_bytes: int | None
    ) -> web.StreamResponse:
        def reject_body(limit: int, size: int) -> web.HTTPRequestEntityTooLarge:
            error = web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=size)
            error.force_close()
            return error

        if max_body_bytes is not None:
            content_length = request.content_length
            if content_length is not None and content_length > max_body_bytes:
                raise reject_body(max_body_bytes, content_length)

        # A compressed body is decoded here, under the cap, before dispatch.
        decoded: AsyncIterator[bytes] | None = None
        try:
            coding = content_coding(request.headers.get(hdrs.CONTENT_ENCODING))
            if coding is not None:
                decoded = decoded_chunks(
                    request.content,
                    BoundedInflater(coding, max_body_bytes),
                    max_body_bytes,
                )
                if max_body_bytes is not None:
                    decoded = replay([chunk async for chunk in decoded])
        except UnsupportedCodingError as exc:
            raise _refuse(web.HTTPUnsupportedMediaType, str(exc)) from exc
        except BodyTooLargeError as exc:
            raise reject_body(exc.limit, exc.size) from exc
        except MalformedBodyError as exc:
            raise _refuse(web.HTTPBadRequest, str(exc)) from exc

        peer = (
            request.transport.get_extra_info("peername") if request.transport else None
        )
        scope: _AsgiScope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": f"{request.version.major}.{request.version.minor}",
            "method": request.method,
            "scheme": request.scheme,
            "path": request.path,
            "raw_path": request.raw_path.split("?", 1)[0].encode(),
            "query_string": request.query_string.encode(),
            "root_path": "",
            "headers": [(k.lower(), v) for k, v in request.raw_headers],
            "client": (peer[0], peer[1]) if peer else None,
            "server": None,
            "state": {},
        }
        finished = asyncio.Event()
        body_done = False
        body_size = 0
        body_rejection: web.HTTPClientError | None = None
        response: web.StreamResponse | None = None

        async def receive() -> _AsgiMessage:
            nonlocal body_done, body_size, body_rejection
            if body_rejection is not None:
                raise body_rejection
            if decoded is not None and not body_done:
                try:
                    piece = await anext(decoded, None)
                except BodyTooLargeError as exc:
                    body_rejection = reject_body(exc.limit, exc.size)
                    raise body_rejection from exc
                except MalformedBodyError as exc:
                    body_rejection = _refuse(web.HTTPBadRequest, str(exc))
                    raise body_rejection from exc
                body_done = piece is None
                return {
                    "type": "http.request",
                    "body": piece or b"",
                    "more_body": not body_done,
                }
            if not body_done:
                if max_body_bytes is None:
                    chunk = await request.content.readany()
                else:
                    # Read at most the remaining allowance and one overflow byte.
                    chunk = await request.content.read(max_body_bytes - body_size + 1)
                    body_size += len(chunk)
                    if body_size > max_body_bytes:
                        body_rejection = reject_body(max_body_bytes, body_size)
                        raise body_rejection
                body_done = request.content.at_eof()
                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": not body_done,
                }
            await finished.wait()
            return {"type": "http.disconnect"}

        async def send(message: _AsgiMessage) -> None:
            nonlocal response
            if body_rejection is not None:
                return
            if message["type"] == "http.response.start":
                response = web.StreamResponse(status=message["status"])
                for name, value in message.get("headers", ()):
                    if name.lower() not in _SKIPPED_RESPONSE_HEADERS:
                        response.headers.add(
                            name.decode("latin-1"), value.decode("latin-1")
                        )
            elif message["type"] == "http.response.body" and response is not None:
                if not response.prepared:
                    await response.prepare(request)
                await response.write(message.get("body", b""))
                if not message.get("more_body", False):
                    await response.write_eof()
                    finished.set()

        try:
            await app(scope, receive, send)
        except Exception:
            if body_rejection is None:
                logger.exception("mounted ASGI app raised for %s", request.path)
                if response is None or not response.prepared:
                    return web.Response(status=500, text="Internal Server Error")
                raise
        finally:
            finished.set()
        if body_rejection is not None:
            if response is not None and response.prepared:
                # An app streaming its response may already have sent the status.
                request.protocol.force_close()
                return response
            raise body_rejection
        if response is None:
            return web.Response(status=500, text="Internal Server Error")
        return response


__all__ = ["AsgiMounts", "listener_runner"]
