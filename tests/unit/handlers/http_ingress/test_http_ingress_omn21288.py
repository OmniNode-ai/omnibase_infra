# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime-owned HTTP ingress serves contract-declared routes (OMN-21288).

Real aiohttp server and real HTTP requests; routes arrive only through
``contract.yaml`` text parsed by the production discovery code.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from omnibase_infra.errors import RuntimeHostError
from omnibase_infra.handlers.http_ingress import HttpIngress, routes_from_contract
from omnibase_infra.runtime.auto_wiring.discovery import _parse_contract

pytestmark = pytest.mark.unit

FIX = "tests.unit.handlers.http_ingress.ingress_fixtures"
SECRET = "s3cret"
WEBHOOK = f"""
http_routes:
  - operation: receive
    methods: [POST]
    path: /v1/github/webhook
    handler: {{module: {FIX}, name: HandlerWebhook}}
    auth: hmac_body
    auth_secret: WEBHOOK_SECRET
    max_body_bytes: 64
    request_headers: {{event: x-github-event, delivery_id: x-github-delivery}}
    cors: {{allow_origins: ["https://app.example"], allow_headers: [content-type]}}
"""
TENANT = f"""
http_route:
  methods: [GET]
  path: /v1/tenants/me/savings
  handler: {{module: {FIX}, name: HandlerTenantRead}}
  auth: tenant_identity
"""


class Secrets:
    def __init__(self, values: Mapping[str, str]) -> None:
        self.values = dict(values)
        self.calls: list[str] = []

    async def resolve(self, name: str) -> str | None:
        self.calls.append(name)
        return self.values.get(name)


class Identity:
    async def resolve(self, headers: Mapping[str, str]) -> str | None:
        return headers.get("X-Tenant") or None


def _routes(tmp_path: Path, *blocks: str):
    routes = []
    for i, block in enumerate(blocks):
        path = tmp_path / f"c{i}.yaml"
        path.write_text(
            f"name: node_{i}\nnode_type: EFFECT_GENERIC\n{block}", encoding="utf-8"
        )
        contract = _parse_contract(
            contract_path=path,
            entry_point_name=f"node_{i}",
            package_name="fixture",
            package_version="0.0.0",
        )
        routes.extend(HttpIngress.declared([contract]))
    return routes


async def _serve(
    ingress: HttpIngress,
) -> AsyncIterator[str]:
    app = web.Application(middlewares=[ingress.middleware])

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    app.router.add_get("/health", health)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@pytest.fixture
async def stack(tmp_path: Path) -> AsyncIterator[tuple[str, HttpIngress, Secrets]]:
    secrets = Secrets({"WEBHOOK_SECRET": SECRET})
    ingress = HttpIngress(secrets=secrets, identity=Identity())
    assert ingress.build(_routes(tmp_path, WEBHOOK, TENANT))
    await ingress.start()
    async for base in _serve(ingress):
        yield base, ingress, secrets
    await ingress.stop()


def _sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


async def test_one_model_reads_both_block_shapes(tmp_path: Path) -> None:
    routes = _routes(tmp_path, WEBHOOK, TENANT)
    assert [(r.methods, r.path) for r in routes] == [
        (("POST",), "/v1/github/webhook"),
        (("GET",), "/v1/tenants/me/savings"),
    ]
    assert (
        routes_from_contract({"http_routes": [{"method": "GET", "path": "/x"}]}) == ()
    )


async def test_webhook_hmac_dispatches_typed_request(stack) -> None:
    base, ingress, secrets = stack
    body = b'{"zen": "x"}'
    headers = {
        "X-Hub-Signature-256": _sign(body),
        "X-GitHub-Event": "push",
        "X-GitHub-Delivery": "d-1",
    }
    async with aiohttp.ClientSession() as http:
        async with http.post(
            f"{base}/v1/github/webhook", data=body, headers=headers
        ) as r:
            assert r.status == 202
            assert await r.json() == {"event": "push", "delivery": "d-1"}
        async with http.post(
            f"{base}/v1/github/webhook",
            data=body,
            headers={**headers, "X-Hub-Signature-256": _sign(body, "wrong")},
        ) as r:
            assert r.status == 401
        async with http.post(f"{base}/v1/github/webhook", data=body) as r:
            assert r.status == 401
    handler = next(iter(ingress._table.values())).handler
    assert [seen.body for seen in handler.seen] == [body]
    assert secrets.calls == ["WEBHOOK_SECRET"]  # resolved once, lazily, then cached


async def test_secret_resolves_lazily_and_unset_secret_is_503(tmp_path: Path) -> None:
    secrets = Secrets({})
    ingress = HttpIngress(secrets=secrets)
    ingress.build(_routes(tmp_path, WEBHOOK))
    assert secrets.calls == []  # nothing at build time
    async for base in _serve(ingress):
        async with aiohttp.ClientSession() as http:
            async with http.post(f"{base}/v1/github/webhook", data=b"{}") as r:
                assert r.status == 503
    assert secrets.calls == ["WEBHOOK_SECRET"]


async def test_body_cap_413_and_malformed_length_400(stack) -> None:
    base, _, _ = stack
    big = b"x" * 65
    async with aiohttp.ClientSession() as http:
        async with http.post(
            f"{base}/v1/github/webhook",
            data=big,
            headers={"X-Hub-Signature-256": _sign(big)},
        ) as r:
            assert r.status == 413

        async def chunks() -> AsyncIterator[bytes]:  # chunked: no Content-Length
            for _ in range(13):
                yield b"xxxxx"

        async with http.post(f"{base}/v1/github/webhook", data=chunks()) as r:
            assert r.status == 413
    reader, writer = await __import__("asyncio").open_connection(*base[7:].split(":"))
    writer.write(
        b"POST /v1/github/webhook HTTP/1.1\r\nHost: x\r\nContent-Length: 1x\r\n\r\n"
    )
    await writer.drain()
    assert b" 400 " in (await reader.readline())
    writer.close()


async def test_tenant_identity_and_fallthrough_and_405(stack) -> None:
    base, _, _ = stack
    async with aiohttp.ClientSession() as http:
        async with http.get(f"{base}/v1/tenants/me/savings") as r:
            assert r.status == 401
        async with http.get(
            f"{base}/v1/tenants/me/savings", headers={"X-Tenant": "t-9"}
        ) as r:
            assert (r.status, await r.json()) == (200, {"tenant": "t-9", "limit": "5"})
        async with http.get(
            f"{base}/v1/tenants/me/savings?limit=7", headers={"X-Tenant": "t-9"}
        ) as r:
            assert (await r.json())["limit"] == "7"
        async with http.get(
            f"{base}/v1/tenants/me/savings?limit=zz", headers={"X-Tenant": "t-9"}
        ) as r:
            assert r.status == 400
        async with http.post(f"{base}/v1/tenants/me/savings") as r:
            assert r.status == 405 and r.headers["Allow"] == "GET"
        async with http.get(f"{base}/health") as r:
            assert r.status == 200  # not in the table: the runtime's own route
        async with http.get(f"{base}/nothing") as r:
            assert r.status == 404


async def test_unbound_identity_fails_closed() -> None:
    ingress = HttpIngress()
    ingress.build(_routes_inline(TENANT))
    async for base in _serve(ingress):
        async with aiohttp.ClientSession() as http:
            async with http.get(
                f"{base}/v1/tenants/me/savings", headers={"X-Tenant": "t"}
            ) as r:
                assert r.status == 503


def _routes_inline(block: str):
    return list(routes_from_contract(__import__("yaml").safe_load(block)))


async def test_bearer_token_mode() -> None:
    block = f"""
http_route:
  methods: [GET]
  path: /v1/x
  handler: {{module: {FIX}, name: HandlerTenantRead}}
  auth: bearer_token
  auth_secret: TOKEN
"""
    ingress = HttpIngress(secrets=Secrets({"TOKEN": "tok"}))
    ingress.build(_routes_inline(block))
    async for base in _serve(ingress):
        async with aiohttp.ClientSession() as http:
            async with http.get(f"{base}/v1/x") as r:
                assert r.status == 401
            async with http.get(
                f"{base}/v1/x", headers={"Authorization": "Bearer nope"}
            ) as r:
                assert r.status == 401
            async with http.get(
                f"{base}/v1/x", headers={"Authorization": "Bearer tok"}
            ) as r:
                assert r.status == 200


async def test_cors_preflight_and_response_headers(stack) -> None:
    base, _, _ = stack
    async with aiohttp.ClientSession() as http:
        async with http.options(
            f"{base}/v1/github/webhook", headers={"Origin": "https://app.example"}
        ) as r:
            assert r.status == 204
            assert r.headers["Access-Control-Allow-Origin"] == "https://app.example"
        async with http.options(
            f"{base}/v1/github/webhook", headers={"Origin": "https://evil.example"}
        ) as r:
            assert r.status == 404
        async with http.post(
            f"{base}/v1/github/webhook",
            data=b"{}",
            headers={"Origin": "https://app.example"},
        ) as r:
            assert r.headers["Access-Control-Allow-Origin"] == "https://app.example"


async def test_lifespan_runs_and_failing_startup_takes_ingress_out(
    tmp_path: Path,
) -> None:
    ingress = HttpIngress(secrets=Secrets({"WEBHOOK_SECRET": SECRET}))
    ingress.build(_routes(tmp_path, WEBHOOK))
    await ingress.start()
    handler = next(iter(ingress._table.values())).handler
    assert handler.started and not handler.stopped
    await ingress.stop()
    assert handler.stopped

    failing = HttpIngress()
    failing.build(
        _routes_inline(TENANT.replace("HandlerTenantRead", "HandlerFailingStartup"))
    )
    with pytest.raises(RuntimeHostError):
        await failing.start()
    async for base in _serve(failing):
        async with aiohttp.ClientSession() as http:
            async with http.get(f"{base}/v1/tenants/me/savings") as r:
                assert r.status == 503


def test_build_skips_duplicates_untyped_and_missing_handlers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ingress = HttpIngress()
    assert ingress.build(_routes_inline(TENANT) * 2)
    assert "skipping duplicate route" in caplog.text
    for name, why in (("HandlerUntyped", "typed"), ("Missing", "not importable")):
        caplog.clear()
        assert not HttpIngress().build(
            _routes_inline(TENANT.replace("HandlerTenantRead", name))
        )
        assert why in caplog.text


LEGACY = f"""
http_routes:
  - operation: create
    method: POST
    path: "/v1/tenants/me/inference-credentials"
    authorization: tenant
  - operation: revoke
    method: DELETE
    path: "/v1/tenants/me/inference-credentials/{{api_key_ref}}"
    authorization: tenant
handler:
  name: HandlerTenantRead
  module: {FIX}
"""
LEGACY_SINGLE = f"""
http_route:
  method: GET
  path: /v1/usage/privileges
  contract_id: "node_usage_privileges:1.0.0"
  authorization: tenant
  input_schema: {{type: object}}
  handler: {{name: HandlerTenantRead, module: {FIX}}}
"""
NO_AUTH_NODE_SPECIFIC = f"""
http_route:
  handler: {{name: HandlerTenantRead, module: {FIX}}}
  path: /v1/projections/by-correlation
  methods: [GET]
  projection: hook_events
"""
NEEDS_ARGS = f"""
http_route:
  handler: {{name: HandlerNeedsConstructorArgs, module: {FIX}}}
  path: /v1/needs/args
  methods: [GET]
  auth: anonymous
"""


def test_older_spelling_is_read_as_the_one_shape() -> None:
    (route,) = _routes_inline(LEGACY_SINGLE)
    assert route.methods == ("GET",)
    assert route.auth.value == "tenant_identity"
    assert route.handler.name == "HandlerTenantRead"
    anon = routes_from_contract(
        {
            "http_route": {
                "method": "GET",
                "path": "/v1/plans",
                "authorization": "anonymous",
                "handler": {"name": "HandlerTenantRead", "module": FIX},
            }
        }
    )
    assert anon[0].auth.value == "anonymous"


def test_route_without_handler_takes_the_contract_handler() -> None:
    create, revoke = _routes_inline(LEGACY)
    assert (create.methods, create.handler.name) == (("POST",), "HandlerTenantRead")
    assert revoke.path.endswith("/{api_key_ref}")
    assert revoke.auth.value == "tenant_identity"


def test_route_with_no_handler_anywhere_is_skipped_not_fatal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert routes_from_contract({"http_route": {"method": "GET", "path": "/x"}}) == ()
    assert "skipping route /x" in caplog.text


def test_undeclared_auth_on_node_specific_block_is_skipped_not_opened(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert _routes_inline(NO_AUTH_NODE_SPECIFIC) == []
    assert "auth: Field required" in caplog.text


def test_handler_needing_constructor_arguments_is_skipped_others_served(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ingress = HttpIngress()
    served = ingress.build(_routes_inline(NEEDS_ARGS) + _routes_inline(TENANT))
    assert served
    assert "could not be built" in caplog.text
    assert ingress._allowed("/v1/needs/args") == []
    assert ingress._allowed("/v1/tenants/me/savings") == ["GET"]
