# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A contract file on disk is served by the runtime ingress over a real socket (OMN-21288).

The route arrives only through a ``contract.yaml`` file read by the production
discovery code; the request is a real HTTP request over loopback.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from omnibase_infra.handlers.http_ingress import HttpIngress
from omnibase_infra.runtime.auto_wiring.discovery import _parse_contract

pytestmark = pytest.mark.integration

FIX = "tests.unit.handlers.http_ingress.ingress_fixtures"
CONTRACT = f"""name: node_ingress_probe
node_type: EFFECT_GENERIC
http_routes:
  - operation: receive
    methods: [POST]
    path: /v1/probe/webhook
    handler: {{module: {FIX}, name: HandlerWebhook}}
    auth: hmac_body
    auth_secret: PROBE_SECRET
    request_headers: {{event: x-probe-event, delivery_id: x-probe-delivery}}
"""


class Secrets:
    async def resolve(self, name: str) -> str | None:
        return "probe-secret" if name == "PROBE_SECRET" else None


class Identity:
    async def resolve(self, headers: Mapping[str, str]) -> str | None:
        return None


async def test_contract_file_route_is_served_and_unknown_path_falls_through(
    tmp_path: Path,
) -> None:
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(CONTRACT, encoding="utf-8")
    contract = _parse_contract(
        contract_path=contract_path,
        entry_point_name="node_ingress_probe",
        package_name="fixture",
        package_version="0.0.0",
    )
    ingress = HttpIngress(secrets=Secrets(), identity=Identity())
    assert ingress.build(HttpIngress.declared([contract]))
    await ingress.start()

    app = web.Application(middlewares=[ingress.middleware])

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    app.router.add_get("/health", health)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    base = f"http://127.0.0.1:{runner.addresses[0][1]}"
    body = b'{"probe": true}'
    signature = "sha256=" + hmac.new(b"probe-secret", body, hashlib.sha256).hexdigest()
    try:
        async with aiohttp.ClientSession() as http:
            async with http.post(
                f"{base}/v1/probe/webhook",
                data=body,
                headers={
                    "X-Hub-Signature-256": signature,
                    "X-Probe-Event": "ping",
                    "X-Probe-Delivery": "d-7",
                },
            ) as r:
                assert (r.status, await r.json()) == (
                    202,
                    {"event": "ping", "delivery": "d-7"},
                )
            async with http.post(f"{base}/v1/probe/webhook", data=body) as r:
                assert r.status == 401
            async with http.get(f"{base}/health") as r:
                assert (r.status, await r.json()) == (200, {"ok": True})
    finally:
        await runner.cleanup()
        await ingress.stop()
