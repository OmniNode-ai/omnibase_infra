# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A route under a contract-declared ``http_mount`` is left to that mount (OMN-24293).

The mount middleware runs before the ingress middleware, so a request on a
path a mount covers never reaches the ingress. A node that serves its routes
through its own mount also lists them in ``http_routes`` as that mount's route
table; the ingress used to try to bind those blocks itself, and logged
"skipping" for every one whose auth it does not read or whose handler needs the
constructor arguments the mount supplies. Those routes were served all along by
the mount; the ingress now leaves them to it, and binds only routes no mount
covers.

Routes and mounts arrive only through ``contract.yaml`` text parsed by the
production discovery code, and the served case runs the real runtime server.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import aiohttp
import pytest

from omnibase_infra.handlers.http_ingress import HttpIngress
from omnibase_infra.handlers.http_mount import AsgiMounts
from omnibase_infra.models.model_http_mount import ModelHttpMount
from omnibase_infra.runtime.auto_wiring import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.discovery import _parse_contract
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.services.health_checker import ServiceHealth

pytestmark = pytest.mark.unit

FIX = "tests.unit.handlers.http_ingress.ingress_fixtures"
MOUNT_FIX = "tests.unit.handlers.http_mount.asgi_fixtures"

# The gateway's shape: a mount and the mount's own route table, one route with
# the older tenant spelling and a handler that needs constructor arguments.
MOUNTED = f"""
http_mount:
  factory: "{MOUNT_FIX}:create_app"
  path_prefix: "/api/v1"
http_routes:
  - operation: list
    method: GET
    path: "/api/v1/patterns"
    authorization: tenant
    handler: {{name: HandlerNeedsConstructorArgs, module: {FIX}}}
  - operation: echo
    method: POST
    path: "/api/v1/echo"
    handler: {{name: HandlerNeedsConstructorArgs, module: {FIX}}}
"""
# The catalog's shape: no mount of its own, no auth, under another node's mount.
UNDER_OTHER_MOUNT = f"""
http_route:
  handler: {{name: HandlerNeedsConstructorArgs, module: {FIX}}}
  path: "/api/v1/patterns/catalog"
  methods: [GET]
"""
# A mount whose prefix is resolved later: its own routes are still its table.
DEPENDENCY_PREFIX = f"""
http_mount:
  factory: "{MOUNT_FIX}:create_app"
  path_prefix_dependency: "intelligence_prefix"
http_route:
  handler: {{name: HandlerNeedsConstructorArgs, module: {FIX}}}
  path: "/v1/intelligence"
  methods: [GET]
"""
# Positive control: a route no mount covers is still bound and served.
INGRESS_ONLY = f"""
http_route:
  methods: [GET]
  path: /v1/tenants/me/savings
  handler: {{module: {FIX}, name: HandlerTenantRead}}
  auth: anonymous
"""
# A sibling path that only shares the prefix's characters is not covered.
SIBLING = f"""
http_route:
  methods: [GET]
  path: /api/v1x
  handler: {{module: {FIX}, name: HandlerTenantRead}}
  auth: anonymous
"""


def _contracts(tmp_path: Path, *blocks: str) -> tuple[ModelDiscoveredContract, ...]:
    found = []
    for index, block in enumerate(blocks):
        path = tmp_path / f"contract_{index}.yaml"
        path.write_text(
            f"name: node_cover_{index}\n"
            "node_type: EFFECT_GENERIC\n"
            "contract_version: {major: 1, minor: 0, patch: 0}\n"
            f"{block}\n",
            encoding="utf-8",
        )
        found.append(
            _parse_contract(
                contract_path=path,
                entry_point_name=f"node_cover_{index}",
                package_name="fixture",
                package_version="0.0.0",
            )
        )
    return tuple(found)


def _mounts(
    contracts: tuple[ModelDiscoveredContract, ...],
) -> tuple[tuple[Path, ModelHttpMount], ...]:
    return tuple(AsgiMounts.declared_with_paths(contracts))


def _skips(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and "http ingress: skipping" in r.getMessage()
    ]


def test_routes_a_mount_covers_are_left_to_it_without_a_skip(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    contracts = _contracts(
        tmp_path, MOUNTED, UNDER_OTHER_MOUNT, DEPENDENCY_PREFIX, INGRESS_ONLY, SIBLING
    )
    ingress = HttpIngress()
    with caplog.at_level(logging.WARNING):
        routes = HttpIngress.declared(contracts, mounts=_mounts(contracts))
        assert ingress.build(routes)
    assert {r.path for r in routes} == {"/v1/tenants/me/savings", "/api/v1x"}
    assert _skips(caplog) == []
    assert ingress._allowed("/api/v1/patterns") == []
    assert ingress._allowed("/v1/intelligence") == []
    assert ingress._allowed("/v1/tenants/me/savings") == ["GET"]
    assert ingress._allowed("/api/v1x") == ["GET"]


def test_without_mounts_the_same_blocks_are_still_skipped_never_opened(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Negative control: the refusals still hold for a route no mount covers."""
    contracts = _contracts(tmp_path, MOUNTED, UNDER_OTHER_MOUNT)
    ingress = HttpIngress()
    with caplog.at_level(logging.WARNING):
        ingress.build(HttpIngress.declared(contracts))
    skips = _skips(caplog)
    assert any("/api/v1/echo" in m and "auth" in m for m in skips)
    assert any("/api/v1/patterns/catalog" in m for m in skips)
    assert any("could not be built" in m for m in skips)
    assert ingress._allowed("/api/v1/patterns") == []


@pytest.mark.asyncio
async def test_runtime_serves_the_mount_and_the_uncovered_route_with_no_skip(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The boot path: ``attach_manifest`` builds both, as the kernel does."""
    manifest = ModelAutoWiringManifest(
        contracts=_contracts(tmp_path, MOUNTED, UNDER_OTHER_MOUNT, INGRESS_ONLY)
    )
    server = ServiceHealth(runtime=MagicMock(), port=0, host="127.0.0.1")
    await server.start()
    try:
        with caplog.at_level(logging.WARNING):
            server.attach_manifest(manifest)
            if server._mount_task is not None:
                await server._mount_task
        assert _skips(caplog) == []
        assert server._site is not None
        base = f"http://127.0.0.1:{int(server._site.port)}"
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{base}/api/v1/patterns?domain=d") as resp:
                assert resp.status == 200
                assert (await resp.json())["source"] == "mounted-app"
            async with session.get(f"{base}/v1/tenants/me/savings") as resp:
                assert resp.status != 404
    finally:
        await server.stop()


def test_omnimarket_route_shapes_are_all_their_mounts_with_no_skip(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The verbatim omnimarket shapes: every route there sits under a mount."""
    shapes = Path(__file__).parents[3] / "fixtures" / "http_ingress_omnimarket_shapes"
    paths = sorted(shapes.glob("*/contract.yaml"))
    manifest = discover_contracts_from_paths(paths)
    assert len(paths) == 7
    assert manifest.total_errors == 0, manifest.errors
    contracts = manifest.contracts
    assert HttpIngress.declared(contracts)  # without mounts the blocks are read
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        routes = HttpIngress.declared(contracts, mounts=_mounts(contracts))
    assert routes == ()
    assert _skips(caplog) == []
