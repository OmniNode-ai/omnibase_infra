# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-9126 runtime-startup gate for the runtime-owned HTTP ingress (OMN-21288).

The ingress is built at boot from every loaded contract. #6503 stopped the dev
runtime booting because one omnimarket route block (the older ``method`` /
``authorization`` spelling) failed the ingress's validation and the failure
propagated. This gate loads real contract files from disk, builds the ingress
over them exactly as ``AsgiMounts.attach`` does, runs ``wire_from_manifest`` the
way the kernel does, and asserts the boot completes with zero failures.

Contract sources:

* every contract the active environment's ``onex.nodes`` entry points expose
  (``discover_contracts``): the full installed set, which is omnimarket's too
  wherever the runtime image's packages are installed (lab sandbox, runtime
  image);
* ``tests/fixtures/http_ingress_omnimarket_shapes``: verbatim copies of the
  omnimarket route-bearing contracts that broke #6503, so the shapes are gated
  on every runner;
* the roots named by ``ONEX_INGRESS_GATE_CONTRACT_ROOTS`` (``os.pathsep``
  separated), each scanned for ``**/contract.yaml``, for a checkout of a sibling
  repository.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from omnibase_infra.handlers.http_ingress import HttpIngress
from omnibase_infra.handlers.http_mount import AsgiMounts
from omnibase_infra.runtime.auto_wiring import (
    discover_contracts,
    discover_contracts_from_paths,
    wire_from_manifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = [pytest.mark.integration]

_SHAPES = Path(__file__).parents[2] / "fixtures" / "http_ingress_omnimarket_shapes"
_ROOTS_ENV = "ONEX_INGRESS_GATE_CONTRACT_ROOTS"


def _fixture_contracts() -> tuple[ModelDiscoveredContract, ...]:
    paths = sorted(_SHAPES.glob("*/contract.yaml"))
    assert len(paths) == 7
    manifest = discover_contracts_from_paths(paths)
    assert manifest.total_errors == 0, manifest.errors
    return manifest.contracts


def _extra_root_contracts() -> tuple[ModelDiscoveredContract, ...]:
    paths: list[Path] = []
    for root in filter(None, os.environ.get(_ROOTS_ENV, "").split(os.pathsep)):
        paths.extend(sorted(Path(root).rglob("contract.yaml")))
    return discover_contracts_from_paths(paths).contracts if paths else ()


class _StubResultApplier:
    """Stands in for the applier the kernel derives from a durable write effect."""

    async def apply(self, *args: object, **kwargs: object) -> None:
        return None


def test_omnimarket_route_shapes_build_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Both spellings parse; a handler needing constructor arguments is skipped."""
    ingress = HttpIngress()
    with caplog.at_level(logging.WARNING):
        routes = HttpIngress.declared(_fixture_contracts())
        ingress.build(routes)
    paths = {r.path for r in routes}
    # the route block of node_inference_credentials (contract-level handler) parses
    assert "/v1/tenants/me/inference-credentials" in paths
    assert "/v1/plans" in paths
    assert "/v1/workflows" not in paths  # no auth declared: refused, not opened
    # every skip names an unimportable or unbuildable handler, never a shape
    refusals = [r.getMessage() for r in caplog.records if "skipping" in r.getMessage()]
    assert not [m for m in refusals if "inference-credentials" in m and "auth" in m]


def test_only_a_route_that_declared_anonymous_is_served_open() -> None:
    routes = HttpIngress.declared(_fixture_contracts())
    open_paths = {r.path for r in routes if r.auth.value == "anonymous"}
    assert open_paths == {"/v1/plans"}
    # tenant savings and the workflow gateway declare no auth: refused, not opened
    assert "/v1/tenants/me/savings" not in {r.path for r in routes}


@pytest.mark.asyncio
async def test_runtime_boot_wires_real_contracts_with_zero_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Build the ingress and wire the manifest the way the kernel does."""
    manifest = discover_contracts()
    contracts = (*manifest.contracts, *_fixture_contracts(), *_extra_root_contracts())
    assert manifest.total_errors == 0, manifest.errors

    ingress = HttpIngress()
    with caplog.at_level(logging.WARNING):
        ingress.build(HttpIngress.declared(contracts))  # never raises

    report = await wire_from_manifest(
        manifest=manifest,
        dispatch_engine=MessageDispatchEngine(logger=MagicMock()),
        event_bus=None,
        environment="test",
        container=MagicMock(),
        result_appliers_by_contract={
            c.name: _StubResultApplier() for c in manifest.contracts
        },
    )
    assert report.total_failed == 0, [
        r.contract_name for r in report.results if r.outcome.value == "failed"
    ]


def test_mount_covered_routes_are_left_to_their_mount_without_a_skip(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """OMN-24293: the ingress takes no route a declared ``http_mount`` covers."""
    contracts = _fixture_contracts()
    mounts = AsgiMounts.declared_with_paths(contracts)
    assert mounts
    with caplog.at_level(logging.WARNING):
        routes = HttpIngress.declared(contracts, mounts=mounts)
    assert not [r for r in routes if r.path.startswith("/v1/workflows")]
    assert not [r for r in caplog.records if "skipping" in r.getMessage()]
