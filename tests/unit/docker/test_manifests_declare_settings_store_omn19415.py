# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab compose files and catalog bundles say which settings store they use (OMN-19415).

A runtime entry that reads no settings store states that it has none. The lab
lane files without a store and the catalog bundles carry the statement; the
shared base file carries none.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.docker.catalog.generator import generate_compose
from omnibase_infra.docker.catalog.resolver import CatalogResolver
from tests.helpers.lane_overlay_fixtures import load_compose

pytestmark = pytest.mark.unit

_DOCKER = Path(__file__).resolve().parents[3] / "docker"
_ABSENT = "ONEX_SETTINGS_STORE_ABSENT"
_STORE_NAMES = tuple(
    f"ONEX_SETTINGS_STORE_{name}"
    for name in (
        "KIND",
        "ADDRESS",
        "PORT",
        "DATABASE",
        "KEY_PREFIX",
        "LOGIN",
        "PASSWORD",
    )
)
_KERNELS = ("omninode-runtime", "runtime-effects")


def _standalone_lanes() -> tuple[str, ...]:
    """Lane files that declare their own runtime env block."""
    found = []
    for path in sorted(_DOCKER.glob("docker-compose.*.yml")):
        lane = path.name.removeprefix("docker-compose.").removesuffix(".yml")
        key = rf"(?m)^x-{re.escape(lane)}-runtime-env:"
        if re.search(key, path.read_text(encoding="utf-8")):
            found.append(path.name)
    return tuple(found)


def _layerings() -> list[tuple[str, ...]]:
    lanes: list[tuple[str, ...]] = [(name,) for name in _standalone_lanes()]
    simulation = sorted(_DOCKER.glob("docker-compose.sim-*.yml"))
    lanes += [("docker-compose.dogfood.yml", path.name) for path in simulation]
    return lanes


def _environment(layers: tuple[str, ...], service: str) -> dict[str, Any]:
    """One service's environment across compose layers, later keys winning."""
    merged: dict[str, Any] = {}
    for layer in layers:
        declared = (load_compose(_DOCKER / layer).get("services") or {}).get(service)
        merged.update((declared or {}).get("environment") or {})
    return merged


def _states_absent(env: dict[str, Any]) -> bool:
    return env.get(_ABSENT) == "true" and not any(name in env for name in _STORE_NAMES)


def test_the_predicate_refuses_silence_and_a_double_statement() -> None:
    assert not _states_absent({})
    assert not _states_absent({_ABSENT: "true", _STORE_NAMES[0]: "x"})


def test_the_lane_discovery_finds_the_standalone_lanes() -> None:
    # Positive control for the parametrized lanes below.
    assert {"docker-compose.judge.yml", "docker-compose.dogfood.yml"} <= set(
        _standalone_lanes()
    )
    assert len(_layerings()) == 4


@pytest.mark.parametrize("service", _KERNELS)
@pytest.mark.parametrize("layers", _layerings(), ids=lambda layers: layers[-1])
def test_a_lane_without_a_store_states_it(
    layers: tuple[str, ...], service: str
) -> None:
    assert _states_absent(_environment(layers, service))


@pytest.mark.parametrize(
    ("bundle", "services"),
    [
        (
            "runtime-core",
            (*_KERNELS, "skill-lifecycle-consumer", "context-audit-consumer"),
        ),
        (
            "runtime-observability-projections",
            ("tenant-projection-writer", "infra-routing-decisions-consumer"),
        ),
        ("runtime-infrastructure", ("runtime-worker",)),
        ("canary", ("runtime-canary",)),
    ],
)
def test_a_catalog_bundle_states_it(bundle: str, services: tuple[str, ...]) -> None:
    resolver = CatalogResolver(catalog_dir=str(_DOCKER / "catalog"))
    rendered = generate_compose(resolver.resolve([bundle]))["services"]
    assert isinstance(rendered, dict)
    for service in services:
        assert _states_absent(rendered[service]["environment"]), service


def test_the_base_file_states_nothing() -> None:
    """Every lane layers the base file, so a statement there reaches them all."""
    services = load_compose(_DOCKER / "docker-compose.infra.yml")["services"]
    for name, service in services.items():
        assert _ABSENT not in (service.get("environment") or {}), name
