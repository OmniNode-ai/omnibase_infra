# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev and stability runtimes declare the settings store they read (OMN-27465).

The delegation routing-tiers parser reads the code budget from the declared settings
store alone. A runtime whose environment carries none of the store bootstrap inputs
resolves no store, every store-only read returns nothing, and routing then refuses with
``fallback rung local-coder is not declared in tier local``. Every runtime service that
routes or runs delegation work therefore declares the store kind, address, port,
database, key prefix, login and password in the lane compose file it is deployed from.
The values are references to the deploy environment (the settings store render and the
secret store), never literals: the file is public.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.lane_overlay_fixtures import load_compose

pytestmark = pytest.mark.unit

DOCKER = Path(__file__).resolve().parents[3] / "docker"
LAYERS = (
    DOCKER / "docker-compose.dev-lane.yml",
    *sorted(DOCKER.glob("docker-compose.stab*test.yml")),
)
# The projection writer opens the same bounded database pools (OMN-19415).
SERVICES = (
    "omninode-runtime",
    "runtime-effects",
    "runtime-worker",
    "tenant-projection-writer",
)
STORE_NAMES = (
    "ONEX_SETTINGS_STORE_KIND",
    "ONEX_SETTINGS_STORE_ADDRESS",
    "ONEX_SETTINGS_STORE_PORT",
    "ONEX_SETTINGS_STORE_DATABASE",
    "ONEX_SETTINGS_STORE_KEY_PREFIX",
    "ONEX_SETTINGS_STORE_LOGIN",
    "ONEX_SETTINGS_STORE_PASSWORD",
)
_REQUIRED_REF = re.compile(r"^\$\{(?P<name>[A-Z0-9_]+):\?[^}]+\}$")


def _environment(service: dict[str, Any]) -> dict[str, Any]:
    env = service.get("environment") or {}
    if isinstance(env, list):
        return {k: v for k, _, v in (item.partition("=") for item in env)}
    return dict(env)


def _missing(env: dict[str, Any]) -> list[str]:
    return [name for name in STORE_NAMES if not str(env.get(name) or "").strip()]


def test_the_check_sees_a_missing_and_an_empty_name() -> None:
    # Positive control: the predicate rejects an absent, empty or null input.
    assert _missing({}) == list(STORE_NAMES)
    assert "ONEX_SETTINGS_STORE_KIND" in _missing({"ONEX_SETTINGS_STORE_KIND": ""})
    assert "ONEX_SETTINGS_STORE_KIND" in _missing({"ONEX_SETTINGS_STORE_KIND": None})
    full = {name: f"${{{name}:?set it}}" for name in STORE_NAMES}
    assert _missing(full) == []


@pytest.mark.parametrize("layer", LAYERS, ids=lambda p: p.name)
@pytest.mark.parametrize("service", SERVICES)
def test_every_runtime_service_declares_a_settings_store(
    service: str, layer: Path
) -> None:
    declared = (load_compose(layer).get("services") or {}).get(service)
    assert declared is not None, f"{layer.name} declares no {service}"
    missing = _missing(_environment(declared))
    assert not missing, (
        f"{service} in {layer.name} has no settings store input {missing}"
    )


@pytest.mark.parametrize("layer", LAYERS, ids=lambda p: p.name)
@pytest.mark.parametrize("service", SERVICES)
def test_the_store_inputs_are_references_never_literals(
    service: str, layer: Path
) -> None:
    env = _environment(load_compose(layer)["services"][service])
    for name in STORE_NAMES:
        match = _REQUIRED_REF.match(str(env.get(name) or ""))
        assert match, (
            f"{service} in {layer.name} must set {name} from a required ${{{name}:?...}}"
        )
        assert match["name"] == name
