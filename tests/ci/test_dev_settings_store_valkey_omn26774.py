# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26774: the dev settings store runs on its own Valkey.

The shared dev Valkey runs ``allkeys-lru`` and holds Infisical queue keys, so a
setting stored in it can be evicted. The dev-lane overlay declares a dedicated
``settings-store-valkey``: its own container and named volume, ``noeviction``,
append-only persistence, and a published port. The other lanes that layer the
dev-lane overlay fence it. Static layer: reads the compose files as YAML.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit]

DOCKER_DIR = Path(__file__).resolve().parent.parent.parent / "docker"
SERVICE = "settings-store-valkey"


def _load(name: str) -> dict[str, Any]:
    """Parse a compose file; compose's `!override` and `!reset` tags are dropped."""
    text = re.sub(r"!(?:override|reset)\b", "", (DOCKER_DIR / name).read_text())
    loaded: dict[str, Any] = yaml.safe_load(text)
    return loaded


def _services(name: str) -> dict[str, Any]:
    services: dict[str, Any] = _load(name)["services"]
    return services


def _dev_lane() -> dict[str, Any]:
    service: dict[str, Any] = _services("docker-compose.dev-lane.yml")[SERVICE]
    return service


def test_declared_in_dev_lane_with_its_own_container_and_volume() -> None:
    service = _dev_lane()
    assert service["container_name"] == "omnibase-infra-settings-store-valkey"
    assert service["container_name"] != "omnibase-infra-valkey"
    assert "profiles" not in service, "no profile: the core phase must start it"
    volumes = _load("docker-compose.dev-lane.yml")["volumes"]
    named = [v.split(":")[0] for v in service["volumes"]]
    assert named == ["settings_store_valkey_data"]
    assert volumes["settings_store_valkey_data"]["name"] != "omnibase-infra-valkey-data"


def test_never_evicts_and_persists() -> None:
    command = _dev_lane()["command"]
    assert "--maxmemory-policy noeviction" in command
    assert "allkeys-lru" not in command
    assert "--appendonly yes" in command
    assert "--appendfsync everysec" in command


def test_publishes_16380_not_the_shared_valkey_port() -> None:
    (port,) = _dev_lane()["ports"]
    assert port.endswith(":-16380}:6379")
    assert "16379" not in port


def test_password_is_the_existing_lane_secret_and_never_a_literal() -> None:
    service = _dev_lane()
    assert service["environment"]["VALKEY_PASSWORD"] == "${VALKEY_PASSWORD:-}"
    assert "--requirepass" in service["command"]


def _layering_files() -> list[str]:
    """Every overlay that layers the dev-lane overlay.

    The architecture graph's store is the precedent for a dependency the dev-lane
    overlay turns on (OMN-24714): each lane that layers the overlay already
    fences it, so an overlay that carries a fence entry for it layers the
    dev-lane overlay. A file that declares it with an image is a base, not a layer.
    """
    return sorted(
        path.name
        for path in DOCKER_DIR.glob("docker-compose*.yml")
        if path.name != "docker-compose.dev-lane.yml"
        and "image"
        not in _services(path.name).get("omnibase-infra-memgraph", {"image": 1})
    )


def test_every_overlay_that_names_the_service_fences_it() -> None:
    layers = _layering_files()
    assert len(layers) >= 3, layers
    for layer in layers:
        fenced = _services(layer)[SERVICE]
        assert fenced.get("scale") == 0 or fenced.get("profiles"), layer


def test_prepr_slots_fence_it() -> None:
    fenced = _services("docker-compose.prepr.yml")[SERVICE]
    assert fenced["profiles"] == ["prepr-never-start-a-shared-dependency"]


def test_stack_shape_lists_it_as_a_dependency() -> None:
    shape = yaml.safe_load(
        (DOCKER_DIR.parent / "config/validation/stack_shape.yaml").read_text()
    )
    assert SERVICE in shape["dependencies"]
