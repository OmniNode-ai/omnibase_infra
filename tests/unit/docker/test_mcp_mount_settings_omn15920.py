# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime's /mcp mount boots with its host and origin lists set (OMN-15920).

The market MCP server node declares ``ONEX_MCP_ALLOWED_HOSTS`` and
``ONEX_MCP_ALLOWED_ORIGINS`` as the environment variables its HTTP mount reads. With
either unset the mount factory raises and the runtime exits at boot (the prepr slot
run on 2026-11-30). Both are non-secret lists, so the runtime catalog entry carries
them; the bearer credentials (``ONEX_MCP_CREDENTIALS``) are a secret and never appear
in a catalog file.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.lane_overlay_fixtures import load_compose

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT / "docker" / "catalog"
RUNTIME = CATALOG / "services" / "omninode-runtime.yaml"


def _runtime_env() -> dict[str, Any]:
    document = yaml.safe_load(RUNTIME.read_text(encoding="utf-8"))
    return dict(document["hardcoded_env"])


def _entries(raw: Any) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def test_the_scan_splits_a_list_the_way_the_mount_does() -> None:
    assert _entries(" a:*, ,b ") == ["a:*", "b"]
    assert _entries(None) == []


@pytest.mark.parametrize("key", ["ONEX_MCP_ALLOWED_HOSTS", "ONEX_MCP_ALLOWED_ORIGINS"])
def test_the_runtime_entry_sets_each_mount_list(key: str) -> None:
    assert _entries(_runtime_env().get(key)), (
        f"{key} is unset or empty in {RUNTIME.name}"
    )


def test_no_mount_list_admits_every_host_or_origin() -> None:
    env = _runtime_env()
    entries = _entries(env.get("ONEX_MCP_ALLOWED_HOSTS")) + _entries(
        env.get("ONEX_MCP_ALLOWED_ORIGINS")
    )
    assert entries
    assert "*" not in entries


def test_no_catalog_entry_carries_the_bearer_credentials() -> None:
    offenders = [
        str(path.relative_to(ROOT))
        for path in sorted(CATALOG.rglob("*.yaml"))
        if "ONEX_MCP_CREDENTIALS" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, offenders


# ---------------------------------------------------------------------------
# The deployed compose (OMN-27043)
# ---------------------------------------------------------------------------
# The catalog entry above is not what a lane deploys: the dev and stability lanes bring
# up docker-compose.infra.yml with their layer, and the catalog render is used by no
# deploy path. A stability deploy failed health with 503 because the mount refused to
# boot with neither name in the compose.

MOUNT_ENV_NAMES = ("ONEX_MCP_ALLOWED_HOSTS", "ONEX_MCP_ALLOWED_ORIGINS")
DOCKER = ROOT / "docker"
INFRA = DOCKER / "docker-compose.infra.yml"
LAYERS = tuple(sorted(DOCKER.glob("docker-compose.stab*.yml")))
_REQUIRED_REF = re.compile(r"^\$\{(?P<name>[A-Z0-9_]+):\?[^}]+\}$")


def _environment(service: dict[str, Any]) -> dict[str, Any]:
    env = service.get("environment") or {}
    if isinstance(env, list):
        return {k: v for k, _, v in (item.partition("=") for item in env)}
    return dict(env)


def _runtime_services(infra: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Services that boot the kernel: runtime-base builds that take the shared env anchor.

    The three consumer services build on the same base but run no kernel and mount no
    HTTP routes; they take none of x-runtime-env, so ONEX_CONTRACTS_DIR (the anchor's
    marker, not a name this change adds) tells the two groups apart.
    """
    base = infra["x-runtime-base"]
    return {
        name: svc
        for name, svc in infra["services"].items()
        if svc.get("build") == base["build"]
        and "ONEX_CONTRACTS_DIR" in _environment(svc)
    }


def _deployed_env(name: str, layer: Path | None) -> dict[str, Any]:
    """A service's environment as compose merges infra with an layer (layer wins)."""
    merged = _environment(load_compose(INFRA)["services"][name])
    if layer is not None:
        service = (load_compose(layer).get("services") or {}).get(name) or {}
        merged.update(_environment(service))
    return merged


def test_the_scan_finds_the_runtime_services() -> None:
    names = set(_runtime_services(load_compose(INFRA)))
    assert {"omninode-runtime", "runtime-effects"} <= names


def test_the_deployed_check_sees_a_missing_and_an_empty_name() -> None:
    # Positive control: the predicate rejects an absent, empty or null value.
    assert not _declared({})
    assert not _declared({"ONEX_MCP_ALLOWED_HOSTS": ""})
    assert not _declared({"ONEX_MCP_ALLOWED_HOSTS": None})
    assert _declared({"ONEX_MCP_ALLOWED_HOSTS": "${ONEX_MCP_ALLOWED_HOSTS:?set it}"})


def _declared(env: dict[str, Any], key: str = "ONEX_MCP_ALLOWED_HOSTS") -> bool:
    return str(env.get(key) or "").strip() != ""


@pytest.mark.parametrize(
    "layer", [None, *LAYERS], ids=lambda p: p.name if p else "infra"
)
@pytest.mark.parametrize("key", MOUNT_ENV_NAMES)
def test_every_deployed_runtime_service_carries_each_mount_name(
    key: str, layer: Path | None
) -> None:
    services = _runtime_services(load_compose(INFRA))
    assert services
    missing = [n for n in services if not _declared(_deployed_env(n, layer), key)]
    assert not missing, f"{key} is absent or empty for {missing}"


@pytest.mark.parametrize("key", MOUNT_ENV_NAMES)
def test_the_mount_names_come_from_the_settings_store_not_a_literal(key: str) -> None:
    anchor = load_compose(INFRA)["x-runtime-env"]
    match = _REQUIRED_REF.match(str(anchor.get(key) or ""))
    assert match, f"x-runtime-env must set {key} from a required ${{{key}:?...}}"
    assert match["name"] == key


def test_the_mount_names_are_declared_required_env() -> None:
    manifest = (DOCKER / "required-env-vars.manifest.txt").read_text(encoding="utf-8")
    names = {line.strip() for line in manifest.splitlines() if line.strip()}
    assert set(MOUNT_ENV_NAMES) <= names
