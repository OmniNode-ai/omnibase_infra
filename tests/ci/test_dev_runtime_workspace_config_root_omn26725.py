# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev runtime container declares the config root its ticket read resolves (OMN-26725).

The closer's ticket read raised on config/lab/ci_bus_lanes.yaml because
ONEX_WORKSPACE_CONFIG_ROOT was unset in the container, so every run logged
examined=0. The container's lane declaration mount binds config/lab at
/etc/onex/workspace-config/config/lab, so the config root is that fixed path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.lane_overlay_fixtures import load_compose

DOCKER_DIR = Path(__file__).resolve().parents[2] / "docker"
DEV_LANE_PATH = DOCKER_DIR / "docker-compose.dev-lane.yml"
# Primary dev folds the effects role into main: its omninode-runtime container is the
# service of this file, and it carries the lane declaration mount itself (OMN-25856).
DEV_TENANT_FOLD_PATH = DOCKER_DIR / "docker-compose.dev-tenant-fold.yml"
COMPOSE_PATHS = (DEV_LANE_PATH, DEV_TENANT_FOLD_PATH)
CONFIG_ROOT = "/etc/onex/workspace-config"
LANE_MOUNT_SUFFIX = f"{CONFIG_ROOT}/config/lab:ro"


def _services_mounting_lane_declaration(path: Path) -> dict[str, dict[str, object]]:
    services = load_compose(path)["services"]
    return {
        name: config
        for name, config in services.items()
        if any(
            isinstance(volume, str) and volume.endswith(LANE_MOUNT_SUFFIX)
            for volume in config.get("volumes", [])
        )
    }


@pytest.mark.unit
@pytest.mark.parametrize("path", COMPOSE_PATHS, ids=lambda p: p.name)
def test_every_service_mounting_the_lane_declaration_names_its_config_root(
    path: Path,
) -> None:
    mounting = _services_mounting_lane_declaration(path)
    assert mounting, (
        "no dev lane service mounts the lane declaration (positive control)"
    )
    wrong = {
        name: config.get("environment", {}).get("ONEX_WORKSPACE_CONFIG_ROOT")
        for name, config in mounting.items()
        if config.get("environment", {}).get("ONEX_WORKSPACE_CONFIG_ROOT")
        != CONFIG_ROOT
    }
    assert not wrong, f"ONEX_WORKSPACE_CONFIG_ROOT must be {CONFIG_ROOT}: {wrong}"


@pytest.mark.unit
@pytest.mark.parametrize("path", COMPOSE_PATHS, ids=lambda p: p.name)
def test_a_service_without_the_mount_is_not_given_the_root(path: Path) -> None:
    services = load_compose(path)["services"]
    mounting = set(_services_mounting_lane_declaration(path))
    stray = sorted(
        name
        for name, config in services.items()
        if name not in mounting
        and config.get("environment", {}).get("ONEX_WORKSPACE_CONFIG_ROOT")
    )
    assert not stray, f"a config root with no config/lab behind it: {stray}"
