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

DEV_LANE_PATH = (
    Path(__file__).resolve().parents[2] / "docker" / "docker-compose.dev-lane.yml"
)
CONFIG_ROOT = "/etc/onex/workspace-config"
LANE_MOUNT_SUFFIX = f"{CONFIG_ROOT}/config/lab:ro"


def _services_mounting_lane_declaration() -> dict[str, dict[str, object]]:
    services = load_compose(DEV_LANE_PATH)["services"]
    return {
        name: config
        for name, config in services.items()
        if any(
            isinstance(volume, str) and volume.endswith(LANE_MOUNT_SUFFIX)
            for volume in config.get("volumes", [])
        )
    }


@pytest.mark.unit
def test_every_service_mounting_the_lane_declaration_names_its_config_root() -> None:
    mounting = _services_mounting_lane_declaration()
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
def test_a_service_without_the_mount_is_not_given_the_root() -> None:
    services = load_compose(DEV_LANE_PATH)["services"]
    mounting = set(_services_mounting_lane_declaration())
    stray = sorted(
        name
        for name, config in services.items()
        if name not in mounting
        and config.get("environment", {}).get("ONEX_WORKSPACE_CONFIG_ROOT")
    )
    assert not stray, f"a config root with no config/lab behind it: {stray}"
