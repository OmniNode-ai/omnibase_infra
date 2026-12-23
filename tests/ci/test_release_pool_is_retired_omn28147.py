# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The one-job Docker release pool is retired (OMN-28147).

Release jobs take a runner scale set on the lab Kubernetes cluster. A declared
Docker pool that nothing keeps filled holds a host drift item open.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
RELEASE_GROUP = "release-omninode-infra"
RELEASE_CLASS = "release-ephemeral"


def test_release_pool_is_retired_from_the_inventory() -> None:
    fleet = yaml.safe_load((ROOT / "config/runner_fleet.yaml").read_text("utf-8"))
    rows = [row for host in fleet["hosts"] for row in (host, *host.get("pools", []))]
    assert rows, "no runner pool was read from the fleet file"
    assert not [
        row["runner_name_prefix"]
        for row in rows
        if RELEASE_CLASS in row.get("classes", [])
    ]


def test_release_pool_is_retired_from_the_deploy_files() -> None:
    composes = sorted(ROOT.glob("docker/docker-compose.runners-*.yml"))
    assert composes, "no runner compose file was read"
    assert not [p.name for p in composes if RELEASE_GROUP in p.read_text("utf-8")]
