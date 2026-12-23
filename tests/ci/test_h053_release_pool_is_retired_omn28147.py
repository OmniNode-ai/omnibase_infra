# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The h053 one-job release pool is retired (OMN-28147).

Release jobs take a runner scale set on the lab Kubernetes cluster. A declared
Docker pool that nothing keeps filled holds a host drift item open.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
PREFIX = "hp053-omnibase-ci-runner"


def test_h053_release_pool_is_retired_from_the_inventory() -> None:
    fleet = yaml.safe_load((ROOT / "config/runner_fleet.yaml").read_text("utf-8"))
    declared = [
        row["runner_name_prefix"]
        for host in fleet["hosts"]
        for row in (host, *host.get("pools", []))
    ]
    assert declared, "no runner pool was read from the fleet file"
    assert PREFIX not in declared


def test_h053_release_pool_is_retired_from_the_deploy_files() -> None:
    left = sorted(ROOT.glob(f"docker/docker-compose.runners-{PREFIX}*.yml"))
    left += sorted(ROOT.glob(f"docker/runners/systemd/pools/{PREFIX}/*"))
    assert left == []
    needs = (ROOT / "config/service_memory_needs.yaml").read_text("utf-8")
    assert f"  {PREFIX}:" not in needs
    assert f"  {PREFIX}-eph:" not in needs
