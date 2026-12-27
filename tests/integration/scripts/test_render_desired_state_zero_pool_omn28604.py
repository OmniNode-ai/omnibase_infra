# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28604: the declared fleet renders with its real compose files.

A pool declared at zero keeps its compose services, so ``--retire-pool`` can
still name them. This reads the real fleet file and the real compose files of
each host that declares such a pool, and dispatches the contract-declared
``lab_desired_state.render`` operation over its private in-memory bus. Compose
config hashes are placeholders: the subject is which pools are expected.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "scripts/lab_sync"))
from desired_state import parse_desired_state, render_desired_state

pytestmark = pytest.mark.integration

_FLEET = _REPO_ROOT / "config/runner_fleet.yaml"


def _services(prefix: str) -> dict[str, dict[str, Any]]:
    path = _REPO_ROOT / f"docker/docker-compose.runners-{prefix}.yml"
    services: dict[str, dict[str, Any]] = yaml.safe_load(
        path.read_text(encoding="utf-8")
    )["services"]
    return services


def test_a_host_with_a_zero_pool_renders_its_other_pools() -> None:
    fleet_yaml = _FLEET.read_text(encoding="utf-8")
    hosts = [
        host
        for host in yaml.safe_load(fleet_yaml)["hosts"]
        if any(pool["expected_count"] == 0 for pool in host.get("pools", []))
    ]
    assert hosts, "no host declares a pool at zero"
    for host in hosts:
        pools = [host, *host["pools"]]
        services: dict[str, dict[str, Any]] = {}
        for pool in pools:
            services |= _services(pool["runner_name_prefix"])
        inputs = {
            "target_ref": {
                "kind": "merge",
                "repo": "OmniNode-ai/omnibase_infra",
                "ref": "HEAD",
                "commit": "a" * 40,
                "composition": [],
            },
            "host": "host-a",
            "lane": "dev",
            "surface_kind": "runner_fleet",
            "runner_host_address": host["host"],
            "runner_workdir": "/srv/runners/docker",
            "registry_yaml": "registry:\n  - {name: host-a, aliases: [], lanes: []}\n",
            "manifest_yaml": "lanes: {}\n",
            "lock_toml": "",
            "fleet_yaml": fleet_yaml,
            "compose_json": json.dumps({"name": "runners", "services": services}),
            "compose_hashes": "\n".join(f"{key} {'a' * 64}" for key in services),
        }

        runners = parse_desired_state(render_desired_state(inputs).decode()).document[
            "runners"
        ]

        expected = {
            pool["runner_name_prefix"]: pool["expected_count"]
            for pool in pools
            if pool["expected_count"] > 0
        }
        assert {
            pool["name"]: pool["expected_count"] for pool in runners["pools"]
        } == expected
        assert len(runners["containers"]) == sum(expected.values())
