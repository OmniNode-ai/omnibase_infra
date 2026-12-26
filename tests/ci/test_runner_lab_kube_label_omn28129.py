# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The ``lab-kube`` runner label is declared in the fleet inventory and nowhere else (OMN-28129).

A job that reads the lab cluster (the C12 provider catalogue canary) needs ``kubectl`` and a
readable ``lab-ci-reader`` kubeconfig. ``omnibase-ci`` cannot say which runner has both:
pools whose compose sets ``KUBECONFIG`` still fail where the host never provisioned the
file. So the fact is declared per pool in ``config/runner_fleet.yaml`` (class ``lab-kube``),
and the compose files must register exactly that: a pool carries ``lab-kube`` when, and only when,
the inventory declares it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "docker"
LABEL = "lab-kube"
# Pools measured on 2026-12-21 to fail C12: the host had no kubeconfig. Provision it
# and read a passing job there before adding one of these.
UNPROVISIONED_POOLS = {"hp051-omnibase-ci-runner", "hp053-ci-runner"}


def _declared_pools() -> set[str]:
    fleet = load_runner_fleet_config(ROOT / "config" / "runner_fleet.yaml")
    rows = [row for host in fleet.hosts for row in (host, *host.pools)]
    return {row.runner_name_prefix for row in rows if LABEL in row.classes}


def _services(path: Path) -> dict[str, dict[str, Any]]:
    loaded = yaml.safe_load(path.read_text("utf-8"))
    return cast("dict[str, dict[str, Any]]", loaded.get("services", {}))


def _labelled_services() -> dict[str, list[str]]:
    """Compose file name -> services whose RUNNER_LABELS carry the label."""
    found: dict[str, list[str]] = {}
    for path in sorted(DOCKER.glob("docker-compose.runners*.yml")):
        for name, service in _services(path).items():
            environment = service.get("environment") or {}
            if not isinstance(environment, dict):
                continue
            if LABEL in str(environment.get("RUNNER_LABELS", "")).split(","):
                found.setdefault(path.name, []).append(name)
    return found


def test_inventory_declares_the_label_on_one_provisioned_pool() -> None:
    assert len(_declared_pools()) == 1
    assert not _declared_pools() & UNPROVISIONED_POOLS


def test_compose_registers_the_label_exactly_where_the_inventory_declares_it() -> None:
    expected = {
        f"docker-compose.runners-{prefix}.yml": sorted(
            _services(DOCKER / f"docker-compose.runners-{prefix}.yml")
        )
        for prefix in _declared_pools()
    }
    assert expected, "no pool declares the label"
    assert {k: sorted(v) for k, v in _labelled_services().items()} == expected


def test_a_labelled_runner_is_pointed_at_the_read_only_kubeconfig() -> None:
    services = {
        name: service
        for prefix in _declared_pools()
        for name, service in _services(
            DOCKER / f"docker-compose.runners-{prefix}.yml"
        ).items()
    }
    assert services
    for name, service in services.items():
        kubeconfig = service["environment"]["KUBECONFIG"]
        assert kubeconfig.endswith("/.lab-credentials/lab-ci-reader.kubeconfig"), name
        mounts = [
            str(volume)
            for volume in service["volumes"]
            if "/.lab-credentials" in str(volume)
        ]
        assert len(mounts) == 1, name
        assert mounts[0].endswith("/.lab-credentials:ro"), name


def test_the_runner_image_installs_kubectl() -> None:
    dockerfile = (DOCKER / "runners" / "Dockerfile").read_text("utf-8")
    assert "-o /usr/local/bin/kubectl" in dockerfile
