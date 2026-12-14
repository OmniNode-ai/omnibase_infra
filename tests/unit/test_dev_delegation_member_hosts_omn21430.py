# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21430: every lab host other than h201 renders a dev delegation member.

``config/dev_member_hosts.yaml`` declares the hosts under ``delegation_members``;
``docker/docker-compose.dev-delegation-member.yml`` is the one compose file each host
renders. The render here substitutes the host's row into the file's ``${VAR}``
interpolations and asserts what the live bring-up of 2026-12-09 depended on: the
effects role, the dev runtime's instance id, a hostname that sorts after every
container id, and no address or secret in the file.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "config" / "dev_member_hosts.yaml"
COMPOSE = ROOT / "docker" / "docker-compose.dev-delegation-member.yml"
SERVICE = "omninode-runtime"
NODE = "node_delegate_skill_orchestrator"
LAB_HOSTS = {"h051", "h053", "h202"}
_VAR = re.compile(r"\$\{([A-Z0-9_]+)(?::[?-][^}]*)?\}")


def _spec() -> dict[str, Any]:
    loaded = yaml.safe_load(SPEC.read_text("utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _members() -> list[dict[str, Any]]:
    members = _spec()["delegation_members"]
    assert isinstance(members, list)
    return members


def _render(member: dict[str, Any]) -> dict[str, Any]:
    """Render the compose file for one host row, the way the bring-up does."""
    values = {
        "DEV_DELEGATION_MEMBER_HOST": str(member["host"]),
        "DEV_DELEGATION_MEMBER_HOSTNAME": str(member["hostname"]),
        "DEV_BROKER_HOST": "broker.example",
        "DEV_BROKER_PORT": "19092",
    }
    text = _VAR.sub(
        lambda m: values.get(m.group(1), m.group(0)), COMPOSE.read_text("utf-8")
    )
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def test_every_lab_host_but_the_dev_host_is_a_delegation_member() -> None:
    hosts = {str(m["host"]) for m in _members()}
    assert hosts == LAB_HOSTS
    assert "h201" not in hosts
    assert _spec()["delegation_member_node"] == NODE


def test_each_host_renders_the_member_on_the_effects_role_in_the_dev_group() -> None:
    for member in _members():
        services = _render(member)["services"]
        assert list(services) == [SERVICE], member["host"]
        service = services[SERVICE]
        environment = service["environment"]
        assert service["hostname"] == member["hostname"]
        assert environment["ONEX_RUNTIME_NODE_SELECTION"] == NODE
        # Under `main` the node is skipped (its descriptor declares effects).
        assert environment["RUNTIME_PROFILE"] == "effects"
        assert environment["KAFKA_INSTANCE_ID"] == "runtime-main"
        assert environment["ONEX_RUNTIME_SCHEDULER_ENABLED"] == "false"
        assert environment["ONEX_RUNTIME_LANE_HEALTH_SPEAKER"] == "false"
        assert environment["KAFKA_BOOTSTRAP_SERVERS"] == "broker.example:19092"
        assert member["host"] in environment["ONEX_GROUP_ID"]
        assert "ONEX_SKILL_OVERLAY_ROOTS" not in environment
        assert "OMNIMARKET_PROJECTION_RUNTIME_BINDING_OVERLAY" not in environment


def test_hostnames_sort_after_every_container_id_and_are_distinct() -> None:
    hostnames = [str(m["hostname"]) for m in _members()]
    assert len(set(hostnames)) == len(hostnames)
    for hostname in hostnames:
        for first in "0123456789abcdef":
            assert hostname > first + "f" * 11, (hostname, first)


def test_every_row_names_the_store_keys() -> None:
    for member in _members():
        keys = member["store_keys"]
        assert set(keys) == {
            "DEV_KAFKA_SASL_USERNAME",
            "DEV_KAFKA_SASL_PASSWORD",
            "OMNINODE_INTERNAL_DB_URL",
            "OTEL_EXPORTER_OTLP_ENDPOINT",
        }, member["host"]


def test_image_broker_and_credentials_are_required_interpolations() -> None:
    text = COMPOSE.read_text("utf-8")
    code = re.sub(r"#.*", "", text).replace("127.0.0.1", "")
    assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", code)
    assert "ts.net" not in code
    service = yaml.safe_load(text)["services"][SERVICE]
    assert re.fullmatch(
        r"\$\{DEV_DELEGATION_MEMBER_RUNTIME_IMAGE:\?[^}]+\}", service["image"]
    )
    assert service["pull_policy"] == "never"
    environment = service["environment"]
    for name in ("KAFKA_SASL_PASSWORD", "KAFKA_SASL_USERNAME"):
        assert ":?" in environment[name], name
    assert "OMNINODE_INTERNAL_DB_URL:?" in environment["OMNINODE_INTERNAL_DB_URL"]
    assert "DEV_BROKER_PORT:?" in environment["KAFKA_BOOTSTRAP_SERVERS"]
