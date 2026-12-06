# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26316: each declared dev projection-member host renders the member service.

``config/dev_member_hosts.yaml`` declares the hosts and their node selections;
``docker/docker-compose.dev-projection-member.yml`` is the one compose file each host
renders. The render here substitutes the host's row into the file's ``${VAR}``
interpolations and asserts the result.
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
COMPOSE = ROOT / "docker" / "docker-compose.dev-projection-member.yml"
SERVICE = "omninode-runtime"
FORBIDDEN_NODES = ("node_github_repo_gateway_effect",)
EXPECTED = {
    "h051": (
        "projection_claude_hook_events",
        "projection_savings",
        "projection_goal_trace",
    ),
    "h202": (
        "projection_session_content",
        "projection_work_events",
        "projection_session_replay",
    ),
}
_VAR = re.compile(r"\$\{([A-Z0-9_]+)(?::[?-][^}]*)?\}")


def _spec() -> dict[str, Any]:
    loaded = yaml.safe_load(SPEC.read_text("utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _members() -> list[dict[str, Any]]:
    members = _spec()["members"]
    assert isinstance(members, list)
    return members


def _render(member: dict[str, Any]) -> dict[str, Any]:
    """Render the compose file for one host row, the way the deploy agent does."""
    values = {
        "DEV_PROJECTION_MEMBER_HOSTNAME": str(member["hostname"]),
        "DEV_PROJECTION_MEMBER_NODE_SELECTION": ",".join(member["nodes"]),
    }
    text = _VAR.sub(
        lambda m: values.get(m.group(1), m.group(0)), COMPOSE.read_text("utf-8")
    )
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def test_spec_declares_the_measured_member_hosts() -> None:
    declared = {str(m["host"]): tuple(m["nodes"]) for m in _members()}
    assert declared == EXPECTED


def test_each_host_gets_the_member_service_with_its_selection() -> None:
    for member in _members():
        rendered = _render(member)
        services = rendered["services"]
        assert isinstance(services, dict)
        assert list(services) == [SERVICE], member["host"]
        environment = services[SERVICE]["environment"]
        selection = environment["ONEX_RUNTIME_NODE_SELECTION"].split(",")
        assert selection == list(member["nodes"]), member["host"]
        assert services[SERVICE]["hostname"] == member["hostname"]
        assert environment["KAFKA_INSTANCE_ID"] == "runtime-main"
        assert "ONEX_SKILL_OVERLAY_ROOTS" not in environment


def test_hostnames_sort_before_every_container_id_and_are_distinct() -> None:
    hostnames = [str(m["hostname"]) for m in _members()]
    assert len(set(hostnames)) == len(hostnames)
    for hostname in hostnames:
        for first in "0123456789abcdef":
            assert hostname < first + "0" * 11, (hostname, first)


def test_no_member_selects_the_gateway_a_tick_consumer_or_an_excluded_node() -> None:
    excluded = set(_spec()["excluded_nodes"])
    assert "node_hook_tool_outcome_compute" in excluded
    assert set(FORBIDDEN_NODES) <= excluded
    for member in _members():
        nodes = set(member["nodes"])
        assert not nodes & excluded, member["host"]
        # Each selected node is a projection writer: no tick consumer runs here.
        assert all(n.startswith("projection_") for n in nodes), member["host"]
    environment = _render(_members()[0])["services"][SERVICE]["environment"]
    assert environment["ONEX_RUNTIME_SCHEDULER_ENABLED"] == "false"


def test_credentials_and_image_are_required_interpolations() -> None:
    text = COMPOSE.read_text("utf-8")
    code = re.sub(r"#.*", "", text).replace("127.0.0.1", "")
    assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", code)
    service = yaml.safe_load(text)["services"][SERVICE]
    assert re.fullmatch(
        r"\$\{DEV_PROJECTION_MEMBER_RUNTIME_IMAGE:\?[^}]+\}", service["image"]
    )
    assert service["pull_policy"] == "never"
    environment = service["environment"]
    for name in ("KAFKA_SASL_PASSWORD", "KAFKA_SASL_USERNAME"):
        assert ":?" in environment[name], name
    assert "OMNINODE_RUNTIME_PASSWORD:?" in environment["OMNINODE_INTERNAL_DB_URL"]
