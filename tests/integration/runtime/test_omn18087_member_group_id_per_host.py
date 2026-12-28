# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-18087: every declared dev member gets its own kernel consumer groups.

The path is the deploy agent's: the declared member table, the agent's redeploy
handler (which decides the variables a compose file is rendered with), the member
compose file, the runtime's own reading of the rendered environment, and the group
names the kernel derives from it. Only the docker commands are recorded instead of
run.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from omnibase_infra.enums import EnumConsumerGroupPurpose
from omnibase_infra.models.runtime.model_runtime_node_selection import (
    ModelRuntimeNodeSelection,
)
from omnibase_infra.nodes.node_dev_member_redeploy_effect.runtime_dev_member_redeploy import (
    load_delegation_members,
    load_members,
    redeploy_member,
)
from omnibase_infra.utils import compute_consumer_group_id

ROOT = Path(__file__).resolve().parents[3]
TABLE = ROOT / "config" / "dev_member_hosts.yaml"
PROJECTION_COMPOSE = ROOT / "docker" / "docker-compose.dev-projection-member.yml"
DELEGATION_COMPOSE = ROOT / "docker" / "docker-compose.dev-delegation-member.yml"
BUILT = "sha256:" + "b" * 64
KERNEL_NODES = ("contract-registry", "service-registry", "runtime_config")
_VAR = re.compile(r"\$\{([A-Z0-9_]+)(?:(:?[-?])([^}]*))?\}")


@dataclass(frozen=True)
class _Command:
    member: str
    runtime_lane: str = "dev"


def _rendered_environment(member: str) -> dict[str, str]:
    """The member service environment as the deploy agent would start it."""
    started: list[tuple[list[str], dict[str, str]]] = []

    def record(
        argv: list[str], timeout: int, env: Mapping[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        started.append((argv, dict(env or {})))
        # The handler reads the recreated container's image back after the start.
        out = BUILT + "\n" if "inspect" in argv else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    redeploy_member(
        _Command(member=member),
        members=load_members(TABLE),
        delegation_members=load_delegation_members(TABLE),
        agent_host=member.rpartition(":")[2],
        agent_env={"KAFKA_BOOTSTRAP_SERVERS": "broker.example:19092"},
        build_image=lambda: BUILT,
        store_env=lambda _row: {},
        compose_file=PROJECTION_COMPOSE,
        delegation_compose_file=DELEGATION_COMPOSE,
        run=record,
    )
    argv, env = next((a, e) for a, e in started if "up" in a)
    compose = Path(argv[argv.index("-f") + 1])

    def interpolate(match: re.Match[str]) -> str:
        name, operator, fallback = match.groups()
        if name in env:
            return env[name]
        return fallback if operator in ("-", ":-") else ""

    document = yaml.safe_load(compose.read_text("utf-8"))
    environment = document["services"]["omninode-runtime"]["environment"]
    return {
        key: _VAR.sub(interpolate, str(value)) for key, value in environment.items()
    }


def _declared_members() -> list[str]:
    return [*load_members(TABLE)] + [
        f"delegation:{host}" for host in load_delegation_members(TABLE)
    ]


def _kernel_groups(selection: ModelRuntimeNodeSelection) -> set[str]:
    return {
        compute_consumer_group_id(
            selection.kernel_identity("local", "runtime_config", node, "1.0.0"),
            EnumConsumerGroupPurpose.CONSUME,
        )
        for node in KERNEL_NODES
    }


def test_no_two_declared_members_share_a_kernel_group() -> None:
    owners: dict[str, list[str]] = {}
    members = _declared_members()
    for member in members:
        environment = _rendered_environment(member)
        selection = ModelRuntimeNodeSelection.from_env(environment)
        assert selection.contracts and selection.declared_group_id, member
        for group in _kernel_groups(selection):
            owners.setdefault(group, []).append(member)
    assert len(members) > 1
    shared = {group: who for group, who in owners.items() if len(who) > 1}
    assert not shared, f"one kernel group, several members: {shared}"


def test_a_member_keeps_its_kernel_groups_when_its_node_list_changes() -> None:
    for member in _declared_members():
        environment = _rendered_environment(member)
        changed = {
            **environment,
            "ONEX_RUNTIME_NODE_SELECTION": (
                environment["ONEX_RUNTIME_NODE_SELECTION"] + ",projection_added"
            ),
        }
        assert _kernel_groups(
            ModelRuntimeNodeSelection.from_env(environment)
        ) == _kernel_groups(ModelRuntimeNodeSelection.from_env(changed)), member
