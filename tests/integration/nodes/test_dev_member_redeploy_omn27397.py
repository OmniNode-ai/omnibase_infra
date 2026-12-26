# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The member redeploy against the shipped member table, compose file and contract (OMN-27397)."""

from __future__ import annotations

import importlib
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
NODE = "omnibase_infra.nodes.node_dev_member_redeploy_effect"
COMPOSE = REPO_ROOT / "docker" / "docker-compose.dev-projection-member.yml"
BUILT = "sha256:" + "b" * 64


def _module():
    return importlib.import_module(f"{NODE}.runtime_dev_member_redeploy")


def test_every_declared_member_gets_the_compose_variables_the_action_owns() -> None:
    module = _module()
    members = module.load_members(REPO_ROOT / "config" / "dev_member_hosts.yaml")
    assert members
    owned = set(
        re.findall(
            r"\$\{(DEV_PROJECTION_MEMBER_[A-Z_]+):\?", COMPOSE.read_text("utf-8")
        )
    )
    assert owned
    for host in members:
        envs: list[dict[str, str]] = []

        def run(argv, timeout, env=None, _envs=envs, _out=BUILT):
            if "up" in argv:
                _envs.append(dict(env or {}))
            stdout = _out + "\n" if "inspect" in argv[:2] else ""
            return subprocess.CompletedProcess(argv, 0, stdout, "")

        module.redeploy_member(
            SimpleNamespace(member=host, runtime_lane="dev"),
            members=members,
            agent_host=host,
            agent_env={"KAFKA_BOOTSTRAP_SERVERS": "broker.example:19092"},
            build_image=lambda: BUILT,
            store_env=lambda row: {},
            compose_file=COMPOSE,
            run=run,
        )
        assert owned <= set(envs[0]), host


def test_every_declared_delegation_member_gets_the_compose_variables_the_action_owns() -> (
    None
):
    module = _module()
    table = REPO_ROOT / "config" / "dev_member_hosts.yaml"
    delegation = module.load_delegation_members(table)
    assert delegation
    compose = REPO_ROOT / "docker" / "docker-compose.dev-delegation-member.yml"
    owned = set(
        re.findall(
            r"\$\{(DEV_DELEGATION_MEMBER_[A-Z_]+):\?", compose.read_text("utf-8")
        )
    )
    assert owned
    for host in delegation:
        calls: list[tuple[list[str], dict[str, str]]] = []

        def run(argv, timeout, env=None, _calls=calls, _out=BUILT):
            _calls.append((list(argv), dict(env or {})))
            stdout = _out + "\n" if "inspect" in argv[:2] else ""
            return subprocess.CompletedProcess(argv, 0, stdout, "")

        module.redeploy_member(
            SimpleNamespace(member=f"delegation:{host}", runtime_lane="dev"),
            members={},
            delegation_members=delegation,
            agent_host=host,
            agent_env={"KAFKA_BOOTSTRAP_SERVERS": "broker.example:19092"},
            build_image=lambda: BUILT,
            store_env=lambda row: {},
            compose_file=COMPOSE,
            delegation_compose_file=compose,
            run=run,
        )
        ((argv, env),) = [c for c in calls if "up" in c[0]]
        assert argv[argv.index("-p") + 1] == "dev-delegation-member", host
        assert owned <= set(env), host


def test_the_contract_routes_to_a_class_the_node_module_defines() -> None:
    contract = yaml.safe_load(
        (
            REPO_ROOT
            / "src/omnibase_infra/nodes/node_dev_member_redeploy_effect/contract.yaml"
        ).read_text("utf-8")
    )
    routed = contract["handler_routing"]["handlers"][0]["handler"]
    assert hasattr(importlib.import_module(routed["module"]), routed["name"])
