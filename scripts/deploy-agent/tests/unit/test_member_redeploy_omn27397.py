# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27397: the deploy agent redeploys a dev runtime member from the dev build.

Measured 2026-12-11: the hook-event projection group was held by a dev runtime member
whose build predated omnibase_infra#6625, because no declared path redeployed a member
(the agent rolled the main dev runtime only). The member-redeploy action rebuilds the
named member's image from the current dev build and recreates the member; a target
on any lane but dev is refused with a typed error, before any build.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.events import EnumRuntimeLane, ModelRebuildRequested, Scope

pytestmark = pytest.mark.unit

BUILT = "sha256:" + "b" * 64
AGENT_ENV = {"KAFKA_BOOTSTRAP_SERVERS": "broker.example:19092"}
MEMBERS = {
    "h051": {
        "hostname": "0-h051-dev-member",
        "nodes": ["projection_claude_hook_events", "projection_savings"],
        "store_keys": {"DEV_KAFKA_SASL_USERNAME": "H202_DEV_KAFKA_SASL_USERNAME"},
    }
}


def _handler() -> Any:
    return executor_mod.load_dev_boot_guard(
        "nodes.node_dev_member_redeploy_effect.runtime_dev_member_redeploy"
    )


def _cmd(**update: Any) -> ModelRebuildRequested:
    fields: dict[str, Any] = {
        "correlation_id": uuid4(),
        "requested_by": "operator/member-redeploy",
        "scope": Scope.RUNTIME,
        "runtime_lane": EnumRuntimeLane.DEV,
        "git_ref": "a" * 40,
        "member": "h051",
    }
    fields.update(update)
    return ModelRebuildRequested(**fields)


class _Recorder:
    def __init__(self, *, running: str = BUILT) -> None:
        self.calls: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.builds = 0
        self.running = running

    def run(self, argv: list[str], timeout: int, **kw: Any) -> Any:
        self.calls.append(argv)
        self.envs.append(dict(kw.get("env") or {}))
        out = self.running + "\n" if argv[:2] == ["docker", "inspect"] else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    def build(self) -> str:
        self.builds += 1
        return BUILT


def _redeploy(rec: _Recorder, cmd: ModelRebuildRequested, host: str = "h051") -> Any:
    return _handler().redeploy_member(
        cmd,
        members=MEMBERS,
        agent_host=host,
        agent_env=AGENT_ENV,
        build_image=rec.build,
        store_env=lambda row: {"DEV_KAFKA_SASL_USERNAME": "from-the-store"},
        run=rec.run,
        compose_file=Path("docker/docker-compose.dev-projection-member.yml"),
    )


def test_member_redeploy_builds_the_dev_image_and_recreates_the_named_member() -> None:
    rec = _Recorder()

    result = _redeploy(rec, _cmd())

    assert rec.builds == 1
    up = next(c for c in rec.calls if "up" in c)
    assert up[:2] == ["docker", "compose"]
    assert "--no-build" in up and "--force-recreate" in up
    assert "docker/docker-compose.dev-projection-member.yml" in up
    env = rec.envs[rec.calls.index(up)]
    assert env["DEV_PROJECTION_MEMBER_RUNTIME_IMAGE"] == BUILT
    assert env["DEV_PROJECTION_MEMBER_HOSTNAME"] == "0-h051-dev-member"
    assert env["DEV_PROJECTION_MEMBER_NODE_SELECTION"] == (
        "projection_claude_hook_events,projection_savings"
    )
    assert env["DEV_KAFKA_SASL_USERNAME"] == "from-the-store"
    assert result == {"member": "h051", "image_digest": BUILT}


def test_member_redeploy_reads_the_running_build_back_and_fails_on_a_mismatch() -> None:
    rec = _Recorder(running="sha256:" + "c" * 64)

    with pytest.raises(RuntimeError, match=r"runs sha256:c+, not the built"):
        _redeploy(rec, _cmd())


@pytest.mark.parametrize("lane", [EnumRuntimeLane.PROD, EnumRuntimeLane.STABILITY_TEST])
def test_member_redeploy_refuses_non_dev(lane: EnumRuntimeLane) -> None:
    rec = _Recorder()
    cmd = _cmd().model_copy(update={"runtime_lane": lane})

    with pytest.raises(_handler().MemberRedeployRefusedError) as refused:
        _redeploy(rec, cmd)

    assert refused.value.reason is _handler().EnumMemberRedeployRefusal.NOT_DEV_LANE
    assert rec.builds == 0 and rec.calls == []


def test_member_redeploy_refuses_an_undeclared_member_and_another_hosts_member() -> (
    None
):
    rec = _Recorder()
    refusal = _handler().EnumMemberRedeployRefusal

    with pytest.raises(_handler().MemberRedeployRefusedError) as undeclared:
        _redeploy(rec, _cmd(member="h999"))
    with pytest.raises(_handler().MemberRedeployRefusedError) as elsewhere:
        _redeploy(rec, _cmd(), host="h202")

    assert undeclared.value.reason is refusal.UNDECLARED_MEMBER
    assert elsewhere.value.reason is refusal.FOREIGN_MEMBER
    assert rec.builds == 0 and rec.calls == []


def test_declared_members_are_read_from_the_dev_member_hosts_table() -> None:
    members = _handler().load_members(
        Path(__file__).resolve().parents[4] / "config" / "dev_member_hosts.yaml"
    )
    assert members["h051"]["hostname"] == "0-h051-dev-member"
    # OMN-27110: the hook-events projection is owned by dev main, not a member.
    assert "projection_claude_hook_events" not in members["h051"]["nodes"]
    assert "projection_savings" in members["h051"]["nodes"]


def test_a_command_without_a_member_is_the_ordinary_rebuild() -> None:
    assert _cmd(member="").member == ""


def test_a_member_command_runs_the_member_job_and_nothing_of_the_main_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent's job for a member command rebuilds the member, not the main lane."""
    import socket

    from deploy_agent import agent as agent_mod
    from deploy_agent.agent import DeployAgent
    from deploy_agent.job_state import JobStore

    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
    monkeypatch.setattr(agent_mod, "STATE_DIR", tmp_path / "agent-state")
    monkeypatch.setattr(agent_mod, "publish_result", lambda payload, config: False)
    monkeypatch.setattr(agent_mod, "LAB_OVERLAY_ENABLED", False)
    monkeypatch.setattr(socket, "gethostname", lambda: "h051")
    agent = DeployAgent(skip_self_update=True)
    agent.job_store = JobStore(tmp_path / "jobs")
    seen: list[str] = []
    monkeypatch.setattr(agent_mod, "REPO_DIR", str(tmp_path))
    monkeypatch.setattr(
        _handler(),
        "redeploy_member",
        lambda cmd, **kw: seen.append(cmd.member)
        or {"member": cmd.member, "image_digest": BUILT},
    )
    monkeypatch.setattr(_handler(), "load_members", lambda path: MEMBERS)
    monkeypatch.setattr(_handler(), "load_delegation_members", lambda path: {})
    monkeypatch.setattr(
        agent,
        "executor",
        type(
            "E",
            (),
            {
                "git_pull": lambda self, ref, **kw: "a" * 40,
                "__getattr__": lambda self, name: lambda *a, **k: [],
                "container_residue": [],
                "sibling_source_refs": {},
                "recreate_supervision": [],
                "verify_recreate": [],
                "oneshot_reruns": [],
                "deps_convergence": [],
                "compose_invocations": [],
                "health_checks": [],
                "cloud_migration_failure": "",
            },
        )(),
    )
    cmd = _cmd()
    agent.job_store.accept(cmd.correlation_id, cmd.model_dump(mode="json"))

    agent._run_deploy(cmd)
    assert agent.executor.__class__.__name__ == "E"

    assert seen == ["h051"]
    job = agent.job_store.load(cmd.correlation_id)
    assert job is not None and job.status == "success"


DELEGATION_MEMBERS = {
    "h053": {
        "hostname": "z-h053-dev-delegation",
        "store_keys": {"DEV_KAFKA_SASL_USERNAME": "H202_DEV_KAFKA_SASL_USERNAME"},
    }
}


def _delegation(rec: _Recorder, cmd: ModelRebuildRequested, host: str = "h053") -> Any:
    return _handler().redeploy_member(
        cmd,
        members={},
        delegation_members=DELEGATION_MEMBERS,
        agent_host=host,
        agent_env=AGENT_ENV,
        build_image=rec.build,
        store_env=lambda row: {"DEV_KAFKA_SASL_USERNAME": "from-the-store"},
        run=rec.run,
        compose_file=Path("docker/docker-compose.dev-projection-member.yml"),
        delegation_compose_file=Path("docker/docker-compose.dev-delegation-member.yml"),
    )


def test_member_redeploy_delegation_recreates_the_delegation_project() -> None:
    rec = _Recorder()

    result = _delegation(rec, _cmd(member="delegation:h053"), "h053")

    assert rec.builds == 1
    up = next(c for c in rec.calls if "up" in c)
    assert up[up.index("-p") + 1] == "dev-delegation-member"
    assert "docker/docker-compose.dev-delegation-member.yml" in up
    assert "--no-build" in up and "--force-recreate" in up
    env = rec.envs[rec.calls.index(up)]
    assert env["DEV_DELEGATION_MEMBER_RUNTIME_IMAGE"] == BUILT
    assert env["DEV_DELEGATION_MEMBER_HOSTNAME"] == "z-h053-dev-delegation"
    assert env["DEV_DELEGATION_MEMBER_HOST"] == "h053"
    inspect = next(c for c in rec.calls if c[:2] == ["docker", "inspect"])
    assert inspect[-1] == "omninode-dev-delegation-member-runtime"
    assert result == {"member": "delegation:h053", "image_digest": BUILT}


def test_member_redeploy_delegation_refuses_an_undeclared_host_before_any_build() -> (
    None
):
    rec = _Recorder()
    refusal = _handler().EnumMemberRedeployRefusal

    with pytest.raises(_handler().MemberRedeployRefusedError) as undeclared:
        _delegation(rec, _cmd(member="delegation:h999"), "h999")
    with pytest.raises(_handler().MemberRedeployRefusedError) as projection_only:
        _delegation(rec, _cmd(member="delegation:h051"), "h051")

    assert undeclared.value.reason is refusal.UNDECLARED_MEMBER
    assert projection_only.value.reason is refusal.UNDECLARED_MEMBER
    assert rec.builds == 0 and rec.calls == []


def test_member_redeploy_refuses_an_unknown_member_kind() -> None:
    rec = _Recorder()

    with pytest.raises(_handler().MemberRedeployRefusedError) as refused:
        _redeploy(rec, _cmd(member="cache:h051"))

    assert refused.value.reason is _handler().EnumMemberRedeployRefusal.UNKNOWN_KIND
    assert rec.builds == 0 and rec.calls == []


def test_declared_delegation_members_are_read_from_the_table() -> None:
    members = _handler().load_delegation_members(
        Path(__file__).resolve().parents[4] / "config" / "dev_member_hosts.yaml"
    )
    assert set(members) == {"h053", "h202", "h051"}
    assert members["h053"]["hostname"] == "z-h053-dev-delegation"


REPO = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize(
    ("member", "compose"),
    [
        ("h202", "docker-compose.dev-projection-member.yml"),
        ("delegation:h202", "docker-compose.dev-delegation-member.yml"),
    ],
)
def test_member_redeploy_supplies_every_compose_variable_nothing_else_does(
    member: str, compose: str
) -> None:
    """The compose file requires variables the agent unit does not carry (ONEX_RUNTIME_LANE,
    the broker allowlist, the active runtime packages); a recreate that omits them fails
    on the first required interpolation, so the member keeps its old image."""
    import re

    handler = _handler()
    table = REPO / "config" / "dev_member_hosts.yaml"
    store = {
        "DEV_KAFKA_SASL_USERNAME": "u",
        "DEV_KAFKA_SASL_PASSWORD": "p",
        "OMNINODE_INTERNAL_DB_URL": "postgresql://x",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://phoenix.example:4317",
    }
    rec = _Recorder()
    handler.redeploy_member(
        _cmd(member=member),
        members=handler.load_members(table),
        delegation_members=handler.load_delegation_members(table),
        agent_host="h202",
        agent_env=AGENT_ENV,
        build_image=rec.build,
        store_env=lambda row: store,
        run=rec.run,
        compose_file=REPO / "docker" / "docker-compose.dev-projection-member.yml",
        delegation_compose_file=REPO / "docker" / compose,
    )
    required = set(
        re.findall(r"\$\{([A-Z_]+):\?", (REPO / "docker" / compose).read_text("utf-8"))
    )
    at = next(i for i, c in enumerate(rec.calls) if "up" in c)
    up_env = rec.envs[at]
    argv = rec.calls[at]
    policy = (
        dict(
            line.split("=", 1)
            for line in (REPO / "docker" / "runtime-policy.env")
            .read_text("utf-8")
            .splitlines()
            if "=" in line and not line.startswith("#")
        )
        if "--env-file" in argv
        else {}
    )
    assert required <= set(up_env) | set(policy), sorted(
        required - set(up_env) - set(policy)
    )
    assert up_env["ONEX_RUNTIME_LANE"] == "dev"


LEGACY_ID = "c0ffee123456"


class _LegacyRecorder(_Recorder):
    """A host that still holds the hand-started container of compose project dev-runtime-member."""

    def __init__(self, *, rm_rc: int = 0) -> None:
        super().__init__()
        self.rm_rc = rm_rc
        self.removed = False

    def run(self, argv: list[str], timeout: int, **kw: Any) -> Any:
        if argv[:2] == ["docker", "ps"]:
            self.calls.append(argv)
            out = "" if self.removed else LEGACY_ID + "\n"
            return subprocess.CompletedProcess(argv, 0, out, "")
        if argv[:3] == ["docker", "rm", "-f"]:
            self.calls.append(argv)
            self.removed = self.rm_rc == 0
            return subprocess.CompletedProcess(argv, self.rm_rc, "", "busy")
        return super().run(argv, timeout, **kw)


def test_member_redeploy_removes_the_legacy_dev_runtime_member_before_the_declared_one() -> (
    None
):
    rec = _LegacyRecorder()

    result = _redeploy(rec, _cmd())

    removal = next(
        i for i, c in enumerate(rec.calls) if c[:3] == ["docker", "rm", "-f"]
    )
    up = next(i for i, c in enumerate(rec.calls) if "up" in c)
    assert rec.calls[removal][-1] == LEGACY_ID
    assert removal < up
    assert any(
        "label=com.docker.compose.project=dev-runtime-member" in c for c in rec.calls[0]
    )
    assert result["image_digest"] == BUILT


def test_member_redeploy_refuses_when_the_legacy_member_cannot_be_removed() -> None:
    rec = _LegacyRecorder(rm_rc=1)
    handler = _handler()

    with pytest.raises(handler.MemberRedeployRefusedError) as raised:
        _redeploy(rec, _cmd())

    assert (
        raised.value.reason
        == handler.EnumMemberRedeployRefusal.LEGACY_MEMBER_NOT_REMOVED
    )
    assert not any("up" in c for c in rec.calls)


def test_the_agent_reads_the_member_key_from_its_own_checkout() -> None:
    """OMN-28269: the agent loads by path, so the shared model is loaded that way too.

    A fresh interpreter, so no earlier import of the package stands in for the load.
    """
    probe = (
        "from deploy_agent import executor\n"
        "node = executor.load_dev_boot_guard("
        "'nodes.node_dev_member_redeploy_effect.runtime_dev_member_redeploy')\n"
        "print(node.member_key('delegation:h051'))\n"
    )
    found = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert found.stdout.strip() == "('delegation', 'h051')"
