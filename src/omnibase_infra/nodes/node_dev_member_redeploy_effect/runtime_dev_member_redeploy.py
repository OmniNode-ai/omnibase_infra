# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Redeploy one dev runtime member from the current dev build (OMN-27397).

A dev runtime member (``config/dev_member_hosts.yaml``) runs the dev runtime image on a
lab host other than the main dev runtime's, and joins its consumer groups. Nothing
redeployed it: a fix merged to dev reached the main runtime and never the member.
This action rebuilds the member's image from the dev build the agent stages and
recreates the member from it, then reads the running image back.

Dev only. A command for any lane but dev is refused with
``MemberRedeployRefusedError`` before any build. Stdlib and PyYAML, and the member key model loaded by
path, because the standalone deploy agent loads it from its own checkout.
"""

from __future__ import annotations

import importlib
import subprocess
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import yaml

if TYPE_CHECKING:
    from omnibase_core.container import ModelONEXContainer
    from omnibase_infra.models.model_dev_member_redeploy_request import (
        ModelDevMemberRedeployRequest,
    )
    from omnibase_infra.models.model_dev_member_redeploy_result import (
        ModelDevMemberRedeployResult,
    )
    from omnibase_infra.nodes.node_dev_member_redeploy_effect.protocol_member_agent import (
        ProtocolMemberAgent,
    )
    from omnibase_infra.nodes.node_dev_member_redeploy_effect.protocol_member_command import (
        ProtocolMemberCommand,
    )

#: One declared member row: strings, the node list and the store key map.
MemberRow = Mapping[str, object]

MEMBER_COMPOSE_PROJECT: Final = (
    "dev-projection-member"  # contract setting compose_project
)
POLICY_ENV: Final = "runtime-policy.env"
MEMBER_CONTAINER: Final = "omninode-dev-projection-member-runtime"
#: OMN-27110: the hand-started projection member the declared project replaces. A host
#: that still holds it would run two members with one hostname beside each other.
LEGACY_MEMBER_COMPOSE_PROJECT: Final = "dev-runtime-member"
DELEGATION_COMPOSE_PROJECT: Final = "dev-delegation-member"
DELEGATION_CONTAINER: Final = "omninode-dev-delegation-member-runtime"
KIND_PROJECTION: Final = "projection"
KIND_DELEGATION: Final = "delegation"
DOCKER_SECONDS: Final = 600
STORE_FOLDER: Final = "/shared/env"
STORE_SECONDS: Final = 10.0


class EnumMemberRedeployRefusal(StrEnum):
    NOT_DEV_LANE = "not_dev_lane"
    UNDECLARED_MEMBER = "undeclared_member"
    FOREIGN_MEMBER = "foreign_member"
    UNKNOWN_KIND = "unknown_kind"
    LEGACY_MEMBER_NOT_REMOVED = "legacy_member_not_removed"


class MemberRedeployRefusedError(RuntimeError):
    """A member redeploy the agent will not run; ``reason`` says why."""

    def __init__(self, reason: EnumMemberRedeployRefusal, detail: str) -> None:
        super().__init__(f"member redeploy refused ({reason.value}): {detail}")
        self.reason = reason


def load_members(path: Path) -> dict[str, MemberRow]:
    """Read the declared members, keyed by host."""
    loaded = yaml.safe_load(path.read_text("utf-8"))
    rows = loaded["members"] if isinstance(loaded, dict) else None
    if not isinstance(rows, list):
        raise RuntimeError(f"{path} declares no members list")
    return {str(row["host"]): dict(row) for row in rows}


def load_delegation_members(path: Path) -> dict[str, MemberRow]:
    """Read the declared delegation members, keyed by host."""
    loaded = yaml.safe_load(path.read_text("utf-8"))
    rows = loaded["delegation_members"] if isinstance(loaded, dict) else None
    if not isinstance(rows, list):
        raise RuntimeError(f"{path} declares no delegation_members list")
    return {str(row["host"]): dict(row) for row in rows}


def redeploy_member(
    cmd: ProtocolMemberCommand,
    *,
    members: Mapping[str, MemberRow],
    agent_host: str,
    build_image: Callable[[], str],
    store_env: Callable[[MemberRow], Mapping[str, str]],
    compose_file: Path,
    delegation_members: Mapping[str, MemberRow] | None = None,
    delegation_compose_file: Path | None = None,
    agent_env: Mapping[str, str] | None = None,
    run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, str]:
    """Build the member image from the dev build and recreate the named member.

    ``cmd.member`` is a host key (a projection member) or ``delegation:<host>`` (a
    delegation member: its own table, compose project and container); any other
    prefix is refused as an unknown kind.
    """
    run = run or _run
    lane = str(getattr(cmd.runtime_lane, "value", cmd.runtime_lane))
    if lane != "dev":
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.NOT_DEV_LANE,
            f"lane {lane!r}; a member is redeployed on the dev lane only",
        )
    kind, host = member_key(cmd.member)
    kind = kind or KIND_PROJECTION
    if kind not in (KIND_PROJECTION, KIND_DELEGATION):
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.UNKNOWN_KIND,
            f"member kind {kind!r} is neither {KIND_PROJECTION!r} nor {KIND_DELEGATION!r}",
        )
    delegation = kind == KIND_DELEGATION
    table = (delegation_members or {}) if delegation else members
    row = table.get(host)
    if row is None:
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.UNDECLARED_MEMBER,
            f"{host!r} is not in the dev {kind} member table",
        )
    if host != agent_host:
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.FOREIGN_MEMBER,
            f"member {host!r} runs on its own host, not {agent_host!r}",
        )
    image_id = build_image()
    if delegation:
        if delegation_compose_file is None:
            raise RuntimeError("a delegation member redeploy needs its compose file")
        project, container, compose = (
            DELEGATION_COMPOSE_PROJECT,
            DELEGATION_CONTAINER,
            delegation_compose_file,
        )
        owned = {
            "DEV_DELEGATION_MEMBER_RUNTIME_IMAGE": image_id,
            "DEV_DELEGATION_MEMBER_HOSTNAME": str(row["hostname"]),
            "DEV_DELEGATION_MEMBER_HOST": host,
        }
    else:
        project, container, compose = (
            MEMBER_COMPOSE_PROJECT,
            MEMBER_CONTAINER,
            compose_file,
        )
        owned = {
            "DEV_PROJECTION_MEMBER_RUNTIME_IMAGE": image_id,
            "DEV_PROJECTION_MEMBER_HOSTNAME": str(row["hostname"]),
            "DEV_PROJECTION_MEMBER_NODE_SELECTION": ",".join(
                cast("Sequence[str]", row["nodes"])
            ),
        }
    env = {
        **_compose_inputs(agent_env or {}, lane),
        **store_env(row),
        **owned,
    }
    if not delegation:
        _remove_legacy_member(run)
    command = [
        "docker", "compose", "-p", project,
        "--env-file", str(compose.parent / POLICY_ENV),
        "-f", str(compose),
        "up", "-d", "--no-build", "--pull", "never", "--force-recreate",
    ]  # fmt: skip
    timeout = DOCKER_SECONDS
    stop = _drain_stop_seconds(container, compose, run)
    if stop is not None:
        command += ["--timeout", str(stop)]
        timeout += stop
    up = run(command, timeout=timeout, env=env)
    if up.returncode != 0:
        raise RuntimeError(f"member {cmd.member} compose up failed: {up.stderr[-400:]}")
    running = run(
        [
            "docker", "inspect", "--format", "{{.Image}}",
            container,
        ],
        timeout=DOCKER_SECONDS,
    )  # fmt: skip
    seen = running.stdout.strip()
    if running.returncode != 0 or seen != image_id:
        raise RuntimeError(f"member {cmd.member} runs {seen}, not the built {image_id}")
    return {"member": cmd.member, "image_digest": image_id}


def _drain_stop_seconds(
    container: str,
    compose_file: Path,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> int | None:
    """Return the stop timeout the running member's stored drain bound needs.

    OMN-27109. ``None`` (no record, or the member could not be asked) leaves the
    compose file's ``stop_grace_period`` in force.
    """
    drain = importlib.import_module(
        "omnibase_infra.handlers.handler_recreate_stop_drain"
    ).HandlerRecreateStopDrain()
    seconds = drain.read_container_drain_seconds(
        container, run=run, timeout=DOCKER_SECONDS
    )
    if seconds is None:
        return None
    stop: int = drain.drain_stop_timeout(
        [],
        seconds,
        lane="dev",
        execution=importlib.import_module("deploy_agent.executor"),
        compose_files=(str(compose_file),),
    )
    return stop


def _legacy_member_ids(
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> list[str]:
    listed = run(
        [
            "docker", "ps", "-a", "-q",
            "--filter", f"label=com.docker.compose.project={LEGACY_MEMBER_COMPOSE_PROJECT}",
        ],
        timeout=DOCKER_SECONDS,
    )  # fmt: skip
    if listed.returncode != 0:
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.LEGACY_MEMBER_NOT_REMOVED,
            f"could not list project {LEGACY_MEMBER_COMPOSE_PROJECT!r}: {listed.stderr[-200:]}",
        )
    return listed.stdout.split()


def _remove_legacy_member(run: Callable[..., subprocess.CompletedProcess[str]]) -> None:
    """Stop and remove any container of the hand-started ``dev-runtime-member`` project.

    The declared member would otherwise start beside it with the same hostname.
    Refused with a typed error when a legacy container is still present afterwards.
    """
    ids = _legacy_member_ids(run)
    if not ids:
        return
    removed = run(["docker", "rm", "-f", *ids], timeout=DOCKER_SECONDS)
    if removed.returncode != 0 or _legacy_member_ids(run):
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.LEGACY_MEMBER_NOT_REMOVED,
            f"container(s) {' '.join(ids)} of project "
            f"{LEGACY_MEMBER_COMPOSE_PROJECT!r} could not be removed: {removed.stderr[-200:]}",
        )


def _compose_inputs(agent_env: Mapping[str, str], lane: str) -> dict[str, str]:
    """The variables the member compose files require that no host store row carries.

    The agent unit declares the dev broker listener (``KAFKA_BOOTSTRAP_SERVERS``,
    ``host:port``) and nothing else a member compose file interpolates, so the lane,
    the broker allowlist, the delegation member's broker host, address and port are
    derived from it and the lane. The listener host is its own address.
    """
    listener = agent_env.get("KAFKA_BOOTSTRAP_SERVERS", "")
    host, _, port = listener.rpartition(":")
    if not host or not port:
        raise RuntimeError(
            "a member redeploy needs KAFKA_BOOTSTRAP_SERVERS (host:port) in the agent environment"
        )
    return {
        "ONEX_RUNTIME_LANE": lane,
        "KAFKA_BOOTSTRAP_SERVERS": listener,
        "KAFKA_BROKER_ALLOWLIST": f"{host}:",
        "DEV_BROKER_HOST": host,
        "DEV_BROKER_ADDRESS": host,
        "DEV_BROKER_PORT": port,
    }


def _run(
    argv: list[str], timeout: int, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    import os

    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env={**os.environ, **env} if env else None,
    )


class DevMemberRedeployEntry:
    """Contract-bound entry of the node: one request, one redeploy."""

    def __init__(self, container: ModelONEXContainer) -> None:
        # The registry uses the interface as a key, never as a constructor.
        key: type[object] = cast("type[object]", Callable)
        redeploy = container.get_service(key)
        if not callable(redeploy):
            raise TypeError("the member redeploy must be callable")
        self._redeploy: Callable[[ModelDevMemberRedeployRequest], dict[str, str]] = (
            redeploy
        )

    def handle(
        self, request: ModelDevMemberRedeployRequest
    ) -> ModelDevMemberRedeployResult:
        from omnibase_infra.models.model_dev_member_redeploy_result import (
            ModelDevMemberRedeployResult,
        )

        return ModelDevMemberRedeployResult(**self._redeploy(request))


def member_key(member: str) -> tuple[str, str]:
    """``(kind, host)`` as ``ModelMemberKey`` reads it, loaded from this checkout: the
    deploy agent's installed package may not carry the model."""
    import importlib.util
    import sys

    name = "omnibase_infra.models.model_member_key"
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).parents[2] / "models" / "model_member_key.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    key = module.ModelMemberKey.parse(member)
    return key.kind, key.host


def _store_env(row: MemberRow, agent_env: Mapping[str, str]) -> dict[str, str]:
    """The member's store-read credentials; a row with no store keys reads none."""
    import importlib.util

    keys = dict(cast("Mapping[str, str]", row.get("store_keys") or {}))
    if not keys:
        return {}
    path = Path(__file__).parents[1] / "node_setup_local_provision_effect"
    spec = importlib.util.spec_from_file_location(
        "member_host_store_env", path / "runtime_host_store_env.py"
    )
    assert spec is not None and spec.loader is not None
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    identity = reader.parse_identity(
        Path(agent_env["DEPLOY_AGENT_STORE_IDENTITY"]).read_text("utf-8")
    )
    return dict(reader.read_host_store(identity, keys, STORE_FOLDER, STORE_SECONDS))


def run_member_job(
    agent: ProtocolMemberAgent,
    cmd: ProtocolMemberCommand,
    agent_env: Mapping[str, str],
) -> None:
    """Run one accepted member command to its terminal state (called under the agent's single-flight lock)."""
    import socket
    import sys

    from deploy_agent.events import Phase, PhaseStatus, Scope
    from deploy_agent.job_state import EnumJobSettlingStage

    executor_mod = sys.modules["deploy_agent.executor"]
    cid = cmd.correlation_id
    agent._state = "deploying"

    def on_phase_update(phase: Phase, status: PhaseStatus) -> None:
        agent.job_store.update_phase(cid, phase, status)

    services: list[str] = []
    try:
        sha = agent.executor.git_pull(
            cmd.git_ref, lane=cmd.runtime_lane, on_phase_update=on_phase_update
        )
        agent._current_git_sha = sha
        agent.job_store.record_git_sha(cid, sha)
        repo = Path(executor_mod.REPO_DIR)
        project = executor_mod.lane_config_for(cmd.runtime_lane).compose_project

        def build_image() -> str:
            agent.executor._compose_build(
                Scope.RUNTIME,
                sha,
                on_phase_update,
                build_source=cmd.build_source,
                runtime_lane=cmd.runtime_lane,
                git_ref=cmd.git_ref,
                services=("omninode-runtime",),
            )
            built = executor_mod._run(
                ["docker", "image", "inspect", "--format", "{{.Id}}",
                 f"{project}-omninode-runtime"],
                timeout=60,
            )  # fmt: skip
            return str(built.stdout).strip()

        table = repo / "config" / "dev_member_hosts.yaml"
        members = load_members(table)
        delegation_members = load_delegation_members(table)
        done = redeploy_member(
            cmd,
            members=members,
            delegation_members=delegation_members,
            delegation_compose_file=repo
            / "docker"
            / "docker-compose.dev-delegation-member.yml",
            agent_env=agent_env,
            agent_host=socket.gethostname().strip().lower().split(".")[0],
            build_image=build_image,
            store_env=lambda row: _store_env(row, agent_env),
            compose_file=repo / "docker" / "docker-compose.dev-projection-member.yml",
        )
        services = [done["member"]]
        agent.job_store.complete(
            cid, status="success", settling_stage=EnumJobSettlingStage.PUBLISH
        )
    except (
        RuntimeError,
        OSError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as error:
        agent.job_store.complete(
            cid,
            status="failed",
            errors=[str(error)],
            settling_stage=EnumJobSettlingStage.PUBLISH,
        )
    agent._publish_terminal(
        cid, facts=agent._terminal_facts([], services, None), onex_api_delivery=None
    )
    agent._state = "idle"
