# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Redeploy one dev runtime member from the current dev build (OMN-27397).

A dev runtime member (``config/dev_member_hosts.yaml``) runs the dev runtime image on a
lab host other than the main dev runtime's, and joins its consumer groups. Nothing
redeployed it: a fix merged to dev reached the main runtime and never the member.
This action rebuilds the member's image from the dev build the agent stages and
recreates the member from it, then reads the running image back.

Dev only. A command for any lane but dev is refused with
``MemberRedeployRefusedError`` before any build. Stdlib and PyYAML only, because the
standalone deploy agent loads it from its own checkout.
"""

from __future__ import annotations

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
MemberRow = Mapping[str, str | Sequence[str] | Mapping[str, str]]

MEMBER_COMPOSE_PROJECT: Final = (
    "dev-projection-member"  # contract setting compose_project
)
MEMBER_CONTAINER: Final = "omninode-dev-projection-member-runtime"
DOCKER_SECONDS: Final = 600
STORE_FOLDER: Final = "/shared/env"
STORE_SECONDS: Final = 10.0


class EnumMemberRedeployRefusal(StrEnum):
    NOT_DEV_LANE = "not_dev_lane"
    UNDECLARED_MEMBER = "undeclared_member"
    FOREIGN_MEMBER = "foreign_member"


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


def redeploy_member(
    cmd: ProtocolMemberCommand,
    *,
    members: Mapping[str, MemberRow],
    agent_host: str,
    build_image: Callable[[], str],
    store_env: Callable[[MemberRow], Mapping[str, str]],
    compose_file: Path,
    run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, str]:
    """Build the member image from the dev build and recreate the named member."""
    run = run or _run
    lane = str(getattr(cmd.runtime_lane, "value", cmd.runtime_lane))
    if lane != "dev":
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.NOT_DEV_LANE,
            f"lane {lane!r}; a member is redeployed on the dev lane only",
        )
    row = members.get(cmd.member)
    if row is None:
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.UNDECLARED_MEMBER,
            f"{cmd.member!r} is not in the dev member table",
        )
    if cmd.member != agent_host:
        raise MemberRedeployRefusedError(
            EnumMemberRedeployRefusal.FOREIGN_MEMBER,
            f"member {cmd.member!r} runs on its own host, not {agent_host!r}",
        )
    image_id = build_image()
    env = {
        **store_env(row),
        "DEV_PROJECTION_MEMBER_RUNTIME_IMAGE": image_id,
        "DEV_PROJECTION_MEMBER_HOSTNAME": str(row["hostname"]),
        "DEV_PROJECTION_MEMBER_NODE_SELECTION": ",".join(
            cast("Sequence[str]", row["nodes"])
        ),
    }
    up = run(
        [
            "docker", "compose", "-p", MEMBER_COMPOSE_PROJECT,
            "-f", str(compose_file),
            "up", "-d", "--no-build", "--pull", "never", "--force-recreate",
        ],
        timeout=DOCKER_SECONDS,
        env=env,
    )  # fmt: skip
    if up.returncode != 0:
        raise RuntimeError(f"member {cmd.member} compose up failed: {up.stderr[-400:]}")
    running = run(
        [
            "docker", "inspect", "--format", "{{.Image}}",
            MEMBER_CONTAINER,
        ],
        timeout=DOCKER_SECONDS,
    )  # fmt: skip
    seen = running.stdout.strip()
    if running.returncode != 0 or seen != image_id:
        raise RuntimeError(f"member {cmd.member} runs {seen}, not the built {image_id}")
    return {"member": cmd.member, "image_digest": image_id}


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


class ServiceDevMemberRedeploy:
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

        done = redeploy_member(
            cmd,
            members=load_members(repo / "config" / "dev_member_hosts.yaml"),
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
