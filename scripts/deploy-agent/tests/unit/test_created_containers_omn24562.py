# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A never-started container neither blocks the rollback capture nor survives a failed up (OMN-24562).

Measured on the lab host 2026-12-14: ``docker ps --all`` with the stability project and
service labels returned the running runtime and a ``created`` leftover of a half-finished
``compose up``; the lookup read two ids as ambiguous, the capture returned no point and every
stability deploy was refused.
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.executor import DeployExecutor, lane_config_for

pytestmark = pytest.mark.unit

LANE = EnumRuntimeLane.STABILITY_TEST
RUNNING = "a" * 64
CREATED = "b" * 64
IMAGE_ID = "sha256:" + "c" * 64


class _FakeDocker:
    """A docker that holds one running and one created container for every service."""

    def __init__(self) -> None:
        self.cmds: list[list[str]] = []
        self.removed: list[str] = []

    def __call__(
        self, argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        self.cmds.append(argv)
        out = ""
        if argv[:2] == ["docker", "ps"]:
            created_only = "status=created" in argv
            ids = [CREATED] if created_only else [RUNNING, CREATED]
            ids = [i for i in ids if i not in self.removed]
            out = "\n".join(ids) + "\n"
        elif argv[:2] == ["docker", "inspect"] and "{{.Id}} {{.State.Status}}" in argv:
            out = "".join(
                f"{i} {'created' if i == CREATED else 'running'}\n" for i in argv[4:]
            )
        elif argv[:2] == ["docker", "inspect"]:
            out = IMAGE_ID if argv[3] == "{{.Image}}" else "runtime:latest"
        elif argv[:2] == ["docker", "rm"]:
            self.removed.append(argv[2])
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")


def test_a_created_leftover_does_not_make_the_service_ambiguous() -> None:
    fake = _FakeDocker()
    with patch("deploy_agent.executor._run", side_effect=fake):
        found = DeployExecutor()._compose_service_container(LANE, "omninode-runtime")
    assert found == RUNNING


def test_two_started_containers_are_still_ambiguous() -> None:
    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if argv[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(
                argv, 0, stdout=f"{RUNNING} running\n{CREATED} running\n", stderr=""
            )
        return subprocess.CompletedProcess(
            argv, 0, stdout=f"{RUNNING}\n{CREATED}\n", stderr=""
        )

    with patch("deploy_agent.executor._run", side_effect=run):
        assert DeployExecutor()._compose_service_container(LANE, "x") == ""


def test_capture_returns_a_point_with_one_running_and_one_created() -> None:
    fake = _FakeDocker()
    executor = DeployExecutor()
    targets = lane_config_for(LANE).runtime_health_targets
    healthy = executor_mod.ModelHealthCheck(
        service="s", endpoint="http://localhost/health", status="pass", detail=""
    )
    with (
        patch("deploy_agent.executor._run", side_effect=fake),
        patch.object(executor, "_probe_runtime_health", return_value=(healthy, None)),
    ):
        point = executor_mod.capture_rollback_point(executor, LANE)
    assert point is not None
    assert {image.container for image in point.images} == {RUNNING}
    assert len(point.images) == len(targets)


def test_removal_takes_only_the_lane_projects_created_containers() -> None:
    fake = _FakeDocker()
    with patch("deploy_agent.executor._run", side_effect=fake):
        removed = executor_mod.load_dev_boot_guard(
            "handler_stability_rollback_waiver"
        ).remove_never_started(
            executor_mod._run, lane_config_for(LANE).compose_project, 5
        )
    assert removed == [CREATED]
    listing = next(c for c in fake.cmds if c[:2] == ["docker", "ps"])
    project = lane_config_for(LANE).compose_project
    assert f"label=com.docker.compose.project={project}" in listing
    assert "status=created" in listing
    assert [c for c in fake.cmds if c[:2] == ["docker", "rm"]] == [
        ["docker", "rm", CREATED]
    ]


def test_the_restore_removes_never_started_containers_before_it_recreates() -> None:
    fake = _FakeDocker()
    executor = DeployExecutor()
    point = executor_mod.ModelRollbackPoint(
        lane=LANE,
        captured_at=datetime.now(UTC),
        images=(
            executor_mod.ModelRetainedImage(
                container="c",
                service="omninode-runtime",
                image_ref="runtime:latest",
                image_id=IMAGE_ID,
            ),
        ),
    )
    order: list[str] = []
    with (
        patch("deploy_agent.executor._run", side_effect=fake),
        patch.object(
            executor, "_compose_up", side_effect=lambda *a, **k: order.append("up")
        ),
        patch.object(executor, "verify", return_value=[]),
    ):
        outcome = executor_mod.restore_rollback_point(
            executor, point, lambda *_a, **_k: None
        )
        order.insert(0, "rm") if CREATED in fake.removed else None
    assert outcome.restored
    assert fake.removed == [CREATED]
    assert order == ["rm", "up"]
