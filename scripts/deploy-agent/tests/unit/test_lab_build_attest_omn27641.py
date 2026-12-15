# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27641 -- lab build attest: push under the configured repository prefix and
write one attestation per merge tag.

Every external command goes through one scripted FakeRegistry runner, so each
failure mode is reachable without Docker, a registry or a cluster.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from deploy_agent.executor import load_dev_boot_guard

load_dev_boot_guard(
    "nodes.node_lab_shadow_roll_effect.runtime_lab_shadow_roll"
).load_siblings()
_RUNTIME = sys.modules[
    "omnibase_infra.nodes.node_lab_shadow_roll_effect.runtime_lab_build_attest"
]
LabBuildAttestIdentityAbsentError = _RUNTIME.LabBuildAttestIdentityAbsentError
LabBuildAttestRuntime = _RUNTIME.LabBuildAttestRuntime

pytestmark = pytest.mark.unit

SETTINGS = {
    "command_timeout_seconds": 120,
    "build_provenance_path": "provenance.json",
}

REGISTRY = "reg.example:5000"
PREFIX = "merge-builds"
DOCKER_CONFIG = "docker-config-dir"
TAG = "20261215T140000Z-0a1b2c3d"

ENV = {
    "DEPLOY_AGENT_LAB_BUILD_PUSH_REGISTRY": REGISTRY,
    "DEPLOY_AGENT_LAB_BUILD_REPOSITORY_PREFIX": PREFIX,
    "DEPLOY_AGENT_LAB_BUILD_PUSH_DOCKER_CONFIG": DOCKER_CONFIG,
}

PROVENANCE: dict[str, Any] = {
    "build_time": "2026-12-15T14:00:00Z",
    "infra_vcs_ref": "0a1b2c3d" + "0" * 32,
    "per_repo_vcs_provenance": {
        "siblings": {
            "omnimarket": {"vcs_ref": "f" * 40, "vcs_dirty": False},
        },
    },
}

IMAGES: dict[str, str] = {
    "omninode-runtime": "id1",
    "omninode-runtime-effects": "id2",
}


class FakeRegistry:
    """Scripted runner: records every argv and simulates one registry.

    ``curl -sfI`` exits 22 while a remote ref is absent and answers its digest after a
    ``docker push`` of that ref; ``docker image inspect`` answers the local digest.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self._remote: dict[str, str] = {}

    @staticmethod
    def _digest(name: str) -> str:
        return "sha256:" + ("a" if name.endswith("runtime") else "b") * 64

    def __call__(self, argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        self.calls.append(argv)
        if argv[0] == "curl":
            url = argv[-1]
            name = url.split("/manifests/")[0].rsplit("/", 1)[-1]
            if name not in self._remote:
                return subprocess.CompletedProcess(argv, 22, "", "404")
            return subprocess.CompletedProcess(
                argv, 0, f"Docker-Content-Digest: {self._remote[name]}\n", ""
            )
        if argv[:2] == ["docker", "push"]:
            name = argv[2].rsplit(":", 1)[0].rsplit("/", 1)[-1]
            self._remote[name] = self._digest(name)
        if argv[:3] == ["docker", "image", "inspect"]:
            name = {"id1": "omninode-runtime", "id2": "omninode-runtime-effects"}[
                argv[-1]
            ]
            return subprocess.CompletedProcess(
                argv,
                0,
                json.dumps([f"{REGISTRY}/{PREFIX}/{name}@{self._digest(name)}"]),
                "",
            )
        return subprocess.CompletedProcess(argv, 0, "", "")

    def push_calls(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["docker", "push"]]


def _attest_dir(state_dir: Path) -> Path:
    return state_dir / "lab-build-attest"


def _runtime(
    runner: FakeRegistry, state_dir: Path, env: dict[str, str] | None = None
) -> LabBuildAttestRuntime:
    return LabBuildAttestRuntime(
        runner,
        state_dir=state_dir,
        settings=SETTINGS,
        env=env if env is not None else ENV,
    )


class TestFailedLaneHealthStillPushesBothImagesWithOneAttestation:
    def test_two_images_pushed_one_attestation(self, tmp_path: Path) -> None:
        runner = FakeRegistry()
        rt = _runtime(runner, tmp_path)

        result = rt.attest(
            tag=TAG,
            images=IMAGES,
            provenance=PROVENANCE,
            lane_health_ok=False,
        )

        assert result.ok is True
        assert len(runner.push_calls()) == 2

        attest_dir = _attest_dir(tmp_path)
        files = list(attest_dir.glob("*.json"))
        assert len(files) == 1

        record = json.loads(files[0].read_text())
        assert set(record.keys()) == {"tag", "revision_vector", "digests", "built_at"}
        assert record["tag"] == TAG
        assert record["built_at"] == "2026-12-15T14:00:00Z"


class TestSameDigestTwiceIsARecordedNoop:
    def test_second_attest_is_noop(self, tmp_path: Path) -> None:
        runner = FakeRegistry()
        rt = _runtime(runner, tmp_path)

        first = rt.attest(
            tag=TAG,
            images=IMAGES,
            provenance=PROVENANCE,
            lane_health_ok=True,
        )
        assert first.ok is True

        second = rt.attest(
            tag=TAG,
            images=IMAGES,
            provenance=PROVENANCE,
            lane_health_ok=True,
        )
        assert second.ok is True
        assert second.noop is True

        assert len(runner.push_calls()) == 2

        attest_dir = _attest_dir(tmp_path)
        files = list(attest_dir.glob("*.json"))
        assert len(files) == 1


class TestAbsentPushIdentityIsATypedRefusalAndRunsNothing:
    def test_empty_env_raises_naming_all_three_variables(self, tmp_path: Path) -> None:
        runner = FakeRegistry()
        rt = _runtime(runner, tmp_path, env={})

        with pytest.raises(LabBuildAttestIdentityAbsentError) as exc_info:
            rt.attest(
                tag=TAG,
                images=IMAGES,
                provenance=PROVENANCE,
                lane_health_ok=True,
            )

        assert set(exc_info.value.names) == {
            "DEPLOY_AGENT_LAB_BUILD_PUSH_REGISTRY",
            "DEPLOY_AGENT_LAB_BUILD_REPOSITORY_PREFIX",
            "DEPLOY_AGENT_LAB_BUILD_PUSH_DOCKER_CONFIG",
        }
        assert runner.calls == []


class TestTheAgentPushesBeforeTheHealthCheck:
    def test_the_attest_follows_the_build_step_and_precedes_verify(self) -> None:
        from deploy_agent import agent as agent_mod

        source = Path(agent_mod.__file__).read_text(encoding="utf-8")
        build = source.index("self.executor.rebuild_scope(")
        attest = source.index("self._shadow.attest_build(cmd, lane_config_for)")
        verify = source.index("health_checks = self.executor.verify(")
        assert build < attest < verify

    def test_an_absent_identity_is_logged_and_runs_no_command(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        runner = FakeRegistry()
        runtime = LabBuildAttestRuntime(
            runner, state_dir=Path("state"), settings=SETTINGS, env={}
        )
        cmd = SimpleNamespace(runtime_lane="dev", pinned_images=None)
        with caplog.at_level("ERROR"):
            runtime.attest_merge_build(cmd, lambda lane: SimpleNamespace())
        assert "lab_build_attest_identity_absent" in caplog.text
        assert runner.calls == []

    def test_a_prod_lane_is_never_attested(self) -> None:
        runner = FakeRegistry()
        runtime = LabBuildAttestRuntime(
            runner, state_dir=Path("state"), settings=SETTINGS, env=ENV
        )
        cmd = SimpleNamespace(runtime_lane="prod", pinned_images=None)
        runtime.attest_merge_build(cmd, lambda lane: SimpleNamespace())
        assert runner.calls == []
