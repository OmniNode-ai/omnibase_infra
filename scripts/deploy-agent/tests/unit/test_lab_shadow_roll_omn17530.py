# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27565 -- after a successful dev roll the lab Kubernetes lane follows it.

Merges deployed to the Compose dev lane and nothing deployed to the lab
Kubernetes the target namespace namespace after the cluster apply was deleted on
2026-11-10 (OMN-23521). The shadow roll pushes the roll's images to the lab
registry, applies the overlay to the target namespace only, pinned to them, waits for the
rollout and writes an ``lab lane`` record naming the merge sha. It runs after
the Docker roll's terminal publish and a failure of any step is recorded loudly
and never reaches the Docker roll.

Every external command goes through one scripted runner, so each failure mode is
reachable without Docker, a registry or a cluster.
"""

from __future__ import annotations

import importlib
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from deploy_agent import agent as agent_mod
from deploy_agent.executor import load_dev_boot_guard
from deploy_agent.lab_overlay import (
    LAB_LANE_VALUE,
    LabOverlayApplier,
    LabOverlayRefusalError,
    ModelLabOverlayCapture,
    load_record,
    record_path,
)

# The agent runs from a venv whose released omnibase_infra predates this node, so the
# node's modules are loaded from the checkout the way the agent loads them.
_RUNTIME = load_dev_boot_guard(
    "nodes.node_lab_shadow_roll_effect.runtime_lab_shadow_roll"
)
_RUNTIME.load_siblings()
LabShadowRollRuntime = _RUNTIME.LabShadowRollRuntime
_HANDLER = importlib.import_module("omnibase_infra.handlers.handler_lab_shadow_roll")
CHECK_COMPANION_IMAGES = _HANDLER.CHECK_COMPANION_IMAGES
CHECK_IDENTITY = _HANDLER.CHECK_IDENTITY
CHECK_IMAGES_PUSHED = _HANDLER.CHECK_IMAGES_PUSHED
CHECK_OVERLAY_APPLIED = _HANDLER.CHECK_OVERLAY_APPLIED
CHECK_PIN_READBACK = _HANDLER.CHECK_PIN_READBACK
CHECK_ROLL_FAILED = _HANDLER.CHECK_ROLL_FAILED
newest_stamped_tag = _HANDLER.newest_stamped_tag
HandlerLabShadowRollQueue = importlib.import_module(
    "omnibase_infra.handlers.handler_lab_shadow_roll_queue"
).HandlerLabShadowRollQueue
ModelLabShadowRollRequest = importlib.import_module(
    "omnibase_infra.models.model_lab_shadow_roll_request"
).ModelLabShadowRollRequest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
_CONTRACT = "src/omnibase_infra/nodes/node_lab_shadow_roll_effect/contract.yaml"
SHA = "c" * 40
OVERLAY_SHA = "d" * 40
STAMP = "20261214T190000Z"
TAG = f"{STAMP}-{SHA[:8]}"
_SETTINGS = yaml.safe_load((REPO_ROOT / _CONTRACT).read_text(encoding="utf-8"))[
    "settings"
]
PUSH = _SETTINGS["push_registry"]
PULL = _SETTINGS["pull_registry"]
RUNTIME_PIN = f"{PULL}/team/omninode-runtime:{TAG}"
API_TAG = "20261214T1345Z-06b13144"
CLOUD_TAG = "20261214T1345Z-06b13144"
KUBECONFIG_ENV = "DEPLOY_AGENT_LAB_KUBECONFIG"
NAMESPACE = "team-ns"
APPLY_SCRIPT_PATH = "tools/apply.sh"
API_REPOSITORY = "team/omnicloud-core"
CLOUD_REPOSITORY = "team/omninode-cloud-migrate"
SETTINGS_ENV = {
    "DEPLOY_AGENT_LAB_SHADOW_NAMESPACE": NAMESPACE,
    "DEPLOY_AGENT_LAB_SHADOW_APPLY_SCRIPT": APPLY_SCRIPT_PATH,
    "DEPLOY_AGENT_LAB_SHADOW_API_REPOSITORY": API_REPOSITORY,
    "DEPLOY_AGENT_LAB_SHADOW_CLOUD_MIGRATE_REPOSITORY": CLOUD_REPOSITORY,
}


class ScriptedRunner:
    """The applier's subprocess runner, scripted by command substring.

    ``fail`` maps a substring to an exit code (non-zero makes ``_run`` raise, as it
    does for a real command); ``answers`` maps a substring to stdout.
    """

    def __init__(
        self,
        *,
        answers: dict[str, str] | None = None,
        fail: dict[str, int] | None = None,
        raises: dict[str, BaseException] | None = None,
    ) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.answers = {
            "/v2/team/omnicloud-core/tags/list": f'{{"tags":["{API_TAG}"]}}',
            "/v2/team/omninode-cloud-migrate/tags/list": (
                f'{{"tags":["{CLOUD_TAG}"]}}'
            ),
            "jsonpath={.spec.template.spec.containers[0].image}": RUNTIME_PIN,
            **(answers or {}),
        }
        self.fail = fail or {}
        self.raises = raises or {}

    def __call__(self, argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        self.calls.append((argv, kwargs))
        joined = " ".join(argv)
        for needle, error in self.raises.items():
            if needle in joined:
                raise error
        for needle, code in self.fail.items():
            if needle in joined:
                return subprocess.CompletedProcess(argv, code, "", f"{needle} refused")
        for needle, out in self.answers.items():
            if needle in joined:
                return subprocess.CompletedProcess(argv, 0, out, "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def argv(self) -> list[str]:
        return [" ".join(argv) for argv, _ in self.calls]

    def containing(self, needle: str) -> list[tuple[list[str], dict[str, Any]]]:
        return [(a, kw) for a, kw in self.calls if needle in " ".join(a)]


def _overlay_capture() -> ModelLabOverlayCapture:
    """The Docker roll's capture, as the agent hands it to the settle."""
    return ModelLabOverlayCapture(
        sha=SHA,
        stamp=STAMP,
        runtime_image=f"team/omninode-runtime:{TAG}",
        infra_migrate_image=f"team/omnibase-infra-migrate:{TAG}",
        pin_error=None,
        compose_omnimarket_version="0.4.61",
        compose_version_error=None,
    )


def _capture(*, sha: str = SHA, pin_error: str | None = None) -> dict[str, Any]:
    return {
        "capture_sha": sha,
        "runtime_image": f"team/omninode-runtime:{TAG}",
        "infra_migrate_image": f"team/omnibase-infra-migrate:{TAG}",
        "capture_error": pin_error,
    }


def _request(capture: dict[str, Any] | None = None) -> ModelLabShadowRollRequest:
    return ModelLabShadowRollRequest(
        sha=SHA,
        correlation_id="cid-1",
        **(capture or _capture()),
        kubeconfig=None,
        namespace=NAMESPACE,
        apply_script=APPLY_SCRIPT_PATH,
        api_repository=API_REPOSITORY,
        cloud_migrate_repository=CLOUD_REPOSITORY,
        push_registry=PUSH,
        pull_registry=PULL,
        budget_seconds=3600,
        command_timeout_seconds=120,
        push_timeout_seconds=900,
        work_dir=Path("/unset"),
    )


class _Rig:
    """The agent's shadow-roll runtime over a scripted runner."""

    def __init__(self, applier: LabOverlayApplier, kubeconfig: Path | None) -> None:
        self.applier = applier
        self.kubeconfig = kubeconfig

    def roll(self, request: ModelLabShadowRollRequest) -> Path | None:
        """Run the roll; the record's path when one was written, else None."""
        request = request.model_copy(
            update={
                "kubeconfig": self.kubeconfig,
                "work_dir": self.applier.state_dir / "lab-overlay" / "work",
            }
        )
        runtime = LabShadowRollRuntime(
            lambda: self.applier,
            state_dir=self.applier.state_dir,
            repo_root=REPO_ROOT,
            env={},
        )
        runtime.run_one(request)
        path = record_path(self.applier.state_dir, request.sha)
        return path if path.exists() else None


class _Applier(LabOverlayApplier):
    """The real applier, with the overlay archive and the record write scripted."""

    archive_raises: BaseException | None = None
    write_raises: BaseException | None = None

    def archive_overlay(self, destination: Path) -> str:
        if self.archive_raises is not None:
            raise self.archive_raises
        script = destination / "tools" / "apply.sh"
        script.parent.mkdir(parents=True)
        script.write_text("#!/usr/bin/env bash\n")
        return OVERLAY_SHA

    def _write_at(self, *args: Any, **kwargs: Any) -> Path:
        if self.write_raises is not None:
            raise self.write_raises
        return super()._write_at(*args, **kwargs)


def _roller(
    tmp_path: Path,
    runner: ScriptedRunner,
    *,
    kubeconfig: Path | None | str = "make",
    archive_raises: BaseException | None = None,
    write_raises: BaseException | None = None,
) -> tuple[_Rig, LabOverlayApplier]:
    if kubeconfig == "make":
        kubeconfig = tmp_path / "lab-deploy.kubeconfig"
        kubeconfig.write_text("apiVersion: v1\n")
    assert kubeconfig is None or isinstance(kubeconfig, Path)
    applier = _Applier(
        state_dir=tmp_path / "state",
        repo_dir=tmp_path / "omnibase_infra",
        overlay_source_dir=tmp_path / "overlay-source",
        env={},
        runner=runner,
    )
    applier.archive_raises = archive_raises
    applier.write_raises = write_raises
    return _Rig(applier, kubeconfig), applier


def _checks(applier: LabOverlayApplier) -> dict[str, dict[str, Any]]:
    record = load_record(applier.state_dir, SHA)
    assert record is not None, "no lab lane record was written for the sha"
    assert record["lane"] == LAB_LANE_VALUE
    assert record["sha"] == SHA
    return {check["name"]: check for check in record["checks"]}


class TestNewestStampedTag:
    def test_orders_by_time_across_both_stamp_shapes(self) -> None:
        tags = [
            "20261214T1221Z-9aa01642",
            "20261214T122102Z-1111aaaa",
            "20261213T2359Z-ffffffff",
        ]
        assert newest_stamped_tag(tags) == "20261214T122102Z-1111aaaa"

    def test_ignores_tags_it_cannot_read(self) -> None:
        assert newest_stamped_tag(["latest", "rollback", "abc"]) is None
        assert (
            newest_stamped_tag(["latest", "20261214T1221Z-9aa01642"])
            == "20261214T1221Z-9aa01642"
        )

    def test_empty(self) -> None:
        assert newest_stamped_tag([]) is None


class TestSuccessfulRoll:
    """AC1 and AC3."""

    def test_pushes_applies_waits_and_records_the_sha(self, tmp_path: Path) -> None:
        runner = ScriptedRunner()
        roller, applier = _roller(tmp_path, runner)

        path = roller.roll(_request())

        assert path is not None
        checks = _checks(applier)
        assert [c["name"] for c in checks.values()] == [
            CHECK_IDENTITY,
            CHECK_IMAGES_PUSHED,
            CHECK_COMPANION_IMAGES,
            CHECK_OVERLAY_APPLIED,
            CHECK_PIN_READBACK,
        ]
        assert all(c["ok"] for c in checks.values())
        for check in checks.values():
            assert SHA in check["evidence"], check
        assert TAG in checks[CHECK_IMAGES_PUSHED]["evidence"]
        assert API_TAG in checks[CHECK_COMPANION_IMAGES]["evidence"]
        assert NAMESPACE in checks[CHECK_PIN_READBACK]["evidence"]

    def test_pushes_both_captured_images_under_the_same_tag(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner()
        roller, _ = _roller(tmp_path, runner)

        roller.roll(_request())

        argv = runner.argv()
        for repo in ("omninode-runtime", "omnibase-infra-migrate"):
            local = f"team/{repo}:{TAG}"
            remote = f"{PUSH}/team/{repo}:{TAG}"
            assert f"docker tag {local} {remote}" in argv
            assert f"docker push {remote}" in argv
            assert argv.index(f"docker tag {local} {remote}") < argv.index(
                f"docker push {remote}"
            )

    def test_applies_to_the_one_namespace_pinned_to_the_pushed_images(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner()
        roller, _ = _roller(tmp_path, runner)

        roller.roll(_request())

        ((argv, kwargs),) = runner.containing("apply.sh")
        assert argv[0] == "bash"
        assert argv[argv.index("--tier") + 1] == "shared"
        assert argv[argv.index("--namespace") + 1] == NAMESPACE
        assert "--namespaced-only" in argv
        assert argv[argv.index("--runtime-image") + 1] == RUNTIME_PIN
        assert (
            argv[argv.index("--infra-migrate-image") + 1]
            == f"{PULL}/team/omnibase-infra-migrate:{TAG}"
        )
        assert (
            argv[argv.index("--api-image") + 1]
            == f"{PULL}/team/omnicloud-core:{API_TAG}"
        )
        assert (
            argv[argv.index("--cloud-migrate-image") + 1]
            == f"{PULL}/team/omninode-cloud-migrate:{CLOUD_TAG}"
        )
        # the identity travels in the child's environment, and so does the
        # work directory the credential files live in
        assert kwargs["env"]["KUBECONFIG"].endswith("lab-deploy.kubeconfig")
        assert "LAB_WORK_DIR" in kwargs["env"]
        # the apply waits for the rollout itself, under the configured budget
        assert kwargs["timeout"] == 3600

    def test_waits_for_the_apply_before_reading_the_live_image(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner()
        roller, _ = _roller(tmp_path, runner)

        roller.roll(_request())

        argv = runner.argv()
        apply_at = next(i for i, a in enumerate(argv) if "apply.sh" in a)
        read_at = next(i for i, a in enumerate(argv) if a.startswith("kubectl get"))
        assert apply_at < read_at

    def test_no_command_names_another_namespace_the_compose_lane_or_its_data(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner()
        roller, _ = _roller(tmp_path, runner)

        roller.roll(_request())

        for line in runner.argv():
            for forbidden in (
                "other-ns",
                "kube-system",
                "default",
                "compose",
                "rpk",
                "psql",
                "omnibase-infra-redpanda",
                "omnibase-infra-postgres",
            ):
                assert forbidden not in line, line
            if line.startswith("kubectl"):
                assert f"-n {NAMESPACE}" in line, line

    def test_the_work_tree_and_work_dir_do_not_outlive_the_roll(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner()
        roller, applier = _roller(tmp_path, runner)

        roller.roll(_request())

        work = applier.state_dir / "lab-overlay" / "work"
        assert list(work.iterdir()) == [], "rendered credential files were left behind"


class TestFailureIsRecordedLoudlyAndContained:
    """AC2."""

    @pytest.mark.parametrize(
        ("scenario", "failing_check", "runner_kwargs"),
        [
            (
                "docker push",
                CHECK_IMAGES_PUSHED,
                {"fail": {"docker push": 1}},
            ),
            (
                "docker tag",
                CHECK_IMAGES_PUSHED,
                {"fail": {"docker tag": 1}},
            ),
            (
                "registry unreadable",
                CHECK_COMPANION_IMAGES,
                {"fail": {"/tags/list": 22}},
            ),
            (
                "registry has no usable tag",
                CHECK_COMPANION_IMAGES,
                {
                    "answers": {
                        "/v2/team/omnicloud-core/tags/list": '{"tags":["latest"]}'
                    }
                },
            ),
            (
                "apply exits non-zero",
                CHECK_OVERLAY_APPLIED,
                {"fail": {"apply.sh": 1}},
            ),
            (
                "apply times out",
                CHECK_OVERLAY_APPLIED,
                {
                    "raises": {
                        "apply.sh": subprocess.TimeoutExpired(["bash"], timeout=3600)
                    }
                },
            ),
            (
                "live image is not the pin",
                CHECK_PIN_READBACK,
                {
                    "answers": {
                        "jsonpath={.spec.template.spec.containers[0].image}": (
                            f"{PULL}/team/omninode-runtime:20261214T1221Z-9aa01642"
                        )
                    }
                },
            ),
        ],
    )
    def test_a_failing_step_writes_a_failing_check_and_raises_nothing(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        scenario: str,
        failing_check: str,
        runner_kwargs: dict[str, Any],
    ) -> None:
        runner = ScriptedRunner(**runner_kwargs)
        roller, applier = _roller(tmp_path, runner)

        with caplog.at_level(logging.ERROR):
            path = roller.roll(_request())  # must not raise

        assert path is not None, scenario
        checks = _checks(applier)
        failed = [c for c in checks.values() if not c["ok"]]
        assert [c["name"] for c in failed] == [failing_check], scenario
        assert SHA in failed[0]["evidence"], scenario
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert errors, "a failed shadow roll must be loud"
        assert any(
            "lab_shadow_roll_failed" in r.getMessage() and SHA in r.getMessage()
            for r in errors
        )

    def test_a_failed_push_stops_before_the_apply(self, tmp_path: Path) -> None:
        runner = ScriptedRunner(fail={"docker push": 1})
        roller, _ = _roller(tmp_path, runner)

        roller.roll(_request())

        assert not runner.containing("apply.sh")
        assert not runner.containing("kubectl")

    def test_an_unexpected_exception_is_recorded_not_raised(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner(raises={"docker push": RuntimeError("boom")})
        roller, applier = _roller(tmp_path, runner)

        roller.roll(_request())

        failed = [c for c in _checks(applier).values() if not c["ok"]]
        assert [c["name"] for c in failed] == [CHECK_ROLL_FAILED]
        assert "RuntimeError" in failed[0]["evidence"]

    def test_an_unwritable_record_is_logged_not_raised(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        runner = ScriptedRunner()
        roller, _ = _roller(tmp_path, runner, write_raises=OSError("disk full"))

        with caplog.at_level(logging.ERROR):
            assert roller.roll(_request()) is None

        assert any("could not write" in r.getMessage() for r in caplog.records)

    def test_an_archive_failure_is_recorded(self, tmp_path: Path) -> None:
        runner = ScriptedRunner()
        roller, applier = _roller(
            tmp_path, runner, archive_raises=LabOverlayRefusalError("git fetch failed")
        )

        roller.roll(_request())

        failed = [c for c in _checks(applier).values() if not c["ok"]]
        assert [c["name"] for c in failed] == [CHECK_OVERLAY_APPLIED]
        assert not runner.containing("apply.sh")


class TestNoIdentityNoWrite:
    def test_without_a_kubeconfig_nothing_runs_and_the_record_says_why(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner()
        roller, applier = _roller(tmp_path, runner, kubeconfig=None)

        roller.roll(_request())

        assert runner.calls == []
        failed = [c for c in _checks(applier).values() if not c["ok"]]
        assert [c["name"] for c in failed] == [CHECK_IDENTITY]
        assert KUBECONFIG_ENV in failed[0]["evidence"]

    @pytest.mark.parametrize(
        "variable",
        list(SETTINGS_ENV),
    )
    def test_an_unset_lab_name_is_a_recorded_failure_naming_the_variable(
        self, tmp_path: Path, variable: str
    ) -> None:
        field = {
            "DEPLOY_AGENT_LAB_SHADOW_NAMESPACE": "namespace",
            "DEPLOY_AGENT_LAB_SHADOW_APPLY_SCRIPT": "apply_script",
            "DEPLOY_AGENT_LAB_SHADOW_API_REPOSITORY": "api_repository",
            "DEPLOY_AGENT_LAB_SHADOW_CLOUD_MIGRATE_REPOSITORY": (
                "cloud_migrate_repository"
            ),
        }[variable]
        runner = ScriptedRunner()
        roller, applier = _roller(tmp_path, runner)

        roller.roll(_request().model_copy(update={field: ""}))

        assert runner.calls == []
        failed = [c for c in _checks(applier).values() if not c["ok"]]
        assert [c["name"] for c in failed] == [CHECK_IDENTITY]
        assert variable in failed[0]["evidence"]
        assert SHA in failed[0]["evidence"]

    def test_a_kubeconfig_path_that_is_not_a_file_runs_nothing(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner()
        roller, applier = _roller(tmp_path, runner, kubeconfig=tmp_path / "missing")

        roller.roll(_request())

        assert runner.calls == []
        assert [c["name"] for c in _checks(applier).values() if not c["ok"]] == [
            CHECK_IDENTITY
        ]


class TestACaptureIsOnlyUsedForItsOwnSha:
    def test_another_jobs_capture_is_refused_before_any_push(
        self, tmp_path: Path
    ) -> None:
        runner = ScriptedRunner()
        roller, applier = _roller(tmp_path, runner)

        roller.roll(_request(_capture(sha="e" * 40)))

        assert not runner.containing("docker")
        assert [c["name"] for c in _checks(applier).values() if not c["ok"]] == [
            CHECK_IMAGES_PUSHED
        ]

    def test_a_failed_capture_pushes_nothing(self, tmp_path: Path) -> None:
        runner = ScriptedRunner()
        roller, applier = _roller(tmp_path, runner)

        roller.roll(_request(_capture(pin_error="docker tag failed")))

        assert not runner.containing("docker")
        failed = [c for c in _checks(applier).values() if not c["ok"]]
        assert "docker tag failed" in failed[0]["evidence"]


class TestWorker:
    def test_a_newer_request_replaces_an_unstarted_one(self) -> None:
        import threading

        started = threading.Event()
        release = threading.Event()
        seen: list[str] = []

        def run_one(request: ModelLabShadowRollRequest) -> None:
            seen.append(request.sha)
            if request.sha == "a" * 40:
                started.set()
                release.wait(5)

        worker = HandlerLabShadowRollQueue(run_one)

        def req(sha: str) -> ModelLabShadowRollRequest:
            return _request().model_copy(update={"sha": sha})

        worker.submit(req("a" * 40))
        assert started.wait(5)
        worker.submit(req("b" * 40))
        worker.submit(req("c" * 40))  # replaces b before it started
        release.set()
        assert worker.drain(5)
        assert seen == ["a" * 40, "c" * 40]
        worker.shutdown()

    def test_a_raising_runner_does_not_kill_the_worker(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        calls: list[str] = []

        def run_one(request: ModelLabShadowRollRequest) -> None:
            calls.append(request.sha)
            if request.sha == "a" * 40:
                msg = "boom"
                raise RuntimeError(msg)

        worker = HandlerLabShadowRollQueue(run_one)
        with caplog.at_level(logging.ERROR):
            worker.submit(_request().model_copy(update={"sha": "a" * 40}))
            assert worker.drain(5)
            worker.submit(_request().model_copy(update={"sha": "b" * 40}))
            assert worker.drain(5)
        assert calls == ["a" * 40, "b" * 40]
        assert any("lab_shadow_roll_failed" in r.getMessage() for r in caplog.records)
        worker.shutdown()


class TestAgentWiring:
    """The roll hangs off the settle AFTER the terminal publish, and cannot touch it."""

    @staticmethod
    def _fake_agent(order: list[str], shadow: Any) -> SimpleNamespace:
        fake = SimpleNamespace()
        fake.job_store = SimpleNamespace(set_settling=lambda *a, **k: None)
        fake._build_onex_api_image = lambda *a, **k: "f" * 40
        fake._deliver_onex_api_pin = lambda *a, **k: None
        fake._publish_terminal = lambda *a, **k: order.append("publish")
        fake._shadow = shadow
        return fake

    @staticmethod
    def _settle(fake: SimpleNamespace) -> None:
        cmd = SimpleNamespace(correlation_id="cid-1")
        settle: Any = agent_mod.DeployAgent._settle_success
        settle(
            fake,
            cmd,
            sha=SHA,
            stamp=STAMP,
            capture=_overlay_capture(),
            facts=None,
        )

    def test_the_shadow_roll_is_queued_after_the_terminal_publish(self) -> None:
        order: list[str] = []
        shadow = SimpleNamespace(
            submit=lambda cmd, sha, capture: order.append(f"shadow:{sha}")
        )

        self._settle(self._fake_agent(order, shadow))

        assert order == ["publish", f"shadow:{SHA}"]

    def test_a_raising_build_still_publishes_and_still_queues(self) -> None:
        order: list[str] = []
        shadow = SimpleNamespace(submit=lambda *a: order.append("shadow"))
        fake = self._fake_agent(order, shadow)

        def boom(*a: Any, **k: Any) -> str:
            msg = "docker build died"
            raise RuntimeError(msg)

        fake._build_onex_api_image = boom
        self._settle(fake)

        assert order == ["publish", "shadow"]

    def test_the_agent_owns_one_runtime_over_its_own_applier_and_state_dir(
        self,
    ) -> None:
        source = " ".join(Path(agent_mod.__file__).read_text(encoding="utf-8").split())
        assert "LabShadowRollRuntime( self._lab_overlay_applier," in source
        assert "state_dir=STATE_DIR," in source
        assert "repo_root=Path(__file__).resolve().parents[3]," in source
        assert "self._shadow.shutdown()" in source


class TestRuntime:
    """The seam the agent calls: it builds the request and never raises."""

    @staticmethod
    def _runtime(
        tmp_path: Path, env: dict[str, str], queue: Any
    ) -> LabShadowRollRuntime:
        return LabShadowRollRuntime(
            lambda: None,
            state_dir=tmp_path,
            repo_root=REPO_ROOT,
            env=env,
            queue=queue,
        )

    def test_the_request_carries_the_identity_and_registries_from_the_environment(
        self, tmp_path: Path
    ) -> None:
        submitted: list[ModelLabShadowRollRequest] = []
        runtime = self._runtime(
            tmp_path,
            {KUBECONFIG_ENV: "/x/deploy.kubeconfig", **SETTINGS_ENV},
            SimpleNamespace(submit=submitted.append),
        )

        runtime.submit(SimpleNamespace(correlation_id="cid-9"), SHA, _overlay_capture())

        (request,) = submitted
        assert request.sha == SHA
        assert (request.namespace, request.apply_script) == (
            NAMESPACE,
            APPLY_SCRIPT_PATH,
        )
        assert (request.api_repository, request.cloud_migrate_repository) == (
            API_REPOSITORY,
            CLOUD_REPOSITORY,
        )
        assert request.correlation_id == "cid-9"
        assert request.kubeconfig == Path("/x/deploy.kubeconfig")
        assert request.push_registry == PUSH
        assert request.pull_registry == PULL
        assert request.budget_seconds == 3600
        assert (request.command_timeout_seconds, request.push_timeout_seconds) == (
            120,
            900,
        )
        assert request.runtime_image.endswith(TAG)
        assert request.capture_sha == SHA
        assert request.work_dir == tmp_path / "lab-overlay" / "work"

    def test_the_registries_and_budget_can_be_set_in_the_environment(
        self, tmp_path: Path
    ) -> None:
        submitted: list[ModelLabShadowRollRequest] = []
        runtime = self._runtime(
            tmp_path,
            {
                "DEPLOY_AGENT_LAB_REGISTRY_PUSH": "push.lab:5000",
                "DEPLOY_AGENT_LAB_REGISTRY_PULL": "reg.lab:5000",
                "DEPLOY_AGENT_LAB_SHADOW_BUDGET": "90",
            },
            SimpleNamespace(submit=submitted.append),
        )

        runtime.submit(SimpleNamespace(correlation_id="c"), SHA, _overlay_capture())

        assert (submitted[0].push_registry, submitted[0].pull_registry) == (
            "push.lab:5000",
            "reg.lab:5000",
        )
        assert submitted[0].budget_seconds == 90

    def test_with_no_kubeconfig_in_the_environment_the_request_has_none(
        self, tmp_path: Path
    ) -> None:
        submitted: list[ModelLabShadowRollRequest] = []
        runtime = self._runtime(tmp_path, {}, SimpleNamespace(submit=submitted.append))

        runtime.submit(SimpleNamespace(correlation_id="c"), SHA, _overlay_capture())

        assert [r.kubeconfig for r in submitted] == [None]

    def test_a_queue_failure_is_logged_and_not_raised(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        def submit(request: ModelLabShadowRollRequest) -> None:
            msg = "pool is shut down"
            raise RuntimeError(msg)

        runtime = self._runtime(tmp_path, {}, SimpleNamespace(submit=submit))

        with caplog.at_level(logging.ERROR):
            runtime.submit(SimpleNamespace(correlation_id="c"), SHA, _overlay_capture())

        assert any("lab_shadow_roll_failed" in r.getMessage() for r in caplog.records)

    def test_switched_off_it_queues_nothing_and_says_so(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        submitted: list[ModelLabShadowRollRequest] = []
        runtime = self._runtime(
            tmp_path,
            {"DEPLOY_AGENT_LAB_SHADOW_ROLL": "off"},
            SimpleNamespace(submit=submitted.append),
        )

        with caplog.at_level(logging.INFO):
            runtime.submit(SimpleNamespace(correlation_id="c"), SHA, _overlay_capture())

        assert submitted == []
        assert any("shadow roll disabled" in r.getMessage() for r in caplog.records)

    def test_the_record_lands_where_the_lab_overlay_reader_looks(
        self, tmp_path: Path
    ) -> None:
        """``/lab-overlay/<sha>`` reads ``record_path``; the runtime writes the same file."""
        roller, applier = _roller(tmp_path, ScriptedRunner())

        written = roller.roll(_request())

        assert written == record_path(applier.state_dir, SHA)

    def test_with_no_kubeconfig_nothing_runs_and_the_record_is_written(
        self, tmp_path: Path
    ) -> None:
        """End to end through the runtime: the record fails ``shadow_identity``."""
        runner = ScriptedRunner()
        applier = _Applier(
            state_dir=tmp_path / "state",
            repo_dir=tmp_path / "omnibase_infra",
            overlay_source_dir=tmp_path / "overlay-source",
            env={},
            runner=runner,
        )
        submitted: list[ModelLabShadowRollRequest] = []
        runtime = LabShadowRollRuntime(
            lambda: applier,
            state_dir=applier.state_dir,
            repo_root=REPO_ROOT,
            env={},
            queue=SimpleNamespace(submit=submitted.append),
        )

        runtime.submit(SimpleNamespace(correlation_id="c"), SHA, _overlay_capture())
        runtime.run_one(submitted[0])

        assert runner.calls == []
        failed = [c for c in _checks(applier).values() if not c["ok"]]
        assert [c["name"] for c in failed] == [CHECK_IDENTITY]
