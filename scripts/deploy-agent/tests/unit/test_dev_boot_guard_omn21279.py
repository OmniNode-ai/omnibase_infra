# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Replay the three exhausted dev runtimes from job c37f6142 (2026-10-25)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
import yaml
from deploy_agent import executor as executor_mod
from deploy_agent.events import EnumRuntimeLane, ModelRebuildRequested, Scope
from deploy_agent.executor import DeployExecutor

from tests.unit.test_auto_rollback import _agent

guard_mod = executor_mod.load_dev_boot_guard()

pytestmark = [pytest.mark.unit, pytest.mark.dev_boot_guard]
BAD_COMMIT = "67735dc2a39458a6a1cff5d029c8470151cf17ef"
GOOD_COMMIT = "a" * 40
BOOT_ERROR = (
    "[entrypoint] BOOT FAILED 5/5: exit 1: ProtocolConfigurationError "
    "ONEX_CORE_041_INVALID_CONFIGURATION: BIFROST_BASE_CONTRACT_PATH is unset "
    "or blank; there is no default."
)
SERVICES = ("omninode-runtime", "runtime-effects", "runtime-worker")


def _ready_reader_groups() -> str:
    """A Stable-group listing that holds the ledger reader the contract declares.

    OMN-27233: the post-roll proof waits, with real sleeps, until this group is listed,
    so a fake dev host that omits it spends the whole declared window on every roll.
    """
    contract = (
        Path(__file__).resolve().parents[4]
        / "src/omnibase_infra/contracts/work_ledger_query_client.contract.yaml"
    )
    declared = yaml.safe_load(contract.read_text(encoding="utf-8"))
    return "".join(declared["post_roll_readiness"]["reader_group_match"])


def _containers(*, healthy: bool = True) -> list[dict]:
    project = executor_mod.lane_config_for(EnumRuntimeLane.DEV).compose_project
    return [
        {
            "Id": f"container-{service}",
            "Name": f"/{project}-{service}-1",
            "Image": "sha256:" + str(index + 1) * 64,
            "State": {
                "Status": "running",
                "Health": {"Status": "healthy" if healthy else "starting"},
            },
            "Config": {
                "Image": f"runtime-{service}:latest",
                "Healthcheck": {
                    "StartPeriod": 10_000_000_000,
                    "Interval": 1_000_000_000,
                    "Timeout": 1_000_000_000,
                    "Retries": 5,
                },
                "Labels": {
                    "com.docker.compose.project": project,
                    "com.docker.compose.service": service,
                    "com.docker.compose.oneoff": "False",
                    "com.docker.compose.config-hash": f"hash-{service}",
                    "org.opencontainers.image.revision": GOOD_COMMIT,
                },
            },
        }
        for index, service in enumerate(SERVICES)
    ]


def without_env_unset(argv: list[str]) -> list[str]:
    """``argv`` without the ``env -u NAME ...`` prefix the guard runs its commands under (OMN-26316)."""
    if argv[:1] != ["env"]:
        return argv
    rest = argv[1:]
    while rest[:1] == ["-u"] or (rest and "=" in rest[0] and rest[0][0].isupper()):
        rest = rest[2:] if rest[0] == "-u" else rest[1:]
    return rest


@pytest.fixture
def docker(monkeypatch: pytest.MonkeyPatch) -> dict:
    state = {
        "containers": _containers(),
        "logs": "",
        "commands": [],
        "raw_commands": [],
        "ledger": '{"status": "ok", "rows": []}',
        "ledger_exit": 0,
        "ledger_raises": None,
        "reader_groups": _ready_reader_groups(),
    }
    project = executor_mod.lane_config_for(EnumRuntimeLane.DEV).compose_project
    state["compose"] = {
        "name": project,
        "services": {
            service: {
                "image": "runtime:latest",
                "environment": {"BIFROST_BASE_CONTRACT_PATH": "/old/base.yaml"},
                "depends_on": {"postgres": {"condition": "service_healthy"}},
                "networks": {"default": None},
                "volumes": [
                    {"type": "volume", "source": "data", "target": "/app/data"}
                ],
            }
            for service in SERVICES
        },
        "networks": {"default": {"name": f"{project}_default"}},
        "volumes": {"data": {"name": f"{project}_data"}},
    }

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        state["raw_commands"].append(list(argv))
        argv = without_env_unset(argv)
        state["commands"].append(argv)
        output = ""
        if argv[:2] == ["docker", "ps"]:
            output = "\n".join(c["Id"] for c in state["containers"])
        elif argv[:2] == ["docker", "inspect"]:
            output = json.dumps(state["containers"])
        elif argv[:2] == ["docker", "logs"]:
            output = state["logs"]
        elif argv[:3] == ["docker", "exec", "omnibase-infra-redpanda"]:
            output = state["reader_groups"]
        elif argv[0].endswith("/scripts/onex"):
            # OMN-25942: the post-roll work-ledger proof.
            raises = state["ledger_raises"]
            if isinstance(raises, list):
                # One entry per call; None means the call answers.
                raises = raises.pop(0) if raises else None
            if raises is not None:
                raise raises
            return subprocess.CompletedProcess(
                argv, state["ledger_exit"], state["ledger"], ""
            )
        elif "config" in argv:
            output = (
                "\n".join(f"{s} hash-{s}" for s in SERVICES)
                if "--hash" in argv
                else json.dumps(state["compose"])
            )
        elif "up" in argv:
            state["containers"] = _containers()
            state["logs"] = ""
        return subprocess.CompletedProcess(argv, 0, output, "")

    monkeypatch.setattr(executor_mod, "_run", run)
    # OMN-25942: the post-roll proof reads its declaration from the deploy-source clone.
    monkeypatch.setattr(executor_mod, "REPO_DIR", str(Path(__file__).parents[4]))
    state["deliver_reports"] = guard_mod.deliver_reports
    monkeypatch.setattr(guard_mod, "deliver_reports", Mock())
    return state


def test_recorded_boot_exhaustion_fails_without_spending_the_start_window(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker["containers"] = _containers(healthy=False)
    docker["logs"] = (
        BOOT_ERROR + "\n[entrypoint] RETRIES EXHAUSTED: 5 consecutive failing boots"
    )
    sleep = Mock(side_effect=AssertionError("exhausted boots must fail immediately"))
    monkeypatch.setattr(guard_mod.time, "sleep", sleep)
    guard = executor_mod.DevBootGuard(DeployExecutor(), tmp_path)
    with pytest.raises(
        guard_mod.DevBootFailedError, match="BIFROST_BASE_CONTRACT_PATH"
    ):
        guard.wait()
    sleep.assert_not_called()


def test_all_three_containers_must_be_docker_healthy(
    tmp_path: Path, docker: dict
) -> None:
    docker["containers"][2]["State"]["Health"]["Status"] = "unhealthy"
    with pytest.raises(guard_mod.DevBootFailedError, match="runtime-worker"):
        executor_mod.DevBootGuard(DeployExecutor(), tmp_path).wait()


def test_starting_containers_get_their_declared_window(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker["containers"] = _containers(healthy=False)
    tick = [0.0]
    monkeypatch.setattr(guard_mod.time, "monotonic", lambda: tick[0])

    def sleep(seconds: float) -> None:
        tick[0] += seconds
        if tick[0] >= 10:
            docker["containers"] = _containers()

    monkeypatch.setattr(guard_mod.time, "sleep", sleep)
    executor_mod.DevBootGuard(DeployExecutor(), tmp_path).wait()
    assert tick[0] == 10


def test_window_expires_even_when_docker_keeps_reporting_starting(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker["containers"] = _containers(healthy=False)
    tick = [0.0]
    monkeypatch.setattr(guard_mod.time, "monotonic", lambda: tick[0])
    monkeypatch.setattr(
        guard_mod.time, "sleep", lambda seconds: tick.__setitem__(0, tick[0] + seconds)
    )
    with pytest.raises(guard_mod.DevBootFailedError, match="window"):
        executor_mod.DevBootGuard(DeployExecutor(), tmp_path).wait()
    assert tick[0] == 20


@pytest.mark.parametrize("failure", ["compose", "probe-timeout", "boots"])
def test_failed_deploy_redeploys_retained_images_and_old_settings_and_stays_failed(
    tmp_path: Path, docker: dict, failure: str
) -> None:
    executor = DeployExecutor()
    executor.verify = Mock(return_value=[])
    guard = executor_mod.DevBootGuard(executor, tmp_path)
    guard.prepare()
    saved = copy.deepcopy(docker["compose"])
    docker["compose"]["services"]["omninode-runtime"]["environment"] = {}
    mark_failed = Mock()
    with pytest.raises(guard_mod.DevBootRecoveryError, match=BAD_COMMIT):
        with guard.protect("c37f6142", BAD_COMMIT, mark_failed):
            docker["containers"] = _containers(healthy=False)
            docker["logs"] = BOOT_ERROR
            if failure == "compose":
                raise RuntimeError("compose up failed")
            if failure == "probe-timeout":
                raise subprocess.TimeoutExpired("curl", 10)
            guard.wait()
    mark_failed.assert_called_once()
    up = next(argv for argv in docker["commands"] if "up" in argv)
    assert up[:2] == ["docker", "compose"]
    assert up[up.index("-p") + 1] == saved["name"]
    assert "--no-build" in up and "--no-deps" in up
    assert up[up.index("--pull") + 1] == "never"
    assert set(up[-3:]) == set(SERVICES)
    recovered = json.loads(Path(up[up.index("-f") + 1]).read_text())
    assert recovered["services"]["omninode-runtime"]["environment"] == {
        "BIFROST_BASE_CONTRACT_PATH": "/old/base.yaml"
    }
    assert all("boot-good" in s["image"] for s in recovered["services"].values())
    assert recovered["networks"]["default"]["external"] is True
    assert recovered["volumes"]["data"]["external"] is True
    assert not any(argv[0] == "git" for argv in docker["commands"])
    incidents = list(tmp_path.rglob("incident-*.json"))
    assert len(incidents) == 1
    incident = json.loads(incidents[0].read_text())
    assert incident["commit"] == BAD_COMMIT
    assert incident["restored_revision"] == GOOD_COMMIT
    assert "BIFROST_BASE_CONTRACT_PATH" in incident["error"]
    assert incident["recovery_verified"] is True
    executor.verify.assert_called_once()


def test_last_healthy_snapshot_survives_agent_restart(
    tmp_path: Path, docker: dict
) -> None:
    first = executor_mod.DevBootGuard(DeployExecutor(), tmp_path)
    first.prepare()
    docker["containers"] = _containers(healthy=False)
    second = executor_mod.DevBootGuard(DeployExecutor(), tmp_path)
    second.prepare()
    point = second.point.current
    assert point is not None and point.revision == GOOD_COMMIT
    assert (second.snapshot_path.stat().st_mode & 0o777) == 0o400


def test_no_healthy_history_refuses_before_replacing_any_container(
    tmp_path: Path, docker: dict
) -> None:
    docker["containers"] = _containers(healthy=False)
    with pytest.raises(guard_mod.DevBootFailedError, match="last healthy"):
        executor_mod.DevBootGuard(DeployExecutor(), tmp_path).prepare()
    assert not any("up" in argv for argv in docker["commands"])


def test_recovery_also_restores_a_container_left_absent_by_compose(
    tmp_path: Path, docker: dict
) -> None:
    executor = DeployExecutor()
    executor.verify = Mock(return_value=[])
    guard = executor_mod.DevBootGuard(executor, tmp_path)
    guard.prepare()
    with pytest.raises(guard_mod.DevBootRecoveryError, match="verified=True"):
        with guard.protect("missing-container", BAD_COMMIT, Mock()):
            docker["containers"].pop()
            raise RuntimeError("compose failed after removing the worker")
    assert len(docker["containers"]) == 3
    assert any("up" in argv for argv in docker["commands"])


def test_predeploy_refusal_keeps_the_original_healthy_family_running(
    tmp_path: Path, docker: dict
) -> None:
    guard = executor_mod.DevBootGuard(DeployExecutor(), tmp_path)
    guard.prepare()
    with pytest.raises(guard_mod.DevBootRecoveryError):
        with guard.protect("bad-candidate", BAD_COMMIT, Mock()):
            raise guard_mod.DevBootFailedError(
                "BIFROST_BASE_CONTRACT_PATH is unset or blank"
            )
    assert not any("up" in argv for argv in docker["commands"])


def test_new_container_generation_on_same_image_still_restores_old_settings(
    tmp_path: Path, docker: dict
) -> None:
    executor = DeployExecutor()
    executor.verify = Mock(return_value=[])
    guard = executor_mod.DevBootGuard(executor, tmp_path)
    guard.prepare()
    with pytest.raises(guard_mod.DevBootRecoveryError, match="verified=True"):
        with guard.protect("same-image-new-config", BAD_COMMIT, Mock()):
            for container in docker["containers"]:
                container["Id"] = "candidate-" + container["Id"]
            raise RuntimeError(
                "candidate HTTP health failed after config-only recreate"
            )
    assert any("up" in argv for argv in docker["commands"])


def test_failed_recovery_is_reported_without_losing_the_original_boot_cause(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    guard = executor_mod.DevBootGuard(DeployExecutor(), tmp_path)
    guard.prepare()
    original = executor_mod._run

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "up" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "docker unavailable")
        return original(argv, **kwargs)

    monkeypatch.setattr(executor_mod, "_run", run)
    with pytest.raises(guard_mod.DevBootRecoveryError, match="verified=False"):
        with guard.protect("failed-recovery", BAD_COMMIT, Mock()):
            docker["containers"] = _containers(healthy=False)
            docker["logs"] = BOOT_ERROR
            guard.wait()
    incident = json.loads(next(tmp_path.rglob("incident-*.json")).read_text())
    assert "BIFROST_BASE_CONTRACT_PATH" in incident["error"]
    assert incident["recovery_verified"] is False
    assert incident["ledger_pending"] is True and incident["exception_pending"] is True


def test_canonical_compose_literal_dollars_are_preserved_on_recovery(
    tmp_path: Path, docker: dict
) -> None:
    # `docker compose config --format json` escapes literals for its own
    # round trip. Double-escaping them again changes the runtime's value.
    value = "literal-$$BOOT_GUARD_UNSET_1735"
    docker["compose"]["services"]["omninode-runtime"]["environment"]["VALUE"] = value
    executor = DeployExecutor()
    executor.verify = Mock(return_value=[])
    guard = executor_mod.DevBootGuard(executor, tmp_path)
    guard.prepare()
    with pytest.raises(guard_mod.DevBootRecoveryError):
        with guard.protect("literal-env", BAD_COMMIT, Mock()):
            docker["containers"] = _containers(healthy=False)
            raise RuntimeError("failed candidate")
    recovered = json.loads((guard.root / "recovery-compose.json").read_text())
    assert recovered["services"]["omninode-runtime"]["environment"]["VALUE"] == value


def test_boot_counter_is_detected_after_earlier_attempts_in_the_log(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker["containers"] = _containers(healthy=False)
    docker["logs"] = BOOT_ERROR.replace("5/5", "1/5") + "\n" + BOOT_ERROR
    monkeypatch.setattr(
        guard_mod.time,
        "sleep",
        Mock(side_effect=AssertionError("boot budget exhausted")),
    )
    with pytest.raises(guard_mod.DevBootFailedError, match="BOOT FAILED 5/5"):
        executor_mod.DevBootGuard(DeployExecutor(), tmp_path).wait()


def test_setting_error_logged_separately_from_the_counter_reaches_the_incident(
    tmp_path: Path, docker: dict
) -> None:
    executor = DeployExecutor()
    executor.verify = Mock(return_value=[])
    guard = executor_mod.DevBootGuard(executor, tmp_path)
    guard.prepare()
    with pytest.raises(guard_mod.DevBootRecoveryError):
        with guard.protect("separate-cause", BAD_COMMIT, Mock()):
            docker["containers"] = _containers(healthy=False)
            docker["logs"] = (
                "ProtocolConfigurationError: BIFROST_BASE_CONTRACT_PATH is unset or blank\n"
                "[entrypoint] BOOT FAILED 5/5: exit 1: preflight exited 1"
            )
            guard.wait()
    incident = json.loads(next(tmp_path.rglob("incident-*.json")).read_text())
    assert "BIFROST_BASE_CONTRACT_PATH is unset or blank" in incident["error"]


@pytest.mark.parametrize("missing", ["unset", "package-file", "active-package"])
def test_candidate_preflight_replays_unset_and_missing_package_settings(
    tmp_path: Path, missing: str
) -> None:
    env = {**os.environ, "BIFROST_CONTRACT_PATH": str(tmp_path / "rendered.yaml")}
    env.pop("BIFROST_BASE_CONTRACT_PATH", None)
    env.pop("ONEX_ACTIVE_RUNTIME_PACKAGES", None)
    expected = "BIFROST_BASE_CONTRACT_PATH"
    if missing == "package-file":
        env["BIFROST_BASE_CONTRACT_PATH"] = str(
            tmp_path / "site-packages/missing_package/base.yaml"
        )
    elif missing == "active-package":
        path = tmp_path / "base.yaml"
        path.write_text("{}")
        env["BIFROST_BASE_CONTRACT_PATH"] = str(path)
        env["ONEX_ACTIVE_RUNTIME_PACKAGES"] = "required_package_absent_omn21279"
        expected = "ONEX_ACTIVE_RUNTIME_PACKAGES"
    done = subprocess.run(
        [sys.executable, "-c", guard_mod.candidate_preflight_script(executor_mod)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert done.returncode != 0
    assert expected in done.stderr


def test_candidate_with_existing_contract_and_package_passes(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("{}")
    env = {
        **os.environ,
        "BIFROST_CONTRACT_PATH": "/output.yaml",
        "BIFROST_BASE_CONTRACT_PATH": str(base),
        "ONEX_ACTIVE_RUNTIME_PACKAGES": "json",
    }
    done = subprocess.run(
        [sys.executable, "-c", guard_mod.candidate_preflight_script(executor_mod)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("failure", ["compose", "boots", "probe-timeout"])
def test_agent_real_dev_flow_recovers_before_publishing_failed_job(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    cmd = ModelRebuildRequested(
        correlation_id=uuid4(),
        requested_by="recorded-incident-replay",
        scope=Scope.RUNTIME,
        runtime_lane=EnumRuntimeLane.DEV,
    )
    agent, executor = _agent(tmp_path, monkeypatch, cmd)
    monkeypatch.setattr(
        "deploy_agent.agent.capture_rollback_point", Mock(return_value=None)
    )
    executor.git_pull.return_value = BAD_COMMIT
    executor.dev_boot_config_hashes.side_effect = (
        DeployExecutor().dev_boot_config_hashes
    )
    executor.verify_dev_boot_recovery.side_effect = lambda **kw: executor.verify(
        **kw, lane=EnumRuntimeLane.DEV, recover_runtime=False
    )

    def verify(**kwargs: object) -> list:
        if kwargs.get("recover_runtime") is False:
            kwargs["on_phase_update"](
                executor_mod.Phase.VERIFICATION, executor_mod.PhaseStatus.IN_PROGRESS
            )
            recovering = agent.job_store.load(cmd.correlation_id)
            assert recovering is not None and recovering.status == "failed"
        return []

    executor.verify.side_effect = verify

    def rebuild(*args: object, **kwargs: object) -> list[str]:
        docker["containers"] = _containers(healthy=False)
        docker["logs"] = BOOT_ERROR
        if failure == "compose":
            raise RuntimeError("compose up left the dev runtimes down")
        if failure == "probe-timeout":
            docker["containers"] = _containers()
            docker["containers"][0]["Image"] = "sha256:" + "9" * 64

            def timeout_then_recover(**kw: object) -> list:
                if kw.get("recover_runtime") is False:
                    return verify(**kw)
                raise subprocess.TimeoutExpired("curl", 10)

            executor.verify.side_effect = timeout_then_recover
        return list(SERVICES)

    executor.rebuild_scope.side_effect = rebuild
    agent._run_deploy(cmd)
    job = agent.job_store.load(cmd.correlation_id)
    assert job is not None and job.status == "failed"
    assert all(guard_mod._healthy(c) for c in docker["containers"])
    assert any("up" in argv for argv in docker["commands"])
    assert BAD_COMMIT in job.errors[0]
    assert f"forward redeploy revision={GOOD_COMMIT} verified=True" in " ".join(
        job.errors
    )


@pytest.mark.parametrize("lane", [EnumRuntimeLane.PROD, EnumRuntimeLane.STABILITY_TEST])
def test_nondev_jobs_never_construct_the_dev_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: EnumRuntimeLane
) -> None:
    cmd = ModelRebuildRequested(
        correlation_id=uuid4(),
        requested_by="lane-fence-test",
        scope=Scope.RUNTIME,
        runtime_lane=lane,
        image_digest="sha256:" + "f" * 64 if lane is EnumRuntimeLane.PROD else None,
    )
    agent, _ = _agent(tmp_path, monkeypatch, cmd)
    guard = Mock(side_effect=AssertionError("non-dev job reached dev boot guard"))
    monkeypatch.setattr("deploy_agent.agent.DevBootGuard", guard)
    agent._run_deploy(cmd)
    guard.assert_not_called()
    job = agent.job_store.load(cmd.correlation_id)
    assert job is not None and job.status == "success"


def test_executor_preflight_runs_before_first_runtime_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(argv)
        return subprocess.CompletedProcess(
            argv,
            1,
            "",
            "BIFROST_BASE_CONTRACT_PATH is unset or blank; there is no default",
        )

    monkeypatch.setattr(executor_mod, "_run", run)
    executor = DeployExecutor()
    with pytest.raises(
        guard_mod.DevBootFailedError, match="BIFROST_BASE_CONTRACT_PATH"
    ):
        executor._compose_up(
            executor_mod.Phase.RUNTIME,
            Scope.RUNTIME,
            list(SERVICES),
            Mock(),
            lane=EnumRuntimeLane.DEV,
        )
    assert len(commands) == 1
    assert "run" in commands[0] and "--no-deps" in commands[0]
    assert "up" not in commands[0]
    assert "--entrypoint" in commands[0]


def test_candidate_preflight_uses_temporary_no_build_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lane_args = executor_mod._compose_file_args(EnumRuntimeLane.DEV)
    overrides: list[Path] = []
    probed: list[str] = []

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert "run" in argv
        assert argv[2 : 2 + len(lane_args)] == lane_args
        extra_args = argv[2 + len(lane_args) :]
        assert extra_args[0] == "-f"
        path = Path(extra_args[1])
        overrides.append(path)
        service = argv[-3]
        probed.append(service)
        content = path.read_text()
        assert f"  {service}:\n" in content
        assert "build: !reset null" in content
        assert f"image: omnibase-infra-{service}" in content
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(executor_mod, "_run", run)
    executor_mod.preflight_dev_images(EnumRuntimeLane.DEV, list(SERVICES))
    assert probed == list(SERVICES)
    assert all(not path.exists() for path in overrides)


@pytest.mark.parametrize("lane", [EnumRuntimeLane.PROD, EnumRuntimeLane.STABILITY_TEST])
def test_candidate_preflight_has_no_nondev_effects(
    monkeypatch: pytest.MonkeyPatch, lane: EnumRuntimeLane
) -> None:
    run = Mock(side_effect=AssertionError("non-dev image was probed"))
    monkeypatch.setattr(executor_mod, "_run", run)
    executor_mod.preflight_dev_images(lane, list(SERVICES))
    run.assert_not_called()


def test_reporting_outage_keeps_status_and_exception_pending_for_retry(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Use the real delivery method here, with both external transports isolated.
    monkeypatch.setattr(guard_mod, "deliver_reports", docker["deliver_reports"])
    root = tmp_path / "reports"
    path = root / "incident-c37f6142.json"
    incident = {
        "job": "c37f6142",
        "commit": BAD_COMMIT,
        "error": BOOT_ERROR,
        "project": "omnibase-infra",
        "restored_revision": GOOD_COMMIT,
        "recovery_verified": True,
        # Inside the abandon bound: an incident older than it is not retried (OMN-26316).
        "at": (datetime.now(UTC) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ledger_pending": True,
        "exception_pending": True,
    }
    executor_mod._atomic_write_private_json(path, incident)
    # The bus append command is a real child process (the guard runs it through one shell);
    # it records what it was given and answers with the receipt status in `status.txt`.
    append = tmp_path / "append.py"
    seen = tmp_path / "seen.jsonl"
    status = tmp_path / "status.txt"
    status.write_text("spooled", encoding="utf-8")
    append.write_text(
        "import json, sys\n"
        f"open({str(seen)!r}, 'a').write(json.dumps({{'argv': sys.argv[1:], 'stdin': sys.stdin.read()}}) + '\\n')\n"
        f"print(json.dumps({{'status': open({str(status)!r}).read(), 'exit_code': 0}}))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ONEX_LEDGER_WRITE_VIA", "bus")
    monkeypatch.setenv(
        "ONEX_LEDGER_BUS_APPEND_COMMAND", f"{sys.executable} {append} --bus-lane dev"
    )
    monkeypatch.setenv("ONEX_LEDGER_HOST_NAME", "h-test")
    monkeypatch.setenv("DEPLOY_AGENT_REPORT_PLUGIN_DIR", str(tmp_path / "plugin"))
    run = Mock(return_value=subprocess.CompletedProcess([], 75, "", "bus unavailable"))

    def routed(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        argv = without_env_unset(argv)
        if argv[0] != "bash":
            return run(argv, **kwargs)
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=20, check=False
        )

    monkeypatch.setattr(executor_mod, "_run", routed)
    # The row's stamp is read per delivery; a delivery pair that straddles a second
    # boundary would otherwise differ in the stamp alone, so the retry-sends-the-same-row
    # assertion below would fail by timing rather than by content.
    monkeypatch.setattr(
        executor_mod, "_dev_boot_timestamp", lambda: "2026-11-24T14:28:05Z"
    )
    executor_mod.deliver_dev_boot_reports(root)
    assert json.loads(path.read_text())["ledger_pending"] is True
    assert json.loads(path.read_text())["exception_pending"] is True
    run.side_effect = [
        subprocess.CompletedProcess(
            [], 0, "EXCEPTION-QUEUE appended id=boot-failed", ""
        ),
    ]
    status.write_text("accepted", encoding="utf-8")
    executor_mod.deliver_dev_boot_reports(root)
    stored = json.loads(path.read_text())
    assert stored["ledger_pending"] is False and stored["exception_pending"] is False
    assert BAD_COMMIT in str(run.call_args_list)
    assert "BIFROST_BASE_CONTRACT_PATH" in str(run.call_args_list)
    # The STATUS row went to the bus append command on stdin (lane, host, request id, rows
    # from stdin); the first delivery was spooled and kept it pending, the second took it.
    sent = [json.loads(line) for line in seen.read_text().splitlines()]
    assert len(sent) == 2 and sent[0] == sent[1]
    assert BAD_COMMIT in sent[0]["stdin"] and "| STATUS |" in sent[0]["stdin"]
    assert sent[0]["stdin"].count("\n") == 1
    argv = sent[0]["argv"]
    assert argv[:2] == ["--bus-lane", "dev"]
    assert argv[argv.index("--lane") + 1] == "deploy-agent-omnibase-infra"
    assert argv[argv.index("--host") + 1] == "h-test"
    assert argv[argv.index("--rows-file") + 1] == "-"
    assert not any("--append" in call.args[0] for call in run.call_args_list)
    calls = run.call_count
    executor_mod.deliver_dev_boot_reports(root)
    assert run.call_count == calls
    assert len(seen.read_text().splitlines()) == 2


def test_second_failed_job_leaves_a_family_the_first_recovery_restored_running(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    # OMN-22478, dev jobs 209869f7 then 54914064 on 2026-11-06. The first job
    # failed after replacing the runtime and recovered from the retained images:
    # same images, new container ids, and a config hash that the regular compose
    # model never reproduces (the image is the retained tag), so `prepare` cannot
    # re-capture the recovered family. The second job failed before any roll (the
    # candidate probe timed out, running containers kept); it read the healthy
    # recovered family as changed and force-recreated all three services, and on
    # that host the recreate hung and left the lane without a runtime.
    executor = DeployExecutor()
    executor.verify = Mock(return_value=[])
    original = executor_mod._run

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        done = original(argv, **kwargs)
        if "up" in argv:
            for container in docker["containers"]:
                container["Id"] = "recovered-" + container["Id"]
                container["Config"]["Labels"]["com.docker.compose.config-hash"] = (
                    "recovery-compose-hash"
                )
        return done

    monkeypatch.setattr(executor_mod, "_run", run)
    first = executor_mod.DevBootGuard(executor, tmp_path)
    first.prepare()
    with pytest.raises(guard_mod.DevBootRecoveryError, match="verified=True"):
        with first.protect("209869f7", BAD_COMMIT, Mock()):
            docker["containers"] = _containers(healthy=False)
            raise RuntimeError("runtime roll stopped at omninode-runtime")
    assert sum("up" in argv for argv in docker["commands"]) == 1
    recovered_ids = sorted(c["Id"] for c in docker["containers"])
    assert recovered_ids[0].startswith("recovered-")

    # The next job, in a fresh agent process, starts from the snapshot on disk.
    second = executor_mod.DevBootGuard(executor, tmp_path)
    second.prepare()
    point = second.point.current
    assert point is not None and sorted(point.container_ids) == recovered_ids
    with pytest.raises(guard_mod.DevBootRecoveryError, match="verified=True"):
        with second.protect("54914064", BAD_COMMIT, Mock()):
            raise RuntimeError(
                "candidate boot probe timed out; running containers kept"
            )
    assert sum("up" in argv for argv in docker["commands"]) == 1
    incident = json.loads((second.root / "incident-54914064.json").read_text())
    assert incident["recovery_skipped_healthy"] is True
    assert sorted(c["Id"] for c in docker["containers"]) == recovered_ids


_REPO_POLICY = Path(__file__).resolve().parents[4] / "docker" / "runtime-policy.env"


def _policy_files(
    tmp_path: Path, unfolded: tuple[str, ...] = ("effects", "workers")
) -> tuple[Path, Path]:
    """The previous generation's policy (``unfolded`` roles not folded) and the repo's current one."""
    current_text = _REPO_POLICY.read_text()
    lines = []
    for line in current_text.splitlines():
        if line.startswith("DEV_RUNTIME_MAIN_FOLDED_PROFILES="):
            kept = [p for p in line.split("=", 1)[1].split(",") if p not in unfolded]
            assert len(kept) == len(line.split("=", 1)[1].split(",")) - len(unfolded)
            line = "DEV_RUNTIME_MAIN_FOLDED_PROFILES=" + ",".join(kept)
        lines.append(line)
    previous = tmp_path / "previous-runtime-policy.env"
    previous.write_text("\n".join(lines) + "\n")
    current = tmp_path / "current-runtime-policy.env"
    current.write_text(current_text)
    return previous, current


def test_a_deploy_that_folds_effects_waits_for_the_services_of_the_new_generation(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OMN-22930 on the dev lane, 2026-11-07: the guard is built before git_pull.

    Job 3715d9e9 rolled the folded runtime, which came up healthy and served 8085
    and 8086, then failed boot recovery with "dev runtime containers absent:
    ['runtime-effects']": the guard still named the service the fold retires.
    """
    previous, current = _policy_files(tmp_path)
    monkeypatch.setattr(executor_mod, "RUNTIME_POLICY_ENV_FILE", previous)
    guard = executor_mod.DevBootGuard(DeployExecutor(), tmp_path)
    assert "runtime-effects" in guard.services
    # git_pull replaces the policy; the rolled family has no runtime-effects.
    monkeypatch.setattr(executor_mod, "RUNTIME_POLICY_ENV_FILE", current)
    docker["containers"] = [
        c
        for c in docker["containers"]
        if c["Config"]["Labels"]["com.docker.compose.service"]
        not in {"runtime-effects", "runtime-worker"}
    ]
    # Failing control: the pre-pull service list refuses the healthy folded family.
    with pytest.raises(guard_mod.DevBootFailedError, match="runtime-effects"):
        guard.wait()
    guard.wait(deployed_generation=True)
    assert "runtime-effects" not in guard.services


def test_a_deploy_that_folds_the_worker_waits_for_the_services_of_the_new_generation(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OMN-21288 (T9): the same pre-pull guard, for the worker the fold retires.

    The previous generation folds effects and still runs runtime-worker; the
    deploy rolls main with the workers role and no runtime-worker container.
    """
    previous, current = _policy_files(tmp_path, unfolded=("workers",))
    monkeypatch.setattr(executor_mod, "RUNTIME_POLICY_ENV_FILE", previous)
    guard = executor_mod.DevBootGuard(DeployExecutor(), tmp_path)
    assert "runtime-worker" in guard.services
    assert "runtime-effects" not in guard.services
    monkeypatch.setattr(executor_mod, "RUNTIME_POLICY_ENV_FILE", current)
    docker["containers"] = [
        c
        for c in docker["containers"]
        if c["Config"]["Labels"]["com.docker.compose.service"]
        not in {"runtime-effects", "runtime-worker"}
    ]
    # Failing control: the pre-pull list still names runtime-worker and refuses.
    with pytest.raises(guard_mod.DevBootFailedError, match="runtime-worker"):
        guard.wait()
    guard.wait(deployed_generation=True)
    assert "runtime-worker" not in guard.services
    assert guard.services == ("omninode-runtime",)
