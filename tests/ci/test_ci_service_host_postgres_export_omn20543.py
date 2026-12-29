# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Service-host resolution in ci.yml retries and reports on failure (OMN-20543 AC4).

Each of the three ci.yml jobs that probe a service container is run for real:
the shell script its resolving step executes, against a local port, with a fake
``docker`` on PATH standing in for the container. One test replays the inspect
and log output recorded from a live Postgres container.
"""

from __future__ import annotations

import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
CONTAINER_STATE = "status=exited health=unhealthy exit=1"


@dataclass(frozen=True)
class Probe:
    job: str
    step_name: str
    service: str
    window_seconds: str


PROBES = (
    Probe("migration-integration", "Resolve Postgres service host", "Postgres", "15"),
    Probe("integration-guard", "Resolve Postgres service host", "Postgres", "15"),
    Probe(
        "service-integration-suites",
        "Resolve the interface this runner reaches published ports on",
        "Qdrant",
        "60",
    ),
)


def _steps(job: str) -> list[dict[str, object]]:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    return workflow["jobs"][job]["steps"]


def _resolving_step(probe: Probe) -> dict[str, object]:
    return next(s for s in _steps(probe.job) if s.get("name") == probe.step_name)


def _script_and_env(probe: Probe, port: int) -> tuple[str, dict[str, str]]:
    """The script the step runs, and the env the runner would give it."""
    step = _resolving_step(probe)
    env = {"POSTGRES_PORT": str(port), "QDRANT_PORT": str(port)}
    uses = step.get("uses")
    if uses is None:
        return str(step["run"]), env
    action = yaml.safe_load(
        (REPO_ROOT / str(uses) / "action.yml").read_text(encoding="utf-8")
    )
    inputs = {k: str(v.get("default", "")) for k, v in action["inputs"].items()}
    inputs.update({k: str(v) for k, v in step["with"].items()})
    inputs["port"] = str(port)
    inputs["container"] = "fake-container-id"
    (run_step,) = action["runs"]["steps"]
    for name, expression in run_step["env"].items():
        key = str(expression).removeprefix("${{ inputs.").removesuffix(" }}")
        env[name] = inputs[key]
    return str(run_step["run"]), env


def _run(
    probe: Probe,
    port: int,
    tmp_path: Path,
    docker_body: str = f'#!/bin/sh\necho "{CONTAINER_STATE}"\n',
    **overrides: str,
) -> tuple[subprocess.CompletedProcess[str], str]:
    script, step_env = _script_and_env(probe, port)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (
        ("docker", docker_body),
        ("python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'),
        ("python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'),
    ):
        (bin_dir / name).write_text(body, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    output = tmp_path / "github_output"
    output.touch()
    env = {
        **os.environ,
        **step_env,
        **overrides,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_OUTPUT": str(output),
    }
    result = subprocess.run(
        ["bash", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return result, output.read_text(encoding="utf-8")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.parametrize("probe", PROBES, ids=lambda p: p.job)
def test_postgres_export_service_listening_after_first_attempt_passes(
    probe: Probe, tmp_path: Path
) -> None:
    port = _free_port()
    stop = threading.Event()

    def listen_late() -> None:
        time.sleep(2.5)
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", port))
            server.listen(8)
            stop.wait(60)

    listener = threading.Thread(target=listen_late, daemon=True)
    listener.start()
    try:
        result, output = _run(probe, port, tmp_path, CONNECT_ATTEMPT_SECONDS="1")
    finally:
        stop.set()
        listener.join(timeout=10)

    assert result.returncode == 0, result.stderr
    assert output.strip() == "host=127.0.0.1"


@pytest.mark.parametrize("probe", PROBES, ids=lambda p: p.job)
def test_postgres_export_service_never_listening_fails_naming_state(
    probe: Probe, tmp_path: Path
) -> None:
    port = _free_port()

    result, output = _run(
        probe,
        port,
        tmp_path,
        CONNECT_WINDOW_SECONDS="2",
        CONNECT_ATTEMPT_SECONDS="1",
    )

    assert result.returncode != 0
    assert output == ""
    assert f"127.0.0.1:{port}" in result.stderr
    assert probe.service in result.stderr
    assert CONTAINER_STATE in result.stderr


@pytest.mark.parametrize("probe", PROBES, ids=lambda p: p.job)
def test_postgres_export_probe_is_the_shared_action_after_checkout(
    probe: Probe,
) -> None:
    steps = _steps(probe.job)
    step = _resolving_step(probe)

    assert step["uses"] == "./.github/actions/resolve-service-host"
    checkout = next(s for s in steps if s.get("id") == "checkout")
    assert checkout["run"] == _steps("lockfile-cve-scan")[0]["run"]
    assert "env" not in checkout
    assert "if" not in checkout and "continue-on-error" not in checkout
    assert steps.index(checkout) < steps.index(step)
    _, env = _script_and_env(probe, 1)
    assert env["CONNECT_WINDOW_SECONDS"] == probe.window_seconds
    assert env["CONNECT_ATTEMPT_SECONDS"] == "3"


@pytest.mark.live_contact(
    "tests/fixtures/ci_service_host_postgres_export_recorded_omn20543.json"
)
def test_postgres_export_failure_prints_a_recorded_container(
    recorded_response: dict[str, object], tmp_path: Path
) -> None:
    """Replay a real container's inspect and log output through the failure path."""
    inspect = recorded_response["docker_inspect"]
    logs = recorded_response["docker_logs"]
    assert isinstance(inspect, dict)
    assert isinstance(logs, dict)
    for name, text in (
        ("inspect.out", inspect["stdout"]),
        ("logs.out", logs["stdout"]),
        ("logs.err", logs["stderr"]),
    ):
        (tmp_path / name).write_text(text, encoding="utf-8")
    # Answers only the format string that was recorded.
    replay = (
        "#!/bin/sh\n"
        f'if [ "$1" = inspect ] && [ "$3" = {shlex.quote(inspect["argv"][3])} ]; then\n'
        f"  cat {shlex.quote(str(tmp_path / 'inspect.out'))}\n"
        'elif [ "$1" = logs ]; then\n'
        f"  cat {shlex.quote(str(tmp_path / 'logs.out'))}\n"
        f"  cat {shlex.quote(str(tmp_path / 'logs.err'))} >&2\n"
        "else\n"
        "  exit 64\n"
        "fi\n"
    )

    result, output = _run(
        PROBES[0],
        _free_port(),
        tmp_path,
        docker_body=replay,
        CONNECT_WINDOW_SECONDS="1",
        CONNECT_ATTEMPT_SECONDS="1",
    )

    assert result.returncode != 0
    assert output == ""
    assert str(recorded_response["closed_port_error"]) in result.stderr
    assert inspect["stdout"] in result.stderr
    assert "database system is ready to accept connections" in result.stderr
