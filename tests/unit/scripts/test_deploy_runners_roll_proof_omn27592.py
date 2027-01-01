# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-27592: ``deploy-runners.sh --rolling`` counts a runner only after a write probe and one job.

A runner reads online as soon as its listener connects, also when it cannot write its temporary
folder and fails every job. The roll functions are extracted from the real script and run in bash,
and the proof runs the real image-roll node. A fake ``ssh`` runs each remote command against a fake
``docker``, so the write probe and the search of the container log execute for real.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
DEPLOY_SCRIPT = REPO_ROOT / "scripts" / "deploy-runners.sh"

SUCCEEDED = "2027-01-01 20:00:00Z: Job pytest shard 3 completed with result: Succeeded"
FAILED = "2027-01-01 20:00:00Z: Job pytest shard 3 completed with result: Failed"
LISTENING = "2027-01-01 20:00:00Z: Listening for Jobs"

pytestmark = pytest.mark.unit


def _extract_function(script_text: str, name: str) -> str:
    start = script_text.index(f"\n{name}() {{") + 1
    first = script_text[start : script_text.index("\n", start)]
    if first.endswith("; }"):
        return first
    return script_text[start : script_text.index("\n}\n", start) + 2]


def _executable(path: Path, text: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _roll(
    tmp_path: Path, *, container_log: str, writable: bool = True
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Roll two runners that read online; return the result and the remote commands run."""
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    job_tmp = tmp_path / "jobtmp"
    if writable:
        job_tmp.mkdir()
    (tmp_path / "container.log").write_text(container_log + "\n")
    _executable(
        bindir / "ssh",
        'command="${@: -1}"\n'
        f'printf "%s\\n" "$command" >> "{tmp_path}/calls.log"\n'
        'case "$command" in\n'
        "  *'arrived on stdin'*) cat > /dev/null ;;\n"
        # A shell function, so the remote script's PATH cannot reach a real docker.
        "  *'docker exec'*|*'docker logs'*)\n"
        f'    docker() {{ "{bindir}/docker" "$@"; }}; export -f docker\n'
        '    exec bash -c "$command" ;;\n'
        "esac\n"
        "exit 0\n",
    )
    _executable(
        bindir / "docker",
        'case "$1" in\n'
        # docker exec -u runner <name> sh -c <probe>
        f'  exec) shift 4; TMPDIR="{job_tmp}" exec "$@" ;;\n'
        f'  logs) cat "{tmp_path}/container.log" ;;\n'
        "esac\n",
    )
    names = [
        "ssh_token_stdin",
        "wait_for_runner_online",
        "roll_one_runner",
        "rolling_deploy",
    ]
    names += [
        name
        for name in ("run_installer_node", "wait_for_runner_proven")
        if f"\n{name}() {{" in script
    ]
    remote_vars = [
        match.group(0)
        for match in re.finditer(
            r"^REMOTE_(?:READ_TOKEN|STORE_ENV)='.*'$", script, flags=re.MULTILINE
        )
    ]
    body = "\n".join(
        [
            "set -euo pipefail",
            'log() { echo "[log] $*"; }',
            'warn() { echo "[warn] $*" >&2; }',
            'err() { echo "[err] $*" >&2; exit 1; }',
            "sleep() { :; }",
            "rsync_artifacts() { :; }",
            "install_runner_slice() { :; }",
            "fleet_services() { printf 'omninode-runner-1\\nomninode-runner-2\\n'; }",
            "wait_for_no_dead_containers() { return 0; }",
            "runner_is_idle() { return 0; }",
            "_runner_cache_key_for_service() { echo key; }",
            "_runner_cache_ready() { return 0; }",
            "runner_container_state() { echo running; }",
            "github_runner_state() { echo 'online false'; }",
            'RUNNER_HOST="fake-host.invalid"',
            'RUNNER_HOST_DIR="/fake/dir"',
            'DRY_RUN=false; TOKEN_FILE=""; ROLL_ONLY=""; ROLL_LIMIT=0',
            "ROLL_SKIP_RETRY_PASSES=0; ROLL_DEAD_MAX_SECONDS=30",
            "ROLL_ONLINE_INTERVAL_SECONDS=10; ROLL_ONLINE_MAX_SECONDS=30",
            "ROLL_JOB_MAX_SECONDS=1",
            f'REPO_ROOT="{REPO_ROOT}"; RUNNER_NAME_PREFIX=omninode-runner',
            f'RUNNER_FLEET_CONFIG="{REPO_ROOT}/config/runner_fleet.yaml"',
            f'ONEX_STATE_DIR="{tmp_path}/state"',
            'DEPLOY_RUNNER_TOKEN="placeholder-not-a-token"',
            *remote_vars,
            *(_extract_function(script, name) for name in names),
            "rolling_deploy",
        ]
    )
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
    result = subprocess.run(
        ["bash", "-c", body], env=env, capture_output=True, text=True, check=False
    )
    return result, (tmp_path / "calls.log").read_text().splitlines()


def _recreated(calls: list[str]) -> list[str]:
    return [call for call in calls if "--force-recreate" in call]


def test_a_runner_that_wrote_and_ran_a_job_is_counted(tmp_path: Path) -> None:
    result, calls = _roll(tmp_path, container_log=f"{LISTENING}\n{SUCCEEDED}")
    assert result.returncode == 0, result.stderr
    assert "Rolled 2/2 runners." in result.stdout
    assert len(_recreated(calls)) == 2


def test_an_online_runner_that_cannot_write_halts_the_roll(tmp_path: Path) -> None:
    result, calls = _roll(
        tmp_path, container_log=f"{LISTENING}\n{SUCCEEDED}", writable=False
    )
    assert result.returncode == 1
    assert "omninode-runner-1 cannot write its temporary folder" in result.stdout
    assert "HALTED at omninode-runner-1" in result.stderr
    assert len(_recreated(calls)) == 1


@pytest.mark.parametrize("container_log", [LISTENING, f"{LISTENING}\n{FAILED}"])
def test_an_online_runner_with_no_successful_job_halts_the_roll(
    tmp_path: Path, container_log: str
) -> None:
    result, calls = _roll(tmp_path, container_log=container_log)
    assert result.returncode == 1
    assert "omninode-runner-1 ran no successful job within 1s" in result.stdout
    assert "HALTED at omninode-runner-1" in result.stderr
    assert len(_recreated(calls)) == 1
