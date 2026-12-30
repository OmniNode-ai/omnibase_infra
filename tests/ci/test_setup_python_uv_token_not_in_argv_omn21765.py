# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-21765 AC4: no command line carries the token when git fetches a package.

``setup-python-uv`` authenticates the git fetches ``uv sync`` makes. A token
written inside the address reaches the command line of ``git remote-https``,
which ``ps`` shows to every login on the runner host.

Each case runs the text of a step of the action, unchanged, with a made-up
token. ``uv`` is a stub that makes one ``git fetch`` of a github.com address.
``git`` is a stand-in that records its arguments and then runs the real git, so
git's own config resolution decides what the next command line holds. The HTTPS
transport helper is a stub that records its arguments and the headers git would
send, and fails: nothing reaches the network.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
ACTION_DIR = REPO_ROOT / ".github/actions/setup-python-uv"
TOKEN = "made-up-token-omn21765-0123456789"
BASIC = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
FORBIDDEN = (TOKEN, BASIC, base64.b64encode(TOKEN.encode()).decode())
PACKAGE_URL = "https://github.com/OmniNode-ai/fake-dependency.git"
# Both steps of the action that run ``uv sync`` with the token: the plain
# install, and the shared-env build (which runs scripts/ci/ensure_ci_env.sh).
STEPS = ("Install dependencies", "Prepare shared CI env")


@dataclass(frozen=True)
class Run:
    argv: str
    transport_argv: str
    headers: list[str]
    mirrored_url: str
    output: str


def _step_text(name: str) -> str:
    action = yaml.safe_load((ACTION_DIR / "action.yml").read_text(encoding="utf-8"))
    step = next(s for s in action["runs"]["steps"] if s.get("name") == name)
    run: str = step["run"]
    return run


def _executable(path: Path, body: str) -> None:
    path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def _run_step(
    name: str, tmp_path: Path, extra_env: dict[str, str], global_config: str = ""
) -> Run:
    real_git = shutil.which("git")
    assert real_git is not None
    bin_dir, exec_dir, home = tmp_path / "bin", tmp_path / "exec", tmp_path / "home"
    workspace = tmp_path / "workspace"
    for directory in (bin_dir, exec_dir, home, workspace):
        directory.mkdir()
    (home / ".gitconfig").write_text(global_config, encoding="utf-8")
    argv_log, transport_log = tmp_path / "argv.log", tmp_path / "transport.log"
    header_log, url_log = tmp_path / "headers.log", tmp_path / "url.log"

    _executable(
        bin_dir / "git",
        f'printf "%s\\n" "git $*" >> "{argv_log}"\nexec "{real_git}" "$@"',
    )
    _executable(
        exec_dir / "git-remote-https",
        f'printf "%s\\n" "git-remote-https $*" | tee -a "{argv_log}" >> "{transport_log}"\n'
        f'"{real_git}" config --get-all http.https://github.com/.extraheader'
        f' >> "{header_log}"\n'
        "exit 1",
    )
    _executable(
        bin_dir / "uv",
        'if [[ "${1:-}" == "sync" ]]; then\n'
        f'  git init -q "{tmp_path}/cache"\n'
        f'  git -C "{tmp_path}/cache" fetch -q {PACKAGE_URL} || true\n'
        f'  git ls-remote --get-url https://example.invalid/probe.git > "{url_log}"\n'
        "fi",
    )

    # The files ci_env_digest.py hashes, and the project ensure_ci_env.sh reads.
    for relative in (
        ".github/actions/setup-python-uv/action.yml",
        "scripts/ci/ci_env_digest.py",
        "scripts/ci/ensure_ci_env.sh",
        "pyproject.toml",
        "uv.lock",
    ):
        (workspace / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / relative, workspace / relative)

    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_EXEC_PATH": str(exec_dir),
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_FETCH_TOKEN": TOKEN,
        "GITHUB_ACTION_PATH": str(ACTION_DIR),
        "GITHUB_ENV": str(tmp_path / "github_env"),
        "RUNNER_TEMP": str(tmp_path),
        "CACHE_ENABLED": "true",
        "INSTALL_ARGS": "--frozen",
        "UV_SYNC_ATTEMPTS": "1",
        "UV_SYNC_RETRY_DELAY_SECONDS": "0",
        "OMNI_CI_ENV_ROOT": str(tmp_path / "ci-envs"),
        **extra_env,
    }
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", _step_text(name)],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output

    def read(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""

    return Run(
        argv=read(argv_log),
        transport_argv=read(transport_log),
        headers=read(header_log).splitlines(),
        mirrored_url=read(url_log).strip(),
        output=output,
    )


@pytest.mark.parametrize("step", STEPS)
def test_no_git_command_line_carries_the_token(step: str, tmp_path: Path) -> None:
    run = _run_step(step, tmp_path, {})

    # The fetch happened, so the clean listing below is not an empty one.
    assert PACKAGE_URL in run.transport_argv, run.output
    for secret in FORBIDDEN:
        assert secret not in run.argv


@pytest.mark.parametrize("step", STEPS)
def test_git_still_receives_the_token_as_a_header(step: str, tmp_path: Path) -> None:
    run = _run_step(step, tmp_path, {})

    assert run.headers[-1:] == [f"AUTHORIZATION: basic {BASIC}"], run.output


@pytest.mark.parametrize("step", STEPS)
def test_a_persisted_header_is_reset_not_sent_twice(step: str, tmp_path: Path) -> None:
    """git sends every value of the list; an empty value drops the earlier ones."""
    persisted = '[http "https://github.com/"]\n\textraheader = AUTHORIZATION: basic x\n'

    run = _run_step(step, tmp_path, {}, global_config=persisted)

    assert run.headers == [
        "AUTHORIZATION: basic x",
        "",
        f"AUTHORIZATION: basic {BASIC}",
    ], run.output


@pytest.mark.parametrize("step", STEPS)
def test_job_git_settings_already_in_the_environment_survive(
    step: str, tmp_path: Path
) -> None:
    """The runner's job-started hook hands mirror redirects in as GIT_CONFIG_*."""
    run = _run_step(
        step,
        tmp_path,
        {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "url.https://mirror.invalid/.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://example.invalid/",
        },
    )

    assert run.mirrored_url == "https://mirror.invalid/probe.git", run.output
    assert run.headers[-1:] == [f"AUTHORIZATION: basic {BASIC}"]
