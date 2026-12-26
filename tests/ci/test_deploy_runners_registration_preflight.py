# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Run the rolling entrypoint against recording SSH and registry boundaries.

The cache probe deliberately succeeds: a directory alone cannot establish
that the recreated runner can restore a working registration. No live runner
or credential is used by these execution tests.
"""

from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/deploy-runners.sh"

# OMN-22898 retired the primary host's general pool, so the repository's own compose
# and fleet config declare no `omninode-runner-N` for `--rolling` to roll. The
# roll is exercised in a sandbox copy of the entrypoint whose config and compose
# declare a two-runner general pool; everything else the script reads is the
# repository's own file.
SANDBOX_FLEET_CONFIG = """\
version: "1.0"
github_org: FakeOrg
runner_host: fake-host
runner_group: fake-group
runner_name_prefix: omninode-runner
expected_count: 2
burst_count: 2
hosts:
  - host: fake-host
    arch: amd64
    runner_name_prefix: omninode-runner
    expected_count: 2
    classes: [action]
"""
SANDBOX_COMPOSE = """\
services:
  omninode-runner-1:
    environment:
      RUNNER_TOKEN: ${RUNNER_TOKEN:-}
  omninode-runner-2:
    environment:
      RUNNER_TOKEN: ${RUNNER_TOKEN:-}
"""


def _build_sandbox_repo(tmp_path: Path) -> Path:
    """A repository root whose entrypoint, fleet config and compose are fixtures."""
    sandbox = tmp_path / "repo"
    for relative in (
        "docker/runners/systemd",
        "scripts",
        "config",
    ):
        (sandbox / relative).mkdir(parents=True)
    (sandbox / "scripts/deploy-runners.sh").write_text(SCRIPT.read_text())
    (sandbox / "config/runner_fleet.yaml").write_text(SANDBOX_FLEET_CONFIG)
    (sandbox / "docker/docker-compose.runners.yml").write_text(SANDBOX_COMPOSE)
    (sandbox / "docker/runners/systemd/omnirunners.slice").write_text(
        (ROOT / "docker/runners/systemd/omnirunners.slice").read_text()
    )
    return sandbox


FAKE_TOKEN = "test-registration-handle"


def _stand_in_host_home(env: dict[str, str], tmp_path: Path) -> None:
    """A host home with a store reader that answers, so no test reaches the machine's own store (OMN-24239)."""
    home = tmp_path / "home"
    reader = home / ModelRunnerLabHostTablePolicy().store_reader_home_relative
    reader.parent.mkdir(parents=True)
    reader.write_text("", encoding="utf-8")
    env["HOME"] = str(home)


@pytest.fixture
def boundary(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    env = dict(os.environ)
    env.pop("DEPLOY_RUNNER_TOKEN", None)
    env.pop("RUNNER_TOKEN", None)
    env.update(
        PATH=f"{bindir}:{env['PATH']}",
        RUNNER_TEST_ROOT=str(tmp_path),
        ROLL_ONLINE_MAX_SECONDS="4",
        ROLL_ONLINE_INTERVAL_SECONDS="1",
        ROLL_SKIP_RETRY_PASSES="0",
    )
    programs = {
        "ssh": r"""
            import os, re, subprocess, sys
            from pathlib import Path
            root = Path(os.environ["RUNNER_TEST_ROOT"])
            command = sys.argv[2]
            with (root / "calls").open("a") as log:
                log.write("ssh\n")
            if "systemctl show" in command:
                print(os.environ["RUNNER_TEST_SLICE"])
            elif " config " in command:
                print("    RUNNER_LABELS: test-label\n    GITHUB_ORG_URL: https://github.com/FakeOrg")
            elif "docker inspect" in command:
                print("true")
            elif "docker top" in command:
                print("0")
            elif "status=dead" in command:
                pass  # OMN-21807: the host lists no Dead container
            elif "docker ps" in command:
                print("omninode-runner-2 running")
            elif "--force-recreate" in command:
                command = re.sub(r"cd \S+/\.omnibase/runners", "cd " + str(root), command)
                sys.exit(subprocess.run(["bash", "-c", command], check=False).returncode)
        """,
        "docker": r"""
            import os, sys
            from pathlib import Path
            root = Path(os.environ["RUNNER_TEST_ROOT"])
            if "--force-recreate" in sys.argv:
                if os.environ.get("RUNNER_TOKEN") != "test-registration-handle":
                    print("recreate did not receive the registration handle", file=sys.stderr)
                    sys.exit(1)
                (root / "recreated").write_text(sys.argv[-1])
        """,
        "gh": r"""
            import json, os
            from pathlib import Path
            root = Path(os.environ["RUNNER_TEST_ROOT"])
            status = "online"
            if (root / "recreated").exists():
                polls = root / "polls"
                count = int(polls.read_text()) + 1 if polls.exists() else 1
                polls.write_text(str(count))
                status = "offline" if count < 2 or os.environ.get("RUNNER_TEST_OFFLINE") else "online"
            print(json.dumps({"runners": [{"name": "omninode-runner-2", "status": status,
                                         "busy": bool(os.environ.get("RUNNER_TEST_BUSY"))}]}))
        """,
        "rsync": r"""
            import os
            from pathlib import Path
            with (Path(os.environ["RUNNER_TEST_ROOT"]) / "calls").open("a") as log:
                log.write("rsync\n")
        """,
        # The sandbox root has no project for `uv run --project` to resolve; the
        # runner temp-directory node it would start is not what these tests probe.
        "uv": """
            import sys
            sys.stdin.read()  # the script pipes the request in
            sys.exit(0)
        """,
    }
    for name, body in programs.items():
        program = bindir / name
        program.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body).lstrip())
        program.chmod(0o755)
    # Match the existing slice installation readback without touching systemd.
    values = []
    for line in (
        (ROOT / "docker/runners/systemd/omnirunners.slice").read_text().splitlines()
    ):
        key, _, value = line.partition("=")
        if key in {"MemoryHigh", "MemoryMax", "MemorySwapMax", "CPUWeight"}:
            if value.endswith("G"):
                value = str(int(value[:-1]) * 1024**3)
            elif value.endswith("M"):
                value = str(int(value[:-1]) * 1024**2)
            values.append(f"{key}={value}")
    assert values
    env["RUNNER_TEST_SLICE"] = "\n".join(sorted(values))
    _build_sandbox_repo(tmp_path)
    _stand_in_host_home(env, tmp_path)
    return env, tmp_path


def run_roll(
    env: dict[str, str], *args: str, timeout: int = 30
) -> subprocess.CompletedProcess[str]:
    sandbox = Path(env["RUNNER_TEST_ROOT"]) / "repo"
    return subprocess.run(
        [
            "bash",
            str(sandbox / "scripts/deploy-runners.sh"),
            "--rolling",
            "--only=omninode-runner-2",
            *args,
        ],
        cwd=sandbox,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("token", [None, "", " \t\n"])
def test_missing_token_refuses_before_any_remote_action(
    boundary: tuple[dict[str, str], Path], dry_run: bool, token: str | None
) -> None:
    env, root = boundary
    if token is not None:
        env["DEPLOY_RUNNER_TOKEN"] = token
    result = run_roll(env, *(["--dry-run"] if dry_run else []))
    assert result.returncode != 0, result.stdout + result.stderr
    assert "DEPLOY_RUNNER_TOKEN" in result.stderr
    assert not (root / "calls").exists(), "preflight must precede sync and all SSH"
    assert not (root / "recreated").exists()


@pytest.mark.parametrize("source", ["environment", "file"])
def test_supplied_token_reaches_recreate_and_online_poll(
    boundary: tuple[dict[str, str], Path], source: str
) -> None:
    env, root = boundary
    args = []
    if source == "environment":
        env["DEPLOY_RUNNER_TOKEN"] = FAKE_TOKEN
    else:
        token_file = root / "operator-supplied-token"
        token_file.write_text(FAKE_TOKEN)
        token_file.chmod(0o600)
        args.append(f"--token-file={token_file}")
    result = run_roll(env, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (root / "recreated").read_text() == "omninode-runner-2"
    assert int((root / "polls").read_text()) >= 2
    assert "back online after ~2s" in result.stdout
    assert FAKE_TOKEN not in result.stdout + result.stderr
    for artifact in ("calls", "recreated", "polls"):
        assert FAKE_TOKEN not in (root / artifact).read_text()


def test_whitespace_token_file_blocks_even_with_an_environment_token(
    boundary: tuple[dict[str, str], Path],
) -> None:
    env, root = boundary
    env["DEPLOY_RUNNER_TOKEN"] = FAKE_TOKEN
    token_file = root / "operator-supplied-token"
    token_file.write_text(" \t\n")
    result = run_roll(env, f"--token-file={token_file}")
    assert result.returncode != 0
    assert "DEPLOY_RUNNER_TOKEN" in result.stderr
    assert not (root / "calls").exists()


def test_supplied_token_dry_run_never_recreates(
    boundary: tuple[dict[str, str], Path],
) -> None:
    env, root = boundary
    env["DEPLOY_RUNNER_TOKEN"] = FAKE_TOKEN
    result = run_roll(env, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--force-recreate" in result.stdout
    assert not (root / "recreated").exists()
    assert FAKE_TOKEN not in result.stdout + result.stderr


def test_supplied_token_does_not_override_busy_check(
    boundary: tuple[dict[str, str], Path],
) -> None:
    env, root = boundary
    env.update(DEPLOY_RUNNER_TOKEN=FAKE_TOKEN, RUNNER_TEST_BUSY="1")
    result = run_roll(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Still busy" in result.stderr
    assert not (root / "recreated").exists()


def test_runner_that_stays_offline_halts_after_recreate(
    boundary: tuple[dict[str, str], Path],
) -> None:
    env, root = boundary
    env.update(DEPLOY_RUNNER_TOKEN=FAKE_TOKEN, RUNNER_TEST_OFFLINE="1")
    result = run_roll(env)
    assert result.returncode != 0
    assert (root / "recreated").read_text() == "omninode-runner-2"
    assert "HALTED at omninode-runner-2" in result.stderr


def test_production_online_window_is_240_seconds() -> None:
    assert (
        'ROLL_ONLINE_MAX_SECONDS="${ROLL_ONLINE_MAX_SECONDS:-240}"'
        in SCRIPT.read_text()
    )


@pytest.mark.live_contact(
    "tests/ci/fixtures/rolling_runner_registration_preflight.json"
)
@pytest.mark.parametrize("mode", ["normal", "dry-run"])
def test_replay_actual_tokenless_cli_refusal(
    recorded_response: dict[str, object], mode: str
) -> None:
    """Replay captured, unstubbed preflight failures; no live registration claim."""
    responses = recorded_response["responses"]
    assert isinstance(responses, dict)
    response = responses[mode]
    assert response["returncode"] == 1
    assert response["sync_started"] is False
    assert response["recreate_started"] is False
    assert "DEPLOY_RUNNER_TOKEN" in response["stderr"]
    assert "before recreating any container" in response["stderr"]
    assert ("--dry-run" in response["command"]) == (mode == "dry-run")
