# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The ``--ephemeral`` stand-up counts a finished one-job runner as success (OMN-28147).

A throwaway runner is deregistered by GitHub once its job ends, so the registry
never reads it ``online`` again. The shipped script runs here against stub
``gh``/``ssh``/``docker``: no runner, host or token is touched.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/deploy-runners.sh"
ENTRYPOINT = ROOT / "docker/runners/entrypoint.sh"
MARKER = "[entrypoint] Ephemeral runner finished (exit 0)"
SLICE = ROOT / "docker/runners/systemd/pools/hp051-omnibase-ci-runner/omnirunners.slice"
NAMES = tuple(f"hp051-omnibase-ci-runner-eph-{n}" for n in (1, 2))

# ssh runs only the container-state read for real (against the stub docker).
SSH = r"""#!/bin/sh
for last; do :; done
case "$last" in
  'systemctl show'*) printf '%s\n' "$SLICE_LIVE" ;;
  *'docker inspect'*)
    [ -z "$SSH_STATE_READ_FAILS" ] || exit 255
    # A function, not PATH: the script's own preamble prepends /usr/local/bin.
    exec sh -c "docker() { \"$STUB_BIN/docker\" \"\$@\"; }; $last" ;;
  *'printf %s "$HOME"'*) printf /srv/runner ;;
  *) cat >/dev/null ;;
esac
"""
DOCKER = r"""#!/bin/sh
case "$1" in
  inspect) echo "$RUNNER_STATE" ;;
  logs) echo "$RUNNER_LOG" ;;
  *) exit 64 ;;
esac
"""
UV = r"""#!/bin/sh
while [ "$1" != python ]; do shift; done
shift
case "$*" in *run_node_by_name*) cat >/dev/null; exit 0 ;; esac
case "$*" in
  *runtime_runner_ephemeral_completion*)
    # Every poll of one run asks the same question of the same stubs: run the
    # real module once and replay it, so 20 polls do not pay 20 imports.
    [ -f "$READ_CACHE" ] || "$TEST_PYTHON" "$@" >"$READ_CACHE" || exit 1
    exec cat "$READ_CACHE" ;;
esac
exec "$TEST_PYTHON" "$@"
"""
QUIET = "#!/bin/sh\nexit 0\n"
GH = "#!/bin/sh\necho '{\"runners\": []}'\n"


def _slice_live() -> str:
    """What ``systemctl show`` reads back for the pool's own slice file."""
    units = {"G": 1024**3, "M": 1024**2}
    keys = ("MemoryHigh", "MemoryMax", "MemorySwapMax", "CPUWeight")
    lines = []
    for line in SLICE.read_text().splitlines():
        key, _, value = line.partition("=")
        if key in keys:
            if value[-1] in units:
                value = str(int(value[:-1]) * units[value[-1]])
            lines.append(f"{key}={value}")
    return "\n".join(lines)


def _stand_up(
    tmp_path: Path, *, state: str, log: str, read_fails: bool = False
) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {"ssh": SSH, "docker": DOCKER, "uv": UV, "gh": GH}
    stubs |= {"rsync": QUIET, "sleep": QUIET}
    for name, body in stubs.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    token = tmp_path / "token"
    token.write_text("fixture-token\n")
    return subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--host=h051",
            "--pool=hp051-omnibase-ci-runner",
            "--ephemeral",
            "--skip-build",
            "--limit=2",
            f"--token-file={token}",
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "STUB_BIN": str(bin_dir),
            "PYTHONPATH": str(ROOT / "src"),
            "RUNNER_FLEET_CONFIG_PATH": str(ROOT / "config/runner_fleet.yaml"),
            "ONEX_STATE_DIR": str(tmp_path / "state"),
            "TEST_PYTHON": sys.executable,
            "SLICE_LIVE": _slice_live(),
            "RUNNER_STATE": state,
            "READ_CACHE": str(tmp_path / "read-cache"),
            "RUNNER_LOG": log,
            "SSH_STATE_READ_FAILS": "1" if read_fails else "",
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_registered_runners_that_exited_0_are_success(tmp_path: Path) -> None:
    result = _stand_up(tmp_path, state="exited 0", log=MARKER)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Not online after" not in result.stderr


@pytest.mark.parametrize(
    ("state", "log", "read_fails"),
    [
        ("exited 1", MARKER, False),
        ("exited 0", "[entrypoint] Shutdown requested", False),
        ("running 0", "[entrypoint] Starting runner", False),
        ("exited 0", MARKER, True),
    ],
    ids=["failed", "never-finished-a-job", "still-offline", "state-unreadable"],
)
def test_anything_else_still_fails_the_stand_up(
    tmp_path: Path, state: str, log: str, read_fails: bool
) -> None:
    result = _stand_up(tmp_path, state=state, log=log, read_fails=read_fails)
    assert result.returncode != 0, result.stdout + result.stderr
    assert f"Not online after 300s: {' '.join(NAMES)}" in result.stderr


def test_the_entrypoint_still_prints_the_line_the_stand_up_reads() -> None:
    assert "Ephemeral runner finished (exit ${exit_code})" in ENTRYPOINT.read_text()
