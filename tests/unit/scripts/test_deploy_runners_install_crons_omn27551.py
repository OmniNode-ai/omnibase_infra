# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27551: ``deploy-runners.sh --install-crons`` installs the host crons and touches nothing else.

The ``runner-host-config-drift`` cron (OMN-26105) is the one setup that rolls every secondary pool onto a merged
Compose change, but only the full primary deploy installed it, and that deploy needs a registration token and
recreates the fleet. No host carried the cron, so the store mounts of omnibase_infra#6712 never reached a running
runner. The mode runs the shipped installer function alone: no token, no container, no image, no rsync.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/deploy-runners.sh"

FAKE_TOOL = r"""#!/bin/bash
tool="$(basename "$0")"
if [[ "$tool" == crontab ]]; then
    if [[ "${1:-}" == "-l" ]]; then cat "$TMP_CRONTAB" 2>/dev/null; exit 0; fi
    cat > "$TMP_CRONTAB"; exit 0
fi
echo "$tool $*" >> "$TMP_CALLS"
exit 0
"""


def run_mode(
    tmp_path: Path, *flags: str
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("crontab", "ssh", "rsync", "docker", "gh", "sudo", "uv"):
        tool = bindir / name
        tool.write_text(FAKE_TOOL)
        tool.chmod(0o755)
    crontab = tmp_path / "crontab.txt"
    crontab.write_text("0 0 * * * keep-me\n")
    calls = tmp_path / "calls.txt"
    fixture_root = tmp_path / "repo"
    (fixture_root / "scripts").mkdir(parents=True)
    for name in ("config", "docker", "src"):
        (fixture_root / name).symlink_to(ROOT / name, target_is_directory=True)
    harness = fixture_root / "scripts/deploy-runners.sh"
    harness.write_text(SCRIPT.read_text())
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "TMP_CRONTAB": str(crontab),
        "TMP_CALLS": str(calls),
    }
    result = subprocess.run(
        ["bash", str(harness), *flags],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return result, crontab, calls


def test_install_crons_installs_the_config_drift_cron_and_nothing_else(
    tmp_path,
) -> None:
    result, crontab, calls = run_mode(tmp_path, "--install-crons")
    assert result.returncode == 0, result.stdout + result.stderr
    text = crontab.read_text()
    assert "# runner-host-config-drift" in text
    assert "keep-me" in text
    assert not calls.exists(), calls.read_text()


def test_install_crons_dry_run_writes_no_crontab(tmp_path) -> None:
    """Control: the crontab write comes from the mode, not from the harness."""
    result, crontab, _ = run_mode(tmp_path, "--install-crons", "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert crontab.read_text() == "0 0 * * * keep-me\n"


def test_install_crons_name_uv_by_its_full_path(tmp_path) -> None:
    """OMN-28172: cron runs with PATH=/usr/bin:/bin, where a user's uv is not found, so every line that said ``uv run``
    failed at once and the runner pools kept their old settings. Each line names the uv the installer found."""
    result, crontab, _ = run_mode(tmp_path, "--install-crons")
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [
        line
        for line in crontab.read_text().splitlines()
        if "# runner-host-" in line and " run python " in line
    ]
    assert len(lines) == 4, lines
    uv = tmp_path / "bin" / "uv"
    for line in lines:
        assert f"{uv} run python " in line, line
        assert " uv run " not in line, line
        assert "(uv run " not in line, line
