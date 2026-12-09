# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-19034 — the census gate refuses a non-zero drift count, end to end.

These cases drive the shipped checker and reporter as processes, over inputs
the test writes itself. They import nothing from the census helpers, so they
run unchanged against the tree the drift-count assertion first merged in and
against every tree since: the evidence verifier replays a bound check at that
merged fix, and a check that needs a later symbol cannot be replayed there.

The sibling OMN-18949 suites cover the same rules at function level; this file
is the replayable form of AC-1 to AC-4.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts"
CHECKER = SCRIPTS / "check_lane_census_drift.py"
REPORTER = REPO_ROOT / "deploy" / "maintenance" / "omninode-system-slack-report.sh"

pytestmark = pytest.mark.unit

_EMITTED = "2026-09-18T06:55:01.971641+00:00"


def _manifest(path: Path) -> Path:
    """A manifest that declares one container, plus a stub per generator-mapped lane."""
    sys.path.insert(0, str(SCRIPTS))
    from generate_claude_lane_block import _LANE_BOUNDARY, _LANE_PORT_MAP

    lanes: dict[str, object] = {
        lane: {"optional": True, "services": []}
        for lane in sorted(set(_LANE_PORT_MAP) | set(_LANE_BOUNDARY))
    }
    lanes["dev"] = {
        "compose_project": "omnibase-infra-x",
        "services": [{"name": "omninode-runtime", "kind": "service", "replicas": 1}],
    }
    path.write_text(yaml.safe_dump({"schema_version": "1.0.0", "lanes": lanes}))
    return path


def _snapshot(
    path: Path,
    *,
    emitted: str = _EMITTED,
    lanes_checked: list[str],
    findings: list[dict[str, str]],
) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "emitted_at": emitted,
                "lanes_checked": lanes_checked,
                "drift_count": len(findings),
                "findings": findings,
            }
        )
    )
    return path


def _check(manifest: Path, snapshot: Path) -> subprocess.CompletedProcess[str]:
    # The checker reports a nonzero drift count as advisory when Actions sets
    # GITHUB_EVENT_NAME=pull_request (OMN-17427). These cases assert the
    # enforcing mode (push and workflow_dispatch), so they pin the event.
    env = {**os.environ, "GITHUB_EVENT_NAME": "push"}
    return subprocess.run(
        [
            sys.executable,
            str(CHECKER),
            "--manifest",
            str(manifest),
            "--snapshot",
            str(snapshot),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )


def _kinds(proc: subprocess.CompletedProcess[str]) -> list[str]:
    return [f["kind"] for f in json.loads(proc.stdout)["findings"]]


def test_drift_count_gate_refuses_one_item_and_keeps_the_other_two_behaviours(
    tmp_path: Path,
) -> None:
    """AC-1, AC-2 and AC-3 in one replayable case.

    One check carries the three, because AC-2 and AC-3 describe behaviour the
    pre-fix gate already had; only AC-1 is red there, and a check bound to AC-2
    or AC-3 alone could never fail against that gate. Here the first assertion
    is the one that does, and the other two prove the new rule is additive and
    the gate is not simply always red.
    """
    manifest = _manifest(tmp_path / "lane-manifest.yaml")
    unknown = {"lane": "dev", "kind": "unexpected_container", "container": "stray"}

    # AC-1: one live drift item refuses, and the row is the drift-count row.
    one = _check(
        manifest,
        _snapshot(tmp_path / "one.json", lanes_checked=["dev"], findings=[unknown]),
    )
    assert one.returncode != 0
    assert "nonzero_drift_count" in _kinds(one)

    # AC-2: drift count 0 with a manifest contradiction still refuses, for the
    # consistency reason alone and with no drift-count row.
    mismatch = _check(
        manifest,
        _snapshot(
            tmp_path / "mismatch.json",
            lanes_checked=["dev", "retired-lane"],
            findings=[],
        ),
    )
    assert mismatch.returncode != 0
    assert "snapshot_lane_unknown" in _kinds(mismatch)
    assert "nonzero_drift_count" not in _kinds(mismatch)

    # AC-3: a clean pair still passes.
    clean = _check(
        manifest,
        _snapshot(tmp_path / "clean.json", lanes_checked=["dev"], findings=[]),
    )
    assert clean.returncode == 0, clean.stdout + clean.stderr


def _stage_reporter(tmp_path: Path) -> Path:
    """Copy the reporter with a stub PATH and its /data paths moved into tmp_path."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "flock").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "timeout").write_text('#!/usr/bin/env bash\nshift\nexec "$@"\n')
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    lines = REPORTER.read_text().splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.startswith("PATH="):
            lines.insert(index + 1, f'PATH="{bin_dir}:$PATH"\n')
            break
    else:
        raise AssertionError("no PATH assignment found in the reporter")
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    text = "".join(lines).replace("/data/maintenance", str(sandbox))
    text = text.replace(
        "/run/omninode-system-slack-report.lock", str(tmp_path / "lock")
    )
    staged = tmp_path / "staged-report.sh"
    staged.write_text(text)
    return staged


def test_live_drift_reaches_the_channel_as_critical_naming_the_lane_and_remedy(
    tmp_path: Path,
) -> None:
    """AC-4: a fresh snapshot carrying findings reaches the issues list.

    The census probe reads OMNINODE_CENSUS_LIVE_SNAPSHOT, the census the host
    writes, and must neither report "the timer may have stopped" for a fresh
    snapshot nor grade its drift below CRITICAL.
    """
    import datetime as dt

    manifest = _manifest(tmp_path / "lane-manifest.yaml")
    snapshot = _snapshot(
        tmp_path / "live-census.json",
        emitted=dt.datetime.now(dt.UTC).isoformat(),
        lanes_checked=["dev"],
        findings=[
            {"lane": "dev", "kind": "unexpected_container", "container": "stray-a"},
            {"lane": "dev", "kind": "unexpected_container", "container": "stray-b"},
        ],
    )
    env = dict(os.environ)
    env.update(
        {
            "OMNINODE_ALERT_ENV_FILE": str(tmp_path / "absent.env"),
            "OMNINODE_ALERT_STATE_DIR": str(tmp_path / "sandbox" / "state"),
            "OMNINODE_ALERT_LOG_DIR": str(tmp_path / "sandbox" / "logs"),
            "OMNINODE_ALERT_LOCK_FILE": str(tmp_path / "lock"),
            "SLACK_BOT_TOKEN": "unused-in-dry-run",
            "SLACK_CHANNEL_ID": "C-TEST",
            "OMNINODE_CI_PROBE_ENABLED": "0",
            "OMNINODE_RUNNER_TREE_CHECK_ENABLED": "0",
            "OMNINODE_FLEET_PROBE_ENABLED": "0",
            "OMNINODE_CENSUS_PROBE_ENABLED": "1",
            "OMNINODE_CENSUS_MANIFEST": str(manifest),
            "OMNINODE_CENSUS_CHECKER": str(CHECKER),
            "OMNINODE_CENSUS_PYTHON": sys.executable,
            "OMNINODE_CENSUS_LIVE_SNAPSHOT": str(snapshot),
            # The reporter runs the checker with this environment: pin the
            # enforcing event and a home the runner's account does not own.
            "GITHUB_EVENT_NAME": "push",
            "HOME": str(tmp_path),
        }
    )
    staged = _stage_reporter(tmp_path)
    proc = subprocess.run(
        ["bash", str(staged), "--mode", "dry-run"],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    report = proc.stdout
    if not report.strip():
        logs = sorted((tmp_path / "sandbox" / "logs").glob("*.log"))
        report = logs[-1].read_text() if logs else ""
    assert report.strip(), (
        f"no report: rc={proc.returncode} stderr={proc.stderr[-2000:]}"
    )
    assert "*Lane census*" in report
    section = report.split("*Lane census*", 1)[1].split("*Active issues*", 1)[0]
    assert "timer may have stopped" not in section
    assert "2 drift item(s)" in section and "dev" in section
    assert "declare it in the lane manifest" in section
    issues = report.split("*Active issues*", 1)[1]
    assert "census" in issues and "CRITICAL" in issues
