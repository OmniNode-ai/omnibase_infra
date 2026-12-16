# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27641 -- row_sink publishes exactly one ledger row per build_pushed/push_attest outcome."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent.agent import JOB_READING
from deploy_agent.executor import load_dev_boot_guard
from deploy_agent.lab_overlay import LabOverlayApplier

_RUNTIME = load_dev_boot_guard(
    "nodes.node_lab_shadow_roll_effect.runtime_lab_shadow_roll"
)
_RUNTIME.load_siblings()
LabShadowRollRuntime = _RUNTIME.LabShadowRollRuntime

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
SHA = "0a1b2c3d" + "e" * 32
STAMP = "20261215T150000Z"
TAG = f"{STAMP}-{SHA[:8]}"
PREFIX = "merge-builds"
SOURCE = "lane-b-runtime:latest"
SOURCES = f"lane-a=lane-a-runtime:latest, lane-b={SOURCE}"
DIGEST = "sha256:" + "a" * 64
PROVENANCE = {
    "build_time": "2026-12-15T15:00:00Z",
    "infra_vcs_ref": SHA,
    "per_repo_vcs_provenance": {
        "siblings": {"omnimarket": {"vcs_ref": "f" * 40, "vcs_dirty": False}}
    },
}
CID = "cid-1"


class SyncPool:
    """Runs a submitted call at once, so the test reads the result on its own thread."""

    def submit(self, fn: Any, *args: Any) -> None:
        fn(*args)

    def shutdown(self, wait: bool = False) -> None:
        return None


def _parse_row(row: str) -> dict[str, str]:
    """Parse a pipe-delimited ledger row into a dict of key=value cells."""
    cells: dict[str, str] = {}
    for part in row.split(" | "):
        if "=" in part:
            k, v = part.split("=", 1)
            cells[k.strip()] = v.strip()
    return cells


def _make_runner(
    fail_cmd: list[str] | None = None,
    fail_stderr: str = "boom",
) -> Any:
    """Return a fake_runner that scripts argv-based responses, optionally failing one step."""
    pushed = False

    def fake_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal pushed
        argv = list(argv)

        if fail_cmd and argv[: len(fail_cmd)] == fail_cmd:
            return subprocess.CompletedProcess(argv, 1, "", fail_stderr)

        if argv[:2] == ["docker", "push"]:
            pushed = True
            return subprocess.CompletedProcess(argv, 0, "", "")

        if argv[0] == "docker" and argv[1] == "tag":
            return subprocess.CompletedProcess(argv, 0, "", "")

        if argv[0] == "docker" and argv[1] == "run":
            return subprocess.CompletedProcess(argv, 0, json.dumps(PROVENANCE), "")

        if argv[:3] == ["docker", "build", "-f"]:
            return subprocess.CompletedProcess(argv, 0, "", "")

        if argv[0] == "git" and argv[1] == "rev-parse":
            return subprocess.CompletedProcess(argv, 0, SHA + "\n", "")

        if argv[0] == "git" and argv[1] == "archive":
            return subprocess.CompletedProcess(argv, 0, "", "")

        if argv[0] == "tar":
            return subprocess.CompletedProcess(argv, 0, "", "")

        if argv[0] == "curl":
            if not pushed:
                return subprocess.CompletedProcess(argv, 22, "", "404")
            out = f"HTTP/1.1 200 OK\r\nDocker-Content-Digest: {DIGEST}\r\n"
            return subprocess.CompletedProcess(argv, 0, out, "")

        return subprocess.CompletedProcess(argv, 0, "", "")

    return fake_runner


def _make_applier(
    tmp_path: Path,
    fail_cmd: list[str] | None = None,
    fail_stderr: str = "boom",
) -> LabOverlayApplier:
    runner = _make_runner(fail_cmd, fail_stderr)
    return LabOverlayApplier(
        state_dir=tmp_path / "state",
        repo_dir=tmp_path / "repo",
        overlay_source_dir=tmp_path / "overlay",
        env={},
        runner=runner,
    )


def _runtime(
    tmp_path: Path,
    row_sink: Any,
    env: dict[str, str] | None = None,
    fail_cmd: list[str] | None = None,
    fail_stderr: str = "boom",
) -> Any:
    applier = _make_applier(tmp_path, fail_cmd, fail_stderr)
    if env is None:
        env = {
            "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX": PREFIX,
            "DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES": SOURCES,
        }
    runtime = LabShadowRollRuntime(
        lambda: applier,
        state_dir=tmp_path,
        repo_root=REPO_ROOT,
        env=env,
        queue=SimpleNamespace(handle=lambda r: None, shutdown=lambda: None),
        row_sink=row_sink,
    )
    runtime._attest_pool = SyncPool()
    runtime.applier = applier
    return runtime


def _agent(runtime: Any, sha: str = SHA) -> Any:
    return SimpleNamespace(
        _current_git_sha=sha,
        _lab_overlay_applier=lambda: runtime.applier,
    )


def _cmd(pinned: dict[str, str] | None = None) -> Any:
    return SimpleNamespace(
        correlation_id=CID,
        pinned_images=pinned,
        runtime_lane="lane-b",
    )


# ---------------------------------------------------------------------------
# 1. Each step failure produces result=failed with the correct step name
# ---------------------------------------------------------------------------

FAIL_STEPS = [
    (["docker", "tag"], "tag"),
    (["docker", "run"], "provenance"),
    (["docker", "build", "-f", "docker/Dockerfile.migrate"], "migrate-build"),
    (["git", "fetch"], "overlay-archive"),
    (["docker", "build", "-f", "docker/onex-api/Dockerfile"], "api-build"),
    (["curl"], "attest"),
]


@pytest.mark.parametrize(
    ("fail_cmd", "expected_step"),
    FAIL_STEPS,
    ids=[s for _, s in FAIL_STEPS],
)
def test_step_failure_emits_failed_row(
    tmp_path: Path,
    fail_cmd: list[str],
    expected_step: str,
) -> None:
    rows: list[str] = []
    runtime = _runtime(
        tmp_path,
        row_sink=rows.append,
        fail_cmd=fail_cmd,
        fail_stderr=f"boom {expected_step}",
    )
    agent = _agent(runtime)
    cmd = _cmd()

    runtime.build_pushed(agent, cmd)

    assert len(rows) == 1
    cells = _parse_row(rows[0])
    assert cells["result"] == "failed"
    assert cells["step"] == expected_step
    assert "boom" in cells["error"]
    assert cells["job"] == CID


# ---------------------------------------------------------------------------
# 2. Missing DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX -> result=failed step=settings
# ---------------------------------------------------------------------------


def test_missing_prefix_emits_failed_settings_row(tmp_path: Path) -> None:
    rows: list[str] = []
    env = {"DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES": SOURCES}
    runtime = _runtime(tmp_path, row_sink=rows.append, env=env)
    agent = _agent(runtime)
    cmd = _cmd()

    runtime.build_pushed(agent, cmd)

    assert len(rows) == 1
    cells = _parse_row(rows[0])
    assert cells["result"] == "failed"
    assert cells["step"] == "settings"
    assert cells["job"] == CID


# ---------------------------------------------------------------------------
# 3. Long error (500 chars) -> error cell is at most 200 characters
# ---------------------------------------------------------------------------


def test_long_error_is_truncated_to_200_chars(tmp_path: Path) -> None:
    rows: list[str] = []
    long_stderr = "x" * 500
    runtime = _runtime(
        tmp_path,
        row_sink=rows.append,
        fail_cmd=["docker", "tag"],
        fail_stderr=long_stderr,
    )
    agent = _agent(runtime)
    cmd = _cmd()

    runtime.build_pushed(agent, cmd)

    assert len(rows) == 1
    cells = _parse_row(rows[0])
    assert cells["result"] == "failed"
    assert len(cells["error"]) <= 200


# ---------------------------------------------------------------------------
# 4. Skipped outcomes
# ---------------------------------------------------------------------------


def test_unnamed_lane_skips_with_no_source_image(tmp_path: Path) -> None:
    rows: list[str] = []
    runtime = _runtime(tmp_path, row_sink=rows.append)
    agent = _agent(runtime)
    cmd = _cmd()
    cmd.runtime_lane = "prod"

    runtime.build_pushed(agent, cmd)

    assert len(rows) == 1
    cells = _parse_row(rows[0])
    assert cells["result"] == "skipped"
    assert cells["reason"] == "no-source-image"
    assert cells["job"] == CID


def test_overlay_off_skips_with_overlay_off(tmp_path: Path) -> None:
    rows: list[str] = []
    env = {
        "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX": PREFIX,
        "DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES": SOURCES,
        "DEPLOY_AGENT_LAB_OVERLAY": "off",
    }
    runtime = _runtime(tmp_path, row_sink=rows.append, env=env)
    agent = _agent(runtime)
    cmd = _cmd()

    runtime.build_pushed(agent, cmd)

    assert len(rows) == 1
    cells = _parse_row(rows[0])
    assert cells["result"] == "skipped"
    assert cells["reason"] == "overlay-off"
    assert cells["job"] == CID


def test_short_sha_skips_with_sha_not_40_chars(tmp_path: Path) -> None:
    rows: list[str] = []
    runtime = _runtime(tmp_path, row_sink=rows.append)
    agent = _agent(runtime, sha="a" * 39)
    cmd = _cmd()

    runtime.build_pushed(agent, cmd)

    assert len(rows) == 1
    cells = _parse_row(rows[0])
    assert cells["result"] == "skipped"
    assert cells["reason"] == "sha-not-40-chars"
    assert cells["job"] == CID


def test_pinned_images_skips_with_pinned_restore(tmp_path: Path) -> None:
    rows: list[str] = []
    runtime = _runtime(tmp_path, row_sink=rows.append)
    agent = _agent(runtime)
    cmd = _cmd(pinned={"a": "b"})

    runtime.build_pushed(agent, cmd)

    assert len(rows) == 1
    cells = _parse_row(rows[0])
    assert cells["result"] == "skipped"
    assert cells["reason"] == "pinned-restore"
    assert cells["job"] == CID


# ---------------------------------------------------------------------------
# 5. Happy path -> result=pushed with tag and digests
# ---------------------------------------------------------------------------


def test_happy_path_emits_pushed_row(tmp_path: Path) -> None:
    rows: list[str] = []
    runtime = _runtime(tmp_path, row_sink=rows.append)
    agent = _agent(runtime)
    cmd = _cmd()

    runtime.build_pushed(agent, cmd)

    assert len(rows) == 1
    cells = _parse_row(rows[0])
    assert cells["result"] == "pushed"
    assert cells["tag"].endswith(f"-{SHA[:8]}")
    assert cells["job"] == CID
    digests = cells["digests"]
    assert "omninode-runtime" in digests
    assert "infra-migrate" in digests
    assert "onex-api" in digests


# ---------------------------------------------------------------------------
# 6. The job's reading reads the job against its push state and the registry
# ---------------------------------------------------------------------------


def _reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: dict[str, str] | None
) -> tuple[str, bool]:
    """Read one merge build job against ``state``; returns the row it wrote and whether it asked."""
    reading = load_dev_boot_guard(JOB_READING)
    out = tmp_path / "rows.txt"
    script = tmp_path / "append.sh"
    script.write_text(f'#!/bin/sh\ncat >> "{out}"\n', encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("ONEX_LEDGER_BUS_APPEND_COMMAND", str(script))
    monkeypatch.setenv("ONEX_LEDGER_HOST_NAME", "h")
    cid = uuid4()
    if state is not None:
        directory = tmp_path / "merge-build-push"
        directory.mkdir()
        record = {
            "started_at": 0.0,
            "registry": "reg:1",
            "repository": f"{PREFIX}/omninode-runtime",
        }
        (directory / f"{cid}.json").write_text(json.dumps({**record, **state}))
    asked: list[list[str]] = []
    found = state is not None and state.get("found") == "yes"

    def head(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        asked.append(list(argv))
        if found:
            return subprocess.CompletedProcess(
                argv, 0, f"HTTP/1.1 200 OK\r\nDocker-Content-Digest: {DIGEST}\r\n", ""
            )
        return subprocess.CompletedProcess(argv, 22, "", "404")

    request = reading.request_module.ModelDeployJobReadingRequest(
        correlation_id=cid,
        runtime_lane="lane-b",
        scope="runtime",
        job_outcome="success",
        published_at=datetime.now(UTC),
    )
    settings = reading.load_settings(agent_mod)
    reading.read_merge_build(request, settings, tmp_path, head)
    return (out.read_text() if out.exists() else ""), bool(asked)


def test_a_merge_build_job_with_no_push_state_reads_not_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row, _ = _reading(tmp_path, monkeypatch, None)

    assert "verdict=NOT_WORKING" in row
    assert "reason=no-tag-pushed" in row
    assert "alarm=merge-build-no-tag-pushed" in row
    assert "verdict=WORKING" not in row


def test_a_pushed_tag_the_registry_finds_reads_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row, asked = _reading(
        tmp_path, monkeypatch, {"result": "pushed", "tag": TAG, "found": "yes"}
    )

    assert asked
    assert "verdict=WORKING" in row


def test_a_pushed_tag_the_registry_misses_reads_not_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row, asked = _reading(tmp_path, monkeypatch, {"result": "pushed", "tag": TAG})

    assert asked
    assert "verdict=NOT_WORKING" in row
    assert "reason=no-tag-pushed" in row


def test_a_failed_push_reads_not_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row, asked = _reading(tmp_path, monkeypatch, {"result": "failed", "tag": TAG})

    assert not asked
    assert "reason=no-tag-pushed" in row


def test_the_state_marks_only_a_merge_build(tmp_path: Path) -> None:
    """A lane the host names no image for leaves a row but no state, so it is no merge build."""
    rows: list[str] = []
    runtime = _runtime(tmp_path, row_sink=rows.append)
    cmd = _cmd()
    cmd.runtime_lane = "prod"
    runtime.build_pushed(_agent(runtime), cmd)
    assert not (tmp_path / "merge-build-push" / f"{CID}.json").exists()

    runtime = _runtime(tmp_path, row_sink=rows.append)
    runtime.build_pushed(_agent(runtime), _cmd())
    state = json.loads((tmp_path / "merge-build-push" / f"{CID}.json").read_text())
    assert state["result"] == "pushed"
    assert state["repository"] == f"{PREFIX}/omninode-runtime"
