# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The job-started hook refuses a public repository's job (OMN-28212).

A self-hosted runner can reach copies of private repositories, so no job of a
public repository may start on one. The block is run from the hook file itself,
in bash, against the event payloads GitHub writes; the last two tests run the
whole hook against a workspace that must survive a refusal.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK = REPO_ROOT / "docker" / "runners" / "runner-job-started.sh"
REPO = "OmniNode-ai/example"

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("jq") is None, reason="jq is on every runner"),
]

_EVENTS: dict[str, dict[str, object]] = {
    "push": {"ref": "refs/heads/dev"},
    "schedule": {"schedule": "0 * * * *"},
    "merge_group": {"merge_group": {"head_sha": "a"}},
    "workflow_dispatch": {"inputs": {}},
    "same_repository_pull_request": {
        "pull_request": {
            "head": {"repo": {"full_name": REPO}},
            "base": {"repo": {"full_name": REPO}},
        }
    },
}


def _payload(event: str, **repository: object) -> dict[str, object]:
    return {**_EVENTS[event], "repository": {"full_name": REPO, **repository}}


def _block() -> str:
    found = re.search(
        r"^# >>> fork refusal.*?^# <<< fork refusal",
        HOOK.read_text(encoding="utf-8"),
        re.DOTALL | re.MULTILINE,
    )
    assert found is not None
    return found.group(0)


def _run_block(tmp_path: Path, payload: str | None) -> subprocess.CompletedProcess[str]:
    event = tmp_path / "event.json"
    if payload is not None:
        event.write_text(payload, encoding="utf-8")
    return subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{_block()}\n"],
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_REF": "refs/heads/dev",
        },
    )


@pytest.mark.parametrize("event", sorted(_EVENTS))
def test_failing_control_a_public_repository_job_is_refused(
    tmp_path: Path, event: str
) -> None:
    done = _run_block(
        tmp_path,
        json.dumps(_payload(event, private=False, visibility="public")),
    )
    assert done.returncode == 1
    assert "a public repository, OMN-28212" in done.stdout


@pytest.mark.parametrize("event", sorted(_EVENTS))
def test_a_private_repository_job_passes(tmp_path: Path, event: str) -> None:
    done = _run_block(
        tmp_path,
        json.dumps(_payload(event, private=True, visibility="private")),
    )
    assert (done.returncode, done.stdout) == (0, "")


@pytest.mark.parametrize(
    "payload",
    [None, "not json", json.dumps({"repository": {"full_name": REPO}})],
    ids=["missing", "unreadable", "no_visibility"],
)
def test_a_payload_that_does_not_say_public_does_not_fail_the_job(
    tmp_path: Path, payload: str | None
) -> None:
    assert _run_block(tmp_path, payload).returncode == 0


def _has_gnu_realpath_m() -> bool:
    try:
        result = subprocess.run(
            ["realpath", "-m", "."], capture_output=True, check=False, timeout=5
        )
    except OSError:
        return False
    return result.returncode == 0


needs_gnu_realpath = pytest.mark.skipif(
    not _has_gnu_realpath_m(), reason="the hook needs GNU `realpath -m`"
)


def _run_hook(
    tmp_path: Path, *, private: bool
) -> tuple[subprocess.CompletedProcess[str], Path]:
    home = tmp_path / "runner"
    workspace = home / "_work" / "example" / "example"
    workspace.mkdir(parents=True)
    left_behind = workspace / "left-behind"
    left_behind.write_text("earlier job\n", encoding="utf-8")
    event = tmp_path / "event.json"
    event.write_text(json.dumps(_payload("push", private=private)), encoding="utf-8")
    done = subprocess.run(
        ["bash", str(HOOK)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "RUNNER_HOME": str(home),
            "GITHUB_WORKSPACE": str(workspace),
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_REF": "refs/heads/dev",
            "RUNNER_DISK_ADMISSION_MIN_FREE_GB": "0",
            "OMNI_GIT_MIRROR_DISABLE": "1",
        },
    )
    return done, left_behind


@needs_gnu_realpath
def test_failing_control_the_whole_hook_leaves_a_public_job_untouched(
    tmp_path: Path,
) -> None:
    done, left_behind = _run_hook(tmp_path, private=False)
    assert done.returncode == 1
    assert "a public repository, OMN-28212" in done.stdout
    assert left_behind.exists()


@needs_gnu_realpath
def test_the_whole_hook_still_runs_a_private_job(tmp_path: Path) -> None:
    done, left_behind = _run_hook(tmp_path, private=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert not left_behind.exists()
