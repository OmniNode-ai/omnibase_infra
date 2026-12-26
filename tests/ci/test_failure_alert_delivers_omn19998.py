# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: a failure alert that reaches nobody turns its job red.

Slack answers a refused post with HTTP 200 and ``"ok": false``. Both alert
steps used ``curl -f`` and an ``|| echo`` and named a channel that does not
exist, so ``channel_not_found`` on 2026-12-24 and 2026-12-25 left the nightly
alert job green. This runs each workflow's own script against a recorded
answer.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
_ALERTING = ("nightly-integration.yml", "dep-provenance-lineage-live-canary.yml")
# The body of run 51723566291, job 159920465311.
_REFUSED = '{"ok":false,"error":"channel_not_found"}'


def _step(workflow_file: str) -> dict[str, object]:
    workflow = yaml.safe_load((_WORKFLOWS / workflow_file).read_text(encoding="utf-8"))
    steps = workflow["jobs"]["notify-on-failure"]["steps"]
    return next(step for step in steps if step["name"] == "Post Slack alert")


def _run(
    tmp_path: Path, workflow_file: str, answer: str, **env: str
) -> subprocess.CompletedProcess[str]:
    curl = tmp_path / "curl"
    curl.write_text(f"#!/bin/sh\nprintf '%s' '{answer}'\n", encoding="utf-8")
    curl.chmod(curl.stat().st_mode | stat.S_IXUSR)
    script = str(_step(workflow_file)["run"]).replace("${{", "").replace("}}", "")
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", **env},
    )


_STORED = {"SLACK_BOT_TOKEN": "stand-in", "SLACK_CHANNEL_ID": "C0STANDIN"}


@pytest.mark.parametrize("workflow_file", _ALERTING)
def test_refused_post_fails_the_step(tmp_path: Path, workflow_file: str) -> None:
    done = _run(tmp_path, workflow_file, _REFUSED, **_STORED)

    assert done.returncode != 0
    assert "channel_not_found" in done.stdout + done.stderr


@pytest.mark.parametrize("workflow_file", _ALERTING)
def test_accepted_post_passes(tmp_path: Path, workflow_file: str) -> None:
    assert _run(tmp_path, workflow_file, '{"ok":true}', **_STORED).returncode == 0


@pytest.mark.parametrize("workflow_file", _ALERTING)
def test_a_missing_login_fails_the_step_instead_of_skipping_it(
    tmp_path: Path, workflow_file: str
) -> None:
    assert "if" not in _step(workflow_file)
    assert _run(tmp_path, workflow_file, '{"ok":true}').returncode != 0
