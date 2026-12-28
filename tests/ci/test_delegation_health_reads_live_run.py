# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28632 -- the delegation-health check reads the delegation run that runs.

The reusable's own read step fills the lab regression run's repository and
workflow into the source list; the check turns red when the newest reading is
bad or older than its declared age. The repository name arrives as a secret, so
the public job log masks it.
"""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci import delegation_health_check as dh

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 27, 17, 0, 0, tzinfo=UTC)
REUSABLE = Path(".github/workflows/delegation-health-reusable.yml")
LIVE = "lab-run-under-test.yml"
RETIRED = "delegation-regression-nightly.yml"
CALLER = Path(".github/workflows/delegation-health-check.yml")
CONFIG = Path("config/delegation_health_check.yaml")
OVERLAY = "overlay-under-test"
SECRET = "${{ secrets.LAB_REGRESSION_REPO }}"


def _steps() -> list[dict[str, Any]]:
    doc = yaml.safe_load(REUSABLE.read_text(encoding="utf-8"))
    steps: list[dict[str, Any]] = doc["jobs"]["delegation-health"]["steps"]
    return steps


def _reader() -> dict[str, Any]:
    (step,) = [s for s in _steps() if "delegation_health_check.py" in s.get("run", "")]
    return step


def _run_read_step(
    tmp_path: Path,
    overlay: str,
    *,
    workflow: str = LIVE,
    stub_body: str = "exit 0\n",
) -> tuple[int, Path]:
    """Run the step's own script with a stub ``uv``; by default it does nothing."""
    stub = tmp_path / "bin" / "uv"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text(f"#!/bin/sh\n{stub_body}", encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    done = subprocess.run(
        ["bash", "-c", _reader()["run"]],
        env={
            "PATH": f"{stub.parent}{os.pathsep}{os.environ['PATH']}",
            "LAB_REGRESSION_REPO": overlay,
            "LAB_REGRESSION_WORKFLOW": workflow,
            "REPO_KEY": "omnimarket",
            "PR_CHANGED_FILES": "",
            "PR_LABELS": "runtime_change",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        },
        capture_output=True,
        check=False,
        timeout=30,
    )
    return done.returncode, tmp_path / "delegation-health-sources.yaml"


def _row(run_id: int, conclusion: str, age_hours: float, branch: str) -> dict[str, Any]:
    stamp = (NOW - timedelta(hours=age_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "id": run_id,
        "conclusion": conclusion,
        "created_at": stamp,
        "run_started_at": stamp,
        "run_attempt": 1,
        "event": "schedule",
        "head_branch": branch,
        "status": "completed",
    }


def _check(
    monkeypatch: pytest.MonkeyPatch, config: Path, live_rows: list[dict[str, Any]]
) -> tuple[int, str, list[str]]:
    """The retired workflow answers with its last red run, 348 hours old."""
    paths: list[str] = []

    def fake(path: str) -> bytes:
        paths.append(path)
        if f"/workflows/{RETIRED}/" in path:
            rows = [_row(100, "failure", 348.0, "dev")]
        elif f"/workflows/{LIVE}/" in path:
            rows = live_rows
        else:
            rows = [_row(300, "success", 0.5, "dev")]
        return json.dumps({"workflow_runs": rows}).encode()

    monkeypatch.setattr("scripts.ci.lab_pass_receipt._gh_api", fake)
    out = io.StringIO()
    code = dh.evaluate_delegation_health(
        dh.load_config(config).sources,
        runtime_affecting=True,
        labels=(),
        out=out,
        now=NOW,
        record={},
    )
    return code, out.getvalue(), paths


def _rendered(tmp_path: Path) -> Path:
    code, config = _run_read_step(tmp_path, OVERLAY)
    assert code == 0
    return config


def test_a_fresh_green_live_run_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code, output, paths = _check(
        monkeypatch, _rendered(tmp_path), [_row(200, "success", 9.0, "main")]
    )
    assert code == 0, output
    assert any(
        f"repos/OmniNode-ai/{OVERLAY}/actions/workflows/{LIVE}/" in p for p in paths
    ), paths
    assert not any(f"/workflows/{RETIRED}/" in p for p in paths), paths


@pytest.mark.parametrize(
    "live", [("failure", 9.0), ("success", 27.0)], ids=["bad", "older-than-26h"]
)
def test_a_bad_or_old_live_run_is_red(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, live: tuple[str, float]
) -> None:
    code, output, _ = _check(
        monkeypatch, _rendered(tmp_path), [_row(200, *live, "main")]
    )
    assert code == 1, output
    assert "lab-regression-run: red, run 200" in output


@pytest.mark.live_contact("tests/fixtures/omn28632/lab-regression-runs.json")
def test_the_recorded_lab_listing_reads_green_on_its_newest_run(
    recorded_response: dict[str, object], tmp_path: Path
) -> None:
    """The real reader over the recorded listing, through a stand-in ``gh``."""
    listing = tmp_path / "listing.json"
    listing.write_text(json.dumps(recorded_response), encoding="utf-8")
    stub = tmp_path / "gh-bin" / "gh"
    stub.parent.mkdir()
    stub.write_text(f"#!/bin/sh\ncat '{listing}'\n", encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    (source,) = [
        s for s in dh.load_config(_rendered(tmp_path)).sources if s.workflow == LIVE
    ]
    program = (
        "import io, sys; from datetime import datetime; "
        "from scripts.ci import delegation_health_check as dh; "
        "out = io.StringIO(); "
        "source = dh.ModelVerdictSource.model_validate_json(sys.argv[1]); "
        "code = dh.evaluate_delegation_health((source,), runtime_affecting=True, "
        "labels=(), out=out, now=datetime.fromisoformat(sys.argv[2]), record={}); "
        "print(out.getvalue()); sys.exit(code)"
    )
    done = subprocess.run(
        [sys.executable, "-c", program, source.model_dump_json(), NOW.isoformat()],
        env={**os.environ, "PATH": f"{stub.parent}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "lab-regression-run: green, run 52075670843" in done.stdout


@pytest.mark.parametrize("overlay", ["", "owner/name", "a b"])
def test_an_unnamed_overlay_repository_fails_the_step(
    tmp_path: Path, overlay: str
) -> None:
    code, config = _run_read_step(tmp_path, overlay)
    assert code != 0
    assert not config.exists()


@pytest.mark.parametrize("workflow", ["", "dir/run.yml", "run", "a b.yml"])
def test_an_unnamed_workflow_fails_the_step(tmp_path: Path, workflow: str) -> None:
    code, config = _run_read_step(tmp_path, OVERLAY, workflow=workflow)
    assert code != 0
    assert not config.exists()


def test_the_repository_name_reaches_token_and_reader_only_as_a_secret() -> None:
    """A secret is masked in the job log; a variable expanded in a step is not."""
    (token,) = [s for s in _steps() if s.get("id") == "token"]
    assert SECRET in token["with"]["repositories"].split("\n")
    assert token["with"]["permission-actions"] == "read"
    assert _reader()["env"]["LAB_REGRESSION_REPO"] == SECRET
    assert _reader()["env"]["LAB_REGRESSION_WORKFLOW"] == (
        "${{ vars.OMNI_LAB_REGRESSION_WORKFLOW }}"
    )
    assert "OMNI_CI_OVERLAY_REPO" not in REUSABLE.read_text(encoding="utf-8")
    caller = yaml.safe_load(CALLER.read_text(encoding="utf-8"))
    secrets = caller["jobs"]["delegation-health-check"]["secrets"]
    assert secrets["LAB_REGRESSION_REPO"] == "${{ vars.OMNI_CI_OVERLAY_REPO }}"


def test_the_shipped_source_list_names_neither_repository_nor_workflow() -> None:
    (source,) = [
        s for s in dh.load_config(CONFIG).sources if s.name == "lab-regression-run"
    ]
    assert source.repo == "OmniNode-ai/{lab_regression_repo}"
    assert source.workflow == "{lab_regression_workflow}"


def test_the_read_step_passes_rendered_config_to_the_script(tmp_path: Path) -> None:
    """The --config argument points at the sed-rendered sources file."""
    code, config = _run_read_step(
        tmp_path,
        OVERLAY,
        stub_body='printf "%s\\n" "$@" > "$RUNNER_TEMP/uv-argv.txt"\nexit 0\n',
    )
    assert code == 0
    argv = (tmp_path / "uv-argv.txt").read_text(encoding="utf-8").splitlines()
    config_arg = argv[argv.index("--config") + 1]
    assert config_arg == str(tmp_path / "delegation-health-sources.yaml")
    cfg = dh.load_config(config)
    assert any(s.repo == f"OmniNode-ai/{OVERLAY}" for s in cfg.sources)
    assert not any("{" in s.repo for s in cfg.sources)
