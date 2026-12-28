# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28632 -- end-to-end integration test for the delegation-health read step."""

from __future__ import annotations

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

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
REUSABLE = REPO_ROOT / ".github/workflows" / "delegation-health-reusable.yml"
LIVE = "lab-run-under-test.yml"
OVERLAY = "overlay-under-test"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "omn28632" / "lab-regression-runs.json"


def _read_step_script() -> str:
    doc = yaml.safe_load(REUSABLE.read_text(encoding="utf-8"))
    steps: list[dict[str, Any]] = doc["jobs"]["delegation-health"]["steps"]
    (step,) = [s for s in steps if "delegation_health_check.py" in s.get("run", "")]
    script: str = step["run"]
    return script


def _shifted_rows(conclusion: str) -> list[dict[str, Any]]:
    raw = json.loads(FIXTURES.read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    rows: list[dict[str, Any]] = []
    for i, run in enumerate(raw["workflow_runs"]):
        shifted = dict(run)
        base = now - timedelta(hours=3 + i * 24)
        for key in ("created_at", "updated_at"):
            shifted[key] = base.strftime("%Y-%m-%dT%H:%M:%SZ")
        shifted["run_started_at"] = shifted["created_at"]
        shifted["head_branch"] = "main"
        shifted["event"] = "schedule"
        shifted["status"] = "completed"
        shifted["run_attempt"] = 1
        if i == 0:
            shifted["conclusion"] = conclusion
        rows.append(shifted)
    return rows


@pytest.mark.parametrize("conclusion", ["success", "failure"])
def test_read_step_end_to_end(tmp_path: Path, conclusion: str) -> None:
    """Run the step's real bash script with stub uv/gh, no monkeypatching."""
    # --- workspace layout ---
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "config").symlink_to(REPO_ROOT / "config")
    (workspace / "scripts").symlink_to(REPO_ROOT / "scripts")
    validator_dir = (
        workspace / ".deploy-gate-source" / ".github" / "actions" / "deploy-gate"
    )
    validator_dir.mkdir(parents=True)
    (validator_dir / "validate_pr_deploy_required.py").write_text(
        "def find_runtime_paths(files): return files\n", encoding="utf-8"
    )

    # --- stub uv ---
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv_stub = bin_dir / "uv"
    uv_stub.write_text(
        f"#!{sys.executable}\n"
        "import sys, os\n"
        "args = sys.argv[1:]\n"
        "if args and args[0] == 'run':\n"
        "    args = args[1:]\n"
        "while args and args[0] == '--no-project':\n"
        "    args = args[1:]\n"
        "while args and args[0] == '--with':\n"
        "    args = args[2:]\n"
        "if args and args[0] == 'python3':\n"
        "    args = args[1:]\n"
        "os.execv(sys.executable, [sys.executable] + args)\n",
        encoding="utf-8",
    )
    uv_stub.chmod(uv_stub.stat().st_mode | stat.S_IEXEC)

    # --- stub gh ---
    gh_log = tmp_path / "gh-log.txt"
    gh_stub = bin_dir / "gh"
    rows_json = json.dumps({"workflow_runs": _shifted_rows(conclusion)})
    gh_stub.write_text(
        f"#!{sys.executable}\n"
        "import sys, json, os\n"
        f"log = {str(gh_log)!r}\n"
        "path = sys.argv[2] if len(sys.argv) > 2 else ''\n"
        "with open(log, 'a') as f:\n"
        "    f.write(path + '\\n')\n"
        "if '{' in path:\n"
        "    sys.exit(1)\n"
        f"if {LIVE!r} in path:\n"
        f"    print({rows_json!r})\n"
        "    sys.exit(0)\n"
        "import json as _j\n"
        "from datetime import datetime, timezone\n"
        "now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')\n"
        "print(_j.dumps({'workflow_runs': [{\n"
        "    'id': 99999999, 'status': 'completed', 'conclusion': 'success',\n"
        "    'event': 'schedule', 'head_branch': 'dev', 'run_attempt': 1,\n"
        "    'created_at': now, 'updated_at': now, 'run_started_at': now\n"
        "}]}))\n",
        encoding="utf-8",
    )
    gh_stub.chmod(gh_stub.stat().st_mode | stat.S_IEXEC)

    # --- run the step ---
    summary = tmp_path / "summary.md"
    summary.touch()
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "LAB_REGRESSION_REPO": OVERLAY,
        "LAB_REGRESSION_WORKFLOW": LIVE,
        "REPO_KEY": "omnimarket",
        "PR_CHANGED_FILES": "src/x.py",
        "PR_LABELS": "runtime_change",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    done = subprocess.run(
        ["bash", "-c", _read_step_script()],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    # --- assertions ---
    record_path = tmp_path / "delegation-health-record.json"
    assert record_path.exists(), done.stdout + done.stderr
    record = json.loads(record_path.read_text(encoding="utf-8"))

    if conclusion == "success":
        assert done.returncode == 0, done.stdout + done.stderr
        assert record["red_runs"] == []
    else:
        assert done.returncode != 0, done.stdout + done.stderr
        assert record["red_runs"] == [
            {
                "source": "lab-regression-run",
                "run_id": str(_shifted_rows(conclusion)[0]["id"]),
            }
        ]

    # gh log checks
    log_lines = gh_log.read_text(encoding="utf-8").splitlines()
    assert any(
        line.startswith(f"repos/OmniNode-ai/{OVERLAY}/actions/workflows/{LIVE}/")
        for line in log_lines
    ), log_lines
    assert not any("{" in line for line in log_lines), log_lines
