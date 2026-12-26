# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-14193: one failed uv download must not turn a required check red.

``astral-sh/setup-uv`` fetches the uv tool from an outside host and fails its
step when that fetch fails once. On omnibase_infra#6971 a test split ended that
way on a 503, before any test ran. The shared ``setup-python-uv`` action must
therefore wait and try the download a second time, and the test-split job must
take uv through that action.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
ACTION = REPO_ROOT / ".github/actions/setup-python-uv/action.yml"
CI_WORKFLOW = REPO_ROOT / ".github/workflows/ci.yml"
ACTION_USES = "./.github/actions/setup-python-uv"
SETUP_UV = "astral-sh/setup-uv@"


def _action() -> dict[str, Any]:
    action: dict[str, Any] = yaml.safe_load(ACTION.read_text(encoding="utf-8"))
    return action


def _steps() -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = _action()["runs"]["steps"]
    return steps


def _is_setup_uv(step: dict[str, Any]) -> bool:
    return str(step.get("uses", "")).startswith(SETUP_UV)


def _first_tries() -> list[tuple[int, dict[str, Any]]]:
    """Every setup-uv step that is not itself the retry of an earlier one."""
    return [
        (index, step)
        for index, step in enumerate(_steps())
        if _is_setup_uv(step) and ".outcome" not in str(step.get("if", ""))
    ]


def test_the_action_has_both_of_its_install_branches() -> None:
    """Positive control: an empty list would make the cases below pass unread."""
    assert [step["name"] for _, step in _first_tries()] == [
        "Install uv",
        "Install uv (ephemeral runner)",
    ]


@pytest.mark.parametrize("branch", [0, 1], ids=["warm", "ephemeral"])
def test_a_failed_uv_download_is_tried_again_after_a_wait(branch: int) -> None:
    steps = _steps()
    index, first = _first_tries()[branch]

    assert first.get("continue-on-error") is True, (
        f"{first['name']!r} ends the job on its first failed download"
    )
    failed = f"steps.{first['id']}.outcome == 'failure'"

    wait, second = steps[index + 1], steps[index + 2]
    assert wait.get("if") == failed
    assert 'sleep "${UV_DOWNLOAD_RETRY_DELAY_SECONDS}"' in wait.get("run", "")
    assert wait["env"]["UV_DOWNLOAD_RETRY_DELAY_SECONDS"] == (
        "${{ inputs.uv-download-retry-delay-seconds }}"
    )
    delay = _action()["inputs"]["uv-download-retry-delay-seconds"]["default"]
    assert int(delay) > 0, "no wait before the second try"
    assert wait.get("shell") == "bash"

    assert second.get("if") == failed
    assert second["uses"] == first["uses"]
    assert second["with"] == first["with"], "the retry must install the same uv"
    assert "continue-on-error" not in second, (
        "a second failed download must still fail the job"
    )


def test_the_test_split_job_takes_uv_through_the_shared_action() -> None:
    job = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "test-parallel"
    ]
    uses = [str(step.get("uses", "")) for step in job["steps"]]

    assert job["name"].startswith("Tests (Split ")
    assert ACTION_USES in uses
    assert not [ref for ref in uses if ref.startswith(SETUP_UV)]
