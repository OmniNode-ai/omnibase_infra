# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dependency-pins job holds no hook-rev exemption (OMN-23246).

RULING 2026-12-05T22:18:54Z allows no fourth extension of the exemption for the
check-public-runner-placement hook rev 1c9566e2c249, which ends 2026-12-15. The hook
block sits on the same omnibase_core dev-merge tag as every other core block, and the
dependency-pins job reads the policy from the tag its workflow is called at.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tests.ci.test_draft_runs_nothing_omn26815 import DRAFT_IF

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
RETIRED_REV_PREFIX = "1c9566e2c249"
FULL_SHA = re.compile(r"[0-9a-f]{40}")
DEV_TAG = re.compile(r"dev-(\d{14})-[0-9a-f]{12}")


def _core_tag() -> str:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(
        r'omnibase-core = \{ git = "[^"]+", tag = "([^"]+)" \}', pyproject
    )
    assert match is not None
    return match.group(1)


def _job() -> dict[str, object]:
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["dependency-pins"]
    assert isinstance(job, dict)
    return job


def test_dependency_pins_ref_is_the_core_tag_the_workflow_is_called_at() -> None:
    job = _job()
    inputs = job["with"]
    assert isinstance(inputs, dict)
    assert set(inputs) == {"omnibase-core-ref"}
    ref = str(inputs["omnibase-core-ref"])
    # A tag, not a commit sha: the sibling sha-pin ratchet refuses new sha pins.
    assert DEV_TAG.fullmatch(ref), ref
    assert not FULL_SHA.fullmatch(ref)
    assert str(job["uses"]).endswith(f"@{ref}")
    assert ref == _core_tag()


def test_dependency_pins_job_still_calls_the_core_workflow_unconditionally() -> None:
    job = _job()
    assert str(job["uses"]).startswith(
        "OmniNode-ai/omnibase_core/.github/workflows/dependency-pins.yml@"
    )
    assert job["if"] == DRAFT_IF
    assert "needs" not in job


def test_no_core_hook_rev_is_held_back_omn23246() -> None:
    """Every core hook block, the placement hook included, names the package pin's tag."""
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    placement = [
        entry
        for entry in config["repos"]
        if any(hook["id"] == "check-public-runner-placement" for hook in entry["hooks"])
    ]
    assert len(placement) == 1
    revs = {
        str(entry["rev"])
        for entry in config["repos"]
        if str(entry["repo"]).endswith("/omnibase_core")
    }
    assert revs == {_core_tag()}
    assert not any(rev.startswith(RETIRED_REV_PREFIX) for rev in revs)


def test_exemption_comments_are_gone_omn23246() -> None:
    for name in (".pre-commit-config.yaml", ".github/workflows/ci.yml"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert RETIRED_REV_PREFIX not in text, name
        assert "RULING 2026-11-09T01:57:48Z" not in text, name
