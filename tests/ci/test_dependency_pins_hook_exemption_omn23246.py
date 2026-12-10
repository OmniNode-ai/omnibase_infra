# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dependency-pins job reads the core policy that exempts one hook rev (OMN-23246).

RULING 2026-11-09T01:57:48Z keeps the check-public-runner-placement hook pinned at one
omnibase_core rev past the 14-tag bound for seven days. The exemption itself lives in
omnibase_core's dependency_pin_policy.yaml, which the reusable workflow reads from the
checkout it is given, so the caller job names that checkout by its dev-merge tag. These tests hold the caller
to the ruling: one input, a dev tag, the held-back rev unchanged and still
the only hook off the dev-merge tag.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
HELD_BACK_REV_PREFIX = "1c9566e2c249"
EXEMPTION_TAG = "dev-20261205044737-0b3968d9b784"
# Cut time of omnibase_core#2423 (dev-20261205044737-0b3968d9b784): the exemption to 2026-12-15.
EXTENDED_EXEMPTION_CUT_UTC = "20261205044737"
FULL_SHA = re.compile(r"[0-9a-f]{40}")


def _job() -> dict[str, object]:
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["dependency-pins"]
    assert isinstance(job, dict)
    return job


def test_dependency_pins_job_passes_the_core_dev_tag_carrying_the_exemption() -> None:
    inputs = _job()["with"]
    assert isinstance(inputs, dict)
    assert inputs == {"omnibase-core-ref": EXEMPTION_TAG}
    # A tag, not a commit sha: the sibling sha-pin ratchet refuses new sha pins.
    assert not FULL_SHA.fullmatch(EXEMPTION_TAG)


def test_dependency_pins_ref_is_not_older_than_the_extended_exemption_omn25506() -> (
    None
):
    """The ref must be cut at or after omnibase_core#2333, which moved the date to 2026-11-24.

    dev-merge tags are ``dev-<UTC yyyymmddHHMMSS>-<sha12>``, so a lexicographic compare
    on the timestamp orders them. The tag this job named before OMN-25506 was cut
    2026-11-09 and still carries the 2026-11-16 date, which is past.
    """
    inputs = _job()["with"]
    assert isinstance(inputs, dict)
    ref = str(inputs["omnibase-core-ref"])
    match = re.fullmatch(r"dev-(\d{14})-[0-9a-f]{12}", ref)
    assert match is not None, ref
    assert match.group(1) >= EXTENDED_EXEMPTION_CUT_UTC, ref


def test_dependency_pins_job_still_calls_the_core_workflow_unconditionally() -> None:
    job = _job()
    assert str(job["uses"]).startswith(
        "OmniNode-ai/omnibase_core/.github/workflows/dependency-pins.yml@"
    )
    assert "if" not in job
    assert "needs" not in job


def test_held_back_hook_rev_is_the_ruled_one_and_alone() -> None:
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    held = [
        (str(entry["rev"]), [str(hook["id"]) for hook in entry["hooks"]])
        for entry in config["repos"]
        if any(hook["id"] == "check-public-runner-placement" for hook in entry["hooks"])
    ]
    assert len(held) == 1
    rev, hooks = held[0]
    assert rev.startswith(HELD_BACK_REV_PREFIX)
    assert FULL_SHA.fullmatch(rev)
    assert hooks == ["check-public-runner-placement"]


def test_every_other_core_hook_rev_names_the_core_tag_the_package_pin_names() -> None:
    """Only the held-back hook is off the pinned tag; the rest follow uv.lock's core pin."""
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(
        r'omnibase-core = \{ git = "[^"]+", tag = "([^"]+)" \}', pyproject
    )
    assert match is not None
    core_tag = match.group(1)
    revs = {
        str(entry["rev"])
        for entry in config["repos"]
        if str(entry["repo"]).endswith("/omnibase_core")
        and not any(
            hook["id"] == "check-public-runner-placement" for hook in entry["hooks"]
        )
    }
    assert revs == {core_tag}
