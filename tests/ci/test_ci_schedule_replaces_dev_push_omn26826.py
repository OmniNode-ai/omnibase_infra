# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Dev is not re-tested on push; one scheduled run precedes the release cut (OMN-26826).

Every commit on ``dev`` has already passed the merge queue's full ``merge_group``
run, so a push run of the same matrix re-tests it (the CI review measured 14,400
runner minutes of such runs). ``ci.yml`` therefore triggers on ``push`` to
``main`` only, and on one ``schedule`` run that finishes before the 07:11 UTC
release cut (``release-train-nightly.yml``). omnibase_core's 07:13 cron is after
that cut and must not be copied.

Three properties, each a failing test when it regresses:

1. ``push`` does not list ``dev``; it still lists ``main``.
2. a ``schedule`` entry exists and fires before 07:11 UTC.
3. any job ``if:`` that names the ``push`` event also admits ``schedule``, except
   a job whose push arm is pinned to ``refs/heads/main`` (the dormant
   ``runtime-boot-smoke``: a scheduled run is on ``dev`` and must not wake it).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_CUT_MINUTES_UTC = 7 * 60 + 11


def _workflow() -> dict[Any, Any]:
    loaded = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _triggers() -> dict[str, Any]:
    wf = _workflow()
    triggers = wf.get(True, wf.get("on"))
    assert isinstance(triggers, dict), "ci.yml has no parsable `on:` block"
    return triggers


def test_push_does_not_list_dev() -> None:
    branches = _triggers()["push"]["branches"]
    assert "dev" not in branches, (
        f"ci.yml triggers on push to dev again: {branches!r}; the merge queue "
        "already ran the full suite on this commit"
    )


def test_push_still_lists_main() -> None:
    assert "main" in _triggers()["push"]["branches"]


def test_schedule_fires_before_release_cut() -> None:
    schedule = _triggers().get("schedule")
    assert schedule, "ci.yml has no schedule entry"
    for entry in schedule:
        minute, hour, dom, month, dow = str(entry["cron"]).split()
        assert (dom, month, dow) == ("*", "*", "*"), entry
        assert minute.isdigit() and hour.isdigit(), (
            f"cron must be one fixed daily time: {entry!r}"
        )
        assert int(hour) * 60 + int(minute) < RELEASE_CUT_MINUTES_UTC, (
            f"scheduled run {entry['cron']!r} is not before 07:11 UTC"
        )


def test_every_push_gated_job_admits_schedule() -> None:
    offenders: dict[str, str] = {}
    for name, job in _workflow()["jobs"].items():
        condition = str(job.get("if", ""))
        if "'push'" not in condition:
            continue
        if "refs/heads/main" in condition:
            continue
        if "'schedule'" not in condition:
            offenders[name] = condition
    assert not offenders, (
        "a job `if:` names the push event without admitting schedule, so the "
        f"scheduled run skips it: {offenders!r}"
    )
