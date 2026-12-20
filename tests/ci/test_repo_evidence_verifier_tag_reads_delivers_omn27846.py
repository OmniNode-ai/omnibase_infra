# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27846: the Repo Evidence Gate caller installs a verifier that reads a change's delivers list.

node_dod_verify first reads a contract's top-level ``delivers`` list at omnimarket tag
dev-20261207182058-d4aeae3055bb. A caller pinned before it judges every criterion of a
ticket, so a change that delivers one of three is refused for the other two.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.ci.receipt_gate_pin import RECEIPT_GATE_PIN_SHA, RECEIPT_GATE_REUSABLE

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CALLER_PATH = REPO_ROOT / ".github" / "workflows" / "call-repo-evidence-gate.yml"

_DELIVERS_FIRST_STAMP = 20261207182058
_VERIFIER_TAG = "dev-20261215034248-3b0045affbf0"


def _job() -> dict[str, Any]:
    caller = yaml.safe_load(CALLER_PATH.read_text(encoding="utf-8"))
    job: dict[str, Any] = caller["jobs"]["repo-evidence"]
    return job


def test_verifier_tag_reads_delivers() -> None:
    tag = _job()["with"]["verifier-tag"]
    match = re.fullmatch(r"dev-(\d{14})-[0-9a-f]{12}", tag)
    assert match, tag
    assert int(match.group(1)) >= _DELIVERS_FIRST_STAMP, tag


def test_every_input_is_kept() -> None:
    job = _job()
    inputs = dict(job["with"])
    # OMN-21504: the dod_verify overlay input is pinned, content included, by
    # test_repo_evidence_caller_parent_overlay_omn21504.py; here it must only be present.
    assert inputs.pop("dod-verify-overlay", None)
    assert inputs == {
        "evidence-source": "caller",
        "verifier-tag": _VERIFIER_TAG,
        "compare-with-occ": "false",
        "shadow": "false",
        "check-timeout-seconds": "180",
    }
    assert job["uses"] == f"{RECEIPT_GATE_REUSABLE}@{RECEIPT_GATE_PIN_SHA}"
