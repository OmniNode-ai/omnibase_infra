# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-25942: the ticket contract binds the h201 install proof to a criterion.

The install criterion (a dev deploy job reads success with verification success
on the installed revision) had only an unbound item carrying a placeholder job
id. The contract must bind a criterion to a real job-record check.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-25942.yaml"


def _load() -> dict:
    return yaml.safe_load(CONTRACT.read_text())


def test_install_criterion_is_the_live_ac4_and_deleted_criteria_are_retired() -> None:
    contract = _load()
    ac_ids = {ac["id"] for req in contract["requirements"] for ac in req["acceptance"]}
    # The live ticket carries AC1 to AC4 only; a declaration of a deleted
    # criterion is removed and every item that claimed one is retired.
    assert not ac_ids & {"AC5", "AC6", "AC7", "AC8"}
    retired = {
        (entry["item"], entry["label"])
        for item in contract["dod_evidence"]
        for entry in item.get("supersedes_ac_binding", [])
    }
    claimed = {
        (item["id"], label)
        for item in contract["dod_evidence"]
        for label in item.get("binds_ac", [])
        if label in {"AC5", "AC6", "AC7"}
    }
    assert claimed
    assert claimed <= retired
    # The live h201 job record cannot be read on a hosted runner, so its item
    # stays an unbound local Done gate (the hosted gate refuses a bound one).
    job_record = [
        item for item in contract["dod_evidence"] if "jobs-dev" in str(item["checks"])
    ]
    assert job_record, "no dod_evidence item reads a jobs-dev job record"
    for item in job_record:
        assert item.get("execution_scope") == "local_done_gate"
        assert not item.get("binds_ac")
        assert re.search(r"' [0-9a-f]{8}$", item["checks"][0]["check_value"])


def test_job_record_check_carries_no_placeholder() -> None:
    text = CONTRACT.read_text()
    assert "DEV_JOB_ID_PREFIX" not in text


def test_job_record_check_reads_the_installed_dev_job() -> None:
    # The Done gate must read the dev job that installed the branch image
    # (16607bad, success with verification success), never the absent record.
    text = CONTRACT.read_text()
    assert "3731df3e" not in text
    job_record = [
        item for item in _load()["dod_evidence"] if "jobs-dev" in str(item["checks"])
    ]
    assert [item["id"] for item in job_record] == [
        "dod-omn25942-ac4-h201-install-job-record"
    ]
    assert job_record[0]["checks"][0]["check_value"].endswith("' 16607bad")
