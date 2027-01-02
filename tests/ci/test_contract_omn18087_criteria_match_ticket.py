# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-18087: the contract declares the ticket's criteria and no other.

The ticket carries AC1 to AC10 and AC12 to AC16. AC8 is not restated in the contract: its text
names a path this public repository's hygiene gate refuses, and ``delivers`` leaves it
out of the drift judgment. The read is of the contract as committed at
``HEAD``: the hosted control copies the new contract over the merge base's tree, so a
working-tree read could not tell the two apart.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_CONTRACT = "contracts/OMN-18087.yaml"
# sha256 of each criterion as the contract states it (whitespace collapsed): the
# ticket's text read on 2026-12-29 without its markdown marks and links.
_TICKET_CRITERIA = {
    "AC1": "fd06eab87e1a7d41b7a8438873bfcc532c39154e227286f17c4503d4eeadec85",
    "AC2": "6c3dfcc5936978ef97c3bf75938ed1182118c190f519f2b55fe3034b9f37ab69",
    "AC3": "50cf8afe1e2911a4ad3cf21c587dae291a10c450dc1b06c76aaaf4dd3080f5be",
    "AC4": "525ea5a8af013b281d82f4feaac5e5af952332e6d294a4fbd918a15488ea9716",
    "AC5": "ac9bdaf2119b173de82d2cd33a6602e7796554e072ef279fbec22e51a7d5cc0b",
    "AC6": "6b4c37f8cad48a5beb590a37797c1ae78540f0a2e55ddd68375b393647eac2bc",
    "AC7": "88092c1ba1963726949637ecfdda3fb89d14870a8fa9f240777ecda8a5d31713",
    "AC9": "39cb8fdd8d10e555d66583ee2684d5498aa3f45e704e3456a93e36922ff79bc0",
    "AC10": "2c4b957621dcf8b1c724a8cab83ee56ff1b7f0125eb90f693f108d24697d36a4",
    "AC12": "aeb731bec5ba6768d821af38c31da97f522c925df11ebc1c1930696ebc7251fc",
    "AC13": "41b3e913f9292a92c6ef30637ea0df09121e7b78b57dc3864ddd36ecac67a16a",
    "AC14": "7f16da35532871b2cbceab4b8087376da41e645b6e17b2a4ba92e08b4c00e561",
    "AC15": "b4137c610f84adfb492491c2efb2ab6631a9b598359660d98c04f043f8ab63e3",
    "AC16": "bf2f25a2692e1e1a31c6fdfd7153c81dc496fb130a0ea9a6c283fc2d138db936",
}


def _committed_contract() -> dict[str, Any]:
    """Return the contract as committed at HEAD, never the working tree."""
    text = subprocess.run(
        ["git", "show", f"HEAD:{_CONTRACT}"],
        cwd=_ROOT,
        env=scrub_git_location_env(os.environ),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    document = yaml.safe_load(text)
    assert isinstance(document, dict)
    return document


def test_contract_states_the_ticket_criteria_and_no_other() -> None:
    declared = {
        a["id"]: hashlib.sha256(" ".join(a["statement"].split()).encode()).hexdigest()
        for r in _committed_contract()["requirements"]
        for a in r["acceptance"]
    }
    assert declared == _TICKET_CRITERIA


def test_no_live_claim_names_a_label_the_contract_does_not_declare() -> None:
    items = _committed_contract()["dod_evidence"]
    retired = {
        (entry["item"], entry["label"])
        for item in items
        for entry in item.get("supersedes_ac_binding") or []
    }
    claims = {
        (item["id"], label) for item in items for label in item.get("binds_ac") or []
    }
    assert retired <= claims, retired - claims
    live = {label for _, label in claims - retired}
    assert live <= set(_TICKET_CRITERIA), live - set(_TICKET_CRITERIA)
