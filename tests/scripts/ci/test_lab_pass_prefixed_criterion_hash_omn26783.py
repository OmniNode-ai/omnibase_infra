# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26783: lab checks read criterion_hash as bare hex or sha256:<64hex>."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.ci import lab_pass_receipt as lab
from tests.scripts.ci._lab_pass_fixtures import SHA_4ACA, receipt

pytestmark = pytest.mark.unit

_DIGEST = "a" * 64


def _bind(
    monkeypatch: pytest.MonkeyPatch, criterion_hash: str
) -> lab.ModelLabPassCheck:
    lane = lab.EnumLabLane.COMPOSE_DEV
    contract = {
        "ticket_id": "OMN-26783",
        "requirements": [
            {"acceptance": [{"id": "AC1", "statement": "AC1: the lane is ready."}]}
        ],
        "dod_evidence": [
            {
                "id": f"lab-pass-{lane.value}-ready_main",
                "binds_ac": ["AC1"],
                "ac_bindings": [
                    {
                        "label": "AC1",
                        "criterion_hash": criterion_hash,
                        "accepted_by": "author",
                        "accepted_at": "2026-11-29T21:00:00Z",
                    }
                ],
            }
        ],
    }

    def git_read(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        output = (
            json.dumps(contract)
            if args[-1].endswith(".yaml")
            else "fix(OMN-26783): ready"
        )
        return subprocess.CompletedProcess(args, 0, output, "")

    monkeypatch.setattr(lab.subprocess, "run", git_read)
    checks, _, _ = lab.bind_commit_checks(
        SHA_4ACA, lane, receipt(SHA_4ACA).checks, Path()
    )
    return checks[0]


@pytest.mark.parametrize("written", [_DIGEST, f"sha256:{_DIGEST}"])
def test_both_hash_forms_pin_the_bare_digest(
    monkeypatch: pytest.MonkeyPatch, written: str
) -> None:
    check = _bind(monkeypatch, written)
    assert check.ac_binding_hashes == (("AC1", _DIGEST),)


def test_a_malformed_prefixed_digest_is_still_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="full pins"):
        _bind(monkeypatch, "sha256:" + "a" * 63)
