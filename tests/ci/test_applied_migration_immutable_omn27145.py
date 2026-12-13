# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""An applied migration file is never edited (OMN-27145).

``node_canary_score_reducer`` 0002 was rewritten in place after dev had applied
it. Its recorded checksum then no longer matched the file, the replay proof
refused adoption, and every later migration stayed blocked. The delta belongs in
a successor ordinal, never in the applied file.

``_AS_APPLIED`` pins what the dev ``platform_catalog.schema_migrations`` ledger
recorded. The manifest row is not evidence of that: an in-place edit moves the
file and its manifest row together, so a file-equals-manifest check passes on a
rewritten file. Only a pin that was taken from the applied row can fail it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

_FORWARD = Path(__file__).resolve().parents[2] / "docker" / "migrations" / "forward"
_MANIFEST = _FORWARD / "_ledger" / "application-migrations.tsv"

_CANARY_0002 = (
    "nodes/node_canary_score_reducer/0002_capability_scores_tenant_id_and_rls.sql"
)

# Checksums recorded by the applied dev ledger. Add a row only from a readback.
_AS_APPLIED: dict[str, str] = {
    _CANARY_0002: "74d38cca4463ed4f4d20169164d788c5afc79eea58b7f2abd02ef23093388ba4",
}


def _sha256(artifact_path: str) -> str:
    return hashlib.sha256((_FORWARD / artifact_path).read_bytes()).hexdigest()


def _manifest_checksums() -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in _MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            fields = line.split("\t")
            checksums[fields[0]] = fields[5]
    return checksums


@pytest.mark.parametrize("artifact_path", sorted(_AS_APPLIED))
def test_applied_file_bytes_match_the_recorded_checksum(artifact_path: str) -> None:
    actual = _sha256(artifact_path)
    assert actual == _AS_APPLIED[artifact_path], (
        f"{artifact_path} hashes to {actual} but the applied ledger recorded "
        f"{_AS_APPLIED[artifact_path]}. Do not edit an applied migration; "
        "restore it and add the next ordinal in the same node directory."
    )


@pytest.mark.parametrize("artifact_path", sorted(_AS_APPLIED))
def test_manifest_declares_the_recorded_checksum(artifact_path: str) -> None:
    assert _manifest_checksums().get(artifact_path) == _AS_APPLIED[artifact_path]


def test_every_declared_file_matches_its_manifest_checksum() -> None:
    checksums = _manifest_checksums()
    assert checksums
    mismatched = sorted(p for p, c in checksums.items() if _sha256(p) != c)
    assert not mismatched, f"files differ from the manifest: {mismatched}"
