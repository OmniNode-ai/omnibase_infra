# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The forward runner checks its own manifests on every awk a migrate Job can meet (OMN-28271).

The lab roll runs the runner in the postgres:16.4 image, whose awk is mawk 1.3.4 20200120. That mawk reads the
``{n}`` of a pattern as plain text, so a digest test written ``/^[0-9a-f]{64}$/`` refused all 456 rows of a correct
manifest and the Job ended before its first step.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER = REPO_ROOT / "scripts" / "run-forward-migrations.sh"
LEDGER_DIR = REPO_ROOT / "docker" / "migrations" / "forward" / "_ledger"
BLOCKS = "application-migration-blocks.tsv"
#: An awk call's program: the quoted text after its options (``-F '\\t'`` is an option's value, not the program).
_AWK_PROGRAM = re.compile(
    r"\bawk\b(?:\s+-F\s*'[^']*'|\s+-F\s*\S+|\s+-v\s+\S+|\s*\\\n)*\s+'([^']*)'"
)
_INTERVAL = re.compile(r"/[^/\n]*[\])\w]\{\d+(?:,\d*)?\}[^/\n]*/")

pytestmark = pytest.mark.unit


def _validator() -> str:
    text = RUNNER.read_text(encoding="utf-8")
    start = text.index("validate_application_migration_manifest() {")
    return text[start : text.index("\n}\n", start) + 3]


def _validate(
    manifest: Path, path_prefix: Path | None = None
) -> subprocess.CompletedProcess[str]:
    script = (
        "set -eu\n"
        + (f"PATH='{path_prefix}':$PATH\n" if path_prefix else "")
        + f"APPLICATION_MIGRATION_MANIFEST='{manifest}'\n"
        + f"APPLICATION_MIGRATION_BLOCKS='{LEDGER_DIR / BLOCKS}'\n"
        + _first_two_checks()
    )
    return subprocess.run(
        ["sh", "-c", script], capture_output=True, text=True, check=False
    )


def _first_two_checks() -> str:
    body = _validator()
    blocks = re.findall(r"  if ! awk -F '\\t' '.*?\n  fi\n", body, re.DOTALL)
    assert len(blocks) >= 2, "the runner no longer checks both declarations"
    return "".join(blocks[:2])


def test_no_awk_pattern_uses_a_repetition_count() -> None:
    programs = _AWK_PROGRAM.findall(RUNNER.read_text(encoding="utf-8"))
    assert programs, "no awk program was found in the runner"
    assert [m.group(0) for p in programs for m in _INTERVAL.finditer(p)] == []


def test_the_committed_declarations_pass_the_runner_s_own_check() -> None:
    result = _validate(LEDGER_DIR / "application-migrations.tsv")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("digest", ["a" * 63, "a" * 65, "g" * 64, ""])
def test_a_wrong_digest_is_still_refused(tmp_path: Path, digest: str) -> None:
    row = (LEDGER_DIR / "application-migrations.tsv").read_text(encoding="utf-8")
    fields = row.splitlines()[0].split("\t")
    fields[5] = digest
    bad = tmp_path / "application-migrations.tsv"
    bad.write_text("\t".join(fields) + "\n", encoding="utf-8")
    result = _validate(bad)
    assert result.returncode != 0
    assert "application migration manifest" in result.stderr


@pytest.mark.skipif(shutil.which("mawk") is None, reason="mawk is not installed")
def test_mawk_accepts_the_committed_declarations(tmp_path: Path) -> None:
    (tmp_path / "awk").symlink_to(str(shutil.which("mawk")))
    result = _validate(LEDGER_DIR / "application-migrations.tsv", tmp_path)
    assert result.returncode == 0, result.stderr
