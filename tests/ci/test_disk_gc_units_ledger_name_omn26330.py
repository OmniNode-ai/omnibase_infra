# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No disk-gc unit or installer spells the ledger file's name (OMN-26330, OMN-22917).

The ledger file census counts a ``.service`` comment that spells the ledger
file's name as a reader, because the census does not strip comments from that
suffix. Two prose comments in ``deploy/disk-gc`` did (OMN-26330); they say
"the rolling work ledger".

The one executable read left in those units was the ``--ledger`` argument of
``onex-worktree-prune.service`` and the file check of
``install-worktree-prune.sh``. omniclaude's ``worktree_auto_prune.py`` now
reads the CLAIM and TERMINAL rows through the work-ledger reader node (reader
name ``worktree-auto-prune``) and takes no ``--ledger`` argument, so both are
gone (OMN-22917). The positive control scans a line that spells the name, so
the zeros are real.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

UNIT_DIR = Path(__file__).resolve().parents[2] / "deploy" / "disk-gc"
# Spelled in two parts so this module is not itself a census hit.
LEDGER_FILE_NAME = "ROLLING_WORK" + "_LEDGER"


def _lines_naming_the_ledger(unit: Path) -> list[str]:
    return [
        line
        for line in unit.read_text(encoding="utf-8").splitlines()
        if LEDGER_FILE_NAME in line
    ]


def test_the_disk_gc_unit_comments_do_not_spell_the_ledger_file_name() -> None:
    offenders = {
        unit.name: hits
        for unit in sorted(UNIT_DIR.glob("*.service"))
        if (
            hits := [
                line
                for line in _lines_naming_the_ledger(unit)
                if line.lstrip().startswith("#")
            ]
        )
    }
    assert offenders == {}, (
        "a comment in a disk-gc unit spells the ledger file's name, which the "
        f"census counts as a reader: {offenders}"
    )


def test_no_disk_gc_unit_or_installer_spells_the_ledger_file_name() -> None:
    offenders = {
        path.name: hits
        for path in sorted(UNIT_DIR.iterdir())
        if path.suffix in {".service", ".sh", ".timer"}
        and (hits := _lines_naming_the_ledger(path))
    }
    assert offenders == {}, (
        "a disk-gc unit or installer names the ledger file, which the census "
        f"counts as a reader: {offenders}"
    )


def test_the_prune_unit_exec_start_hands_the_classifier_no_ledger_argument() -> None:
    unit = (UNIT_DIR / "onex-worktree-prune.service").read_text(encoding="utf-8")
    exec_start = [line for line in unit.splitlines() if line.startswith("ExecStart=")]
    assert len(exec_start) == 1
    assert "--worktrees-root" in exec_start[0]
    assert "--ledger " not in exec_start[0]


def test_the_scan_sees_a_line_that_spells_the_ledger_file_name(
    tmp_path: Path,
) -> None:
    """Positive control: a line naming the file is found, so the zeros above are real."""
    planted = tmp_path / "planted.service"
    planted.write_text(f"ExecStart=/bin/true --ledger /x/{LEDGER_FILE_NAME}.md\n")
    assert _lines_naming_the_ledger(planted) == [
        f"ExecStart=/bin/true --ledger /x/{LEDGER_FILE_NAME}.md"
    ]
