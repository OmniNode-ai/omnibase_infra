# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The compaction active-work command runs as a real process against a real reader process (OMN-21090).

No monkeypatching: the module is started with ``python -m``, it starts the reader command as a
child process, and the exit code and stdout are read back.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROW_OPEN = (
    "2026-12-13T10:00:00Z | CLAIM | lane=lane-a | ticket=OMN-111 | actor=x | "
    "scope=wire the retry hook into the dispatcher"
)
OPEN_LINE = (
    "OPEN-CLAIM lane=lane-a claim=2026-12-13T10:00:00Z db:1 ticket=OMN-111 host=h1"
)
MODULE = (
    "omnibase_infra.nodes.node_ledger_open_claims_effect.runtime_compaction_active_work"
)


def _reader(path: Path, *, code: int) -> Path:
    path.write_text(
        textwrap.dedent(
            f"""
            import sys
            query = sys.argv[sys.argv.index("--query") + 1]
            if query == "rows":
                print({ROW_OPEN!r})
            else:
                print("open-claims open=1")
                print({OPEN_LINE!r})
            sys.exit({code})
            """
        ),
        encoding="utf-8",
    )
    return path


def _transcript(path: Path, *, boundary: bool) -> Path:
    records: list[dict[str, object]] = [
        {"type": "user", "message": {"role": "user", "content": "start"}}
    ]
    if boundary:
        records.append(
            {"type": "system", "subtype": "compact_boundary", "content": "compacted"}
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _run(transcript: Path, reader: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            MODULE,
            "--transcript",
            str(transcript),
            "--reader-command",
            f"{sys.executable} {reader}",
            "--reader",
            "compaction-active-work",
            "--window-hours",
            "72",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_boundary_transcript_prints_open_item_through_a_real_reader(
    tmp_path: Path,
) -> None:
    done = _run(
        _transcript(tmp_path / "t.jsonl", boundary=True),
        _reader(tmp_path / "reader.py", code=0),
    )
    assert done.returncode == 0, done.stderr
    assert "OMN-111" in done.stdout
    assert "wire the retry hook into the dispatcher" in done.stdout


def test_transcript_without_boundary_prints_nothing(tmp_path: Path) -> None:
    done = _run(
        _transcript(tmp_path / "t.jsonl", boundary=False),
        _reader(tmp_path / "reader.py", code=0),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout == ""


def test_refused_reader_exits_3(tmp_path: Path) -> None:
    done = _run(
        _transcript(tmp_path / "t.jsonl", boundary=True),
        _reader(tmp_path / "reader.py", code=3),
    )
    assert done.returncode == 3
    assert "REFUSED" in done.stderr
