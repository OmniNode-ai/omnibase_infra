# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""After a compaction boundary in a transcript, the open active-work items are printed (OMN-21090).

Operator ruling 2026-12-13T14:42:20Z: a compaction drops goals, decisions and requirements, so
the open ones must be read back from the ledger and shown again. The transcript is replayed;
the items come from the ledger reader node, never from a file.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from omnibase_infra.handlers import ledger_bus_calls
from omnibase_infra.handlers.handler_compaction_active_work import (
    HandlerCompactionActiveWork,
    LedgerReadRefusedError,
)
from omnibase_infra.models.model_compaction_active_work_request import (
    ModelCompactionActiveWorkRequest,
)
from omnibase_infra.nodes.node_ledger_open_claims_effect.runtime_compaction_active_work import (
    main,
)

pytestmark = pytest.mark.unit

ROW_OPEN = (
    "2026-12-13T10:00:00Z | CLAIM | lane=lane-a | ticket=OMN-111 | actor=x | "
    "scope=wire the retry hook into the dispatcher"
)
ROW_DONE = "2026-12-13T09:00:00Z | CLAIM | lane=lane-d | ticket=OMN-222 | scope=old"
OPEN_LINE = (
    "OPEN-CLAIM lane=lane-a claim=2026-12-13T10:00:00Z db:1 ticket=OMN-111 host=h1"
)


def _transcript(path: Path, *, boundary: bool) -> Path:
    records: list[dict[str, object]] = [
        {"type": "user", "message": {"role": "user", "content": "start"}},
        {"type": "assistant", "message": {"role": "assistant", "content": "ok"}},
    ]
    if boundary:
        records += [
            {
                "type": "system",
                "subtype": "compact_boundary",
                "content": "Conversation compacted",
            },
            {
                "type": "user",
                "isCompactSummary": True,
                "message": {"role": "user", "content": "summary"},
            },
        ]
    records.append({"type": "user", "message": {"role": "user", "content": "go on"}})
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


class Reader:
    def __init__(self, code: int = 0) -> None:
        self.code = code
        self.queries: list[str] = []

    def __call__(
        self, argv: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        query = argv[argv.index("--query") + 1]
        self.queries.append(query)
        out = (
            [ROW_DONE, ROW_OPEN]
            if query == "rows"
            else ["open-claims open=1", OPEN_LINE]
        )
        return subprocess.CompletedProcess(
            argv, self.code, stdout="".join(f"{x}\n" for x in out), stderr="refused\n"
        )


def _request(path: Path) -> ModelCompactionActiveWorkRequest:
    return ModelCompactionActiveWorkRequest(
        transcript_path=str(path),
        reader_command="/venv/bin/python -m reader_module",
        reader="compaction-active-work",
        window_hours=72,
    )


def test_replayed_boundary_prints_each_open_item_with_ticket_and_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = Reader()
    monkeypatch.setattr(ledger_bus_calls.subprocess, "run", reader)
    result = HandlerCompactionActiveWork().handle(
        _request(_transcript(tmp_path / "t.jsonl", boundary=True))
    )
    assert result.compacted is True
    assert [i.ticket for i in result.items] == ["OMN-111"]
    assert result.items[0].next_step == "wire the retry hook into the dispatcher"
    assert "OMN-111" in result.report
    assert "wire the retry hook into the dispatcher" in result.report
    assert "OMN-222" not in result.report
    assert reader.queries == ["open-claims", "rows"]


def test_transcript_without_a_boundary_prints_nothing_and_reads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = Reader()
    monkeypatch.setattr(ledger_bus_calls.subprocess, "run", reader)
    result = HandlerCompactionActiveWork().handle(
        _request(_transcript(tmp_path / "t.jsonl", boundary=False))
    )
    assert result.compacted is False
    assert result.report == ""
    assert reader.queries == []


def test_a_refused_reader_after_a_boundary_is_a_refusal_never_an_empty_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger_bus_calls.subprocess, "run", Reader(code=3))
    with pytest.raises(LedgerReadRefusedError):
        HandlerCompactionActiveWork().handle(
            _request(_transcript(tmp_path / "t.jsonl", boundary=True))
        )


def test_command_line_prints_the_report_and_exits_3_on_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _transcript(tmp_path / "t.jsonl", boundary=True)
    argv = [
        "--transcript",
        str(path),
        "--reader-command",
        "/venv/bin/python -m reader_module",
        "--reader",
        "compaction-active-work",
        "--window-hours",
        "72",
    ]
    monkeypatch.setattr(ledger_bus_calls.subprocess, "run", Reader())
    assert main(argv) == 0
    assert "OMN-111" in capsys.readouterr().out
    monkeypatch.setattr(ledger_bus_calls.subprocess, "run", Reader(code=3))
    assert main(argv) == 3
