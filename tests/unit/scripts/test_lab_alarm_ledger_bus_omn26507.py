# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lab alarm appends its row through the bus append command, with no ledger path (OMN-26507).

The alarm ran the ledger tool's file-resolving append, which took the ledger of record from a
path variable in the launch agent's environment. It now puts the row on stdin of the bus append
command ``ONEX_LEDGER_BUS_APPEND_COMMAND`` names; the unit and its installer name no ledger file.
Each test runs with that path variable unset and no ledger file on disk.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts.lab_alarm import LedgerAppendError, make_ledger_appender

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PLIST = REPO_ROOT / "scripts" / "launchd" / "com.omninode.lab-alarm.plist.template"
INSTALLER = REPO_ROOT / "scripts" / "launchd" / "install-lab-alarm.sh"
CONFIG = REPO_ROOT / "config" / "lab_alarm.json"
PATH_VARIABLE = "ONEX_LEDGER" + "_PATH"
RECORD_VARIABLE = "LAB_ALARM_LEDGER" + "_RECORD"
ENV = {"ONEX_LEDGER_BUS_APPEND_COMMAND": "x", "ONEX_LEDGER_HOST_NAME": "h"}
LEDGER_NAME = "ROLLING_WORK" + "_LEDGER"


def _completed(
    out: str, code: int = 0, err: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, out, err)


def test_ledger_bus_append_puts_the_row_on_stdin_of_the_bus_command() -> None:
    calls: list[tuple[list[str], str]] = []

    def runner(
        argv: Sequence[str], *, timeout: float, stdin: str
    ) -> subprocess.CompletedProcess[str]:
        calls.append((list(argv), stdin))
        return _completed("")

    append = make_ledger_appender(
        {
            "ONEX_LEDGER_BUS_APPEND_COMMAND": "bus-append --bus-lane dev",
            "ONEX_LEDGER_HOST_NAME": "h-test",
        },
        runner=runner,
    )
    append("2026-12-09T00:00:00Z | FRICTION | lane=lab-alarm | a ; $(b) 'c'")
    argv, stdin = calls[0]
    assert argv == [
        "bus-append",
        "--bus-lane",
        "dev",
        "--lane",
        "lab-alarm",
        "--host",
        "h-test",
        "--request-id",
        "rid-1",
        "--rows-file",
        "-",
    ]
    assert (
        stdin
        == "2026-12-09T00:00:00Z | FRICTION | lane=lab-alarm | a ; $(b) 'c' | req=rid-1\n"
    )


def test_ledger_bus_append_refusal_and_timeout_are_ledger_append_errors() -> None:
    def refusing(
        argv: Sequence[str], *, timeout: float, stdin: str
    ) -> subprocess.CompletedProcess[str]:
        return _completed("", 2, "refused: FRICTION row carries no cost")

    with pytest.raises(LedgerAppendError, match=r"exited 2.*no cost"):
        make_ledger_appender(ENV, runner=refusing)("row")

    def hung(
        argv: Sequence[str], *, timeout: float, stdin: str
    ) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(list(argv), timeout)

    with pytest.raises(LedgerAppendError, match="timed out"):
        make_ledger_appender(ENV, runner=hung)("row")


def test_ledger_bus_append_default_runner_feeds_the_row_to_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PATH_VARIABLE, raising=False)
    sink = tmp_path / "received.json"
    script = tmp_path / "fake_bus_append.py"
    script.write_text(
        "import json, sys\n"
        f"open({str(sink)!r}, 'w').write(json.dumps("
        "{'argv': sys.argv[1:], 'stdin': sys.stdin.read()}))\n",
        encoding="utf-8",
    )
    make_ledger_appender(
        {
            "ONEX_LEDGER_BUS_APPEND_COMMAND": f"{sys.executable} {script}",
            "ONEX_LEDGER_HOST_NAME": "h-test",
        }
    )("one | row ; $(x)")
    seen = json.loads(sink.read_text(encoding="utf-8"))
    assert seen["stdin"].startswith("one | row ; $(x) | req=")
    assert seen["argv"][-2:] == ["--rows-file", "-"]
    assert not list(tmp_path.glob("*.md"))


def test_no_ledger_file_path_in_the_lab_alarm_unit_installer_or_config() -> None:
    for path in (PLIST, INSTALLER, CONFIG):
        text = path.read_text(encoding="utf-8")
        assert PATH_VARIABLE not in text, path.name
        assert RECORD_VARIABLE not in text, path.name
        assert LEDGER_NAME not in text, path.name
        assert "onex-ledger" not in text, path.name
    plist = PLIST.read_text(encoding="utf-8")
    assert "ONEX_LEDGER_BUS_APPEND_COMMAND" in plist
    assert "ONEX_LEDGER_BUS_APPEND_COMMAND" in INSTALLER.read_text(encoding="utf-8")
