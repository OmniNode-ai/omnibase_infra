# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The two calls a host-side caller makes to the work ledger over the bus (OMN-20547, OMN-26507).

Not a handler: the handlers that read the ledger rows, read the open claims and append a row all
call through here, so the reader command line and the append command line are built in one place.

READ. ``call_reader`` runs the ledger reader node
(``python -m omnimarket.nodes.node_work_ledger_reader_effect``) for one named reader and query. A
reader that exits 3 (not in the overlays' ``moved_readers``), 1 (stale), 69 (unreadable) or cannot
be run is a refusal (:class:`LedgerReadRefusedError`): nothing is read from the ledger file in its
place.

CONSENT AND TIPS (OMN-28262). ``read_consent_row`` answers the one OPERATOR-CONSENT row stamped at a
cited instant, and ``ledger_holds`` whether a row of the last 30 days holds a text. Both ask the
reader command of the environment; no reader command, or no answer, is a refusal.

WRITE. ``append_row_over_bus`` runs the bus append command (omnimarket's ``work-ledger append``)
with the row on stdin and ``--lane``, ``--host``, ``--request-id`` and ``--rows-file -`` on its
command line. ``onex-ledger`` is not used for it: that tool takes the ledger file path as its target
even in bus mode.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Mapping

from omnibase_infra.models.operational_timeouts import TIMEOUTS

READER_MODULE = "omnimarket.nodes.node_work_ledger_reader_effect"
_ROW_STAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
# The widest window a rows read takes (the reader node's own bound).
_WIDEST_WINDOW_HOURS = 30 * 24


class LedgerReadRefusedError(OSError):
    """The ledger was not read; the message names why (an OSError, so a caller that
    treats an unreadable ledger file as a refusal treats this the same way)."""


def call_reader(
    reader_command: str,
    reader: str,
    query: str,
    window_hours: int | None,
    extra: tuple[str, ...] = (),
) -> list[str]:
    """One reader call; the lines it printed, or a refusal."""
    argv = [
        *shlex.split(reader_command),
        "--reader",
        reader,
        "--query",
        query,
        *(() if window_hours is None else ("--window-hours", str(window_hours))),
        *extra,
    ]
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=TIMEOUTS.ledger_reader_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LedgerReadRefusedError(f"ledger reader {query} not run: {exc}") from exc
    if proc.returncode != 0:
        summary = (proc.stderr or "").strip().splitlines()[-1:] or ["no output"]
        raise LedgerReadRefusedError(
            f"ledger reader exit {proc.returncode} ({query}): {summary[0]}"
        )
    return (proc.stdout or "").splitlines()


def reader_command_from(environ: Mapping[str, str]) -> str:
    """``ONEX_LEDGER_READER_COMMAND``, else the reader node on the bus append's interpreter."""
    declared = environ.get("ONEX_LEDGER_READER_COMMAND", "").strip()
    if declared:
        return declared
    append = environ.get("ONEX_LEDGER_BUS_APPEND_COMMAND", "").strip()
    if append:
        return f"{shlex.quote(shlex.split(append)[0])} -m {READER_MODULE}"
    raise LedgerReadRefusedError(
        "no ledger reader command: set ONEX_LEDGER_READER_COMMAND or "
        "ONEX_LEDGER_BUS_APPEND_COMMAND"
    )


def read_consent_row(environ: Mapping[str, str], reader: str, stamp: str) -> str:
    """The one OPERATOR-CONSENT row stamped ``stamp``, or a refusal."""
    if _ROW_STAMP.match(stamp) is None:
        raise LedgerReadRefusedError(
            f"consent citation {stamp!r} is not a row stamp YYYY-MM-DDTHH:MM:SSZ"
        )
    lines = call_reader(
        reader_command_from(environ),
        reader,
        "row-at",
        None,
        ("--at", stamp, "--kind", "OPERATOR-CONSENT"),
    )
    rows = [x for x in lines if x.startswith(f"{stamp} | OPERATOR-CONSENT |")]
    if len(rows) != 1:
        raise LedgerReadRefusedError(
            f"expected one OPERATOR-CONSENT row stamped {stamp}, "
            f"the ledger reader answered {len(rows)}"
        )
    return rows[0]


def ledger_holds(environ: Mapping[str, str], reader: str, text: str) -> bool:
    """True when a ledger row of the last 30 days holds ``text``."""
    lines = call_reader(
        reader_command_from(environ),
        reader,
        "rows",
        _WIDEST_WINDOW_HOURS,
        ("--term", text),
    )
    return any(text in line for line in lines)


def append_row_over_bus(
    command: str,
    *,
    lane: str,
    host: str,
    row: str,
    request_id: str,
    env: Mapping[str, str],
    timeout: float | None,
) -> str:
    """Append ``row`` through the bus append command; ``""`` when it took it, else why not."""
    argv = [
        *shlex.split(command),
        "--lane",
        lane,
        "--host",
        host,
        "--request-id",
        request_id,
        "--rows-file",
        "-",
    ]
    try:
        done = subprocess.run(
            argv,
            input=f"{row} | req={request_id}\n",
            capture_output=True,
            text=True,
            env=dict(env),
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"append-command-failed:{type(exc).__name__}"
    if done.returncode != 0:
        tail = done.stderr.strip()[-300:].replace("\n", " | ")
        return f"append-command-exit-{done.returncode}: {tail}".rstrip(": ")
    return ""


__all__ = [
    "LedgerReadRefusedError",
    "append_row_over_bus",
    "call_reader",
    "ledger_holds",
    "read_consent_row",
    "reader_command_from",
]
