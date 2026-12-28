# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Close a delegate receipt whose client process ended before recording (OMN-18925).

``onex delegate`` files an ``in_flight`` receipt before it waits for the
terminal. A client ended with ``SIGKILL`` runs no code, so that receipt would
read ``in_flight`` for ever. The next run on the same state root closes it.

A receipt is stale when the process named by its ``writer_pid`` no longer
exists. A reused process id reads as alive and leaves the receipt as it is. The
check is by process id, so it holds only for a state root one host writes.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from omnibase_core.enums.enum_skill_result_status import EnumSkillResultStatus
from omnibase_infra.enums.enum_delegate_incomplete_class import (
    EnumDelegateIncompleteClass,
)

__all__ = ["close_stale_receipts", "read_in_flight_receipt"]

#: Receipts last written before this are not read, which bounds the scan.
_SCAN_WINDOW_SECONDS = 7 * 24 * 3600
#: A provisional receipt is small; a larger file holds a terminal.
_PROVISIONAL_MAX_BYTES = 16 * 1024


def _read_object(path: Path) -> dict[str, object]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def read_in_flight_receipt(path: Path) -> dict[str, object]:
    """The receipt at ``path`` while it is still provisional, else empty."""
    receipt = _read_object(path)
    if receipt.get("terminal_class") != EnumDelegateIncompleteClass.IN_FLIGHT.value:
        return {}
    return receipt


def _process_has_ended(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


def _in_flight_of_ended_client(path: Path) -> dict[str, object]:
    """The receipt at ``path`` when it is stale, else an empty mapping."""
    if not _process_has_ended(read_in_flight_receipt(path).get("writer_pid")):
        return {}
    # Read again: the client may have written its terminal and exited between
    # the first read and the process check.
    return read_in_flight_receipt(path)


def _recorded_outcome(
    run_dir: Path, correlation_id: object
) -> tuple[str, EnumSkillResultStatus] | None:
    """What this run's own ``workflow_result.json`` says, when it has one.

    The file must be stamped with this run id, and a terminal payload in it must
    name this run's correlation id. ``completed`` with no such payload is not
    believed.
    """
    data = _read_object(run_dir / "workflow_result.json")
    result = data.get("result")
    if data.get("run_id") != run_dir.name or not isinstance(result, str):
        return None
    terminal = data.get("terminal_payload")
    payload = terminal.get("payload") if isinstance(terminal, dict) else None
    if not isinstance(payload, dict):
        payload = {}
    named = payload.get("correlation_id")
    if named is not None and named != correlation_id:
        return None
    if result == "completed" and named is None:
        return None
    if payload.get("status") == "failed":
        return result, EnumSkillResultStatus.FAILED
    status = {
        "completed": EnumSkillResultStatus.SUCCESS,
        "partial": EnumSkillResultStatus.PARTIAL,
    }.get(result, EnumSkillResultStatus.FAILED)
    return result, status


def _seconds_since(written_at: object) -> int | None:
    if not isinstance(written_at, str):
        return None
    try:
        dispatched = datetime.fromisoformat(written_at)
        return max(0, int((datetime.now(UTC) - dispatched).total_seconds()))
    except (ValueError, TypeError):
        return None


def _replace(path: Path, receipt: dict[str, object]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
    Path(handle.name).replace(path)


def _close(path: Path) -> bool:
    receipt = _in_flight_of_ended_client(path)
    if not receipt:
        return False
    seconds = _seconds_since(receipt.get("written_at"))
    since = "an unknown time" if seconds is None else f"{seconds} s"
    outcome = _recorded_outcome(path.parent, receipt.get("correlation_id"))
    if outcome is None:
        status = EnumSkillResultStatus.FAILED
        found = "no outcome of this run is recorded on this host"
    else:
        status = outcome[1]
        receipt["workflow_result"] = outcome[0]
        found = f"workflow_result.json reads {outcome[0]}"
    receipt.update(
        {
            "terminal_class": EnumDelegateIncompleteClass.CLIENT_ENDED.value,
            "status": status.value,
            "seconds_since_dispatch": seconds,
            "closed_at": datetime.now(UTC).isoformat(),
            "failure_reason": (
                f"client ended before recording: closed {since} after dispatch; {found}"
            ),
        }
    )
    _replace(path, receipt)
    return True


def close_stale_receipts(state_root: Path) -> tuple[str, ...]:
    """Close every stale ``in_flight`` receipt under ``state_root``.

    Returns the run ids closed. A receipt that cannot be read or written is left
    as it is: closing an old run must not stop the run that is starting.
    """
    oldest = time.time() - _SCAN_WINDOW_SECONDS
    closed: list[str] = []
    for path in (state_root / "runs").glob("*/receipt.json"):
        try:
            stat = path.stat()
            if stat.st_mtime < oldest or stat.st_size > _PROVISIONAL_MAX_BYTES:
                continue
            if _close(path):
                closed.append(path.parent.name)
        except OSError:
            continue
    return tuple(sorted(closed))
