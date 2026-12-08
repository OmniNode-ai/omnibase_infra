# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run a CI probe script and read back its JSON record (OMN-26963).

Shared by the scheduled canary handlers. The probe's exit code is the verdict:
0 pass, 1 a finding, anything else could not run. A missing or unreadable
record is never a pass.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

EXIT_PASS = 0
EXIT_FINDINGS = 1


class ProbeRunOutcome:
    """The result of one probe run: a record, or why none was read."""

    def __init__(
        self,
        *,
        returncode: int = -1,
        record: dict[str, object] | None = None,
        failure: str = "",
    ) -> None:
        self.returncode = returncode
        self.record = record
        self.failure = failure

    @property
    def passed(self) -> bool:
        return (
            self.record is not None
            and self.returncode == EXIT_PASS
            and self.record.get("verdict") == "pass"
        )

    @property
    def could_not_run(self) -> bool:
        return self.record is None or self.returncode not in (EXIT_PASS, EXIT_FINDINGS)


def run_probe(
    argv: list[str], *, record_path: str, timeout_seconds: float, label: str
) -> ProbeRunOutcome:
    """Run ``argv`` (which must write its record to ``record_path`` or a temp file)."""
    with tempfile.TemporaryDirectory() as scratch:
        record_file = (
            Path(record_path) if record_path else Path(scratch) / "record.json"
        )
        try:
            done = subprocess.run(
                [*argv, "--record", str(record_file)],
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return ProbeRunOutcome(failure=f"{label} probe did not finish: {exc}")
        try:
            record = json.loads(record_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return ProbeRunOutcome(
                returncode=done.returncode,
                failure=(
                    f"{label} probe exit {done.returncode} left no readable record: "
                    f"{exc}; stderr: {done.stderr.strip()[-400:]}"
                ),
            )
    if not isinstance(record, dict):
        return ProbeRunOutcome(
            returncode=done.returncode, failure=f"{label} record is not an object"
        )
    return ProbeRunOutcome(returncode=done.returncode, record=record)
