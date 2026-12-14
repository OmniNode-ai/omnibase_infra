# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Command line of the post-compaction active-work print, for a SessionStart(compact) hook (OMN-21090).

Prints the open ledger CLAIMs when the transcript holds a compact_boundary record and prints
nothing otherwise. Exit 0 answered, 3 refused (reason on stderr): an unread ledger is never
shown as an empty list.

    python -m omnibase_infra.nodes.node_ledger_open_claims_effect.runtime_compaction_active_work \\
        --transcript <jsonl> --reader-command <cmd> --reader <name> --window-hours <n>
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from omnibase_infra.handlers.handler_compaction_active_work import (
    LedgerReadRefusedError,
    print_active_work,
)
from omnibase_infra.models.model_compaction_active_work_request import (
    ModelCompactionActiveWorkRequest,
)

EXIT_OK = 0
EXIT_REFUSED = 3


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report, or refuse with exit 3."""
    parser = argparse.ArgumentParser(prog="runtime_compaction_active_work")
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--reader-command", required=True)
    parser.add_argument("--reader", required=True)
    parser.add_argument("--window-hours", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        result = print_active_work(
            ModelCompactionActiveWorkRequest(
                transcript_path=args.transcript,
                reader_command=args.reader_command,
                reader=args.reader,
                window_hours=args.window_hours,
            )
        )
    except (LedgerReadRefusedError, OSError, ValidationError) as exc:
        sys.stderr.write(f"runtime_compaction_active_work: REFUSED: {exc}\n")
        return EXIT_REFUSED
    if result.report:
        sys.stdout.write(f"{result.report}\n")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
