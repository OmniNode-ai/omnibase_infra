# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node runtime for ``runner-config-drift``: the 15-minute pass that rolls one idle runner of a drifted pool (OMN-26105).

Run as ``python -m omnibase_infra.nodes.node_deploy_runners.runtime_runner_config_drift``.
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Protocol

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)


class ProtocolRunnerRoll(Protocol):
    async def handle(
        self, request: ModelRunnerImageRollRequest
    ) -> ModelRunnerImageRollResult: ...


def _sanitize(value: str) -> str:
    """Replace newlines and pipe characters so a cell never breaks the row format."""
    return value.replace("\n", " ").replace("\r", " ").replace("|", "/")


def secondary_ci_pools(fleet_config: Path) -> list[tuple[str, str]]:
    """Return (host, runner_name_prefix) for every pool of every fleet host whose
    host != fleet.runner_host and whose classes include "action"."""
    fleet = load_runner_fleet_config(fleet_config)
    pools: list[tuple[str, str]] = []
    for host in fleet.hosts:
        if host.host == fleet.runner_host:
            continue
        rows: list[tuple[str, tuple[str, ...]]] = [
            (host.runner_name_prefix, host.classes)
        ] + [(pool.runner_name_prefix, pool.classes) for pool in host.pools]
        pools += [
            (host.host, prefix) for prefix, classes in rows if "action" in classes
        ]
    return pools


def _default_append_row(ledger_append_cmd: str) -> Callable[[str], None]:
    """Return a function that appends a row via subprocess or stdout."""

    def append(row: str) -> None:
        if ledger_append_cmd:
            subprocess.run(shlex.split(ledger_append_cmd) + [row], check=True)
        else:
            sys.stdout.write(row + "\n")

    return append


def _format_row(
    lane: str,
    ticket: str,
    prefix: str,
    installed: str,
    observed: str,
    text: str,
) -> str:
    """Format a single STATUS ledger row."""
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    parts = [
        ts,
        "STATUS",
        f"lane={_sanitize(lane)}",
        f"ticket={_sanitize(ticket)}",
        f"pool={_sanitize(prefix)}",
        f"installed={_sanitize(installed)}",
        f"observed={_sanitize(observed)}",
        _sanitize(text),
    ]
    return " | ".join(parts)


async def _run_pass(
    handler: ProtocolRunnerRoll,
    pools: list[tuple[str, str]],
    repo_root: Path,
    fleet_config: Path,
    lane: str,
    ticket: str,
    append_row: Callable[[str], None],
) -> int:
    """Run the drift pass over all pools. Returns 0 if all succeeded, 1 if any failed."""
    any_failed = False

    for host, prefix in pools:
        # Step 1: drift report
        reading = await handler.handle(
            ModelRunnerImageRollRequest(
                host=host,
                prefix=prefix,
                repo_root=repo_root,
                fleet_config=fleet_config,
                drift_report=True,
            )
        )

        if not reading.success:
            error_text = reading.error_message or "unreadable"
            append_row(
                _format_row(
                    lane=lane,
                    ticket=ticket,
                    prefix=prefix,
                    installed="none",
                    observed="unreadable",
                    text=error_text or "the roll recreated nothing",
                )
            )
            any_failed = True
            continue

        # Step 2: no drift, nothing to do
        if not reading.drifted:
            continue

        # Step 3: roll one runner
        roll = await handler.handle(
            ModelRunnerImageRollRequest(
                host=host,
                prefix=prefix,
                repo_root=repo_root,
                fleet_config=fleet_config,
                drift_report=False,
                limit=1,
                skip_build=True,
            )
        )

        if not roll.success:
            first_drifted = reading.drifted[0] if reading.drifted else ""
            error_text = roll.error_message or ""
            append_row(
                _format_row(
                    lane=lane,
                    ticket=ticket,
                    prefix=prefix,
                    installed="none",
                    observed=first_drifted,
                    text=error_text or "the roll recreated nothing",
                )
            )
            any_failed = True
            continue

        # Step 4: read back after roll
        after = await handler.handle(
            ModelRunnerImageRollRequest(
                host=host,
                prefix=prefix,
                repo_root=repo_root,
                fleet_config=fleet_config,
                drift_report=True,
            )
        )

        # Build installed value
        if roll.recreated:
            installed = f"{host}:{','.join(roll.recreated)}"
        else:
            installed = f"{host}:none"

        # Build observed value
        if roll.recreated:
            recreated_set = set(roll.recreated)
            filtered_observed = tuple(
                entry
                for entry in after.observed
                if any(entry.startswith(f"{r}=") for r in recreated_set)
            )
            observed_str = ";".join(filtered_observed) if filtered_observed else ""
        else:
            observed_str = ";".join(after.observed)

        append_row(
            _format_row(
                lane=lane,
                ticket=ticket,
                prefix=prefix,
                installed=installed,
                observed=observed_str,
                text="one idle runner recreated from the synced Compose, no registration token used",
            )
        )

    return 1 if any_failed else 0


def main(
    argv: list[str] | None = None,
    *,
    handler: ProtocolRunnerRoll | None = None,
    append_row: Callable[[str], None] | None = None,
) -> int:
    """Exit 0 when no pool failed, 1 when any failed."""
    parser = argparse.ArgumentParser(
        description="Drift-check and roll secondary CI runner pools."
    )
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--fleet-config", type=Path, required=True)
    parser.add_argument("--lane", default="runner-config-drift")
    parser.add_argument("--ticket", default="OMN-26105")
    parser.add_argument("--ledger-append-cmd", default="")
    args = parser.parse_args(argv)

    if handler is None:
        handler = HandlerRunnerImageRoll()

    if append_row is None:
        append_row = _default_append_row(args.ledger_append_cmd)

    pools = secondary_ci_pools(args.fleet_config)

    return asyncio.run(
        _run_pass(
            handler=handler,
            pools=pools,
            repo_root=args.repo_root,
            fleet_config=args.fleet_config,
            lane=args.lane,
            ticket=args.ticket,
            append_row=append_row,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
