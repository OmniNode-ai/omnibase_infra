# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26105: the 15-minute runner drift pass rolls one idle runner of a pool that differs and writes one STATUS row.

A merged pool Compose change reached no running runner because the roll was hand-run and needed a registration token.
The pass reads every secondary CI pool (``drift_report``), and for a pool that differs asks the roll for one runner
(``limit=1``, no token file), then reads the pool again and appends one ledger STATUS carrying ``installed=`` and the
``observed=`` readback.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.nodes.node_deploy_runners import runtime_runner_config_drift as cron
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"


class _Handler:
    """Reads answer from ``readings`` in order per pool prefix; a roll answers ``rolled``."""

    def __init__(
        self,
        readings: dict[str, list[ModelRunnerImageRollResult]],
        rolled: ModelRunnerImageRollResult | None = None,
    ) -> None:
        self.readings = {prefix: list(items) for prefix, items in readings.items()}
        self.rolled = rolled
        self.requests: list[ModelRunnerImageRollRequest] = []

    async def handle(
        self, request: ModelRunnerImageRollRequest
    ) -> ModelRunnerImageRollResult:
        self.requests.append(request)
        if request.drift_report:
            queue = self.readings.get(request.prefix)
            if not queue:
                return ModelRunnerImageRollResult(success=True)
            return queue.pop(0) if len(queue) > 1 else queue[0]
        assert self.rolled is not None
        return self.rolled


def _ci_pools() -> list[tuple[str, str]]:
    fleet = load_runner_fleet_config(FLEET)
    pools: list[tuple[str, str]] = []
    for host in fleet.hosts:
        if host.host == fleet.runner_host:
            continue
        rows = [(host.runner_name_prefix, host.classes)] + [
            (pool.runner_name_prefix, pool.classes) for pool in host.pools
        ]
        pools += [
            (host.host, prefix) for prefix, classes in rows if "action" in classes
        ]
    return pools


def _run(handler: _Handler, rows: list[str]) -> int:
    return cron.main(
        ["--repo-root", str(ROOT), "--fleet-config", str(FLEET)],
        handler=handler,
        append_row=rows.append,
    )


def test_runner_config_drift_pools_are_the_secondary_ci_pools_only() -> None:
    prefixes = {prefix for _host, prefix in cron.secondary_ci_pools(FLEET)}
    assert prefixes == {prefix for _host, prefix in _ci_pools()}
    assert prefixes
    assert not {p for p in prefixes if "customer-plane" in p or "verify" in p}


def test_runner_config_drift_pass_in_sync_pools_roll_nothing_and_write_nothing() -> (
    None
):
    handler = _Handler({})
    rows: list[str] = []
    assert _run(handler, rows) == 0
    assert rows == []
    assert all(request.drift_report for request in handler.requests)


def test_runner_config_drift_pass_rolls_one_runner_without_a_token_and_writes_one_status() -> (
    None
):
    host, prefix = _ci_pools()[0]
    runner = f"{prefix}-2"
    before = ModelRunnerImageRollResult(
        success=True,
        drifted=(f"{runner}=mount:/store/reader",),
        observed=(f"{runner}=mount:/store/reader",),
    )
    after = ModelRunnerImageRollResult(success=True, observed=(f"{runner}=in-sync",))
    handler = _Handler(
        {prefix: [before, after]},
        rolled=ModelRunnerImageRollResult(success=True, recreated=(runner,)),
    )
    rows: list[str] = []
    assert _run(handler, rows) == 0
    (roll,) = [r for r in handler.requests if not r.drift_report]
    assert roll.prefix == prefix and roll.host == host
    assert roll.limit == 1
    assert roll.token_path is None
    assert len(rows) == 1
    row = rows[0]
    assert " | STATUS | " in row
    assert "ticket=OMN-26105" in row
    assert f"installed={host}:{runner}" in row
    assert f"observed={runner}=in-sync" in row


def test_runner_config_drift_pass_that_rolled_nothing_reports_why_and_exits_nonzero() -> (
    None
):
    _host, prefix = _ci_pools()[0]
    runner = f"{prefix}-1"
    before = ModelRunnerImageRollResult(
        success=True, drifted=(f"{runner}=mount:/x",), observed=(f"{runner}=mount:/x",)
    )
    handler = _Handler(
        {prefix: [before]},
        rolled=ModelRunnerImageRollResult(
            success=False,
            error_message="No registration token was given; pass --token-file.",
        ),
    )
    rows: list[str] = []
    assert _run(handler, rows) == 1
    assert len(rows) == 1
    assert "installed=none" in rows[0]
    assert "--token-file" in rows[0]


def test_runner_config_drift_pass_unreadable_pool_is_reported_not_in_sync() -> None:
    _host, prefix = _ci_pools()[0]
    handler = _Handler(
        {
            prefix: [
                ModelRunnerImageRollResult(success=False, error_message="unreadable")
            ]
        }
    )
    rows: list[str] = []
    assert _run(handler, rows) == 1
    assert not [r for r in handler.requests if not r.drift_report]


def test_runner_config_drift_cron_entry_runs_the_pass_every_fifteen_minutes() -> None:
    script = (ROOT / "scripts" / "deploy-runners.sh").read_text(encoding="utf-8")
    (line,) = [
        row
        for row in script.splitlines()
        if "# runner-host-config-drift" in row and "*/15" in row
    ]
    assert "nodes.node_deploy_runners.runtime_runner_config_drift" in line
    assert "--token-file" not in line
    # The install replaces its own previous entry instead of stacking a second one.
    assert "|runner-host-config-drift|" in script
