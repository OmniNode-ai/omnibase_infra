# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26044: a lane that holds 0037 back does not run its predecessor 0036a.

THE RECORDED FAILURE (a compose lane's forward-migration, exit 3 at
2026-12-19T01:13Z)::

    [forward-migration]   apply node:node_projection_delegation:0036a_drop_tenant_id_dependent_views_before_0037.sql...
    ERROR:  OMN-26044: views read delegation_events.tenant_id that no pending
    migration recreates (projection_cost_savings_overview,
    projection_delegation_daily, projection_delegation_model_routing,
    projection_delegation_quality_gate, projection_delegation_quality_weekly,
    projection_delegation_savings, projection_delegation_savings_series,
    projection_delegation_summary, projection_delegation_token_usage); rebuild
    them first, this migration never uses CASCADE

THE ROOT CAUSE, MEASURED ON THAT LANE. ``delegation_events.tenant_id`` is
``text`` there and ``0037`` (the retype to uuid) is in the operator fence, which
only the dev lane releases. ``0037`` therefore never runs on the lane and nothing
ever retypes the column. ``0036a`` exists only to clear the views that would stop
``0037``'s retype; it is not in the fence, so the compose runner applied it on a
lane where its successor is held, found nine dependent views whose creating
migrations are already recorded (nothing would recreate them), and refused, as it
is written to. The refusal is correct for the staging Job, which runs ``0037``.
It is a false stop on a lane that holds ``0037`` back, and it ended the run before
the seams phase.

THE FIX is in the runner, not the SQL: the runner gates ``0036a`` with its successor
(``node_gate_id``), so it is fenced while ``0037`` is fenced and released where
``0037`` is released. Where ``0037`` is released (the dev lane) ``0036a`` still runs
first and its guard still refuses an unknown reader, so nothing is loosened. The
fence manifest cannot name ``0036a``: the staging Job reads the same manifest and
must keep applying it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.scripts import test_node_migration_fence_parity as _fence
from tests.scripts.test_forward_migration_advisory_lock import PgTarget, _psql

pg_target = _fence.pg_target
node_db = _fence.node_db

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "run-forward-migrations.sh"
_FORWARD = REPO_ROOT / "docker" / "migrations" / "forward"

_NODE = "node_projection_delegation"
_0036A = "0036a_drop_tenant_id_dependent_views_before_0037.sql"
_0037 = "0037_delegation_events_uuid_mixed_representation_guard_before_set_role.sql"
_AFTER = "0038_a_migration_after_the_held_pair.sql"
_ID_0036A = f"node:{_NODE}:{_0036A}"
_ID_0037 = f"node:{_NODE}:{_0037}"
_ID_AFTER = f"node:{_NODE}:{_AFTER}"

# The nine views the stability lane's 0036a named, read from the failure above.
_DEPENDENT_VIEWS = (
    "projection_cost_savings_overview",
    "projection_delegation_daily",
    "projection_delegation_model_routing",
    "projection_delegation_quality_gate",
    "projection_delegation_quality_weekly",
    "projection_delegation_savings",
    "projection_delegation_savings_series",
    "projection_delegation_summary",
    "projection_delegation_token_usage",
)

_PROOF_TIMEOUT = _fence._RUNNER_PROOF_PYTEST_TIMEOUT_SECONDS

# The lane's database shape: tenant_id still text, nine views reading it.
_STABILITY_SHAPE = """\
CREATE TABLE public.delegation_events (tenant_id text, payload text);
CREATE VIEW public.projection_cost_savings_overview AS SELECT tenant_id FROM public.delegation_events;
CREATE VIEW public.projection_delegation_daily AS SELECT tenant_id FROM public.delegation_events;
CREATE VIEW public.projection_delegation_model_routing AS SELECT tenant_id FROM public.delegation_events;
CREATE VIEW public.projection_delegation_quality_gate AS SELECT tenant_id FROM public.delegation_events;
CREATE VIEW public.projection_delegation_quality_weekly AS SELECT tenant_id FROM public.delegation_events;
CREATE VIEW public.projection_delegation_savings AS SELECT tenant_id FROM public.delegation_events;
CREATE VIEW public.projection_delegation_savings_series AS SELECT tenant_id FROM public.delegation_events;
CREATE VIEW public.projection_delegation_summary AS SELECT tenant_id FROM public.delegation_events;
CREATE VIEW public.projection_delegation_token_usage AS SELECT tenant_id FROM public.delegation_events;
"""


@pytest.fixture
def held_pair_tree(tmp_path: Path) -> Path:
    """The real 0036a beside a marker 0037 (fenced, as shipped) and a later control."""
    forward = tmp_path / "migrations" / "forward"
    forward.mkdir(parents=True)
    (forward / "001_noop.sql").write_text("SELECT 1;\n")
    node_dir = forward / "nodes" / _NODE
    node_dir.mkdir(parents=True)
    shutil.copyfile(_FORWARD / "nodes" / _NODE / _0036A, node_dir / _0036A)
    (node_dir / _0037).write_text(
        f"CREATE TABLE public.{_fence._marker_for(_ID_0037)} (id INT);\n"
    )
    (node_dir / _AFTER).write_text(
        f"CREATE TABLE public.{_fence._marker_for(_ID_AFTER)} (id INT);\n"
    )
    _fence._write_fence_manifest(forward, (_ID_0037,))
    _fence._write_grandfather_manifest(forward)
    _fence._write_application_ledger_contract(forward)
    return forward


def _seed(pg_target: PgTarget, node_db: str) -> PgTarget:
    scoped = PgTarget(
        host=pg_target.host,
        port=pg_target.port,
        user=pg_target.user,
        password=pg_target.password,
        dbname=node_db,
    )
    _psql(scoped, _STABILITY_SHAPE)
    return scoped


@pytest.mark.integration
@pytest.mark.timeout(_PROOF_TIMEOUT)
def test_lane_holding_0037_runs_past_0036a_and_leaves_the_views(
    pg_target: PgTarget, held_pair_tree: Path, node_db: str
) -> None:
    """GREEN: the stability shape no longer ends the run at 0036a."""
    scoped = _seed(pg_target, node_db)

    result = _fence._run(RUNNER, pg_target, held_pair_tree, node_db)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "OMN-26044" not in result.stderr
    assert (
        f"SKIP (operator-gated, see OMN-14974/OMN-15313/OMN-15335/OMN-15343): {_ID_0036A}"
        in (result.stdout)
    ), f"0036a was not skipped with its held successor:\n{result.stdout}"
    # It ran past the pair: the control after 0037 applied.
    assert _fence._table_exists(pg_target, node_db, _fence._marker_for(_ID_AFTER)), (
        "the run stopped at the held pair; the later migration never applied"
    )
    # 0037 stayed held, and 0036a dropped nothing.
    assert not _fence._table_exists(pg_target, node_db, _fence._marker_for(_ID_0037)), (
        "the fenced 0037 was applied"
    )
    for view in _DEPENDENT_VIEWS:
        assert (
            _psql(scoped, f"SELECT to_regclass('public.{view}') IS NOT NULL") == "t"
        ), f"{view} was dropped"
    assert (
        _psql(
            scoped,
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'public.delegation_events'::regclass "
            "AND attname = 'tenant_id'",
        )
        == "text"
    )
    # A skip is never recorded: releasing 0037 later must still run 0036a first.
    ledger = _fence._ledger_ids(pg_target, node_db)
    assert _ID_0036A not in ledger and _ID_0037 not in ledger
    assert _ID_AFTER in ledger


@pytest.mark.integration
@pytest.mark.timeout(_PROOF_TIMEOUT)
def test_lane_releasing_0037_still_runs_0036a_and_its_guard_still_refuses(
    pg_target: PgTarget, held_pair_tree: Path, node_db: str
) -> None:
    """The guard is not loosened: where 0037 will run, 0036a runs and refuses."""
    _seed(pg_target, node_db)

    result = _fence._run(RUNNER, pg_target, held_pair_tree, node_db, lane="dev")

    assert result.returncode != 0, result.stdout + result.stderr
    assert _ID_0036A not in "".join(
        ln for ln in result.stdout.splitlines() if "SKIP" in ln
    )
    assert f"apply {_ID_0036A}" in result.stdout
    assert (
        "views read delegation_events.tenant_id that no pending migration recreates"
        in result.stderr
    )
    assert not _fence._table_exists(pg_target, node_db, _fence._marker_for(_ID_AFTER))


def test_the_held_pair_is_a_real_fenced_successor_that_sorts_after_its_predecessor() -> (
    None
):
    """The declared pair names files that exist, a fenced successor and an unfenced predecessor."""
    runner = RUNNER.read_text(encoding="utf-8")
    assert "node:node_projection_delegation:0036a_*) echo " in runner
    assert _ID_0037 in runner
    assert (_FORWARD / "nodes" / _NODE / _0036A).is_file()
    assert (_FORWARD / "nodes" / _NODE / _0037).is_file()
    fenced = _fence.manifest_ids()
    assert _ID_0037 in fenced
    assert _ID_0036A not in fenced, (
        "0036a is fenced: the staging Job reads the same manifest and would stop "
        "applying it, so the hold must stay in the runner"
    )
    assert _0037 > _0036A
