# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No node migration may grant to role_omnidash by name on a cloud lane.

role_omnidash is created only by ``docker/legacy-rds-fixture/cluster-seed.sql``
and derived per verify slot by ``scripts/provision_db_slot.sh``. No cloud lane
has it, and the migrate Job's identity is NOCREATEROLE, so on cloud dev the Job
died ``BackoffLimitExceeded`` on the first of five such files with ``ERROR: role
"role_omnidash" does not exist`` (cloud dev, 2026-12-10T18:27:47Z),
taking every node migration after it with it.

The five files are not edited: their sha256 is declared in
``_ledger/application-migrations.tsv`` and recorded per lane, so an edit refuses
every lane that already applied them. Each is fenced and replaced by an ordered
successor that resolves the principal at apply time (OMN-27246).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FORWARD = REPO_ROOT / "docker" / "migrations" / "forward"
NODES = FORWARD / "nodes"
FENCE = FORWARD / "fenced-node-migrations.yaml"
LEDGER = FORWARD / "_ledger" / "application-migrations.tsv"
CLASSES = REPO_ROOT / "config" / "migration_classes.yaml"
RUNNER = REPO_ROOT / "scripts" / "run-forward-migrations.sh"

ROLE = "role_omnidash"
TOKEN = re.compile(rf"(?<![A-Za-z0-9_]){ROLE}(?![A-Za-z0-9_])")

# The five measured on cloud dev, each with the successor that replaces it.
SUPERSEDED = {
    "node_projection_consumer_flow/0006_grant_role_omnidash_consumer_flow_windows_retention.sql": "node_projection_consumer_flow/0008_grant_dashboard_reader_consumer_flow_windows_omn27246.sql",
    "node_projection_pr_state/0002_grant_role_omnidash_pr_state_select.sql": "node_projection_pr_state/0003_grant_dashboard_reader_pr_state_omn27246.sql",
    "node_projection_lab_job/0002_grant_role_omnidash_lab_job_state_select.sql": "node_projection_lab_job/0003_grant_dashboard_reader_lab_job_state_omn27246.sql",
    "node_projection_registration/0008_grant_role_omnidash_projection_watermarks.sql": "node_projection_registration/0009_grant_dashboard_reader_projection_watermarks_omn27246.sql",
    "node_projection_work_ledger/0005_grant_role_omnidash_work_ledger_rows_select.sql": "node_projection_work_ledger/0014_grant_dashboard_reader_work_ledger_rows_omn27246.sql",
}

pytestmark = pytest.mark.unit


def _executable(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("--")
    ]


def _fenced_ids() -> set[str]:
    return set(
        re.findall(r'^\s*-\s*id:\s*"([^"]*)"', FENCE.read_text(encoding="utf-8"), re.M)
    )


def _ledger_rows() -> dict[str, str]:
    rows = {}
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        rows[fields[0]] = fields[5]
    return rows


def _names_the_role_unguarded(path: Path) -> bool:
    """Grants to the literal role with no pg_roles guard around them."""
    lines = _executable(path)
    if not any(TOKEN.search(line) for line in lines):
        return False
    return "pg_roles" not in "\n".join(lines)


def test_every_migration_that_names_the_role_unguarded_is_fenced() -> None:
    fenced = _fenced_ids()
    unfenced = sorted(
        str(path.relative_to(NODES))
        for path in NODES.rglob("*.sql")
        if _names_the_role_unguarded(path)
        and f"node:{path.parent.name}:{path.name}" not in fenced
    )
    assert unfenced == [], (
        f"these grant to role_omnidash by name and would stop a cloud lane: {unfenced}"
    )


@pytest.mark.parametrize(("old", "successor"), sorted(SUPERSEDED.items()))
def test_each_superseded_id_is_fenced_and_has_an_ordered_successor(
    old: str, successor: str
) -> None:
    node, old_name = old.split("/")
    successor_node, successor_name = successor.split("/")
    assert f"node:{node}:{old_name}" in _fenced_ids()
    assert successor_node == node
    path = NODES / successor
    assert path.is_file()
    # Append-only: the successor holds a unique ordinal in its node stream, and a
    # later migration may follow it.
    prefix = successor_name.split("_")[0]
    same_ordinal = [p.name for p in path.parent.glob(f"{prefix}_*.sql")]
    assert same_ordinal == [successor_name]
    assert int(successor_name.split("_")[0]) > int(old_name.split("_")[0])


@pytest.mark.parametrize("successor", sorted(SUPERSEDED.values()))
def test_each_successor_resolves_the_principal_it_grants_to(successor: str) -> None:
    text = (NODES / successor).read_text(encoding="utf-8")
    statements = "\n".join(_executable(NODES / successor))
    # Nothing is granted to the literal role, and nothing asserts on it.
    assert not TOKEN.search(statements.replace("'role_omnidash'", "", 1)) or (
        "pg_roles" in statements
    )
    assert "FROM pg_catalog.pg_roles WHERE rolname = 'role_omnidash'" in statements
    # The fall-back is the role the migration itself connects as, which is the
    # same principal the runtime's omnidash DSN names on a cloud lane.
    assert "target_role := current_user" in statements
    # Both branches grant with static SQL (the application database SQL gate
    # cannot prove a dynamic relation target): role_omnidash by name where it
    # exists, CURRENT_USER where it does not.
    assert "EXECUTE" not in statements
    assert "TO role_omnidash;" in statements
    assert "TO CURRENT_USER;" in statements
    # The assertion reads back the principal that was actually granted.
    assert "AND grantee = target_role" in statements
    assert "RAISE EXCEPTION" in text


@pytest.mark.parametrize(
    "relative", sorted(list(SUPERSEDED) + list(SUPERSEDED.values()))
)
def test_declared_checksum_matches_the_file_on_disk(relative: str) -> None:
    rows = _ledger_rows()
    key = f"nodes/{relative}"
    assert key in rows, f"{key} is not declared in application-migrations.tsv"
    on_disk = hashlib.sha256((NODES / relative).read_bytes()).hexdigest()
    assert rows[key] == on_disk


@pytest.mark.parametrize("successor", sorted(SUPERSEDED.values()))
def test_each_successor_declares_a_migration_class(successor: str) -> None:
    # forward-only, not expand-only: the grant sits in a DO block, which the
    # class checker cannot read (OMN-19344 rule RB).
    assert f"forward/nodes/{successor}: forward-only" in CLASSES.read_text(
        encoding="utf-8"
    )


def test_no_lane_release_un_gates_a_superseded_id() -> None:
    """A release would re-introduce the wall these ids were fenced for."""
    runner = RUNNER.read_text(encoding="utf-8")
    block = runner[runner.index("LANE_RELEASED_NODE_MIGRATION_IDS=") :]
    block = block[: block.index("is_lane_released_node_migration()")]
    for old in SUPERSEDED:
        node, name = old.split("/")
        assert f"node:{node}:{name}" not in block
