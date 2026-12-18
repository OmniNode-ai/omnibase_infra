# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The vendored delegation predecessor migrations are declared with their real digests."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FORWARD = ROOT / "docker" / "migrations" / "forward"
LEDGER = FORWARD / "_ledger" / "application-migrations.tsv"
CLASSES = ROOT / "config" / "migration_classes.yaml"

PREDECESSORS = (
    "nodes/node_projection_delegation/0009b_drop_stale_delegation_dashboard_views.sql",
    "nodes/node_projection_delegation/0009c_reset_drifted_delegation_dashboard_views.sql",
    "nodes/node_projection_delegation/0036a_drop_tenant_id_dependent_views_before_0037.sql",
    "nodes/node_projection_savings/075a_reset_drifted_savings_views_before_076.sql",
    "nodes/node_projection_delegation_inference_response/0000z_keep_tenant_rekeyed_shape_before_0001.sql",
    "nodes/node_projection_delegation_inference_response/0000y_keep_tenant_rekeyed_shape_reading_the_job_ledger.sql",
)


@pytest.mark.unit
@pytest.mark.parametrize("relative", PREDECESSORS)
def test_predecessor_is_declared_with_its_sha256(relative: str) -> None:
    digest = hashlib.sha256((FORWARD / relative).read_bytes()).hexdigest()
    rows = [
        line.split("\t")
        for line in LEDGER.read_text().splitlines()
        if line.startswith(relative + "\t")
    ]
    assert len(rows) == 1
    assert rows[0][-1] == digest


@pytest.mark.unit
@pytest.mark.parametrize("relative", PREDECESSORS)
def test_predecessor_is_classified_forward_only(relative: str) -> None:
    line = next(
        (
            entry
            for entry in CLASSES.read_text().splitlines()
            if entry.strip().startswith(f"forward/{relative}:")
        ),
        "",
    )
    assert "forward-only" in line


def _code_lines(sql: str) -> str:
    return "\n".join(
        line for line in sql.splitlines() if not line.lstrip().startswith("--")
    )


@pytest.mark.unit
@pytest.mark.parametrize("relative", PREDECESSORS)
def test_predecessor_builds_no_relation_name_at_run_time(relative: str) -> None:
    """The application SQL gate cannot prove a name built by EXECUTE format()."""
    code = _code_lines((FORWARD / relative).read_text())
    assert "format(" not in code
    assert "v_table" not in code
    assert "v_check" not in code
    assert "v_view" not in code


@pytest.mark.unit
def test_every_node_migration_name_is_one_the_job_accepts() -> None:
    """The k8s Job's validate_node_migration_id refuses the whole run on one bad
    name: ^node:<dir>:[0-9]{3,8}[a-z]?_[a-z0-9_]+\\.sql$ (OMN-26044, 0000zz)."""
    accepted = re.compile(r"[0-9]{3,8}[a-z]?_[a-z0-9_]+\.sql")
    refused = sorted(
        path.relative_to(FORWARD).as_posix()
        for path in (FORWARD / "nodes").glob("*/*.sql")
        if not accepted.fullmatch(path.name)
    )
    assert refused == []
