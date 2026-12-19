# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27952 -- the stability lane's ``gateway_workflows`` carries every column the gateway reads.

Recorded incident (2026-12-19 13:17:46Z, the stability lane runtime log, one dispatched C16
receipt identity run, the same signature as scheduled runs 63 to 65): ``POST /v1/workflows``
answered 500 and the runtime logged::

    asyncpg.exceptions.UndefinedColumnError: column "terminal_prompt_tokens" does not exist

raised from the gateway's ``admit()`` read (omnimarket ``node_workflow_gateway_effect``,
``store_postgres.py``, ``_SQL_FETCH_ROW_COLUMNS``). ``RECORDED_ADMIT_SELECT_COLUMNS`` is that
SELECT's column list as read from the running image. ``public.gateway_workflows`` on the lane was
created by ``tenant_identity_schema.sql`` (create where absent, never altered) and lacked three
columns the cloud migration 20261215_gateway_workflows_terminal_token_split.sql adds.

These pins read the committed seam files as data: every recorded column is created by the create
step or added by the token split seam, the seam is idempotent, gated and nullable, the gateway
lane file and the cloud apply entry both reach it before the readback, and the readback declares
the three columns (it raises on a column present but not declared). The live behaviour is proved
by ``tests/integration/migrations/test_gateway_workflows_terminal_token_split_runner_omn27952.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from omnibase_infra.topology.application_database import load_topology_profile
from omnibase_infra.validation.application_database_domain_enforcement import (
    lint_application_database_sql,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
SEAMS = ROOT / "docker" / "migrations" / "seams"
SEAM = SEAMS / "gateway_workflows_terminal_token_split.sql"
SCHEMA = SEAMS / "tenant_identity_schema.sql"
READBACK = SEAMS / "tenant_identity_schema_readback.sql"
LANE = SEAMS / "tenant_identity_gateway_lane.sql"
CLOUD_ENTRY = SEAMS / "cloud" / "apply_cloud_database.sql"

# The recorded admit SELECT, in the order the gateway wrote it (position 21 on, the three that failed).
RECORDED_ADMIT_SELECT_COLUMNS: tuple[str, ...] = (
    "workflow_id",
    "tenant_id",
    "workflow_type",
    "status",
    "envelope_id",
    "correlation_id",
    "command_topic",
    "submitted_at",
    "updated_at",
    "terminal_model_used",
    "terminal_total_tokens",
    "terminal_latency_ms",
    "terminal_route",
    "terminal_provider",
    "terminal_credential_source",
    "result_content",
    "terminal_failure_class",
    "terminal_failure_code",
    "terminal_failure_reason",
    "terminal_remediation",
    "terminal_rule_evaluations",
    "terminal_prompt_tokens",
    "terminal_completion_tokens",
)
SPLIT_COLUMNS = (
    "terminal_prompt_tokens",
    "terminal_completion_tokens",
    "terminal_cost_usd",
)


def _text(path: Path) -> str:
    assert path.is_file(), f"{path} does not exist"
    return path.read_text(encoding="utf-8")


def _sql_lines(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("--"))


def _created_gateway_workflows_columns() -> set[str]:
    create = re.search(
        r"CREATE TABLE public\.gateway_workflows \((?P<body>.*?)\n    \);",
        _text(SCHEMA),
        re.DOTALL,
    )
    assert create is not None, (
        "tenant_identity_schema.sql has no gateway_workflows CREATE"
    )
    names = set()
    for line in create.group("body").splitlines():
        match = re.match(r"\s+([a-z_]+)\s+(?!KEY|NOT)\S", line)
        if match and match.group(1) != "CONSTRAINT":
            names.add(match.group(1))
    return names


def _seam_added_columns() -> set[str]:
    sql = _sql_lines(_text(SEAM))
    alter = re.search(r"ALTER\s+TABLE\s+public\.gateway_workflows(?P<body>[^;]*);", sql)
    assert alter is not None, "the seam has no ALTER TABLE public.gateway_workflows"
    return set(
        re.findall(r"ADD\s+COLUMN\s+IF\s+NOT\s+EXISTS\s+([a-z_]+)", alter.group("body"))
    )


def test_every_recorded_admit_column_exists_after_create_plus_seam() -> None:
    available = _created_gateway_workflows_columns() | _seam_added_columns()
    missing = [c for c in RECORDED_ADMIT_SELECT_COLUMNS if c not in available]
    assert not missing, (
        f"the gateway's admit SELECT reads {missing}, which neither the create step "
        "nor the token split seam gives the lane's gateway_workflows"
    )


def test_seam_adds_the_three_columns_nullable_without_default_idempotently() -> None:
    assert _seam_added_columns() == set(SPLIT_COLUMNS)
    sql = _sql_lines(_text(SEAM))
    alter = re.search(r"ALTER\s+TABLE[^;]*;", sql)
    assert alter is not None
    assert not re.search(r"NOT\s+NULL|\bDEFAULT\b", alter.group(0), re.IGNORECASE), (
        "the split columns are nullable and undefaulted: existing rows must be unchanged"
    )
    assert "terminal_cost_usd numeric(14, 6) NULL" in alter.group(0)


def test_seam_alter_sits_inside_the_table_gate_with_named_skips() -> None:
    sql = _sql_lines(_text(SEAM))
    db_gate = sql.index("datname = :'cloud_database'")
    connect = sql.index(r'\connect :"cloud_database"')
    table_gate = sql.index("to_regclass('public.gateway_workflows') IS NOT NULL")
    alter = sql.index("ALTER TABLE public.gateway_workflows")
    assert db_gate < connect < table_gate < alter
    gate = re.search(r"\\if :table_present\b(?P<body>.*?)\\endif", sql, re.DOTALL)
    assert gate is not None
    then_branch, sep, else_branch = gate.group("body").partition(r"\else")
    assert sep and "ALTER TABLE" in then_branch and "ALTER TABLE" not in else_branch
    assert "skip  gateway_workflows terminal token split (table" in else_branch
    assert "skip  gateway_workflows terminal token split (database" in sql


def test_seam_reads_the_columns_back_and_raises_on_drift() -> None:
    block = re.search(
        r"DO\s+\$(?P<tag>\w+)\$(?P<body>.*?)\$(?P=tag)\$", _text(SEAM), re.DOTALL
    )
    assert block is not None
    body = block.group("body")
    for needle in (
        "col.found_type IS NULL",
        "col.found_nullable <> 'YES'",
        "RAISE EXCEPTION",
    ):
        assert needle in body
    for column in SPLIT_COLUMNS:
        assert f"'{column}'" in body


def test_seam_has_no_unqualified_application_relation_target() -> None:
    """The application database SQL gate (OMN-15361) reads ``INTO <name>`` as a relation target."""
    violations = lint_application_database_sql(
        _text(SEAM), load_topology_profile("local")
    )
    assert violations == ()


def test_seam_issues_no_grant_and_writes_no_row() -> None:
    sql = _sql_lines(_text(SEAM)).upper()
    for verb in ("GRANT ", "INSERT ", "UPDATE ", "DELETE ", "DROP ", "TRUNCATE "):
        assert verb not in sql, f"the seam must not run {verb.strip()}"


@pytest.mark.parametrize("entry", [LANE, CLOUD_ENTRY], ids=["lab-lane", "cloud-entry"])
def test_entry_reaches_the_seam_after_expiry_and_before_the_readback(
    entry: Path,
) -> None:
    sql = _sql_lines(_text(entry))
    expiry = sql.index("tenant_api_keys_expiry.sql")
    split = sql.index("gateway_workflows_terminal_token_split.sql")
    readback = sql.index("tenant_identity_schema_readback.sql")
    assert expiry < split < readback


def test_readback_declares_the_three_columns_with_their_types() -> None:
    sql = _text(READBACK)
    for line in (
        "gateway_workflows|column|terminal_prompt_tokens|integer|YES|",
        "gateway_workflows|column|terminal_completion_tokens|integer|YES|",
        "gateway_workflows|column|terminal_cost_usd|numeric|YES|",
    ):
        assert line in sql, f"the readback does not declare {line!r}"
