# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The code job table and its writer's grant come from omnimarket's files (OMN-28279).

omnimarket's capability-map writer counts each ended code job in
``delegation_capability_code_jobs``. The table must exist, and the runtime must
resolve the writer's grant, before omnimarket's change can follow.

Failure modes this file catches:
  F1 a vendored file is absent or differs from the omnimarket source (git blob id);
  F2 its ledger row is absent, carries another sha256, or the wrong scope;
  F3 its class is wrong, or the FORCE step is not fenced, or the create step is;
  F4 a shipped topology instance does not carry the writer's table privileges.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_FORWARD = _ROOT / "docker" / "migrations" / "forward"
_NODE = "node_projection_delegation_capability_map"
_TABLE = "delegation_capability_code_jobs"
_CREATE = f"0003_create_{_TABLE}.sql"
_FORCE_RLS = f"0004_force_rls_{_TABLE}.sql"
_FINAL_TESTS = f"0005_add_{_TABLE}_final_tests.sql"
# (file, git blob id of omnimarket's source file)
_FILES = [
    (_CREATE, "0f9c709d98a73b65a2f29c9093144ce2568eed39"),
    (_FORCE_RLS, "ce98e1856edb0b72185b7e7f33ddb51f8ac89ff8"),
    (_FINAL_TESTS, "c1b887b6d66cb538ab5a97250beaed846250a8f5"),
]
_PROFILES = sorted((_ROOT / "src/omnibase_infra/topology/instances").glob("*.yaml"))


def _blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@pytest.mark.parametrize(("name", "blob"), _FILES)
def test_code_jobs_migration_is_vendored(name: str, blob: str) -> None:
    vendored = _FORWARD / "nodes" / _NODE / name
    assert vendored.is_file(), f"{name} is not vendored"
    assert _blob_id(vendored.read_bytes()) == blob


@pytest.mark.parametrize(("name", "blob"), _FILES)
def test_code_jobs_ledger_row_binds_the_vendored_bytes(name: str, blob: str) -> None:
    rel = f"nodes/{_NODE}/{name}"
    ledger = _FORWARD / "_ledger" / "application-migrations.tsv"
    rows = [line.split("\t") for line in ledger.read_text("utf-8").splitlines()]
    (row,) = [r for r in rows if r[0] == rel]
    owner = f"node:{_NODE}"
    assert row[1:5] == [owner, owner, "tenant", f"{owner}:{name}"]
    assert row[5] == hashlib.sha256((_FORWARD / rel).read_bytes()).hexdigest()


@pytest.mark.parametrize(("name", "blob"), _FILES)
def test_code_jobs_migration_is_declared_forward_only(name: str, blob: str) -> None:
    path = _ROOT / "config" / "migration_classes.yaml"
    declared = yaml.safe_load(path.read_text("utf-8"))["migrations"]
    assert declared.get(f"forward/nodes/{_NODE}/{name}") == "forward-only"


def test_code_jobs_only_the_force_rls_step_is_fenced() -> None:
    path = _FORWARD / "fenced-node-migrations.yaml"
    fenced = {
        e["id"]
        for e in yaml.safe_load(path.read_text("utf-8"))["fenced_node_migrations"]
    }
    assert f"node:{_NODE}:{_FORCE_RLS}" in fenced
    assert f"node:{_NODE}:{_CREATE}" not in fenced


@pytest.mark.parametrize("instance", _PROFILES, ids=lambda p: p.stem)
def test_code_jobs_writer_privileges_are_in_the_topology(instance: Path) -> None:
    topology = yaml.safe_load(instance.read_text("utf-8"))
    principal = topology["databases"]["application"]["principals"][
        "tenant_projection_writer"
    ]
    (grant,) = [
        g
        for g in principal["grants"]
        if g["object_type"] == "TABLE"
        and g["schema"] == "public"
        and _TABLE in g["objects"]
    ]
    # access read_write: the runtime refuses the binding without all three.
    assert set(grant["privileges"]) == {"SELECT", "INSERT", "UPDATE"}
