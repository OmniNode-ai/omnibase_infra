# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit-level proof that the topology instance files declare role_omnidash as
read-only on public.generation_events and that the write grants are limited to
the two dashboard tables (consumer_flow_windows, projection_watermarks).

Jonah's ruling on OMN-27016 (2026-12-12): the dashboard writes only those two
tables; the runtime writers own the event tables. Migration
``node_projection_delegation/0071`` takes the write away in the database; these
checks keep the declaration from drifting back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
INSTANCE_ROOT = REPO_ROOT / "src" / "omnibase_infra" / "topology" / "instances"

_INSTANCES = tuple(sorted(path.stem for path in INSTANCE_ROOT.glob("*.yaml")))

_WRITES = {"INSERT", "UPDATE", "DELETE", "TRUNCATE"}
_DASHBOARD_WRITES = {
    ("omninode_internal", "consumer_flow_windows"),
    ("omninode_internal", "projection_watermarks"),
}


def _load(instance: str) -> dict[str, Any]:
    path = INSTANCE_ROOT / f"{instance}.yaml"
    with path.open() as fh:
        return yaml.safe_load(fh)


def _grants_for_role_omnidash(instance: str) -> list[dict[str, Any]]:
    doc = _load(instance)
    return doc["databases"]["application"]["principals"]["role_omnidash"]["grants"]


@pytest.mark.parametrize("instance", _INSTANCES)
def test_generation_events_is_read_only_for_role_omnidash(instance: str) -> None:
    grants = _grants_for_role_omnidash(instance)
    matching = [
        g
        for g in grants
        if g["object_type"] == "TABLE"
        and g.get("schema") == "public"
        and "generation_events" in g["objects"]
    ]
    assert len(matching) == 1, (
        f"expected one TABLE grant naming generation_events, got {len(matching)}"
    )
    assert matching[0]["privileges"] == ["SELECT"]


@pytest.mark.parametrize("instance", _INSTANCES)
def test_role_omnidash_writes_only_the_two_dashboard_tables(instance: str) -> None:
    grants = _grants_for_role_omnidash(instance)
    write_pairs: set[tuple[str, str]] = set()
    for g in grants:
        if g["object_type"] != "TABLE":
            continue
        if not set(g["privileges"]) & _WRITES:
            continue
        for table in g["objects"]:
            write_pairs.add((g.get("schema", ""), table))
    assert write_pairs == _DASHBOARD_WRITES
