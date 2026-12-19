# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27718: the delegation_events FORCE migration is fenced and classified."""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = "nodes/node_projection_delegation/0072_force_rls_delegation_events.sql"
FENCE_ID = "node:node_projection_delegation:0072_force_rls_delegation_events.sql"


def test_force_migration_file_exists() -> None:
    assert (ROOT / "docker/migrations/forward" / MIGRATION).is_file()


def test_force_migration_is_in_the_fence_manifest() -> None:
    manifest = yaml.safe_load(
        (ROOT / "docker/migrations/forward/fenced-node-migrations.yaml").read_text()
    )
    entries = {e["id"]: e for e in manifest["fenced_node_migrations"]}
    assert entries[FENCE_ID]["ticket"] == "OMN-27718"


def test_force_migration_is_classified() -> None:
    classes = yaml.safe_load((ROOT / "config/migration_classes.yaml").read_text())
    assert classes["migrations"]["forward/" + MIGRATION] == "forward-only"
