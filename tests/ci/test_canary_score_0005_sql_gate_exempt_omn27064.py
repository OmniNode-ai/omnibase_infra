# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27064: canary 0005 restates the policy on the legacy public table."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ci.check_application_database_sql import (
    _is_legacy_default_schema_sql_path,
)

pytestmark = pytest.mark.unit

_NODE_DIR = Path("docker/migrations/forward/nodes/node_canary_score_reducer")


def test_0005_is_exempt_like_its_0002_and_0003_siblings() -> None:
    for name in (
        "0002_capability_scores_tenant_id_and_rls.sql",
        "0003_capability_scores_tenant_id_to_uuid.sql",
        "0005_capability_scores_policy_type_aware_restatement.sql",
    ):
        assert _is_legacy_default_schema_sql_path(_NODE_DIR / name)


def test_exemption_is_exact_path_only() -> None:
    assert not _is_legacy_default_schema_sql_path(
        _NODE_DIR / "0006_capability_scores_other.sql"
    )
