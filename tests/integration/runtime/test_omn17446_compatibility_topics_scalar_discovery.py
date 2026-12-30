# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17446: scalar compatibility_publish_topics must fail discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths

pytestmark = pytest.mark.integration


def test_scalar_compatibility_publish_topics_is_parse_error(tmp_path: Path) -> None:
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(
        "name: node_scalar_topics\n"
        "node_type: REDUCER_GENERIC\n"
        "contract_version: {major: 1, minor: 0, patch: 0}\n"
        "compatibility_publish_topics: 5\n",
        encoding="utf-8",
    )

    manifest = discover_contracts_from_paths([contract_path])

    assert manifest.total_discovered == 0
    assert manifest.total_errors == 1
    assert manifest.errors[0].reason == "parse_error"
    assert manifest.errors[0].error.startswith("Failed to parse contract:")
    assert (
        "compatibility_publish_topics must be a string or sequence of strings"
        in manifest.errors[0].error
    )
