# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Prove forwarder-effect models pass infra pattern validation with the existing exemptions."""

from pathlib import Path

import pytest

from omnibase_infra.validation import infra_validators as validators

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MODELS_DIR = (
    _REPO_ROOT
    / "src"
    / "omnibase_infra"
    / "nodes"
    / "node_bus_forwarder_effect"
    / "models"
)


def test_models_pass_with_existing_exemptions_only() -> None:
    """No exemption is added for this node's models: the list only shrinks."""
    result = validators.validate_infra_patterns(directory=_MODELS_DIR)
    assert result.metadata is not None
    assert result.metadata.files_processed > 0
    assert result.errors == []
    assert result.is_valid is True
