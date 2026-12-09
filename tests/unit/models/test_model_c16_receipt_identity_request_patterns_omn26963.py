# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The C16 request model passes the core Pydantic pattern check the ONEX Validators job runs."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import omnibase_infra.models.model_c16_receipt_identity_request as module
from omnibase_core.validation.checker_pydantic_pattern import PydanticPatternChecker

pytestmark = pytest.mark.unit


def _issues(source: str, path: str) -> list[str]:
    checker = PydanticPatternChecker(path)
    checker.visit(ast.parse(source))
    return checker.issues


def test_the_c16_request_model_has_no_pattern_issue() -> None:
    path = Path(module.__file__)
    assert _issues(path.read_text(), str(path)) == []


def test_a_name_suffixed_string_field_is_a_pattern_issue() -> None:
    """Known bad: the checker flags a field named for an entity."""
    source = "from pydantic import BaseModel\nclass ModelX(BaseModel):\n    credential_other_name: str = ''\n"
    assert _issues(source, "model_x.py") != []
