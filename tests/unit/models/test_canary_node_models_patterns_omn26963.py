# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The C11 and C12 canary request and result models pass the core Pydantic pattern check."""

from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType

import pytest

import omnibase_infra.models.model_c11_negative_paths_request as c11_request
import omnibase_infra.models.model_c11_negative_paths_result as c11_result
import omnibase_infra.models.model_c12_provider_catalogue_request as c12_request
import omnibase_infra.models.model_c12_provider_catalogue_result as c12_result
import omnibase_infra.models.model_c28_consumer_flow_request as c28_request
import omnibase_infra.models.model_c28_consumer_flow_result as c28_result
import omnibase_infra.models.model_chain_canary_check_request as chain_request
import omnibase_infra.models.model_chain_canary_check_result as chain_result
from omnibase_core.validation.checker_pydantic_pattern import PydanticPatternChecker

pytestmark = pytest.mark.unit


def _issues(source: str, path: str) -> list[str]:
    checker = PydanticPatternChecker(path)
    checker.visit(ast.parse(source))
    return checker.issues


@pytest.mark.parametrize(
    "module",
    [
        c11_request,
        c11_result,
        c12_request,
        c12_result,
        c28_request,
        c28_result,
        chain_request,
        chain_result,
    ],
)
def test_the_canary_models_have_no_pattern_issue(module: ModuleType) -> None:
    path = Path(str(module.__file__))
    assert _issues(path.read_text(), str(path)) == []


def test_a_name_suffixed_string_field_is_a_pattern_issue() -> None:
    """Known bad: the checker flags a field named for an entity."""
    source = "from pydantic import BaseModel\nclass ModelX(BaseModel):\n    credential_other_name: str = ''\n"
    assert _issues(source, "model_x.py") != []
