# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-25912: the window and announce checks of the contract name test files.

A hosted ``dod_verify`` kills a check at its per-check ceiling (30 s). The window
check named the whole ``tests/unit/handlers`` directory (1928 tests) to run a few
cases selected with ``-k``, and ran 28 s of the ceiling. Each check names the test
file that holds its cases, so collection stays small.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-25912.yaml"
_FILE_BOUND_IDS = (
    "dod-omn25912-ac2-window",
    "dod-omn25912-ac2-window-requester",
    "dod-omn25912-ac4-announce",
)


def _items() -> dict[str, dict[str, Any]]:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    return {item["id"]: item for item in document["dod_evidence"]}


def _selected_paths(item_id: str) -> list[str]:
    (check,) = _items()[item_id]["checks"]
    words = shlex.split(str(check["check_value"]))
    return [w for w in words if w.startswith(("tests/", "scripts/"))]


@pytest.mark.parametrize("item_id", _FILE_BOUND_IDS)
def test_check_names_test_files_not_a_directory(item_id: str) -> None:
    paths = _selected_paths(item_id)
    assert paths, f"{item_id} names no test path"
    for path in paths:
        assert path.endswith(".py"), f"{item_id} selects {path}, not a test file"


@pytest.mark.parametrize("item_id", _FILE_BOUND_IDS)
def test_named_test_file_exists(item_id: str) -> None:
    root = _CONTRACT.parents[1]
    for path in _selected_paths(item_id):
        assert (root / path).is_file(), f"{item_id} names missing file {path}"
