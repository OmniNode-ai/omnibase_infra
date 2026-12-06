# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26316: the 24 GiB dev main memory limit is bound in OMN-26316's own contract.

The memory-limit change was first filed under another ticket whose live text is a sibling
repository's ci failure. It belongs to OMN-26316 (the dev runtime answers /health inside its
start period; a runtime thrashing in swap against a 6 GiB limit does not), so its evidence
is an item of ``contracts/OMN-26316.yaml`` that binds the live ticket's AC4, and no second
contract carries it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_CONTRACT = _ROOT / "contracts" / "OMN-26316.yaml"
_ITEM_ID = "dod-omn26316-dev-main-memory-24gib"
_TEST_FILE = "tests/unit/runtime/test_dev_runtime_memory_limit_oom_omn26316.py"


def _items() -> list[dict[str, Any]]:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    return [i for i in document["dod_evidence"] if i["id"] == _ITEM_ID]


def test_memory_item_is_bound_to_the_live_ac4_in_this_contract() -> None:
    (item,) = _items()
    assert item["binds_ac"] == ["AC4"]
    commands = [c["check_value"] for c in item["checks"]]
    assert any(_TEST_FILE in c for c in commands)
    assert any("render_runtime_policy_env.py --check-env-file" in c for c in commands)


def test_no_other_ticket_contract_carries_the_memory_change() -> None:
    assert not (_ROOT / "contracts" / "OMN-26933.yaml").exists()
