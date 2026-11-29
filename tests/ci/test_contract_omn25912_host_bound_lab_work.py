# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-25912: the host-bound items of ``contracts/OMN-25912.yaml`` run on a lab host.

The AC5 job-record read and the integration proof need h201 or a lab host, which a
hosted runner cannot reach. Each is a local Done gate item that binds no criterion
and reaches the lab through the workspace ``onex lab-work run`` on the dev bus lane
at the checked-out sha (the same shape as ``contracts/OMN-26712.yaml``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-25912.yaml"
_HOST_BOUND_IDS = (
    "dod-omn25912-ac5-integrated",
    "dod-omn25912-ac5-recreates-only",
    "dod-omn25912-integration-proof",
)
_WRAPPER = '"${OMNI_HOME:?}/omnibase_infra/scripts/onex" lab-work run'


def _items() -> dict[str, dict[str, Any]]:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    return {item["id"]: item for item in document["dod_evidence"]}


def _command(item_id: str) -> str:
    (check,) = _items()[item_id]["checks"]
    return str(check["check_value"])


@pytest.mark.parametrize("item_id", _HOST_BOUND_IDS)
def test_host_bound_item_is_local_done_gate_and_binds_no_criterion(
    item_id: str,
) -> None:
    item = _items()[item_id]
    assert item.get("execution_scope") == "local_done_gate"
    assert not item.get("binds_ac")


@pytest.mark.parametrize("item_id", _HOST_BOUND_IDS)
def test_host_bound_item_uses_the_workspace_wrapper_on_the_dev_lane_at_head(
    item_id: str,
) -> None:
    """The venv's own ``onex`` lacks ``lab-work``; no ssh, which does not resolve."""
    command = _command(item_id)
    assert _WRAPPER in command
    assert " onex lab-work run" not in command
    assert "--bus-lane dev" in command
    assert "git rev-parse HEAD" in command
    assert "ssh " not in command


@pytest.mark.parametrize("item_id", _HOST_BOUND_IDS)
def test_host_bound_item_listens_briefly_for_placement(item_id: str) -> None:
    """The verifier kills a check at 30 s; the default advertisement window cost ~30 s."""
    assert "--window 3" in _command(item_id)


def test_job_record_reads_stay_on_h201() -> None:
    assert "--host h201" in _command("dod-omn25912-ac5-integrated")
    assert "--host h201" in _command("dod-omn25912-ac5-recreates-only")


def test_hosted_items_stay_hosted() -> None:
    items = _items()
    for item_id in (
        "dod-omn25912-ac5-wiring",
        "dod-omn25912-ac5-recreates-only-read",
    ):
        assert items[item_id]["binds_ac"] == ["AC5"]
        assert items[item_id].get("execution_scope") in (None, "hosted")
