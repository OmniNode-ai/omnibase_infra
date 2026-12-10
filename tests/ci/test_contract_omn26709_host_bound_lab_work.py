# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26709: the host-bound items of ``contracts/OMN-26709.yaml`` run on a lab host.

The post-deploy read of the dev runtime container needs Docker on the host that runs the
dev containers (h201), which neither a hosted runner nor the gate host has. It is a local
Done gate item that binds no criterion and reaches h201 through the workspace
``onex lab-work run`` on the dev bus lane at the checked-out sha (the shape of
``contracts/OMN-25912.yaml``). The ``onex validate`` item goes through the workspace
wrapper because a bare ``onex`` is not on the gate host's PATH.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26709.yaml"
_POST_DEPLOY_ID = "dod-omn26709-post-deploy-guard-in-image"
_INTEGRATION_ID = "dod-omn26709-integration-proof-guard"
_WRAPPER = '"${OMNI_HOME:?}/omnibase_infra/scripts/onex"'


def _items() -> dict[str, dict[str, Any]]:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    return {item["id"]: item for item in document["dod_evidence"]}


def _commands(item_id: str) -> list[str]:
    return [
        str(c["check_value"])
        for c in _items()[item_id]["checks"]
        if c["check_type"] == "command"
    ]


@pytest.mark.parametrize("item_id", [_POST_DEPLOY_ID, _INTEGRATION_ID])
def test_host_bound_item_is_local_done_gate_and_binds_no_criterion(
    item_id: str,
) -> None:
    item = _items()[item_id]
    assert item.get("execution_scope") == "local_done_gate"
    assert not item.get("binds_ac")


def test_post_deploy_reads_go_through_lab_work_on_h201_at_head() -> None:
    commands = _commands(_POST_DEPLOY_ID)
    assert len(commands) == 2
    for command in commands:
        assert f"{_WRAPPER} lab-work run" in command
        assert "--bus-lane dev" in command
        assert "--host h201" in command
        assert "git rev-parse HEAD" in command
        assert "--window 15" in command
        assert "-- python3 -c " in command
        assert not command.startswith("docker ")


def test_post_deploy_reads_never_name_docker_as_the_lab_work_executable() -> None:
    # `onex lab-work run` refuses any executable outside its allowlist and `docker` is
    # not on it (the unit came back status=refused on 2026-11-29), so the container is
    # read by an allowed `python3` that runs `docker exec` on the host.
    for command in _commands(_POST_DEPLOY_ID):
        tail = command.split(" -- ", 1)[1]
        assert tail.split()[0] == "python3"
        assert '"docker","exec","omninode-runtime"' in tail.replace(" ", "")


def test_post_deploy_placement_window_outlasts_the_advertisement_cadence() -> None:
    # Hosts advertise about every ten seconds; a 3 s listen window missed h201 on
    # 2026-11-29 and the unit was refused with could_not_check, so the window is 15 s.
    for command in _commands(_POST_DEPLOY_ID):
        (window,) = re.findall(r"--window (\d+)", command)
        assert int(window) >= 15


def test_post_deploy_reads_keep_their_predicates() -> None:
    joined = " ".join(_commands(_POST_DEPLOY_ID))
    assert "handler_cloud_lab_guard import refuse_in_cloud_mode" in joined
    assert "^runner_host.*invalid$" in joined
    assert "/app/config/runner_fleet.yaml" in joined


def test_onex_validate_uses_the_workspace_wrapper_not_a_bare_onex() -> None:
    (validate,) = [c for c in _commands(_INTEGRATION_ID) if " validate " in c]
    assert validate.startswith(f"env PYTHONDONTWRITEBYTECODE=1 {_WRAPPER} validate ")
    assert validate.endswith("src/omnibase_infra/nodes/node_cloud_lab_guard_effect")


def test_acceptance_criteria_stay_bound_by_hosted_items() -> None:
    items = _items()
    for item_id, ac in (
        ("dod-omn26709-ac1-shipped-files-clean", "AC1"),
        ("dod-omn26709-ac2-cloud-mode-refusal", "AC2"),
        ("dod-omn26709-ac3-cloud-start-no-lab-values", "AC3"),
    ):
        assert items[item_id]["binds_ac"] == [ac]
        assert items[item_id].get("execution_scope") in (None, "hosted")
