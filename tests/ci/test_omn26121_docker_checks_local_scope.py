# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The two OMN-26121 render checks that need the docker CLI run in the local Done gate.

The hosted verifier's runtime image has no ``docker`` binary, so a check that
renders a compose file fails there with ``FileNotFoundError: 'docker'``. Both
items keep every clause; only where they run is declared.
"""

from __future__ import annotations

from pathlib import Path

import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26121.yaml"

DOCKER_ITEMS = (
    "dod-omn26121-ac7-stability-declaration-render",
    "dod-omn26121-ac15-runtime-infisical",
)
RENDER_TEST = "tests/integration/infra/test_stability_test_runtime_compose_render.py"


def _unscoped_docker_items(contract: dict) -> list[str]:
    by_id = {i["id"]: i for i in contract["dod_evidence"]}
    return [
        name
        for name in DOCKER_ITEMS
        if by_id[name].get("execution_scope") != "local_done_gate"
    ]


def test_docker_render_items_are_local_done_gate() -> None:
    contract = yaml.safe_load(CONTRACT.read_text())
    assert _unscoped_docker_items(contract) == []


def test_docker_render_items_keep_their_checks() -> None:
    contract = yaml.safe_load(CONTRACT.read_text())
    by_id = {i["id"]: i for i in contract["dod_evidence"]}
    for name in DOCKER_ITEMS:
        checks = by_id[name]["checks"]
        assert len(checks) == 1
        assert checks[0]["check_type"] == "test_passes"
        assert RENDER_TEST in checks[0]["check_value"]


def test_an_unscoped_docker_item_is_refused() -> None:
    planted = {"dod_evidence": [{"id": n, "checks": []} for n in DOCKER_ITEMS]}
    assert _unscoped_docker_items(planted) == list(DOCKER_ITEMS)
