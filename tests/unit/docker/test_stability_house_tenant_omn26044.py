# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The stability lane's runtimes declare the house tenant (OMN-26044).

omnimarket refuses a delegation terminal that carries no declared tenant (OMN-20651), and the
tenant a terminal carries is the request's, else the runtime's ONEX_TENANT_ID. The stability
lane's runtimes declared none, so every terminal of the lab pass (10 golden cases, run
50460876783 of 2026-12-19) and every scheduled probe was refused by the delegation projection
writer and routed to the dead-letter topic.

The stability lane's tenant_registry_mirror is empty, so the declared identity is the house
slug: the closed legacy mapping resolves it to the house UUID without a mirror row. The dev
lane declares the UUID because its mirror holds the row (OMN-21551).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts.render_runtime_policy_env import load_contract, render_env
from tests.helpers.lane_overlay_fixtures import load_compose

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
TENANT = "ONEX_TENANT_ID"
OPERATOR_OVERRIDE = "STABILITY_TEST_TENANT_ID"
HOUSE_TENANT_SLUG = "omninode"
EXPECTED_ENTRY = f"${{{OPERATOR_OVERRIDE}:-{HOUSE_TENANT_SLUG}}}"
RUNTIMES = ("omninode-runtime", "runtime-effects", "runtime-worker")


def _lane_overlay() -> Path:
    project = render_env(load_contract())["STABILITY_TEST_COMPOSE_PROJECT"]
    for path in sorted((ROOT / "docker").glob("docker-compose.*.yml")):
        match = re.search(r"(?m)^name:\s*(\S+)\s*$", path.read_text(encoding="utf-8"))
        if match and match.group(1) == project:
            return path
    raise AssertionError(f"no compose overlay names project {project!r}")


@pytest.mark.parametrize("service", RUNTIMES)
def test_the_stability_runtime_names_the_house_tenant(service: str) -> None:
    env = load_compose(_lane_overlay())["services"][service]["environment"]
    assert env.get(TENANT) == EXPECTED_ENTRY
