# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27587: an omnimarket merge is routed to the dev stack that is kept current.

Measured 2026-12-14. The second Docker dev stack holds a runtime whose last boot
was 2026-11-14 and failed every retry; every job its deploy agent holds from
2026-11-14 to 2026-12-11 failed with ``no last healthy dev revision; refusing
runtime replacement``. The default instance's lane is the one the dev head is
rolled onto (181 successful rolls since 2026-11-14). A route that names the
dead stack sends an omnimarket merge to a lane that cannot take it, so that
instance is declared unavailable and its route row stays: restoring it is one
value change (OMN-21402).

The test reads every name from the committed table, so it states the rule and
not the lane.
"""

from __future__ import annotations

import pytest

from scripts.ci.deploy_lane_verify_route import load_table, resolve

pytestmark = pytest.mark.unit


def _omnimarket_route() -> dict[str, str]:
    rows = [
        row
        for row in load_table()["routes"]
        if row["requester_repository"] == "omnimarket"
    ]
    assert len(rows) == 1, "one omnimarket route row, kept so restoring is one value"
    return rows[0]


def test_the_instance_the_omnimarket_route_names_is_declared_unavailable() -> None:
    table = load_table()
    named = _omnimarket_route()["instance"]
    assert named != table["default_instance"]
    assert table["instances"][named].get("available") is False


def test_an_omnimarket_merge_resolves_to_the_default_instance() -> None:
    table = load_table()
    default = table["default_instance"]
    resolved = resolve(table, runtime_lane="dev", requested_by="gha/omnimarket/pr-7802")
    verify = table["instances"][default]["verify"]
    assert resolved.instance == default
    assert resolved.targets.receipt_lane == verify["receipt_lane"]
    assert resolved.targets.deploy_agent_url == verify["deploy_agent_url"]


def test_the_default_instance_stays_available() -> None:
    table = load_table()
    assert table["instances"][table["default_instance"]].get("available", True)
