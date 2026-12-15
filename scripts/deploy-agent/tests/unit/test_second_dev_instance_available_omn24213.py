# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24213, superseded by OMN-27587: the second dev instance is declared unavailable again.

OMN-24213 declared it available once its host was back. OMN-27587 (measured
2026-12-14) found its runtime failing every boot since 2026-11-14, so the table
declares it ``available: false`` and an omnimarket dev rebuild resolves to the
default instance. The omnimarket route row stays so restoring is one value.
"""

from __future__ import annotations

import pytest
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.routing import PINNED_DEFAULT_INSTANCE, load_routing_table

pytestmark = pytest.mark.unit

OMNIMARKET_REBUILD = "gha/omnimarket/runtime-rebuild-trigger"


def _omnimarket_instance() -> str:
    table = load_routing_table()
    return next(
        r.instance for r in table.routes if r.requester_repository == "omnimarket"
    )


def test_omnimarket_instance_is_declared_unavailable() -> None:
    table = load_routing_table()
    routed = _omnimarket_instance()
    assert routed != PINNED_DEFAULT_INSTANCE
    assert table.instances[routed].available is False, (
        f"{routed} is declared available, so a rebuild is routed to a stack whose "
        "runtime has failed every boot since 2026-11-14 (OMN-27587)"
    )


def test_omnimarket_dev_rebuild_resolves_to_the_default_instance() -> None:
    table = load_routing_table()
    assert (
        table.route(EnumRuntimeLane.DEV, OMNIMARKET_REBUILD) == PINNED_DEFAULT_INSTANCE
    )


def test_default_instance_stays_available() -> None:
    table = load_routing_table()
    assert table.default_instance == PINNED_DEFAULT_INSTANCE
    assert table.instances[PINNED_DEFAULT_INSTANCE].available is True
