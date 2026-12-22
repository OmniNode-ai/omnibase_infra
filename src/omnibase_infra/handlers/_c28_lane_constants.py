# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""C28 collection expectations of the bus lane access (OMN-28024).

The topics and kinds are the C28 node's contract settings (``contracts/contract_c28_lane_settings.py``); a
test holds them, and the constants here, equal to the board probe's, which grades the same lane
through docker.
"""

from __future__ import annotations

from typing import Final

CURSOR_FIELD: Final[str] = "projection_cursor"
LIVE_WINDOW_MINUTES: Final[int] = 10
#: The live consumer groups, read by a loose index scan over (consumer_group, window_end DESC)
#: with a per-group window_end and window_start bound, not a whole-table distinct over a table
#: of tens of millions of rows.
LIVE_WINDOW_SQL: Final[str] = (
    "with recursive g(consumer_group) as ("
    "(select consumer_group from omninode_internal.consumer_flow_windows "
    "order by consumer_group limit 1) "
    "union all "
    "select (select c.consumer_group from omninode_internal.consumer_flow_windows c "
    "where c.consumer_group > g.consumer_group "
    "order by c.consumer_group limit 1) "
    "from g where g.consumer_group is not null) "
    "select g.consumer_group from g where g.consumer_group is not null and exists ("
    "select 1 from omninode_internal.consumer_flow_windows w "
    "where w.consumer_group = g.consumer_group "
    "and w.window_end > now() - interval '10 minutes' "
    "and w.window_start > now() - interval '10 minutes')"
)

PROBE_CID_PREFIX: Final[str] = "c28c28c2-c28c-"
