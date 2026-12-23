# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C28 bus lane access grades what the board probe's docker access grades (OMN-28024).

An infra handler may not import a node's modules, so the bus lane holds its own copy of the
constants, the wire shapes and the pure graders of ``node_board_probe_effect``. These tests are
the only place the two meet: they fail when the copies drift apart, so the scheduled node and
the workflow cannot come to grade different lanes by different expectations.

Ticket: OMN-28024
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import pytest

from omnibase_infra.contracts.contract_c28_lane_settings import c28_lane_settings
from omnibase_infra.handlers import _c28_bus_grading as lane_grading
from omnibase_infra.handlers import _c28_lane_constants as lane_constants
from omnibase_infra.models import typed_dict_c28_lane as lane_shapes
from omnibase_infra.models.model_c28_lane_check import ModelC28LaneCheck
from omnibase_infra.nodes.node_board_probe_effect.handlers import (
    _consumer_flow_constants as probe_constants,
)
from omnibase_infra.nodes.node_board_probe_effect.handlers import (
    handler_consumer_flow as probe_grading,
)
from omnibase_infra.nodes.node_board_probe_effect.models import (
    typed_dict_consumer_flow as probe_shapes,
)
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_check import (
    ModelConsumerFlowCheck,
)

pytestmark = pytest.mark.unit

CONSTANTS = (
    "CURSOR_FIELD",
    "LIVE_WINDOW_MINUTES",
    "LIVE_WINDOW_SQL",
    "PROBE_CID_PREFIX",
)
SETTINGS = c28_lane_settings()
#: Fields only the bus lane collects: the bus form of what the docker access reads from logs.
LANE_ONLY = {
    "Injection": {"publish_error"},
    "Boot": {"natural_dead_letters", "natural_dead_letters_first"},
}
SHAPES = ("Row", "Page", "Response", "Walk", "Kinds", "Cursor", "Injection", "Boot")


@pytest.mark.parametrize("name", CONSTANTS)
def test_a_constant_the_lane_reads_is_the_one_the_probe_reads(name: str) -> None:
    assert getattr(lane_constants, name) == getattr(probe_constants, name)


def test_the_topics_and_kinds_the_lane_reads_are_the_ones_the_probe_reads() -> None:
    assert SETTINGS.exposure_topic == probe_constants.EXPOSURE_TOPIC
    assert SETTINGS.applied_topic == probe_constants.APPLIED_TOPIC
    assert SETTINGS.seam_dlq_topic == probe_constants.SEAM_DLQ
    assert (
        tuple((k.kind, k.group_prefix, k.topic, k.counter) for k in SETTINGS.kinds)
        == probe_constants.KINDS
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_a_wire_shape_the_lane_collects_is_held_inside_the_probes(shape: str) -> None:
    lane = set(getattr(lane_shapes, f"TypedDictC28Lane{shape}").__annotations__)
    probe = set(getattr(probe_shapes, f"TypedDictConsumerFlow{shape}").__annotations__)
    assert lane - LANE_ONLY.get(shape, set()) <= probe, lane - probe


@pytest.mark.parametrize("shape", ["Row", "Page", "Response", "Walk", "Kinds"])
def test_the_shapes_the_walk_returns_are_the_probes_exactly(shape: str) -> None:
    lane = set(getattr(lane_shapes, f"TypedDictC28Lane{shape}").__annotations__)
    probe = set(getattr(probe_shapes, f"TypedDictConsumerFlow{shape}").__annotations__)
    assert lane == probe


def _rows(window: str, flowing: int) -> list[lane_shapes.TypedDictC28LaneRow]:
    return [
        {
            "consumer_group": f"sample.{prefix}1",
            "topic": topic,
            "window_start": window,
            "messages_in": flowing,
            "messages_out": flowing,
            "flow_state": "FLOWING",
        }
        for _kind, prefix, topic, _counter in probe_constants.KINDS
    ]


@pytest.mark.parametrize(
    "samples",
    [
        [_rows("2026-12-21T10:01:00+00:00", 9), _rows("2026-12-21T10:02:00+00:00", 9)],
        [_rows("2026-12-21T10:01:00+00:00", 0), _rows("2026-12-21T10:01:00+00:00", 0)],
        [_rows("2026-12-21T10:01:00+00:00", 9)],
        [],
    ],
    ids=["advancing", "stalled", "one-sample", "no-sample"],
)
def test_the_kinds_clause_reads_every_sample_as_the_probe_reads_it(
    samples: list[list[lane_shapes.TypedDictC28LaneRow]],
) -> None:
    lane_checks: list[ModelC28LaneCheck] = []
    probe_checks: list[ModelConsumerFlowCheck] = []
    lane_grading.grade_kinds(lane_checks, samples, SETTINGS.kinds)
    probe_grading.grade_kinds(
        probe_checks,
        cast("Sequence[Sequence[probe_shapes.TypedDictConsumerFlowRow]]", samples),
    )
    assert [(c.clause, c.name, c.ok) for c in lane_checks] == [
        (c.clause, c.name, c.ok) for c in probe_checks
    ]


@pytest.mark.parametrize(
    "cursor",
    [
        {
            "pages": [{"row_count": 2, "row_limit": 500, "next_cursor": None}],
            "terminated": True,
            "second_page_differs": None,
            "rows": 2,
            "walked_groups": ["sample.a", "sample.b"],
            "walked_pairs": 2,
            "live_groups": ["sample.a", "sample.b"],
            "undeclared_cursor_control": None,
        },
        {
            "pages": [{"row_count": 2, "row_limit": 500, "next_cursor": None}],
            "terminated": True,
            "second_page_differs": None,
            "rows": 2,
            "walked_groups": ["sample.a"],
            "walked_pairs": 1,
            "live_groups": ["sample.a", "sample.unserved"],
            "undeclared_cursor_control": None,
        },
        {"pages": [], "terminated": False, "rows": 0, "live_groups": []},
    ],
    ids=["every-live-group-reached", "a-live-group-missed", "nothing-walked"],
)
def test_the_cursor_clause_reads_every_walk_as_the_probe_reads_it(
    cursor: lane_shapes.TypedDictC28LaneCursor,
) -> None:
    lane_checks: list[ModelC28LaneCheck] = []
    probe_checks: list[ModelConsumerFlowCheck] = []
    lane_grading.grade_cursor(lane_checks, cursor)
    probe_grading.grade_cursor(
        probe_checks, cast("probe_shapes.TypedDictConsumerFlowCursor", cursor)
    )
    assert [(c.clause, c.name, c.ok) for c in lane_checks] == [
        (c.clause, c.name, c.ok) for c in probe_checks
    ]
