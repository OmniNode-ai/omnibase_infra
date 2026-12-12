# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427 L16: the forwarder contract names the work ledger's command topic set.

The ledger bus-only cutover needs each runtime's forwarder to mirror the ledger
append command to the reducer's bus. Before this change no ``lane_mirror.topic_sets``
entry named a ledger topic, and ``tenant_topics`` (the leg that publishes a topic
under the runtime tenant's physical topic, OMN-21950) was reachable only by
constructing the model directly, so no deployment overlay could select it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.unit.runtime.test_gateway_forwarder_mirror_only_omn20867 import (
    _lane_mirror_block,
    _load,
    _mirror_only_overlay,
)

pytestmark = pytest.mark.unit

_COMMAND = (
    "onex.cmd.omnimarket.work-ledger-append-requested.v1"  # onex-topic-allow: OMN-17427
)
_RECEIPTS = (
    "onex.evt.omnimarket.work-ledger-append-completed.v1",  # onex-topic-allow: OMN-17427
    "onex.evt.omnimarket.work-ledger-append-failed.v1",  # onex-topic-allow: OMN-17427
)


def test_contract_names_the_ledger_command_topic_set() -> None:
    assert tuple(_lane_mirror_block()["topic_sets"]["ledger_command"]) == (_COMMAND,)


def test_contract_names_the_ledger_receipt_topic_set() -> None:
    assert tuple(_lane_mirror_block()["topic_sets"]["ledger_receipt"]) == _RECEIPTS


def test_contract_marks_the_command_set_as_tenant_published() -> None:
    block: dict[str, Any] = _lane_mirror_block()
    assert block["tenant_topic_sets"] == ["ledger_command"]
    assert set(block["tenant_topic_sets"]) <= set(block["topic_sets"])


def test_loader_publishes_the_selected_command_under_the_tenant_topic(
    tmp_path: Path,
) -> None:
    config = _load(
        _mirror_only_overlay(
            tmp_path, topic_sets=["ledger_command"], mirror_lanes=["lane-a"]
        ),
        tmp_path,
    )
    mirror = config.forwarder.lane_mirror
    assert mirror is not None
    assert mirror.topics == (_COMMAND,)
    assert mirror.tenant_topics == (_COMMAND,)


def test_loader_leaves_other_sets_canonical(tmp_path: Path) -> None:
    config = _load(
        _mirror_only_overlay(
            tmp_path,
            topic_sets=["ledger_command", "lab_capacity"],
            mirror_lanes=["lane-a"],
        ),
        tmp_path,
    )
    mirror = config.forwarder.lane_mirror
    assert mirror is not None
    assert mirror.tenant_topics == (_COMMAND,)
    assert len(mirror.topics) == 2


def test_loader_without_the_command_set_has_no_tenant_topics(tmp_path: Path) -> None:
    config = _load(
        _mirror_only_overlay(
            tmp_path, topic_sets=["lab_capacity"], mirror_lanes=["lane-a"]
        ),
        tmp_path,
    )
    mirror = config.forwarder.lane_mirror
    assert mirror is not None
    assert mirror.tenant_topics == ()
