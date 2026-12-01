# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: a signed code_ref_pin command writes, and refuses, a one-shot pin on disk.

Runs the real handler over a real state directory: ``apply_pin_command`` writes the pin
file and ``read_active_pin`` reads it back from disk; refusals leave nothing written.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from omnibase_infra.handlers.handler_dev_lane_code_ref_pin import (
    ENV_STATE_DIR,
    apply_pin_command,
    read_active_pin,
)

pytestmark = pytest.mark.integration

HEAD = "6013569daf5e0328a733858f9f7c49d639f90a87"
LANES = frozenset({"dev"})


def _payload(**over: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "command": "code_ref_pin",
        "action": "set",
        "correlation_id": str(uuid4()),
        "requested_by": "lane-under-test",
        "runtime_lane": "dev",
        "branch": "omn-19998-example",
        "head": HEAD,
        "pr": 6445,
        "ticket": "OMN-19998",
        "ttl_minutes": 60,
        "_signature": "s" * 64,
    }
    payload.update(over)
    return payload


def test_set_writes_a_one_shot_pin_and_release_drops_it(tmp_path: Path) -> None:
    env = {ENV_STATE_DIR: str(tmp_path)}
    assert apply_pin_command(_payload(), LANES, False, env) == ""
    pin = read_active_pin(tmp_path, datetime.now(UTC))
    assert pin is not None and pin.one_shot and pin.head == HEAD
    assert apply_pin_command(_payload(action="release"), LANES, False, env) == ""
    assert read_active_pin(tmp_path, datetime.now(UTC)) is None


@pytest.mark.parametrize(
    ("over", "busy", "token"),
    [
        ({"runtime_lane": "stability"}, False, "invalid_payload"),
        ({"ttl_minutes": 241}, False, "invalid_payload"),
        ({"branch": "dev"}, False, "invalid_payload"),
        ({"head": "abc"}, False, "invalid_payload"),
        ({"correlation_id": "not-a-uuid"}, False, "invalid_payload"),
        ({}, True, "busy"),
    ],
)
def test_refused_command_writes_no_pin(
    tmp_path: Path, over: dict[str, object], busy: bool, token: str
) -> None:
    env = {ENV_STATE_DIR: str(tmp_path)}
    assert apply_pin_command(_payload(**over), LANES, busy, env) == token
    assert read_active_pin(tmp_path, datetime.now(UTC)) is None
