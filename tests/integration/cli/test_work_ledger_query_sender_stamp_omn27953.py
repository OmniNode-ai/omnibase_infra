# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A real process stamps its sender on the work-ledger request payload (OMN-27953).

Runs the shipped client config in a child interpreter with a real environment, so the name the
node's counting line prints is read from the process, not from a stub.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.integration

_PROGRAM = """
import json
from omnibase_infra.handlers.handler_work_ledger_query import (
    load_work_ledger_query_client_config,
)
config = load_work_ledger_query_client_config()
print(json.dumps(config.payload_for({"kind": "status"}, "corr-1", 5.0)))
"""


def _payload(extra_env: dict[str, str]) -> dict[str, object]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ONEX_LEDGER_SENDER", "ONEX_LANE", "XPC_SERVICE_NAME")
    }
    env.update(extra_env)
    done = subprocess.run(
        [sys.executable, "-c", _PROGRAM],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_declared_sender_is_published() -> None:
    payload = _payload({"ONEX_LEDGER_SENDER": "my-unit"})
    assert payload["sender"] == "my-unit"
    assert payload["correlation_id"] == "corr-1"


def test_the_lane_names_the_sender_when_nothing_is_declared() -> None:
    assert _payload({"ONEX_LANE": "lane-0001"})["sender"] == "lane-0001"


def test_an_unnamed_process_still_names_itself() -> None:
    sender = _payload({})["sender"]
    assert isinstance(sender, str) and sender.startswith("proc:")
