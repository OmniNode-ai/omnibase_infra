# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427: importing the installed Kafka transport in a fresh interpreter, the way a
work-ledger point read starts, loads no chain-violation model tree.

The transport imports ``omnibase_infra.errors``, whose ``error_chain_propagation`` imported
``omnibase_infra.models.validation`` eagerly (about 70 ms of a lab pod client's imports,
measured 2026-12-18 with ``python -X importtime``) only to annotate one parameter.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.integration

#: The package a bus read must not load: the chain-violation model tree.
_UNUSED_ON_BUS_READ = ("omnibase_infra.models.validation",)


def _loaded_after(code: str) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    loaded: list[str] = json.loads(done.stdout.strip().splitlines()[-1])
    return loaded


def test_kafka_transport_import_loads_no_chain_violation_models() -> None:
    code = f"""
import json, sys
import omnibase_infra.event_bus.kafka_transport
print(json.dumps([m for m in {list(_UNUSED_ON_BUS_READ)!r} if m in sys.modules]))
"""
    assert _loaded_after(code) == []
