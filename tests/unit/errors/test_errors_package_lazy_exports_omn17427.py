# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427: the Kafka transport import does not load the chain-violation model tree.

A work-ledger point read imports ``omnibase_infra.event_bus.kafka_transport``, which
imports ``omnibase_infra.errors``. That package imports ``error_chain_propagation``,
which imported ``omnibase_infra.models.validation`` (a 140-line eager package, about
70 ms of the client's imports in a lab pod, measured 2026-12-18 with
``python -X importtime``) only to annotate one parameter. A bus read never raises a
``ChainPropagationError``, so the annotation is now imported for type checking only.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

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


def test_errors_package_import_loads_no_chain_violation_models() -> None:
    code = f"""
import json, sys
import omnibase_infra.errors
print(json.dumps([m for m in {list(_UNUSED_ON_BUS_READ)!r} if m in sys.modules]))
"""
    assert _loaded_after(code) == []


def test_chain_propagation_error_still_reports_its_violations() -> None:
    from uuid import uuid4

    from omnibase_infra.enums import EnumChainViolationType
    from omnibase_infra.errors import ChainPropagationError
    from omnibase_infra.models.validation import ModelChainViolation

    violation = ModelChainViolation(
        violation_type=EnumChainViolationType.CORRELATION_MISMATCH,
        expected_value=uuid4(),
        actual_value=uuid4(),
        message_id=uuid4(),
        severity="error",
        violation_message="correlation_id mismatch",
    )
    error = ChainPropagationError("chain broken", violations=[violation])
    assert error.violations == (violation,)
