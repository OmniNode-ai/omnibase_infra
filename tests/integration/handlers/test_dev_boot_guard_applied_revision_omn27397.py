# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A failed dev roll names the revision it left running and its proof state (OMN-27397).

Same harness as the incident-capture integration test (OMN-24013): the guard runs
against a host double that answers the docker and compose commands, and the incident
file is the one the guard persists. A roll that kept the new runtime reads failed with
the applied revision and ``ledger_unproven``; a roll that restored names no revision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.handlers import handler_dev_boot_guard as guard_mod
from tests.integration.handlers.test_handler_dev_boot_guard_incident_capture_omn24013 import (
    NEW_REVISION,
    ROLL_FAILURE,
    _family,
    _guard,
    _Host,
    _unhealthy_runtime_family,
)

pytestmark = pytest.mark.integration

NOT_READY = "work ledger: no answer within 30s on each of 3 attempts"


def _incident(host: _Host) -> dict[str, Any]:
    incidents = [v for k, v in host.written.items() if k.name.startswith("incident-")]
    assert incidents, "the guard must persist an incident record"
    record: dict[str, Any] = incidents[-1]
    return record


def test_kept_runtime_names_applied_revision_and_unproven_ledger(
    tmp_path: Path,
) -> None:
    host = _Host()
    guard = _guard(host, tmp_path)

    with pytest.raises(guard_mod.DevBootRecoveryError) as raised:
        with guard.protect("job-27397a", NEW_REVISION, lambda error: None):
            host.containers = _family(NEW_REVISION)
            raise guard_mod.DevDependencyNotReadyError(NOT_READY)

    assert raised.value.applied_revision == NEW_REVISION
    assert raised.value.proof == "ledger_unproven"
    incident = _incident(host)
    assert incident["applied_revision"] == NEW_REVISION
    assert incident["proof"] == "ledger_unproven"


def test_restored_runtime_names_no_applied_revision(tmp_path: Path) -> None:
    host = _Host()
    guard = _guard(host, tmp_path)

    with pytest.raises(guard_mod.DevBootRecoveryError) as raised:
        with guard.protect("job-27397b", NEW_REVISION, lambda error: None):
            host.containers = _unhealthy_runtime_family()
            raise RuntimeError(ROLL_FAILURE)

    assert raised.value.applied_revision == ""
    assert raised.value.proof == "failed"
    incident = _incident(host)
    assert incident["applied_revision"] == ""
    assert incident["proof"] == "failed"
