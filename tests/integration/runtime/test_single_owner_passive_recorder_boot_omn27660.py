# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The boot judge over this package's real contracts skips passive recorders (OMN-27660).

Runs the real :func:`discover_contracts` and the real single-owner judge, in
the log-only mode the dev runtime boots in. Every command topic that the
ledger projection node records passively must be absent from the judge's
"owned by" violations, and the discovered contract must carry the
declaration the judge reads.
"""

from __future__ import annotations

import logging

import pytest

from omnibase_infra.runtime.auto_wiring import handler_wiring as wiring
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts

pytestmark = pytest.mark.integration

_RECORDER = "node_ledger_projection_compute"


def test_real_recorder_topics_are_never_named_as_multiply_owned(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(wiring.ENV_SINGLE_OWNER_COMMAND_TOPICS, raising=False)
    manifest = discover_contracts()
    recorder = next(c for c in manifest.contracts if c.name == _RECORDER)
    assert recorder.event_bus is not None
    passive = set(recorder.event_bus.passive_topics)
    assert passive, "discovery dropped the recorder's passive_topics"

    with caplog.at_level(logging.ERROR, logger=wiring.logger.name):
        wiring._assert_single_owner_command_topics(manifest)

    named = [topic for topic in sorted(passive) if f"{topic} owned by" in caplog.text]
    assert named == []
