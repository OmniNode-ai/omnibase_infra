# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The broker health reading the broker-loss test waits on (OMN-20867).

The service-backed suites job stops and starts a private broker. This replays
``rpk cluster health`` as recorded from that broker image, running and stopped,
through the predicate the test waits on, with no docker.
"""

from __future__ import annotations

import pytest

from tests.integration.event_bus.test_publish_across_broker_loss_omn20867 import (
    is_healthy,
)


@pytest.mark.live_contact("tests/ci/fixtures/broker_health_omn20867.json")
def test_the_recorded_health_reads_up_only_while_the_broker_runs(
    recorded_response: dict[str, dict[str, object]],
) -> None:
    assert is_healthy(str(recorded_response["running"]["stdout"]))
    assert not is_healthy(str(recorded_response["stopped"]["stdout"]))
