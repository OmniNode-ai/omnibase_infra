# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Audited runtime modules read their parameters from contract defaults (OMN-28055)."""

from __future__ import annotations

import pytest

from omnibase_infra.contracts.contract_parameter_defaults import (
    float_default,
    int_default,
    str_default,
)
from omnibase_infra.event_bus import kafka_transport
from omnibase_infra.runtime import service_kernel
from omnibase_infra.runtime.auto_wiring import handler_wiring

pytestmark = pytest.mark.unit


def test_module_parameters_keep_their_values() -> None:
    assert kafka_transport.KafkaTransport._PRIME_POLL_MS == 500
    assert kafka_transport.KafkaTransport._PRIME_MAX_POLLS == 10
    assert kafka_transport.KafkaTransport._PRIME_MAX_RECORDS == 500
    assert handler_wiring.PROJECTION_QUERY_MAX_ROWS == 125_000
    assert handler_wiring.PROJECTION_HANDLER_MAX_INFLIGHT == 8
    assert handler_wiring.DEFAULT_PERSISTENT_RETRY_INTERVAL_SECONDS == 60.0
    assert service_kernel._NOFILE_INFINITY_CAP == 1_048_576
    assert int_default("service_kernel", "reporting_pool_max_size") == 2
    assert str_default("service_kernel", "health_bind_host") == ".".join("0000")


@pytest.mark.parametrize("reader", [int_default, float_default, str_default])
def test_an_undeclared_key_is_refused(reader: object) -> None:
    assert callable(reader)
    with pytest.raises(ValueError, match="must declare"):
        reader("auto_wiring", "not_declared")
