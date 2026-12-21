# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28028: the serving-skip guard against the real discovered contract tree.

The unit test replays the skips cloud dev logged. This one runs discovery over the
installed ``onex.nodes`` entry points and asserts that every skip that leaves a topic
of an active domain without its consumer is on the acknowledged list, so a contract
added to this tree that would send its topic to the DLQ fails here before it ships.
"""

from __future__ import annotations

import pytest

from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts
from omnibase_infra.utils.util_runtime_packages import get_active_runtime_packages
from omnibase_infra.validation.checker_serving_skip import (
    ACKNOWLEDGED_SERVING_SKIPS,
    find_serving_skips,
)

pytestmark = pytest.mark.integration

_DEV_ACTIVE = get_active_runtime_packages("omnibase_infra,omnimarket")


def test_real_discovery_has_no_unacknowledged_serving_skip() -> None:
    manifest = discover_contracts()
    unacknowledged = [
        s.skipped_contract
        for s in find_serving_skips(manifest, _DEV_ACTIVE)
        if s.skipped_contract not in ACKNOWLEDGED_SERVING_SKIPS
    ]
    assert unacknowledged == []
