# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26774: every lane that layers the dev-lane overlay renders it fenced.

Reads the real compose files from disk (no running service) and checks the
layered result: the dev lane starts the settings store Valkey, and each other
lane stack keeps it off or fenced, so two lanes never fight over its fixed
container name.
"""

from __future__ import annotations

import pytest

from tests.ci._compose_render_omn21099 import (
    BORROWER_STACKS,
    DEV_LANE_OVERLAY,
    load_compose,
)

pytestmark = [pytest.mark.integration]

SERVICE = "settings-store-valkey"


def test_dev_lane_declares_unfenced_settings_store() -> None:
    service = load_compose(DEV_LANE_OVERLAY)["services"][SERVICE]
    assert not service.get("profiles")
    assert "noeviction" in service["command"]


def test_borrower_stacks_exist() -> None:
    assert BORROWER_STACKS, "positive control: some lane layers the dev overlay"


@pytest.mark.parametrize("overlay", sorted(BORROWER_STACKS))
def test_every_borrower_lane_fences_the_settings_store(overlay: str) -> None:
    service = load_compose(overlay)["services"].get(SERVICE)
    assert isinstance(service, dict), f"{overlay} does not fence {SERVICE}"
    assert service.get("scale") == 0 or service.get("profiles"), overlay
