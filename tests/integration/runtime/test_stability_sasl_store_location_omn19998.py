# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The stability lane env document sets only the store location, read by the real parser (OMN-19998)."""

from __future__ import annotations

import json

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_stability_sasl_env as sasl,
)

pytestmark = pytest.mark.integration

STORE_ENV = {
    "STABILITY_TEST_SASL_STORE_HOST": "http://store.invalid:8880",
    "STABILITY_TEST_SASL_STORE_PROJECT_ID": "00000000-0000-4000-8000-000000000000",
    "STABILITY_TEST_SASL_STORE_ENVIRONMENT": "dev",
    "STABILITY_TEST_SASL_STORE_PATH": "/shared/env",
}


def test_the_four_store_location_names_parse() -> None:
    parsed = sasl.parse_store_location(
        json.dumps({"env": STORE_ENV}), lane_id="synthetic-lane", source="overlay"
    )
    assert parsed == STORE_ENV


def test_a_stray_name_refuses_naming_it() -> None:
    text = json.dumps({"env": {**STORE_ENV, "SYNTHETIC_STRAY": "x"}})
    with pytest.raises(RuntimeError, match="SYNTHETIC_STRAY"):
        sasl.parse_store_location(text, lane_id="synthetic-lane", source="overlay")
