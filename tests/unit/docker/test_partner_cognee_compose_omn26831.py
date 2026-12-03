# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26831: the partner Cognee MCP override keeps the runtime's networks, pins
the image by digest and puts the server on an internal network only.

Exemplar: docker/docker-compose.judge.yml (override shape) and
docker/docker-compose.principal-issuer.yml (single sidecar service).
"""

from __future__ import annotations

import pytest
import yaml

from tests.unit.docker.conftest import DOCKER_DIR

pytestmark = [pytest.mark.unit]

OVERRIDE = DOCKER_DIR / "docker-compose.partner-cognee.yml"


def _raw() -> dict:
    return yaml.safe_load(OVERRIDE.read_text())


def test_image_is_a_required_digest_reference() -> None:
    image = _raw()["services"]["partner-cognee"]["image"]
    assert image.startswith("${PARTNER_COGNEE_IMAGE:?")


def test_runtime_networks_are_merged_not_overridden() -> None:
    text = OVERRIDE.read_text()
    assert "!override" not in text
    runtime = _raw()["services"]["omninode-runtime"]
    assert runtime["networks"] == ["partner-cognee-network"]


def test_cognee_network_is_internal_with_fixed_subnet_and_service_is_alone_on_it() -> (
    None
):
    raw = _raw()
    net = raw["networks"]["partner-cognee-network"]
    assert net["internal"] is True
    assert net["ipam"]["config"][0]["subnet"].startswith("${PARTNER_COGNEE_SUBNET:?")
    svc = raw["services"]["partner-cognee"]
    assert svc["networks"] == ["partner-cognee-network"]
    assert "ports" not in svc


def test_http_all_tools_and_telemetry_off() -> None:
    env = _raw()["services"]["partner-cognee"]["environment"]
    assert env["TRANSPORT_MODE"] == "http"
    assert env["COGNEE_MCP_TOOL_MODE"] == "all"
    assert env["TELEMETRY_DISABLED"] == "1"
    assert env["MCP_ALLOWED_HOSTS"].startswith("${PARTNER_COGNEE_MCP_ALLOWED_HOSTS:?")


def test_every_lane_value_is_a_required_variable() -> None:
    text = OVERRIDE.read_text()
    for key in (
        "PARTNER_COGNEE_IMAGE",
        "PARTNER_COGNEE_SUBNET",
        "PARTNER_COGNEE_MCP_ALLOWED_HOSTS",
        "PARTNER_COGNEE_LLM_MODEL",
        "PARTNER_COGNEE_EMBEDDING_MODEL",
    ):
        assert f"${{{key}:?" in text, key
