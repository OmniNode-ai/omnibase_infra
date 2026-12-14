# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26662: every dev member runtime exports spans to Phoenix.

The four dev member compose files set ``OTEL_SERVICE_NAME`` only: no OTLP
endpoint, no exporter, and no network that reaches Phoenix, so Phoenix held no
trace from a member. Each member now reads the endpoint from the settings store
by reference (a required interpolation, never a literal), names the ``otlp``
exporter and joins ``omnibase-infra-network``, the network Phoenix runs on.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
INFRA = ROOT / "docker" / "docker-compose.infra.yml"
MEMBERS = (
    "docker-compose.dev-member.yml",
    "docker-compose.dev-ledger-member.yml",
    "docker-compose.dev-projection-member.yml",
    "docker-compose.dev-delegation-member.yml",
)
NETWORK = "omnibase-infra-network"


def _load(name: str) -> dict[str, object]:
    path = ROOT / "docker" / name
    text = re.sub(r"!override[ \t]*|!!merge[ \t]*", "", path.read_text("utf-8"))
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def _runtime(name: str) -> dict[str, object]:
    services = _load(name)["services"]
    assert isinstance(services, dict)
    assert len(services) == 1
    service = next(iter(services.values()))
    assert isinstance(service, dict)
    return service


@pytest.mark.parametrize("member", MEMBERS)
def test_member_reads_otlp_endpoint_by_reference(member: str) -> None:
    env = _runtime(member)["environment"]
    assert isinstance(env, dict)
    endpoint = str(env.get("OTEL_EXPORTER_OTLP_ENDPOINT", ""))
    # Required interpolation: the value comes from the settings store, never a literal.
    assert re.fullmatch(r"\$\{OTEL_EXPORTER_OTLP_ENDPOINT:\?[^}]+\}", endpoint), (
        endpoint
    )


@pytest.mark.parametrize("member", MEMBERS)
def test_member_names_the_otlp_exporter(member: str) -> None:
    env = _runtime(member)["environment"]
    assert isinstance(env, dict)
    assert env.get("OTEL_TRACES_EXPORTER") == "otlp"
    assert env.get("OTEL_SERVICE_NAME")


def _mapping(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return value


def _names(value: object) -> list[object]:
    assert isinstance(value, list)
    return value


@pytest.mark.parametrize("member", MEMBERS)
def test_member_joins_the_network_phoenix_runs_on(member: str) -> None:
    infra_services = _mapping(_load(INFRA.name)["services"])
    assert NETWORK in _names(_mapping(infra_services["phoenix"])["networks"])
    assert NETWORK in _names(_runtime(member)["networks"])
    declared = _mapping(_mapping(_load(member)["networks"])[NETWORK])
    assert declared["external"] is True
    assert declared["name"] == NETWORK
