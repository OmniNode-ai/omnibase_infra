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


def _deployed_source_check() -> str:
    contract = yaml.safe_load(
        (ROOT / "contracts" / "OMN-26662.yaml").read_text("utf-8")
    )
    for item in contract["dod_evidence"]:
        if item["id"] == "dod-omn26662-member-otlp-deployed-source":
            return str(item["checks"][0]["check_value"])
    raise AssertionError("deployed-source evidence item is missing")


def test_deployed_source_check_survives_pipefail_on_a_large_file(
    tmp_path: Path,
) -> None:
    """The hosted verifier runs checks under pipefail; ``grep -q`` closing the
    pipe early made ``base64 -d`` die of SIGPIPE (exit 141) on a file larger
    than the pipe buffer, failing the check at a head that carries the setting.
    """
    import base64
    import os
    import subprocess

    body = "OTEL_EXPORTER_OTLP_ENDPOINT: x\n" + ("# padding line\n" * 20000)
    encoded = base64.encodebytes(body.encode()).decode()
    payload = tmp_path / "payload.txt"
    payload.write_text(encoded, encoding="utf-8")
    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\ncat "{payload}"\n', encoding="utf-8")
    gh.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    result = subprocess.run(
        ["bash", "-o", "pipefail", "-c", _deployed_source_check()],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
