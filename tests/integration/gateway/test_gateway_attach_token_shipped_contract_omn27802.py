# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27802: the shipped forwarder contract and the deploy agent name one credential.

The attach token is minted from the machine credential the contract's
``credential_ref`` names, so the deploy agent must require that same reference
before it starts the forwarder.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[3]
_CONTRACT = _ROOT / "src/omnibase_infra/nodes/node_bus_forwarder_effect/contract.yaml"
_EXECUTOR = _ROOT / "scripts/deploy-agent/deploy_agent/executor.py"


def _https_ingest() -> dict[str, object]:
    found = _find(yaml.safe_load(_CONTRACT.read_text(encoding="utf-8")))
    assert isinstance(found, dict)
    return found


def _find(node: object) -> object:
    if isinstance(node, dict):
        if "https_ingest" in node:
            return node["https_ingest"]
        for value in node.values():
            hit = _find(value)
            if hit is not None:
                return hit
    elif isinstance(node, list):
        for value in node:
            hit = _find(value)
            if hit is not None:
                return hit
    return None


def test_contract_declares_machine_credential_ref() -> None:
    assert _https_ingest()["credential_ref"] == "gateway.cloud.https.machine_credential"


def test_deploy_agent_requires_the_contract_credential_ref() -> None:
    match = re.search(
        r'^GATEWAY_HTTPS_REQUIRED_REF = "([^"]+)"$',
        _EXECUTOR.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert match is not None
    assert match.group(1) == _https_ingest()["credential_ref"]
