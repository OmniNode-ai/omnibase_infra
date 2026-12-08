# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""C11 and C16 read the gateway they grade from one store setting (OMN-26963).

The same request runs on a hosted runner and on a lab host: neither names an
address, both read ``CHAIN_CANARY_GATEWAY_URL`` through the node contract.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers import (
    handler_c11_negative_paths,
    handler_c16_receipt_identity,
)
from omnibase_infra.handlers._probe_record_runner import ProbeRunOutcome
from omnibase_infra.models.model_c11_negative_paths_request import (
    ModelC11NegativePathsRequest,
)
from omnibase_infra.models.model_c16_receipt_identity_request import (
    ModelC16ReceiptIdentityRequest,
)

pytestmark = pytest.mark.integration

SETTING = "CHAIN_CANARY_GATEWAY_URL"
NODES = Path(__file__).resolve().parents[3] / "src" / "omnibase_infra" / "nodes"


def _c11_request(**fields: Any) -> Any:
    return ModelC11NegativePathsRequest(
        request_timeout_seconds=5.0, timeout_seconds=10.0, **fields
    )


def _c16_request(**fields: Any) -> Any:
    return ModelC16ReceiptIdentityRequest(timeout_seconds=10.0, **fields)


def _capture_c11(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def fake(argv: list[str], **_: Any) -> ProbeRunOutcome:
        seen.append(argv)
        return ProbeRunOutcome(returncode=0, record={"verdict": "pass"})

    monkeypatch.setattr(handler_c11_negative_paths, "run_probe", fake)
    return seen


def test_c11_reads_gateway_from_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SETTING, "https://gateway.example.test")
    seen = _capture_c11(monkeypatch)
    result = asyncio.run(
        handler_c11_negative_paths.HandlerC11NegativePaths().handle(_c11_request())
    )
    assert result.success
    assert seen[0][seen[0].index("--base-url") + 1] == "https://gateway.example.test"


def test_c11_request_url_overrides_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SETTING, "https://gateway.example.test")
    seen = _capture_c11(monkeypatch)
    asyncio.run(
        handler_c11_negative_paths.HandlerC11NegativePaths().handle(
            _c11_request(base_url="https://other.example.test")
        )
    )
    assert seen[0][seen[0].index("--base-url") + 1] == "https://other.example.test"


def test_c11_unset_setting_could_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SETTING, raising=False)
    seen = _capture_c11(monkeypatch)
    result = asyncio.run(
        handler_c11_negative_paths.HandlerC11NegativePaths().handle(_c11_request())
    )
    assert result.outcome == "could_not_run"
    assert SETTING in (result.error_message or "")
    assert seen == []


def test_c11_replay_needs_no_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SETTING, raising=False)
    seen = _capture_c11(monkeypatch)
    result = asyncio.run(
        handler_c11_negative_paths.HandlerC11NegativePaths().handle(
            _c11_request(replay_path="recorded.json")
        )
    )
    assert result.success
    assert "--replay" in seen[0]


def _capture_c16(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def fake(argv: list[str], **kwargs: Any) -> Any:
        seen.append(argv)
        Path(argv[argv.index("--record") + 1]).write_text(
            '{"verdict": "pass", "probes": []}', encoding="utf-8"
        )
        return type("Done", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(handler_c16_receipt_identity.subprocess, "run", fake)
    return seen


def test_c16_reads_gateway_from_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SETTING, "https://gateway.example.test")
    seen = _capture_c16(monkeypatch)
    result = asyncio.run(
        handler_c16_receipt_identity.HandlerC16ReceiptIdentity().handle(_c16_request())
    )
    assert result.success
    assert seen[0][seen[0].index("--base-url") + 1] == "https://gateway.example.test"


def test_c16_unset_setting_could_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SETTING, raising=False)
    seen = _capture_c16(monkeypatch)
    result = asyncio.run(
        handler_c16_receipt_identity.HandlerC16ReceiptIdentity().handle(_c16_request())
    )
    assert result.outcome == "could_not_run"
    assert SETTING in (result.error_message or "")
    assert seen == []


@pytest.mark.parametrize(
    "node", ["node_c11_negative_paths_effect", "node_c16_receipt_identity_effect"]
)
def test_contract_declares_the_setting(node: str) -> None:
    contract = yaml.safe_load((NODES / node / "contract.yaml").read_text("utf-8"))
    assert contract["descriptor"]["gateway_url"] == "${env." + SETTING + "}"
    declared = [
        d["name"] for d in contract["dependencies"] if d["type"] == "environment"
    ]
    assert SETTING in declared
