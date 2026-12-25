# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""``onex delegate`` classes a wait that ends while the command is queued (OMN-22211).

Drives the real click entry point, the real hard-timeout backstop, the real
receipt writer and the real in-memory bus against a contract whose handler
blocks. Only the broker queue-depth probe is replaced, because no broker is
present: it reports the backlog the deployed run 91fda261 observed, and the claim
state a stub consumer states.
"""

from __future__ import annotations

import json
import socket
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from omnibase_infra.cli import cli_delegate
from omnibase_infra.cli.cli_delegate import delegate_command
from omnibase_infra.cli.model_delegate_queue_depth import ModelDelegateQueueDepth
from omnibase_infra.enums.enum_delegate_claim_state import EnumDelegateClaimState
from omnibase_infra.handlers.delegate_claim_read import read_delegate_claim
from omnibase_infra.models.delegation.model_delegate_claim_read_request import (
    ModelDelegateClaimReadRequest,
)
from tests.helpers.cli_registry_stand_in import (
    use_stand_in_registry,
    wiring_authority,
)

_BLOCKING_NOOP_CONTRACT = (
    "---\n"
    "name: blocking_noop\n"
    "node_type: compute\n"
    "terminal_event: onex.evt.proof.blocking-noop-completed.v1\n"
    "handler:\n"
    "  module: tests.fixtures.handler_blocking_noop\n"
    "  class: HandlerBlockingNoop\n"
    "  input_model: tests.fixtures.handler_blocking_noop"
    ".ModelBlockingNoopRequest\n"
    "handler_routing:\n"
    "  default_handler: tests.fixtures.handler_blocking_noop"
    ":HandlerBlockingNoop\n"
)


@pytest.fixture(autouse=True)
def _no_ambient_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMNI_HOME", raising=False)
    monkeypatch.setattr(cli_delegate, "check_omnimarket_drift", lambda **_: None)


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records_ahead: int | None,
    claim_state: EnumDelegateClaimState = EnumDelegateClaimState.NOT_CLAIMED,
) -> dict[str, object]:
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(_BLOCKING_NOOP_CONTRACT, encoding="utf-8")
    monkeypatch.setattr(
        cli_delegate, "_resolve_packaged_contract", lambda _name: contract_path
    )
    monkeypatch.setenv("ONEX_ARTIFACT_STORE_ROOT", str(tmp_path / "artifacts"))
    use_stand_in_registry(
        monkeypatch, wiring_authority(terminal_delivery_margin_seconds=1)
    )
    monkeypatch.setattr(cli_delegate, "_HARD_TIMEOUT_GRACE_SECONDS", 1)
    monkeypatch.setattr(
        cli_delegate,
        "observe_delegate_queue_depth",
        lambda **_kwargs: ModelDelegateQueueDepth(
            records_ahead=records_ahead,
            backlog_records=None if records_ahead is None else records_ahead + 1,
            consumer_group="delegate-consumer-group",
            claim_state=claim_state,
        ),
    )
    state_root = tmp_path / "state"
    result = CliRunner().invoke(
        delegate_command,
        [
            "List the first five prime numbers",
            "--json",
            "--state-root",
            str(state_root),
            "--timeout",
            "1",
            "--emit-socket",
            str(tmp_path / "no-daemon.sock"),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 1
    runs = list((state_root / "runs").iterdir())
    assert len(runs) == 1
    receipt: dict[str, object] = json.loads(
        (runs[0] / "receipt.json").read_text(encoding="utf-8")
    )
    return receipt


@pytest.mark.integration
def test_backlog_ahead_of_command_records_queued_not_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = _run(tmp_path, monkeypatch, 50)

    assert receipt["terminal_class"] == "queued_not_started"
    assert receipt["terminal_recorded"] is False
    assert receipt["attempts"] == []


@pytest.mark.integration
def test_backlog_ahead_with_claim_state_unread_stays_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = _run(tmp_path, monkeypatch, 50, EnumDelegateClaimState.UNREAD)

    assert receipt["terminal_class"] == "timeout"
    queue_depth = receipt["queue_depth"]
    assert isinstance(queue_depth, dict)
    assert queue_depth["claim_state"] == "unread"


@pytest.mark.integration
def test_empty_backlog_stays_a_bare_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = _run(tmp_path, monkeypatch, 0)

    assert receipt["terminal_class"] == "timeout"


@pytest.mark.integration
async def test_claim_read_against_a_closed_port_says_unread(tmp_path: Path) -> None:
    """The real client and factory, with no broker listening: never not_claimed."""
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(
        "delegation_runtime_dispatch:\n"
        "  topics:\n"
        "    command: onex.cmd.proof.delegation-request.v1\n",
        encoding="utf-8",
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    claim = await read_delegate_claim(
        ModelDelegateClaimReadRequest(
            contract_path=contract_path,
            correlation_id=uuid.uuid4(),
            broker=f"127.0.0.1:{port}",
            sent_after=datetime.now(UTC),
        )
    )

    assert claim.claim_state is EnumDelegateClaimState.UNREAD
    assert "KafkaConnectionError" in claim.evidence
