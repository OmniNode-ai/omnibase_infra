# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A work-ledger query request names its sender (OMN-27953).

The member counted 990 unfiltered paged row reads in 10 minutes and the request named no caller. The
client stamps the caller's lane or unit name from its own environment, so the member's counting line
tells one caller from another. The name comes from an explicit declaration first, then the lane, then
the launchd job label, and last from the process and the process that started it.
"""

from __future__ import annotations

import pytest

from omnibase_infra.handlers.handler_work_ledger_query import (
    load_work_ledger_query_client_config,
)
from omnibase_infra.models.model_work_ledger_query_client_config import (
    ModelWorkLedgerQueryClientConfig,
)
from omnibase_infra.models.model_work_ledger_query_sender import (
    ModelWorkLedgerQuerySender,
)

pytestmark = pytest.mark.unit


def _sender(
    env: dict[str, str] | None = None,
    argv: tuple[str, ...] = ("onex", "ledger", "query"),
    parent: str | None = None,
) -> str | None:
    sender = ModelWorkLedgerQuerySender.resolve(env or {}, argv, parent)
    return sender.token if sender is not None else None


def test_an_explicit_sender_wins_over_the_lane() -> None:
    env = {"ONEX_LEDGER_SENDER": "my-unit", "ONEX_LANE": "some-lane-0001"}
    assert _sender(env) == "my-unit"


def test_the_lane_names_the_sender() -> None:
    assert _sender({"ONEX_LANE": "ledger-cut-1345"}) == "ledger-cut-1345"


def test_a_launchd_job_label_names_the_sender() -> None:
    assert (
        _sender({"XPC_SERVICE_NAME": "ai.omninode.queue-status-tick"})
        == "ai.omninode.queue-status-tick"
    )


@pytest.mark.parametrize("label", ["0", "", "application.com.apple.Terminal.123.456"])
def test_a_login_session_label_is_not_a_sender(label: str) -> None:
    sender = _sender({"XPC_SERVICE_NAME": label}, parent="python -m some.tick")
    assert sender is not None
    assert sender.startswith("proc:")


def test_with_no_declaration_the_process_and_its_parent_name_the_sender() -> None:
    sender = _sender(
        argv=("/usr/local/bin/onex", "ledger", "query", "--stdin"),
        parent="/venv/bin/python -m omnimarket.nodes.node_lane_dispatch_intake_effect.runtime_lane_dispatch_tick --state-dir /x",
    )
    assert sender is not None
    assert sender.startswith("proc:onex:")
    assert "runtime_lane_dispatch_tick" in sender


def test_a_parent_script_is_named_by_its_file() -> None:
    sender = _sender(parent="/bin/bash /opt/ticks/queue_tick.sh --now")
    assert sender is not None
    assert sender.endswith(":queue_tick.sh")


def test_no_environment_and_no_parent_still_names_the_process() -> None:
    assert _sender() == "proc:onex"


def test_a_module_run_is_named_by_its_package_not_main() -> None:
    sender = _sender(argv=("/x/omnimarket/nodes/node_foo/__main__.py",))
    assert sender == "proc:node_foo"


def test_the_sender_is_cut_to_the_member_bound_and_holds_no_whitespace() -> None:
    sender = _sender({"ONEX_LANE": "a b\n" + "c" * 400})
    assert sender is not None
    assert len(sender) <= 128
    assert not any(ch.isspace() for ch in sender)


def test_a_blank_declaration_falls_through() -> None:
    assert _sender({"ONEX_LEDGER_SENDER": "   ", "ONEX_LANE": "real-lane"}) == (
        "real-lane"
    )


def test_the_payload_carries_the_sender_and_keeps_a_callers_own() -> None:
    config = _config()
    assert (
        config.payload_for({"query": "rows"}, "c1", 30.0, sender="unit-a")["sender"]
        == "unit-a"
    )
    own = config.payload_for({"sender": "mine"}, "c1", 30.0, sender="unit-a")
    assert own["sender"] == "mine"


def test_the_payload_stamps_this_process_when_the_caller_names_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ONEX_LEDGER_SENDER", "unit-from-env")
    assert _config().payload_for({"query": "rows"}, "c1", 30.0)["sender"] == (
        "unit-from-env"
    )


def _config() -> ModelWorkLedgerQueryClientConfig:
    return load_work_ledger_query_client_config()
