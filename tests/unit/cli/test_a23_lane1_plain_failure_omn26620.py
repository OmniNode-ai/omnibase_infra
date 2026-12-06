# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A failed ``onex delegate`` gives the right advice (OMN-26620 Amendment 23, item 2).

Failure modes, listed before the fix:
  K1  a refused key (``provider_key_rejected``) reads as "not set up" and sends
      the person to ``onex setup`` on a machine that is set up.
  K2  a 429 reads as "run it again with --verbose", though the provider only
      asked us to slow down.
  K3  a 500 from a model server on this machine reads as "did not respond. Check
      it is running", though the server answered.
  K4  a port number such as :5003 or :4010 is taken for an HTTP status, so a
      server that really did not answer reads as a provider error.
  K5  the provider's own words or a key leak into the line.
  K6  the new lines change a mapping that was right: a refused request that is
      not a provider_key_rejected, an unreachable server, a timeout.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from omnibase_infra.cli.cli_delegate import delegate_command
from omnibase_infra.handlers.delegate_plain_failure import plain_delegate_failure
from tests.unit.cli.test_delegate_output_form_follows_stdout_omn20124 import (
    _DISPATCHED,
)

pytestmark = pytest.mark.unit

_KEY_REJECTED = (
    "provider_key_rejected: the provider refused the key registered for this "
    "tenant. Replace it with a valid provider key and retry."
)
_HANDED_BACK = (
    "returned_to_caller: {0}; no model you chose finished the task; do the task "
    "in this session (reason: {0}; last error: {1})"
)
_REFUSED_KEY = (
    "No model answered: your provider key was refused. Replace it with onex "
    "models add <provider>, then run onex models test."
)
_LIMITED = (
    "No model answered: the provider is limiting requests right now. Wait a "
    "minute and try again, or add another model."
)
_PROVIDER_ERROR = "No model answered: the provider had an error. Try again later."
_LOCAL = "http://127.0.0.1:18931/v1/chat/completions"


@pytest.mark.parametrize(
    ("raw", "said"),
    [
        pytest.param(_KEY_REJECTED, _REFUSED_KEY, id="key bare"),
        pytest.param(
            "provider_error: [ONEX_CORE_041_INVALID_CONFIGURATION] " + _KEY_REJECTED,
            _REFUSED_KEY,
            id="key inside a provider error",
        ),
        pytest.param(
            _HANDED_BACK.format("provider_key_rejected", _KEY_REJECTED),
            _REFUSED_KEY,
            id="key handed back",
        ),
        pytest.param(
            _KEY_REJECTED + " (openrouter)",
            "No model answered: your OpenRouter key was refused. Replace it with "
            "onex models add openrouter, then run onex models test.",
            id="key names its provider",
        ),
        pytest.param(
            _HANDED_BACK.format(
                "provider_key_rejected",
                "https://api.openai.com/v1/chat/completions " + _KEY_REJECTED,
            ),
            "No model answered: your OpenAI key was refused. Replace it with onex "
            "models add openai, then run onex models test.",
            id="key names its provider by url",
        ),
        pytest.param(
            _KEY_REJECTED + " openrouter openai",
            _REFUSED_KEY,
            id="two providers named: say none",
        ),
        pytest.param(
            "rate_limited: provider HTTP 429 Too Many Requests for "
            "https://openrouter.ai/api/v1/chat/completions; retry_after=17; "
            "response_body={'error': 'sk-or-v1-abcdef is over its limit'}",
            _LIMITED,
            id="429 provider text",
        ),
        pytest.param(
            _HANDED_BACK.format(
                "every_rung_rate_limited",
                "Client error '429 Too Many Requests' for url '" + _LOCAL + "'",
            ),
            _LIMITED,
            id="429 handed back",
        ),
        pytest.param(
            "Client error '429 Too Many Requests' for url 'https://x.example/v1'",
            _LIMITED,
            id="429 with no delegation word",
        ),
        pytest.param(
            _HANDED_BACK.format(
                "no_rung_reachable",
                f"endpoint {_LOCAL} failed health probe: Server error '500 "
                f"Internal Server Error' for url '{_LOCAL}'",
            ),
            _PROVIDER_ERROR,
            id="500 from a server on this machine",
        ),
        pytest.param(
            "provider_error: provider HTTP 503 Service Unavailable for "
            "https://api.openai.com/v1/chat/completions; response_body={}",
            _PROVIDER_ERROR,
            id="503",
        ),
        pytest.param(
            "Server error '502 Bad Gateway' for url 'https://x.example/v1'",
            _PROVIDER_ERROR,
            id="502 with no delegation word",
        ),
    ],
)
def test_the_advice_matches_what_happened(raw: str, said: str) -> None:
    """K1, K2, K3, K5."""
    assert plain_delegate_failure(raw) == said


@pytest.mark.parametrize(
    "raw",
    [
        _KEY_REJECTED,
        "rate_limited: provider HTTP 429 Too Many Requests; retry_after=17",
        _HANDED_BACK.format("no_rung_reachable", f"{_LOCAL} Server error '500 x'"),
    ],
)
def test_a_machine_that_is_set_up_is_never_told_it_is_not(raw: str) -> None:
    """K1."""
    said = plain_delegate_failure(raw)
    assert "not set up" not in said
    assert "onex setup" not in said
    assert "--verbose" not in said


def test_no_provider_text_and_no_key_reaches_the_line() -> None:
    """K5."""
    raw = (
        "rate_limited: provider HTTP 429 Too Many Requests for "
        "https://openrouter.ai/api/v1/chat/completions; response_body="
        "{'message': 'key sk-or-v1-SECRET123 exceeded org-ABC quota'}"
    )
    said = plain_delegate_failure(raw)
    assert "SECRET123" not in said
    assert "org-ABC" not in said
    assert "http" not in said


@pytest.mark.parametrize(
    "port", ["5003", "4010", "4290", "18500", "50011"], ids=lambda p: f"port {p}"
)
def test_a_port_is_not_an_http_status(port: str) -> None:
    """K4."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    raw = _HANDED_BACK.format(
        "no_rung_reachable", f"endpoint {url} failed health probe"
    )
    assert plain_delegate_failure(raw) == (
        f"No model answered: the local model at http://127.0.0.1:{port} did not "
        "respond. Check it is running, then run onex models test."
    )


@pytest.mark.parametrize(
    ("raw", "said"),
    [
        (
            _HANDED_BACK.format(
                "every_rung_failed",
                "Delegation refused: credential_rejected for the backend's "
                "provider credential",
            ),
            "No model answered: every model refused the request. Check your keys, "
            "then run onex models test.",
        ),
        (
            "provider_error: [ONEX_CORE_041_INVALID_CONFIGURATION] No local model "
            "is declared on this machine: no local rung has an endpoint.",
            "No model answered: no model is set up. Add one with: onex models add "
            "<provider>.",
        ),
        (
            "provider_error: backend call timed out",
            "No model answered in time. Try a shorter prompt or a faster model, or "
            "pass a longer --timeout.",
        ),
        # Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 7): a tenant the
        # service could not look up is a computer that is set up; "not set up" is
        # said only for an install that never minted its identity.
        (
            "returned_to_caller: tenant_unknown; do the task in this session",
            "onex could not confirm your account just now. Try again; if it keeps "
            "failing, sign in again with onex login.",
        ),
    ],
)
def test_the_other_mappings_keep_their_lines(raw: str, said: str) -> None:
    """K6."""
    assert plain_delegate_failure(raw) == said


def _install_failed_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, cause: str, reason: str
) -> None:
    from omnibase_core.enums.enum_workflow_result import EnumWorkflowResult
    from omnibase_infra.cli import cli_delegate, receipt_mode

    contract = tmp_path / "node_delegate_skill_orchestrator" / "contract.yaml"
    contract.parent.mkdir()
    contract.write_text("name: node_delegate_skill_orchestrator\n")
    monkeypatch.setattr(cli_delegate, "_resolve_packaged_contract", lambda _n: contract)
    monkeypatch.setenv("ONEX_ARTIFACT_STORE_ROOT", str(tmp_path / "artifacts"))

    class FailedRuntime:
        exit_code = 1
        handler_result = None

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def run(self) -> EnumWorkflowResult:
            request = json.loads(Path(str(self.kwargs["input_path"])).read_text())
            correlation_id = request["correlation_id"]
            envelope = json.loads(_DISPATCHED.read_text())
            terminal = envelope["result"]["terminal_payload"]
            terminal["correlation_id"] = correlation_id
            terminal["payload"]["correlation_id"] = correlation_id
            terminal["payload"].update(
                attempts=[],
                response="",
                status="failed",
                terminal_failure_cause=cause,
                terminal_failure_reason=reason,
                error_message="",
            )
            state = Path(str(self.kwargs["state_root"]))
            state.mkdir(parents=True, exist_ok=True)
            (state / "workflow_result.json").write_text(
                json.dumps(
                    {
                        "run_id": str(self.kwargs["run_id"]),
                        "wire_correlation_id": correlation_id,
                        "terminal_payload": terminal,
                    }
                )
            )
            return EnumWorkflowResult.FAILED

    monkeypatch.setattr(receipt_mode, "_runtime_factory", lambda _s: FailedRuntime)


@pytest.mark.parametrize(
    ("cause", "reason", "said"),
    [
        (
            "provider_key_rejected",
            "the provider refused the key registered for this tenant",
            _REFUSED_KEY,
        ),
        (
            "rate_limited",
            "provider HTTP 429 Too Many Requests for https://x.example/v1",
            _LIMITED,
        ),
        (
            "provider_error",
            f"Server error '500 Internal Server Error' for url '{_LOCAL}'",
            _PROVIDER_ERROR,
        ),
    ],
)
def test_onex_delegate_says_it_in_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cause: str,
    reason: str,
    said: str,
) -> None:
    """The three failures through the command a person runs."""
    _install_failed_runtime(monkeypatch, tmp_path, cause=cause, reason=reason)
    result = CliRunner().invoke(
        delegate_command,
        [
            "say hello",
            "--state-root",
            str(tmp_path / "state"),
            "--emit-socket",
            str(tmp_path / "no-daemon.sock"),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code != 0
    assert result.stdout == ""
    assert result.stderr.splitlines() == [said]
