# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26620 Amendment 23, fixer f1: more plain-failure cases and --help-all.

Failure modes, listed before the fix:
  P1  provider text with no internal word passes through raw, key fragment too.
  P2  a bare internal code (no colon) passes through raw.
  P3  a 402 / no-credit failure has no line of its own.
  P4  --help-all needs the task-class contract and files a run folder when it
      cannot be read.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from omnibase_infra.cli.cli_delegate import delegate_command
from omnibase_infra.handlers.delegate_plain_failure import plain_delegate_failure

pytestmark = pytest.mark.unit

_KEY_LINE_OPENAI = (
    "No model answered: your OpenAI key was refused. Replace it with onex models "
    "add openai, then run onex models test."
)
_KEY_LINE_ANY = (
    "No model answered: your provider key was refused. Replace it with onex "
    "models add <provider>, then run onex models test."
)
_CREDIT_OPENAI = (
    "No model answered: your OpenAI account has no credit. Add credit with "
    "OpenAI, then try again."
)
_CREDIT_ANY = (
    "No model answered: your provider account has no credit. Add credit with "
    "your provider, then try again."
)
_FIXED = "No model answered. Run onex delegate again with --verbose to see why."


@pytest.mark.parametrize(
    ("raw", "said"),
    [
        (
            "HTTP 401 Unauthorized: Incorrect API key provided: sk-proj-AbCd1234 "
            "for openai",
            _KEY_LINE_OPENAI,
        ),
        (
            "Error code: 401 - {'error': {'message': 'Incorrect API key provided: "
            "sk-proj-AbCd1234', 'code': 'invalid_api_key'}}",
            _KEY_LINE_ANY,
        ),
        (
            "HTTP 403 Forbidden for openrouter",
            _KEY_LINE_ANY.replace("your provider key", "your OpenRouter key").replace(
                "<provider>", "openrouter"
            ),
        ),
        (
            "HTTP 402 Payment Required: insufficient credits on openai",
            _CREDIT_OPENAI,
        ),
        ("Error code: 429 - insufficient_quota", _CREDIT_ANY),
        ("no credit left", _CREDIT_ANY),
        (
            "HTTP 429 Too Many Requests",
            "No model answered: the provider is limiting requests right now. Wait "
            "a minute and try again, or add another model.",
        ),
        (
            "Error code: 503 - upstream unavailable",
            "No model answered: the provider had an error. Try again later.",
        ),
    ],
)
def test_provider_text_is_classified_before_it_can_pass_through(
    raw: str, said: str
) -> None:
    """P1, P3."""
    out = plain_delegate_failure(raw)
    assert out == said
    assert "sk-" not in out and "AbCd" not in out


@pytest.mark.parametrize(
    "raw",
    [
        "something odd happened with sk-proj-AbCd1234 and org-XYZ",
        "the widget exploded",
    ],
)
def test_free_text_is_never_echoed(raw: str) -> None:
    """P1."""
    assert plain_delegate_failure(raw) == _FIXED


@pytest.mark.parametrize(
    ("raw", "needle"),
    [
        ("connection reset by peer no_rung_reachable", "no model could be reached"),
        ("socket closed every_rung_failed", "every model failed"),
        ("oops provider_key_rejected", "key was refused"),
    ],
)
def test_a_bare_internal_code_is_translated(raw: str, needle: str) -> None:
    """P2."""
    out = plain_delegate_failure(raw)
    assert needle in out
    assert "_rung_" not in out and "provider_key_rejected" not in out
    assert "peer" not in out


def test_help_all_needs_no_contract_and_files_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P4: the contract cannot be read, and --help-all still prints, files nothing."""
    from omnibase_infra.cli import cli_delegate, task_class_registry

    def _broken() -> object:
        raise task_class_registry.TaskClassContractError("entry point missing")

    monkeypatch.setattr(cli_delegate, "load_task_class_authority", _broken)
    monkeypatch.setattr(task_class_registry, "load_task_class_authority", _broken)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ONEX_STATE_DIR", raising=False)
    for flag in ("--help-all", "--help"):
        result = CliRunner().invoke(delegate_command, [flag])
        assert result.exit_code == 0, result.output
        assert "could not be read" not in result.output
        assert "--task-type" in result.output or flag == "--help"
    assert not (tmp_path / ".onex_state").exists() or not list(
        (tmp_path / ".onex_state").rglob("run.json")
    )
    assert not list(tmp_path.rglob("receipt.json"))
