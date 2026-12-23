# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""``onex delegate --help`` is short customer help (OMN-26620 Amendment 23, item 24, AC136).

Failure modes, listed before the fix:
  H1  the help is hundreds of lines of notes for the people who build onex.
  H2  it opens "Delegate PROMPT to a local LLM", which is untrue for a cloud model.
  H3  it names ticket ids (OMN-n) and internal words (backend, rung, locus, lane).
  H4  a developer option is hidden and also gone: --help-all must show every option
      and the notes, so nothing is lost.
  H5  the hidden options stop working.
  H6  plain --help needs the task-class contract that only --task-type's help reads.
  H7  --help-all leaves the command changed, so the next --help is long.
  H8  the one-line help ``onex --help`` prints drifts from the command's own.
"""

from __future__ import annotations

import importlib
import re
import tomllib
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from omnibase_infra.cli import cli_delegate
from omnibase_infra.cli.cli_delegate import delegate_command

pytestmark = pytest.mark.unit

_FIRST_LINE = "Send one task to your models and print the answer."
_CUSTOMER_OPTIONS = {"--prompt-file", "--json", "--model", "--help-all", "--help"}
_INTERNAL_WORDS = (
    "backend",
    "rung",
    "tier",
    "locus",
    "kafka",
    "lane",
    "omnimarket",
    "task class",
    "task-class",
    "bifrost",
    "receipt.json",
    "tenant",
)


def _help(*args: str) -> str:
    result = CliRunner().invoke(delegate_command, args)
    assert result.exit_code == 0, result.output
    return result.output


def _options_listed(text: str) -> set[str]:
    return set(re.findall(r"^\s{2}(--?[a-z][a-z-]*)", text, flags=re.MULTILINE)) | set(
        re.findall(r"^\s{2}-\w, (--[a-z-]+)", text, flags=re.MULTILINE)
    )


def test_the_help_is_short() -> None:
    """H1."""
    assert len(_help("--help").splitlines()) <= 25


def test_the_help_says_what_it_does_for_any_model() -> None:
    """H2."""
    text = " ".join(_help("--help").split())
    assert text.startswith("Usage:")
    assert _FIRST_LINE in text
    assert "local LLM" not in text
    assert "local model" not in text.lower()


def test_the_help_says_how_to_set_up_models_and_gives_examples() -> None:
    text = _help("--help")
    flat = " ".join(text.split())
    assert (
        "Set up models with onex models add <provider>, or /config in the onex TUI."
        in flat
    )
    assert 'onex delegate "explain this regex"' in text
    assert "onex delegate --prompt-file task.md" in text


def test_the_help_lists_only_customer_options() -> None:
    """H3."""
    assert _options_listed(_help("--help")) == _CUSTOMER_OPTIONS


def test_the_help_has_no_ticket_id_and_no_internal_word() -> None:
    """H3."""
    text = _help("--help")
    assert re.findall(r"\b[A-Z]{2,5}-\d+\b", text) == []
    assert [word for word in _INTERNAL_WORDS if word in text.lower()] == []


def test_the_help_needs_no_task_class_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H6."""

    def unreadable() -> object:
        raise cli_delegate.TaskClassContractError("no contract on this machine")

    monkeypatch.setattr(cli_delegate, "load_task_class_authority", unreadable)
    assert _FIRST_LINE in " ".join(_help("--help").split())


def test_help_all_shows_every_option_and_the_notes() -> None:
    """H4."""
    text = _help("--help-all")
    flat = " ".join(text.split())
    every = {
        opt
        for param in delegate_command.params
        if isinstance(param, click.Option)
        for opt in param.opts
    }
    assert every <= _options_listed(text) | {"--help-all"}
    assert {"--backend-id", "--bus", "--locus", "--lane", "--state-root"} <= every
    assert (
        "delegation exceeded the handler execution budget of Ns and was cancelled"
        in flat
    )
    assert "240s" in flat
    assert _FIRST_LINE in flat
    assert "local LLM" not in flat


def test_help_all_leaves_the_command_as_it_was() -> None:
    """H7."""
    before = _help("--help")
    _help("--help-all")
    assert _help("--help") == before


def test_every_hidden_option_still_works(tmp_path: Path) -> None:
    """H5: --lane is hidden and still refuses what it refused before."""
    result = CliRunner().invoke(
        delegate_command,
        ["x", "--bus", "kafka", "--state-root", str(tmp_path / "state")],
    )
    assert "--lane" in result.output
    hidden = {
        param.name
        for param in delegate_command.params
        if isinstance(param, click.Option) and param.hidden
    }
    assert {"backend_id", "bus", "locus", "lane", "state_root"} <= hidden


def test_the_line_onex_help_prints_matches() -> None:
    """H8."""
    root = Path(__file__).resolve().parents[3]
    table = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    reference = table["project"]["entry-points"]["onex.cli.help"]["delegate"]
    module_name, attr = reference.split(":", 1)
    declared = getattr(importlib.import_module(module_name), attr)
    assert declared == _FIRST_LINE
    assert click.Command("delegate", help=declared).get_short_help_str(80) == declared
