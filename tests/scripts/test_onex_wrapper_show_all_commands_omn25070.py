# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-25070: the operator wrapper lists every command group for its callers.

Core hides the internal groups (scm, ledger, gate, ticket) from the default
command surface unless ``ONEX_CLI_SHOW_ALL_COMMANDS`` is truthy. The customer
launcher on PATH keeps that default; the sanctioned operator wrapper
``scripts/onex`` exports the switch (default 1) before it execs the CLI, so a
lane that runs ``onex scm`` or ``onex ledger`` through it resolves them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_core.models.cli.model_cli_command_surface import (
    OPERATOR_SWITCH_ENV,
    command_is_visible,
    operator_switch_on,
)
from tests.scripts.onex_dispatch_fake import install_fake_core_cli
from tests.scripts.test_onex_wrapper import _SENTINEL_OK, _Workspace

pytestmark = pytest.mark.unit

_INTERNAL_GROUPS = ("scm", "ledger", "gate", "ticket")

# The fake CLI answers a group's --help only when the switch reached it, the way
# core's command surface does; otherwise it says the group does not exist.
_CORE_LIKE = (
    'case "${ONEX_CLI_SHOW_ALL_COMMANDS:-}" in\n'
    '  1|true|yes|on) printf "SWITCH %s\\n" "$ONEX_CLI_SHOW_ALL_COMMANDS" >> "$WITNESS"; exit 0 ;;\n'
    '  *) echo "No such command" >&2; exit 2 ;;\n'
    "esac\n"
)


@pytest.fixture
def workspace(tmp_path: Path) -> _Workspace:
    return _Workspace(tmp_path)


@pytest.mark.parametrize("group", _INTERNAL_GROUPS)
def test_wrapper_resolves_internal_group_help_with_switch_unset(
    workspace: _Workspace, group: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the variable unset, the wrapper answers `<group> --help` with exit 0."""
    install_fake_core_cli(workspace.dispatch_venv, _CORE_LIKE)
    monkeypatch.delenv(OPERATOR_SWITCH_ENV, raising=False)
    result = workspace.run(group, "--help")
    assert result.returncode == 0, result.stderr
    assert workspace.witness_lines() == ["SWITCH 1"]


def test_wrapper_keeps_an_explicit_switch_value(workspace: _Workspace) -> None:
    """An operator's own value is passed through, not overwritten."""
    install_fake_core_cli(workspace.dispatch_venv, _CORE_LIKE)
    result = workspace.run("scm", "--help", extra_env={OPERATOR_SWITCH_ENV: "true"})
    assert result.returncode == 0, result.stderr
    assert workspace.witness_lines() == ["SWITCH true"]


def test_wrapper_still_runs_the_cli_with_unchanged_argv(
    workspace: _Workspace,
) -> None:
    install_fake_core_cli(
        workspace.dispatch_venv,
        f'printf "ARGV %s\\n" "$*" >> "$WITNESS"\nexit {_SENTINEL_OK}\n',
    )
    result = workspace.run("ledger", "query")
    assert result.returncode == _SENTINEL_OK, result.stderr
    assert workspace.witness_lines() == ["ARGV ledger query"]


@pytest.mark.parametrize("group", _INTERNAL_GROUPS)
def test_customer_surface_hides_internal_groups_without_the_switch(
    group: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The PATH launcher (no wrapper) lists no internal group by default."""
    monkeypatch.delenv(OPERATOR_SWITCH_ENV, raising=False)
    assert operator_switch_on({}) is False
    assert command_is_visible(group) is False
    assert operator_switch_on({OPERATOR_SWITCH_ENV: "1"}) is True
