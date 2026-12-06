# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-25070: the sanctioned wrapper lists every command group; the customer launcher does not.

omnibase-core hides its internal command groups (``scm``, ``ledger``, ``gate``,
``ticket``) from the default listing and lists them when
``ONEX_CLI_SHOW_ALL_COMMANDS`` is truthy. A caller of ``scripts/onex`` -- a local
lane, a hook, an operator -- is in-house, so the wrapper exports the switch with
a default of 1 before it execs the CLI. The launcher a customer puts on PATH is
not this wrapper and never sets it, so the customer surface is unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_core.enums.enum_cli_command_surface import EnumCliCommandSurface
from omnibase_core.models.cli.model_cli_command_surface import (
    CLI_COMMAND_SURFACES,
    OPERATOR_SWITCH_ENV,
    operator_switch_on,
)
from tests.scripts.onex_dispatch_fake import install_fake_core_cli
from tests.scripts.test_onex_wrapper import (
    _REPO_ROOT,
    _SENTINEL_OK,
    _Workspace,
)

pytestmark = pytest.mark.unit

_INTERNAL_GROUPS = ("scm", "ledger", "gate", "ticket")
_REPORT_SWITCH = f'printf "SWITCH=%s\\n" "${{{OPERATOR_SWITCH_ENV}-UNSET}}" >> "$WITNESS"\nexit {_SENTINEL_OK}\n'


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Workspace:
    monkeypatch.delenv(OPERATOR_SWITCH_ENV, raising=False)
    ws = _Workspace(tmp_path)
    ws.write_entrypoint(_REPORT_SWITCH)
    return ws


@pytest.mark.parametrize("group", _INTERNAL_GROUPS)
def test_unset_switch_is_exported_as_one(workspace: _Workspace, group: str) -> None:
    """With the switch unset, the CLI the wrapper execs sees it as 1."""
    result = workspace.run(group, "--help")
    assert result.returncode == _SENTINEL_OK, result.stderr
    assert workspace.witness_lines() == ["SWITCH=1"]


def test_an_explicit_value_is_kept(workspace: _Workspace) -> None:
    """The default never overrides what the caller set."""
    result = workspace.run("scm", "--help", extra_env={OPERATOR_SWITCH_ENV: "0"})
    assert result.returncode == _SENTINEL_OK, result.stderr
    assert workspace.witness_lines() == ["SWITCH=0"]


def test_self_healed_exec_exports_the_switch_too(workspace: _Workspace) -> None:
    """The exec after the one-time reconcile carries the same default."""
    workspace.dispatch_venv.joinpath("bin", "python").unlink()
    workspace.install_reconciler(creates_entrypoint=False)
    staged = workspace.root / "staged-dispatch-venv"
    install_fake_core_cli(staged, _REPORT_SWITCH)
    workspace.reconciler.write_text(
        f'#!/usr/bin/env bash\ncp -R "{staged}/." "{workspace.dispatch_venv}/"\n',
        encoding="utf-8",
    )
    workspace.reconciler.chmod(0o755)
    result = workspace.run("scm", "--help")
    assert result.returncode == _SENTINEL_OK, result.stderr
    assert workspace.witness_lines() == ["SWITCH=1"]


@pytest.mark.parametrize("group", _INTERNAL_GROUPS)
def test_customer_surface_still_hides_the_group(group: str) -> None:
    """Without the switch, core classifies the group INTERNAL: unlisted."""
    assert CLI_COMMAND_SURFACES[group] is EnumCliCommandSurface.INTERNAL
    assert operator_switch_on({}) is False
    assert operator_switch_on({OPERATOR_SWITCH_ENV: "1"}) is True


def test_the_launcher_surface_is_not_the_wrapper() -> None:
    """The wrapper exports the switch; no packaged console script is it."""
    assert f"export {OPERATOR_SWITCH_ENV}=" in (
        _REPO_ROOT / "scripts" / "onex"
    ).read_text(encoding="utf-8")
    pyproject = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert OPERATOR_SWITCH_ENV not in pyproject
