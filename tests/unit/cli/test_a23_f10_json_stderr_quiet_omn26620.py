# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26620 Amendment 23 fixer f10, item 4: a delegation that succeeded stays quiet.

A customer-path run found ``onex delegate --json "say hi"`` writing developer lines to the
terminal on success (drift_guard, task class, the in-memory event bus note that names "this
machine" and the database file, transport, ticket, caller, session model, identity), and the
plain ``onex delegate`` summary saying "saved n/a" when nothing was measured.

Failure modes: a developer line on stderr after a successful ``--json`` run (S1); the receipt
path a program reads is lost from stderr (S2); the detail is lost from the run folder (S3);
``--verbose`` loses the detail it asks for (S4); "saved n/a" said when savings were not
measured (S5); a measured saving no longer said (S6).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from omnibase_infra.cli.cli_delegate import delegate_command
from omnibase_infra.handlers.handler_delegate_human_output import (
    emit_for_person,
    render_delegate_outcome,
)
from tests.unit.cli.test_delegate_output_form_follows_stdout_omn20124 import (
    _install_recorded_runtime,
)
from tests.unit.cli.test_delegate_plain_output_omn26620 import _envelope

pytestmark = pytest.mark.unit

_DEVELOPER = (
    "drift_guard",
    "task class:",
    "transport:",
    "ticket:",
    "caller:",
    "session model:",
    "identity:",
    "inmemory event bus",
    "this machine",
)


def _invoke(tmp_path: Path, *flags: str) -> Result:
    return CliRunner().invoke(
        delegate_command,
        [
            "say hello",
            *flags,
            "--state-root",
            str(tmp_path / "state"),
            "--emit-socket",
            str(tmp_path / "no-daemon.sock"),
        ],
        catch_exceptions=False,
    )


def _run_dir(tmp_path: Path) -> Path:
    return next((tmp_path / "state" / "runs").iterdir())


def test_a_json_run_that_succeeded_says_only_the_artifacts_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1, S2, S3."""
    _install_recorded_runtime(monkeypatch, tmp_path, failed=False)
    result = _invoke(tmp_path, "--json")
    assert result.exit_code == 0, result.output
    said = [line for line in result.stderr.splitlines() if line.strip()]
    assert [w for w in _DEVELOPER if w in result.stderr] == [], result.stderr
    assert said and all(line.startswith("delegate artifacts") for line in said), said
    receipt = _run_dir(tmp_path).resolve() / "receipt.json"
    assert str(receipt) in result.stderr.split()
    log = (_run_dir(tmp_path) / "diagnostics.log").read_text()
    assert "task class:" in log


def test_verbose_json_success_still_shows_the_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S4."""
    _install_recorded_runtime(monkeypatch, tmp_path, failed=False)
    result = _invoke(tmp_path, "--json", "--verbose")
    assert result.exit_code == 0, result.output
    assert "task class:" in result.stderr


@pytest.mark.parametrize(
    ("metrics", "said"),
    [
        ({"cost_usd": 0.0}, "onex delegate: model example-model, 3.5 s, cost $0.00"),
        ({}, "onex delegate: model example-model, 3.5 s, cost n/a"),
        (
            {"cost_usd": 0.0, "cost_savings_usd": 0.00028},
            "onex delegate: model example-model, 3.5 s, cost $0.00, saved $0.00028",
        ),
    ],
)
def test_the_summary_says_savings_only_when_measured(
    tmp_path: Path, metrics: dict[str, object], said: str
) -> None:
    """S5, S6."""
    outcome = render_delegate_outcome(
        _envelope(**metrics), state_root=tmp_path, plain=True
    )
    assert outcome is not None
    assert outcome.stderr == (said,)


_DAMAGED = (
    "onex could not read its settings file (~/.omninode/delegation/delegation.sqlite). "
    "It may be damaged. Move it aside and run onex setup again; your keys will need to "
    "be added again."
)


def test_item6_a_damaged_settings_file_is_said_without_an_error_prefix(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Item 6: the same line onex models list and onex secret list say."""
    code = emit_for_person(None, exit_code=1, detail=_DAMAGED, refused=True)
    assert code == 1
    assert capsys.readouterr().err.splitlines() == [_DAMAGED]


def test_item6_another_refusal_keeps_its_error_prefix(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Item 6 changes only onex's own sentences, not a usage refusal."""
    emit_for_person(
        None, exit_code=2, detail="--timeout must be a number", refused=True
    )
    assert capsys.readouterr().err.startswith("Error: --timeout must be a number")
