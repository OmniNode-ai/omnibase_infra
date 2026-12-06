# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""``onex delegate --json`` says a failure in one plain line (OMN-26620 Amendment 23, item 11).

Failure modes, listed before the fix:
  J1  a failed ``--json`` run writes identity, task class, transport, the typed
      "onex delegate failed: provider_error: [ONEX_CORE_...]" line and the
      "route UNATTRIBUTED" paragraph to stderr, for a person to read.
  J2  the fix empties or alters stdout, so a program loses the receipt JSON.
  J3  the fix changes a run that succeeded: its stderr loses the artifacts line
      with the receipt path.
  J4  ``--verbose`` with ``--json`` loses the detail it asks for.
  J5  the model test in omnimarket (``onex delegate --json --source-surface
      model_check``) used to read stderr, so it kept a full stderr. Amended
      2026-12-06 (OMN-26620 Amendment 23, item 11): the model test reads the
      JSON now, so a model_check run says the same one plain line as any other.
  J6  the detail is lost from the run, not only from the screen.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result

from omnibase_infra.cli.cli_delegate import delegate_command
from tests.unit.cli.test_delegate_output_form_follows_stdout_omn20124 import (
    _install_recorded_runtime,
)

pytestmark = pytest.mark.unit

_PLAIN = (
    "No model answered: no model is set up. Add one with: onex models add <provider>."
)
_INTERNAL_WORDS = (
    "identity:",
    "task class:",
    "transport:",
    "caller:",
    "drift_guard",
    "route UNATTRIBUTED",
    "ONEX_",
    "provider_error",
    "no_provider_key",
    "delegate artifacts",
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


def _envelope_of(stdout: str) -> dict[str, Any]:
    lines = [line for line in stdout.splitlines() if line.startswith("{")]
    assert len(lines) == 1, stdout
    return json.loads(lines[0])


def test_a_failed_json_run_says_one_plain_line_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """J1, with no model set up."""
    _install_recorded_runtime(monkeypatch, tmp_path, failed=True)
    result = _invoke(tmp_path, "--json")
    assert result.exit_code == 1
    assert result.stderr.splitlines() == [_PLAIN]
    assert [word for word in _INTERNAL_WORDS if word in result.stderr] == []


def test_the_json_run_says_what_the_default_run_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """J1: one line for both forms, never two wordings."""
    _install_recorded_runtime(monkeypatch, tmp_path, failed=True)
    plain = _invoke(tmp_path)
    again = tmp_path / "again"
    again.mkdir()
    _install_recorded_runtime(monkeypatch, again, failed=True)
    as_json = _invoke(again, "--json")
    assert plain.stderr == as_json.stderr


def test_the_detail_stays_in_the_json_and_in_the_run_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """J2, J6."""
    _install_recorded_runtime(monkeypatch, tmp_path, failed=True)
    result = _invoke(tmp_path, "--json")
    envelope = _envelope_of(result.stdout)
    payload = envelope["result"]["terminal_payload"]["payload"]
    assert envelope["status"] == "failed"
    assert envelope["exit_code"] == 1
    assert payload["terminal_failure_cause"] == "no_provider_key"
    run_dir = _run_dir(tmp_path)
    assert json.loads((run_dir / "receipt.json").read_text())
    log = (run_dir / "diagnostics.log").read_text()
    assert "identity:" in log
    assert "onex delegate failed: no_provider_key" in log


def test_a_json_run_that_succeeded_keeps_its_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """J3: only a failure is shortened; the receipt path is still said."""
    _install_recorded_runtime(monkeypatch, tmp_path, failed=False)
    result = _invoke(tmp_path, "--json")
    assert result.exit_code == 0, result.output
    assert _envelope_of(result.stdout)["status"] == "success"
    receipt = _run_dir(tmp_path).resolve() / "receipt.json"
    assert str(receipt) in result.stderr.split()
    assert "delegate artifacts:" in result.stderr


def test_verbose_json_still_shows_the_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """J4."""
    _install_recorded_runtime(monkeypatch, tmp_path, failed=True)
    result = _invoke(tmp_path, "--json", "--verbose")
    assert "task class:" in result.stderr
    assert "onex delegate failed: no_provider_key" in result.stderr


def _model_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Result:
    """What the model test runs. The stand-in request model has no provenance field,
    so the provenance the flags add is dropped; the flags themselves are real."""
    from omnibase_infra.cli import cli_delegate

    real = cli_delegate._request_payload
    monkeypatch.setattr(
        cli_delegate,
        "_request_payload",
        lambda *args, **kwargs: {
            key: value
            for key, value in real(*args, **kwargs).items()
            if key != "provenance"
        },
    )
    return _invoke(
        tmp_path,
        "--json",
        "--traffic-class",
        "synthetic",
        "--source-surface",
        "model_check",
    )


# Amended 2026-12-06 (OMN-26620 Amendment 23, item 11): the model test reads the JSON now.
def test_a_model_check_run_says_the_same_one_plain_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """J5: no exception for the model check; its stderr is the plain line."""
    _install_recorded_runtime(monkeypatch, tmp_path, failed=True)
    result = _model_check(tmp_path, monkeypatch)
    assert result.exit_code == 1, result.output
    assert result.stderr.splitlines() == [_PLAIN]
    assert [word for word in _INTERNAL_WORDS if word in result.stderr] == []
    payload = _envelope_of(result.stdout)["result"]["terminal_payload"]["payload"]
    assert payload["terminal_failure_cause"] == "no_provider_key"


# Amended 2026-12-06 (OMN-26620 Amendment 23, item 11): the model test reads the JSON now.
def test_the_real_model_test_parser_reads_the_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """J5 with omnimarket's own functions, wherever omnimarket is installed."""
    module = pytest.importorskip(
        "omnimarket.nodes.node_model_setup_effect.handlers.handler_model_setup"
    )
    _install_recorded_runtime(monkeypatch, tmp_path, failed=True)
    monkeypatch.setenv("ONEX_STATE_DIR", str((tmp_path / "state").resolve()))
    result = _model_check(tmp_path, monkeypatch)
    reason = module._failure_reason(result.stdout, result.stderr, 1)
    receipt = module._receipt(result.stderr, result.stdout)
    assert reason.startswith("no_provider_key")
    assert receipt
