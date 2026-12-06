# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""``onex delegate`` for a person: answer, one line, plain errors (OMN-26620).

Failure modes:
  D1  diagnostics print before the answer, or are lost instead of logged (AC50).
  D2  the summary shows $0.0000 and no savings the receipt holds (AC50).
  D3  a spinner writes into piped output, or is missing on a terminal (AC50).
  D4  a failure prints routing codes instead of what failed and the fix (AC51).
  D5  --verbose or --json lose the detail programs and people rely on.
  D6  an amount prints as "$0." or "$-0.5000" (review of 547c480e).
  D7  a run that exits 0 shows nothing and its answer stays in the log.
  D8  the --timeout advice is lost, or a fault that is no model's reads as one.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from omnibase_infra.cli.cli_delegate import delegate_command
from omnibase_infra.handlers.delegate_plain_failure import plain_delegate_failure
from omnibase_infra.handlers.delegate_spinner import DelegateSpinner
from omnibase_infra.handlers.handler_delegate_human_output import (
    emit_for_person,
    render_delegate_outcome,
)
from tests.unit.cli.test_delegate_output_form_follows_stdout_omn20124 import (
    _install_recorded_runtime,
)

pytestmark = pytest.mark.unit

_DIAGNOSTICS = (
    "drift_guard",
    "task class:",
    "event bus",
    "transport:",
    "ticket:",
    "caller:",
    "session model:",
    "identity:",
    "projection",
    "lane",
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


def _envelope(*, duration_ms: int = 3450, **metrics: object) -> dict[str, object]:
    return {
        "run_id": "11111111-2222-3333-4444-555555555555",
        "status": "success",
        "exit_code": 0,
        "duration_ms": duration_ms,
        "result_model": "omnimarket.ModelDelegateSkillResponse",
        "result": {
            "status": "completed",
            "correlation_id": "99999999-2222-3333-4444-555555555555",
            "task_type": "summarization",
            "attempts": [
                {
                    "tier": "local",
                    "backend_id": "local-url",
                    "model_id": "example-model",
                    "acceptance_decision": "accept",
                    "quality_gate_passed": True,
                }
            ],
            "response": "Hello.",
            "model_name": "example-model",
            "provider": "http://127.0.0.1:8000",
            "metrics": metrics,
        },
    }


def test_delegate_prints_answer_then_one_summary_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_recorded_runtime(monkeypatch, tmp_path, failed=False)
    result = _invoke(tmp_path)
    assert result.exit_code == 0, result.output
    answer = (_run_dir(tmp_path) / "result.txt").read_text().strip()
    assert result.stdout == f"{answer}\n"
    (line,) = result.stderr.splitlines()
    assert line.startswith("onex delegate: model ")
    assert result.output.index(answer) < result.output.index(line)  # answer first
    for part in ("cost ", "saved "):
        assert part in line
    assert [d for d in _DIAGNOSTICS if d in result.output] == []
    log = (_run_dir(tmp_path) / "diagnostics.log").read_text()
    for diagnostic in ("task class:", "ticket:", "transport:"):
        assert diagnostic in log


def test_delegate_summary_shows_savings(tmp_path: Path) -> None:
    outcome = render_delegate_outcome(
        _envelope(cost_usd=0.0, cost_savings_usd=0.00028),
        state_root=tmp_path,
        plain=True,
    )
    assert outcome is not None
    assert outcome.stderr == (
        "onex delegate: model example-model, 3.5 s, cost $0.00, saved $0.00028",
    )


@pytest.mark.parametrize(
    ("metrics", "said"),
    [
        ({"cost_usd": 0.0012, "cost_savings_usd": 1.5}, "cost $0.0012, saved $1.5000"),
        # Amended 2026-12-06 (OMN-26620 Amendment 23, item 4): a saving that was not
        # measured is not said, never "saved n/a".
        ({"cost_usd": 0.000004}, "cost $0.000004"),
        ({}, "cost n/a"),
    ],
)
def test_summary_money_is_never_rounded_away(
    tmp_path: Path, metrics: dict[str, object], said: str
) -> None:
    outcome = render_delegate_outcome(
        _envelope(**metrics), state_root=tmp_path, plain=True
    )
    assert outcome is not None
    assert outcome.stderr[0].endswith(said)


class _Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty


@pytest.mark.parametrize(
    ("out_tty", "err_tty", "spins"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_delegate_spinner_only_on_tty(
    out_tty: bool, err_tty: bool, spins: bool
) -> None:
    written: list[str] = []
    with DelegateSpinner.for_streams(
        _Stream(out_tty), _Stream(err_tty), write=written.append, interval=0.01
    ):
        time.sleep(0.05)
    if not spins:
        assert written == []
        return
    assert any("0s" in text for text in written)
    assert written[-1] == "\r\x1b[K"  # the line is cleared before the answer


_ENDPOINT = "http://127.0.0.1:9/v1/chat/completions"
_HANDED_BACK = "returned_to_caller: {0}; no model you chose finished the task; do the task in this session (reason: {0}; last error: {1})"
_ERRORS = {
    "wrong port": (
        _HANDED_BACK.format(
            "no_rung_reachable", f"endpoint {_ENDPOINT} failed health probe"
        ),
        "No model answered: the local model at http://127.0.0.1:9 did not respond. "
        "Check it is running, then run onex models test.",
    ),
    "no model": (
        "provider_error: [ONEX_CORE_041_INVALID_CONFIGURATION] No local model is "
        "declared on this machine: no local rung (local-coder) has an endpoint.",
        "No model answered: no model is set up. Add one with: onex models add "
        "<provider>.",
    ),
    "every model refused": (
        _HANDED_BACK.format(
            "every_rung_failed",
            "Delegation refused: credential_rejected for the backend's provider "
            f"credential on backend '{_ENDPOINT}'",
        ),
        "No model answered: every model refused the request. Check your keys, then "
        "run onex models test.",
    ),
    "wrong model": (
        _HANDED_BACK.format(
            "every_rung_failed",
            "model_attribution_mismatch: configured model_name='x' is not in the "
            "served ids ['y']",
        ),
        "No model answered: the server does not offer the model asked for. Add it "
        "by a name it serves with onex models add.",
    ),
    "quality": (
        _HANDED_BACK.format("quality_veto", "quality gate vetoed the answer"),
        "No model answered well enough: the answer did not pass its quality check. "
        "Try again, or add a stronger model with onex models add.",
    ),
    "unknown": (
        "returned_to_caller: something_new; do the task in this session",
        "No model answered. Run onex delegate again with --verbose to see why.",
    ),
}
_INTERNAL = ("returned_to_caller", "rung", "backend", "tenant", "do the task in")


@pytest.mark.parametrize("kind", list(_ERRORS))
def test_delegate_errors_plain(kind: str) -> None:
    raw, said = _ERRORS[kind]
    assert plain_delegate_failure(raw) == said
    assert [word for word in _INTERNAL if word in said] == []


def test_a_message_without_internal_words_is_kept() -> None:
    # Amended 2026-12-06 (OMN-26620 Amendment 23, item 1): free text is never
    # echoed (a provider's text can carry a key fragment); a fixed plain line says
    # where to look.
    raw = "the prompt file /tmp/x.md is empty"
    assert plain_delegate_failure(raw) == (
        "No model answered. Run onex delegate again with --verbose to see why."
    )


def test_a_failed_run_says_one_plain_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_recorded_runtime(monkeypatch, tmp_path, failed=True)
    result = _invoke(tmp_path)
    assert result.exit_code != 0
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "No model answered: no model is set up. Add one with: onex models add "
        "<provider>."
    ]
    assert "no_provider_key" in (_run_dir(tmp_path) / "diagnostics.log").read_text()


# Amended 2026-12-06 (OMN-26620 Amendment 23, item 11): --json no longer writes the
# diagnostics to stderr on a failure; it says the one plain line, and --verbose
# (with or without --json) keeps the detail. test_a23_lane1_json_stderr_omn26620.py
# holds the --json cases.
@pytest.mark.parametrize("flag", ["--verbose"])
def test_verbose_and_json_keep_the_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    _install_recorded_runtime(monkeypatch, tmp_path, failed=True)
    result = _invoke(tmp_path, flag)
    assert "task class:" in result.stderr
    assert "onex delegate failed: no_provider_key" in result.stderr
    assert "delegate artifacts" in result.output


def test_verbose_success_names_the_run_and_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_recorded_runtime(monkeypatch, tmp_path, failed=False)
    result = _invoke(tmp_path, "--verbose")
    assert result.exit_code == 0, result.output
    run_dir = _run_dir(tmp_path)
    assert f"full receipt {run_dir.resolve() / 'receipt.json'}" in result.stderr
    assert "delegate artifacts" in result.stdout


def test_a_usage_mistake_is_still_said(tmp_path: Path) -> None:
    result = _invoke(tmp_path, "--json", "--human")
    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


@pytest.mark.parametrize(
    ("amount", "said"),
    [
        (4e-9, "under $0.00000001"),
        (-4e-9, "-under $0.00000001"),
        (-0.5, "-$0.5000"),
        (-0.00028, "-$0.00028"),
        (1e-8, "$0.00000001"),
    ],
)
def test_summary_money_edges(tmp_path: Path, amount: float, said: str) -> None:
    """D6."""
    outcome = render_delegate_outcome(
        _envelope(cost_usd=0.0, cost_savings_usd=amount),
        state_root=tmp_path,
        plain=True,
    )
    assert outcome is not None
    assert outcome.stderr[0].endswith(f"saved {said}")


def test_an_answer_with_no_receipt_in_memory_is_read_from_result_txt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """D7."""
    (tmp_path / "result.txt").write_text("the answer é\n", encoding="utf-8")
    assert emit_for_person(tmp_path, exit_code=0, detail="", envelope=None) == 0
    assert capsys.readouterr().out == "the answer é\n"


def test_exit_zero_with_no_answer_anywhere_is_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """D7."""
    assert emit_for_person(tmp_path, exit_code=0, detail="", envelope=None) == 0
    shown = capsys.readouterr()
    assert shown.out == ""
    assert shown.err == (
        "onex delegate finished with no answer to show. Run it again with --verbose "
        "to see its output.\n"
    )


_BUDGET = (
    "returned_to_caller: budget; do the task in this session (reason: budget; "
    "`--timeout` 300 (`requested_timeout_seconds`) exceeds the 240s ceiling for "
    "task type `document`; pass a `--timeout` of 240 or less, or omit it)"
)


@pytest.mark.parametrize(
    ("raw", "said"),
    [
        (
            _BUDGET,
            "onex delegate did not run: --timeout 300 is over the 240s limit for "
            "document tasks. Pass --timeout 240 or less, or leave it out.",
        ),
        (
            "pre_publish_refusal: `requested_timeout_seconds` less_than_equal: Input "
            "should be less than or equal to 600; supplied by `--timeout`",
            "onex delegate did not run: --timeout was refused (Input should be less "
            "than or equal to 600). Pass a --timeout inside that limit, or leave it "
            "out.",
        ),
        (
            "hard_timeout: onex delegate: exceeded hard timeout of 90s (declared "
            "--timeout plus grace window) — aborting hung call. backend",
            "No model answered in time (90s). Try a shorter prompt or a faster "
            "model, or pass a longer --timeout.",
        ),
        (
            "provider_error: backend call timed out",
            "No model answered in time. Try a shorter prompt or a faster model, or "
            "pass a longer --timeout.",
        ),
        (
            "unhandled_error: KeyError: 'backend'",
            "onex delegate failed: something went wrong inside onex, not with a "
            "model. Run it again with --verbose to see why.",
        ),
        (
            "empty_response: the run produced no answer from the backend",
            "The model returned no answer. Run it again, or run onex models test.",
        ),
    ],
)
def test_timeout_advice_and_causes_that_are_no_models(raw: str, said: str) -> None:
    """D8."""
    assert plain_delegate_failure(raw) == said
