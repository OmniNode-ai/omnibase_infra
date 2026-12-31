# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The last line of ``onex delegate`` when the receipt says the cost was not measured (OMN-26688).

Failure modes:
  N1  an amount above zero is printed as the cost although it was not measured.
  N2  a zero is printed as the cost although it was not measured, so a paid run reads as free.
  N3  a saving is printed beside a cost that is not known.
  N4  --verbose still prints the amount, or loses the run id and the receipt path.
  N5  the field is lost between the receipt on disk and the line.
  N6  the stored receipt loses or changes a cost field when the line says "not known".
  N7  a measured zero, a measured amount, or a receipt without the field stops showing its amount.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.handlers.handler_delegate_human_output import (
    render_delegate_outcome,
)
from tests.unit.cli import test_delegate_output_form_follows_stdout_omn20124 as recorded
from tests.unit.cli.test_delegate_plain_output_omn26620 import (
    _envelope,
    _invoke,
    _run_dir,
)

pytestmark = pytest.mark.unit


def _line(tmp_path: Path, metrics: dict[str, Any], *, plain: bool = True) -> str:
    outcome = render_delegate_outcome(
        _envelope(**metrics), state_root=tmp_path, plain=plain
    )
    assert outcome is not None
    (line,) = outcome.stderr
    return line


@pytest.mark.parametrize(
    "metrics",
    [
        pytest.param({"cost_usd": 0.0000132}, id="N1-amount"),
        pytest.param({"cost_usd": 0.0}, id="N2-zero"),
        pytest.param({"cost_usd": 0.0, "cost_savings_usd": 0.00024}, id="N3-saving"),
    ],
)
def test_a_cost_that_was_not_measured_is_said_as_not_known(
    tmp_path: Path, metrics: dict[str, Any]
) -> None:
    line = _line(tmp_path, {**metrics, "cost_measured": False})
    assert line == "onex delegate: model example-model, 3.5 s, cost not known"


def test_verbose_says_not_known_and_keeps_the_run_and_the_receipt(
    tmp_path: Path,
) -> None:
    """N4."""
    line = _line(tmp_path, {"cost_usd": 0.0000132, "cost_measured": False}, plain=False)
    assert ", cost not known, run 11111111-2222-3333-4444-555555555555," in line
    assert "full receipt " in line
    assert "$" not in line


@pytest.mark.parametrize("flags", [(), ("--verbose",)])
def test_the_command_reads_the_field_from_the_receipt_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    """N4, N5, N6: the real command on a recorded receipt that says the cost was not measured."""
    receipt = json.loads(recorded._DISPATCHED.read_text())
    metrics = receipt["result"]["terminal_payload"]["payload"]["metrics"]
    metrics.update(cost_usd=0.0000132, cost_measured=False)
    changed = tmp_path / "recorded.json"
    changed.write_text(json.dumps(receipt))
    monkeypatch.setattr(recorded, "_DISPATCHED", changed)
    recorded._install_recorded_runtime(monkeypatch, tmp_path, failed=False)
    result = _invoke(tmp_path, *flags)
    assert result.exit_code == 0, result.output
    (line,) = [x for x in result.stderr.splitlines() if x.startswith("onex delegate: ")]
    assert (
        (", cost not known, run " in line)
        if flags
        else line.endswith(", cost not known")
    )
    assert "$" not in line
    stored = json.loads((_run_dir(tmp_path) / "receipt.json").read_text())
    kept = stored["receipt"]["result"]["terminal_payload"]["payload"]["metrics"]
    assert kept == metrics


@pytest.mark.parametrize(
    ("metrics", "said"),
    [
        ({"cost_usd": 0.0, "cost_measured": True}, "cost $0.00"),
        (
            {"cost_usd": 0.0012, "cost_measured": True, "cost_savings_usd": 0.5},
            "cost $0.0012, saved $0.5000",
        ),
        ({"cost_usd": 0.0012}, "cost $0.0012"),
        ({"cost_usd": 0.0012, "cost_measured": None}, "cost $0.0012"),
        ({}, "cost n/a"),
    ],
)
def test_every_other_receipt_keeps_its_line(
    tmp_path: Path, metrics: dict[str, Any], said: str
) -> None:
    """N7."""
    assert _line(tmp_path, metrics) == (
        f"onex delegate: model example-model, 3.5 s, {said}"
    )
