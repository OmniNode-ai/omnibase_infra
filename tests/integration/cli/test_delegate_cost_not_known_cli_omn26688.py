# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""``onex delegate`` from the stored receipt to its last line, with and without a measured cost (OMN-26688).

Two runs of the real command, on receipts that differ only in ``cost_measured``.

Failure modes:
  I1  the line shows the recorded amount as the cost although the receipt says it was not measured.
  I2  the line says "not known" for a cost that was measured.
  I3  the stored receipt loses or changes a cost field on the way.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.unit.cli import test_delegate_output_form_follows_stdout_omn20124 as recorded
from tests.unit.cli.test_delegate_plain_output_omn26620 import _invoke, _run_dir

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("measured", "said"),
    [
        pytest.param(False, "cost not known", id="I1-not-measured"),
        pytest.param(True, "cost $0.0000132", id="I2-measured"),
    ],
)
def test_the_field_in_the_receipt_decides_the_last_line_of_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, measured: bool, said: str
) -> None:
    receipt = json.loads(recorded._DISPATCHED.read_text())
    metrics = receipt["result"]["terminal_payload"]["payload"]["metrics"]
    metrics.update(cost_usd=0.0000132, cost_savings_usd=None, cost_measured=measured)
    changed = tmp_path / "recorded.json"
    changed.write_text(json.dumps(receipt))
    monkeypatch.setattr(recorded, "_DISPATCHED", changed)
    recorded._install_recorded_runtime(monkeypatch, tmp_path, failed=False)

    result = _invoke(tmp_path)

    assert result.exit_code == 0, result.output
    (line,) = [x for x in result.stderr.splitlines() if x.startswith("onex delegate: ")]
    assert line.endswith(f", {said}")
    stored = json.loads((_run_dir(tmp_path) / "receipt.json").read_text())
    assert (
        stored["receipt"]["result"]["terminal_payload"]["payload"]["metrics"] == metrics
    )  # I3
