# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Every deploy unit that runs ``uv run`` must pass ``--no-sync`` (OMN-19998).

``uv run --frozen --project <clone>`` still reconciles the project's venv in
place ("Uninstalled 1 package / Installed 1 package"), so a timer tick rewrote a
shared venv while another reader imported from it and that reader failed with
``ModuleNotFoundError``. The venv is built only by the declared reconcile; a
timer-driven unit reads it as it stands.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]
_DEPLOY = _REPO / "deploy"
_UV_RUN = re.compile(r"\buv run\b([^;|&\n]*)")


def _logical_lines(path: Path) -> list[str]:
    """Join systemd backslash continuations; drop comment lines."""
    lines: list[str] = []
    pending = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not pending and stripped.startswith(("#", ";")):
            continue
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        lines.append(pending + stripped)
        pending = ""
    return lines


def _uv_run_without_no_sync(path: Path) -> list[str]:
    offenders = []
    for line in _logical_lines(path):
        for match in _UV_RUN.finditer(line):
            if "--no-sync" not in match.group(1).split():
                offenders.append(match.group(0).strip())
    return offenders


def _units() -> list[Path]:
    return sorted(_DEPLOY.rglob("*.service"))


def test_scan_sees_uv_run_in_deploy_units() -> None:
    """Positive control: the scan finds the units it is meant to police."""
    scanned = [
        p for p in _units() if any(_UV_RUN.search(ln) for ln in _logical_lines(p))
    ]
    names = {p.name for p in scanned}
    assert {"onex-shadow-review.service", "onex-rung-eval.service"} <= names


def test_scan_flags_a_unit_without_no_sync(tmp_path: Path) -> None:
    """Known bad: a unit with a bare ``uv run --frozen`` is flagged."""
    bad = tmp_path / "bad.service"
    bad.write_text(
        "[Service]\nExecStart=/usr/bin/env uv run --frozen --project /x python -m m\n"
    )
    good = tmp_path / "good.service"
    good.write_text(
        "[Service]\nExecStart=/usr/bin/env uv run --frozen --no-sync --project /x python -m m\n"
    )
    assert _uv_run_without_no_sync(bad)
    assert _uv_run_without_no_sync(good) == []


@pytest.mark.parametrize("unit", _units(), ids=lambda p: str(p.relative_to(_DEPLOY)))
def test_every_deploy_unit_uv_run_carries_no_sync(unit: Path) -> None:
    assert _uv_run_without_no_sync(unit) == []
