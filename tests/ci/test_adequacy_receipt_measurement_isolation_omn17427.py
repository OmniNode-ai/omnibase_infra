# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A receipt measurement reads nothing from, and writes nothing to, a shared data file.

``scripts/ci/adequacy_receipt.py`` measures branch arcs with its own
``coverage.Coverage``. Left on coverage.py's default, that object keeps its data in
``.coverage`` in the working directory, and the first use of a ``CoverageData`` erases
that file. The CI test job runs pytest with ``-n 2``: two worker processes start in one
directory, so one worker's measurement erased and refilled the file the other worker was
reading. A candidate then measured 68 arcs where it has 162, the greedy pick order of
``select_covering`` changed, and ``test_receipt_reproduces_handler_inputs`` failed on a
pull request that does not touch the handler (omnibase_infra#6724, one failure in about
twenty-five runs of ``tests/unit/nodes/`` split two ways on the lab).

The measurement therefore keeps its data in memory. These tests pin that: no data file
appears in the working directory, and a data file that is already there is neither read
nor erased.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from scripts.ci.adequacy_receipt import _coverage_metrics_for, _measured_arcs

pytestmark = pytest.mark.unit

SAMPLE = """\
def pick(flag: bool) -> str:
    if flag:
        return "yes"
    return "no"
"""


def _load_sample(directory: Path) -> tuple[ModuleType, str]:
    path = directory / "adequacy_sample_omn17427.py"
    path.write_text(SAMPLE)
    spec = importlib.util.spec_from_file_location("adequacy_sample_omn17427", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, str(path)


@pytest.fixture
def sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[ModuleType, str]]:
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    module, source_match = _load_sample(tmp_path)
    yield module, source_match
    sys.modules.pop("adequacy_sample_omn17427", None)


def _data_files() -> list[str]:
    return sorted(p.name for p in Path.cwd().glob(".coverage*"))


def test_arc_measurement_writes_no_data_file(
    sample: tuple[ModuleType, str],
) -> None:
    module, source_match = sample
    arcs = _measured_arcs(lambda: module.pick(True), source_match)
    assert arcs, "the sample's branch arcs must be measured"
    assert _data_files() == []


def test_metrics_measurement_writes_no_data_file(
    sample: tuple[ModuleType, str],
) -> None:
    module, source_match = sample
    pct, _missing = _coverage_metrics_for(
        run=lambda: module.pick(False), source_match=source_match
    )
    assert pct > 0.0
    assert _data_files() == []


def test_measurement_does_not_erase_a_data_file_already_present(
    sample: tuple[ModuleType, str],
) -> None:
    module, source_match = sample
    other_workers_data = Path.cwd() / ".coverage"
    other_workers_data.write_bytes(b"another worker's measurement, mid-write")
    _measured_arcs(lambda: module.pick(True), source_match)
    _coverage_metrics_for(run=lambda: module.pick(False), source_match=source_match)
    assert other_workers_data.read_bytes() == b"another worker's measurement, mid-write"
