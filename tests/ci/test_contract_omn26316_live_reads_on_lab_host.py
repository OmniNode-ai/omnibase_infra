# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26316: every live read of the dev runtime in ``contracts/OMN-26316.yaml`` runs on h201.

The Done gate runs on a lab host with no ``omninode-runtime`` container, so a bare
``docker exec`` or a ``curl`` of localhost:8085 there fails with "No such container" and the
transition is refused. Each local Done gate item reaches h201 through ``onex lab-work run``
at the checked-out sha, the shape of ``test_contract_omn26316_ac4_live_read.py``. The AC4
restore read looks only at the agent's job records, not at ``dev-container-reading.json``,
which names the running image ``onex-boot-good-...`` while the build is healthy.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26316.yaml"
_RESTORE_ITEM = "dod-omn26316-ac4-live-health-no-restore"
_JOBS_DIR = "/data/omninode/deploy-agent/state/jobs-dev"


def _items() -> list[dict[str, Any]]:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    return list(document["dod_evidence"])


def _local_gate_commands() -> list[tuple[str, str]]:
    return [
        (i["id"], str(c["check_value"]))
        for i in _items()
        if i.get("execution_scope") == "local_done_gate"
        for c in i["checks"]
        if c["check_type"] == "command"
    ]


def test_every_local_done_gate_read_goes_through_lab_work_on_h201() -> None:
    commands = _local_gate_commands()
    assert len(commands) >= 10
    for item_id, command in commands:
        assert "lab-work run" in command, item_id
        assert "--bus-lane dev --host h201" in command, item_id
        assert "git rev-parse HEAD" in command, item_id
        assert not command.startswith(("docker ", "bash ", "curl ")), item_id


def _restore_snippet() -> str:
    (command,) = [
        c for i, c in _local_gate_commands() if i == _RESTORE_ITEM and "jobs-dev" in c
    ]
    return command.split(" -- python3 -c '", 1)[1].rsplit("'", 1)[0]


def _run_restore(jobs_dir: Path) -> int:
    snippet = _restore_snippet().replace(_JOBS_DIR, str(jobs_dir))
    return subprocess.run(
        [sys.executable, "-c", snippet], capture_output=True, text=True, check=False
    ).returncode


def test_restore_read_ignores_the_container_reading_file(tmp_path: Path) -> None:
    (tmp_path / "dev-container-reading.json").write_text(
        '{"image_ref": "onex-boot-good-omnibase-infra-omninode-runtime:1"}'
    )
    (tmp_path / f"{uuid.uuid4()}.json").write_text('{"state": "succeeded"}')
    assert _run_restore(tmp_path) == 0


def test_restore_read_fails_on_a_job_record_that_restored_boot_good(
    tmp_path: Path,
) -> None:
    (tmp_path / f"{uuid.uuid4()}.json").write_text('{"restored": "onex-boot-good"}')
    assert _run_restore(tmp_path) != 0


def test_restore_read_ignores_a_record_older_than_a_day(tmp_path: Path) -> None:
    old = tmp_path / f"{uuid.uuid4()}.json"
    old.write_text('{"restored": "onex-boot-good"}')
    stale = time.time() - 2 * 86400
    os.utime(old, (stale, stale))
    assert _run_restore(tmp_path) == 0
