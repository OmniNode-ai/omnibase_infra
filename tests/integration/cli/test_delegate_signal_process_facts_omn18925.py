# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A delegate run signalled from another process records where it ran (OMN-18925)."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not hasattr(os, "getpgrp"), reason="needs POSIX groups"),
]

_REPO_ROOT = Path(__file__).resolve().parents[3]

# Only registry discovery and the wait itself are substituted; the signal guard,
# the fact readers and the receipt writer run as shipped.
_CHILD = """
import sys, time
from pathlib import Path

import pytest

from omnibase_infra.cli import cli_delegate
from tests.helpers.cli_registry_stand_in import (
    use_initialised_install,
    use_stand_in_registry,
)

root = Path(sys.argv[1])
patch = pytest.MonkeyPatch()
use_stand_in_registry(patch)
use_initialised_install(patch)
patch.setattr(
    cli_delegate, "_resolve_packaged_contract", lambda _name: root / "contract.yaml"
)

def _wait(**_kwargs):
    if sys.argv[2:]:  # a later run on the same state root does not wait
        return 1
    (root / "waiting").touch()
    time.sleep(60)
    return 1

patch.setattr(cli_delegate, "run_receipt_mode", _wait)
sys.exit(
    cli_delegate.run_delegate(
        prompt="research the routing architecture",
        task_type=None,
        max_tokens=None,
        state_root=root / "state",
        timeout=60,
        verbose=False,
        emit_socket=root / "no-daemon.sock",
    )
)
"""


def _expected_unit() -> str | None:
    """The innermost unit of this process, which the child inherits."""
    cgroup = Path("/proc/self/cgroup")
    if not cgroup.exists():
        return None
    for line in cgroup.read_text(encoding="utf-8").splitlines():
        units = re.findall(r"[^/]+\.(?:service|scope)(?=/|$)", line.split(":", 2)[-1])
        if units:
            return str(units[-1])
    return None


def test_sigterm_from_another_process_records_parent_group_and_unit(
    tmp_path: Path,
) -> None:
    log = tmp_path / "child.log"
    with log.open("wb") as output:
        child = subprocess.Popen(
            [sys.executable, "-c", _CHILD, str(tmp_path)],
            cwd=_REPO_ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 60
            while not (tmp_path / "waiting").exists():
                assert child.poll() is None, log.read_text(errors="replace")
                assert time.monotonic() < deadline, log.read_text(errors="replace")
                time.sleep(0.05)
            child.send_signal(signal.SIGTERM)
            exit_code = child.wait(timeout=30)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    assert exit_code == 128 + signal.SIGTERM, log.read_text(errors="replace")
    (run_dir,) = (tmp_path / "state" / "runs").iterdir()
    receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["terminal_class"] == "interrupted"
    assert receipt["signal"] == "SIGTERM"
    assert receipt["parent_pid"] == os.getpid()
    # The child leads its own session, so its group is its own id, not ours.
    assert receipt["process_group_id"] == child.pid
    assert receipt.get("unit") == _expected_unit()


def test_the_next_run_closes_the_receipt_of_a_killed_client(tmp_path: Path) -> None:
    """AC21: SIGKILL runs no code, so the next run on the state root closes it."""
    log = tmp_path / "child.log"
    command = [sys.executable, "-c", _CHILD, str(tmp_path)]
    with log.open("wb") as output:
        child = subprocess.Popen(
            command,
            cwd=_REPO_ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 60
            while not (tmp_path / "waiting").exists():
                assert child.poll() is None, log.read_text(errors="replace")
                assert time.monotonic() < deadline, log.read_text(errors="replace")
                time.sleep(0.05)
        finally:
            child.kill()
            child.wait()
        (run_dir,) = (tmp_path / "state" / "runs").iterdir()
        receipt = run_dir / "receipt.json"
        assert json.loads(receipt.read_text())["terminal_class"] == "in_flight"
        subprocess.run(
            [*command, "next"],
            cwd=_REPO_ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=60,
            check=False,
        )

    closed = json.loads(receipt.read_text(encoding="utf-8"))
    assert closed["terminal_class"] == "client_ended", log.read_text(errors="replace")
    assert closed["failure_reason"].startswith("client ended before recording")
    assert isinstance(closed["seconds_since_dispatch"], int)
