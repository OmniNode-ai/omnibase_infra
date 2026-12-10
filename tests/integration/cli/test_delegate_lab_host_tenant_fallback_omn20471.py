# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20471: a lab host known only by a fallback target resolves its lab tenant.

h051's hostname is ``hp-gen8``, listed only under ``fallback_targets`` of its row.
The unit twin (``tests/unit/cli/test_delegate_tenant_omn17427.py``) patches the
hostname inside the test process. This one runs a fresh interpreter, reads a lab
table written to disk and asks the shipped ``resolve_delegate_tenant`` the way
``onex delegate`` does, so the answer is what a native job on that host gets.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

# The hosted runner resolves omnibase_infra through PYTHONPATH=src (the package is not installed in
# its venv) and the probe's env is scrubbed, so the fresh interpreter is given the source root.
_SRC = str(Path(__file__).resolve().parents[3] / "src")
_HOUSE = "820272f9-4aaf-5add-a2df-0af942852ab2"

_PROBE = (
    "import socket, sys;"
    "socket.gethostname = lambda: sys.argv[1];"
    "from omnibase_infra.cli import cli_delegate as c;"
    "import os;"
    "print(c.resolve_delegate_tenant(in_process=False, environ=dict(os.environ)))"
)


def _resolve(table: Path, hostname: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _PROBE, hostname],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env={
            "ONEX_LAB_RUN_HOSTS": str(table),
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": _SRC,
        },
    )


@pytest.mark.integration
def test_fallback_targets_hostname_resolves_the_lab_tenant(tmp_path: Path) -> None:
    table = tmp_path / "lab_run_hosts.yaml"
    table.write_text(
        "hosts:\n"
        f"  - name: h051\n    target: h051.invalid\n    tenant_id: {_HOUSE}\n"
        "    fallback_targets:\n    - hp-gen8\n"
        f"  - name: h053\n    target: h053.invalid\n    tenant_id: {_HOUSE}\n",
        encoding="utf-8",
    )
    done = _resolve(table, "hp-gen8")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == _HOUSE


@pytest.mark.integration
def test_hostname_outside_fallback_targets_is_not_a_lab_host(tmp_path: Path) -> None:
    table = tmp_path / "lab_run_hosts.yaml"
    table.write_text(
        "hosts:\n"
        f"  - name: h051\n    target: h051.invalid\n    tenant_id: {_HOUSE}\n"
        "    fallback_targets:\n    - hp-gen8\n",
        encoding="utf-8",
    )
    done = _resolve(table, "omnibook")
    assert done.stdout.strip() != _HOUSE
