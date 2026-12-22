# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The ``runner.ephemeral.completion`` entry, run as the installer runs it (OMN-28147).

``python -m`` in a child process against a stub ``ssh``: no host is touched.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
MODULE = "omnibase_infra.nodes.node_deploy_runners.runtime_runner_ephemeral_completion"


@pytest.mark.parametrize(
    ("ssh_body", "pending"),
    [("echo eph-1", ["eph-2"]), ("exit 255", ["eph-1", "eph-2"])],
    ids=["one-finished", "host-unread"],
)
def test_prints_only_the_runners_still_awaited(
    tmp_path: Path, ssh_body: str, pending: list[str]
) -> None:
    ssh = tmp_path / "ssh"
    ssh.write_text(f"#!/bin/sh\n{ssh_body}\n")
    ssh.chmod(0o755)
    result = subprocess.run(
        [sys.executable, "-m", MODULE, "--host", "runner-host", "eph-1", "eph-2"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == pending
