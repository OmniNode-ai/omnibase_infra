# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The ``runner.ephemeral.completion`` entry, run as the installer runs it (OMN-28147).

``python -m`` in a child process fed the container states on stdin: no host is
touched.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.integration
MODULE = "omnibase_infra.nodes.node_deploy_runners.runtime_runner_ephemeral_completion"


@pytest.mark.parametrize(
    ("observed", "pending"),
    [
        ("eph-1 exited 0 1\neph-2 running 0 0\n", ["eph-2"]),
        ("eph-1 exited 1 1\neph-2 exited 0 0\n", ["eph-1", "eph-2"]),
        ("eph-1 0\n", ["eph-1", "eph-2"]),
        ("", ["eph-1", "eph-2"]),
    ],
    ids=["one-finished", "failed-or-no-job", "inspect-failed", "host-unread"],
)
def test_prints_only_the_runners_still_awaited(
    observed: str, pending: list[str]
) -> None:
    result = subprocess.run(
        [sys.executable, "-m", MODULE, "eph-1", "eph-2"],
        input=observed,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == pending
