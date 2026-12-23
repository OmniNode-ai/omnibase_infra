# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One consumer group must not make the broker NOT READY (OMN-27797).

On 2026-12-23 the lab dev broker read ``Ready=False`` from 16:54:45Z to
17:14:15Z while it served reads and accepted writes. The probe named one group:

    delegate-skill-runtime-port-harness-58b2a391a4724f3285b5c1d8f1391497
    .__i.runtime-main.__t.onex.evt.omnimarket.delegation-harness-completed.v1
    @1509/1559s

It is the reply group of ONE delegation request: it is made when the request is
published and it is finished when the request is. The request had already ended
(``delegate-skill-failed`` at 16:48:17Z) and its consumer kept its membership
without consuming, until the process holding it was replaced. A pod that is not
Ready is removed from its Service, so the one client that dialled the Service
name was refused.

Every group gets a name, so a longer window or one more exempt suffix fixes one
of them and waits for the next. The two questions are separate:

* with no flag (what a container healthcheck and a kubelet probe run): does the
  broker answer and does a partition read return numbers? No consumer group can
  change that answer.
* ``--consumers``: is a group that has committed before holding its offset past
  its declared window while behind? This keeps every window and exemption, and
  exits non-zero so that its caller can raise the alarm.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.unit.docker.test_omn19998_deploy_agent_deferral_window import (
    _declared,
    _group,
    _stub,
)

pytestmark = [pytest.mark.unit]

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE = REPO_ROOT / "docker" / "redpanda" / "broker_readiness_probe.sh"
DECLARATION = REPO_ROOT / "docker" / "redpanda" / "broker_readiness_declaration.conf"

REPLY_GROUP = (
    "delegate-skill-runtime-port-harness-58b2a391a4724f3285b5c1d8f1391497"
    ".__i.runtime-main.__t.onex.evt.omnimarket.delegation-harness-completed.v1"
)
ABANDONED_REPLY = _group(
    REPLY_GROUP, "onex.evt.omnimarket.delegation-harness-completed.v1", 1509, 1511
)

#: Longer than every window the declaration holds.
PAST_EVERY_WINDOW = 86_400


def _run(
    tmp_path: Path,
    stub: str,
    *,
    now: int,
    args: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    rpk = bindir / "rpk"
    # Each call records its arguments, so a test can say what was read.
    calls = tmp_path / "rpk-calls"
    rpk.write_text(
        stub.replace(
            "#!/usr/bin/env bash\n",
            f'#!/usr/bin/env bash\necho "$*" >>"{calls}"\n',
            1,
        )
    )
    rpk.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        [
            "bash",
            str(PROBE),
            "--declaration",
            str(DECLARATION),
            "--state",
            str(tmp_path / "state"),
            "--now",
            str(now),
            *args,
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def test_broker_is_ready_while_an_abandoned_reply_group_is_frozen(
    tmp_path: Path,
) -> None:
    """The incident: the broker serves reads and one request's group is stuck."""
    stub = _stub(ABANDONED_REPLY)
    _run(tmp_path, stub, now=1_000_000)
    later = _run(tmp_path, stub, now=1_000_000 + PAST_EVERY_WINDOW)
    assert later.returncode == 0, later.stdout + later.stderr
    calls = (tmp_path / "rpk-calls").read_text()
    assert "topic describe" in calls
    assert "group describe" not in calls


def test_consumer_check_still_reports_the_frozen_group(tmp_path: Path) -> None:
    """Positive control: the same group is still found, by the consumer check."""
    stub = _stub(ABANDONED_REPLY)
    args = ("--consumers",)
    first = _run(tmp_path, stub, now=1_000_000, args=args)
    assert first.returncode == 0, first.stdout + first.stderr
    later = _run(
        tmp_path,
        stub,
        now=1_000_000 + int(_declared("sync_window_seconds")) + 1,
        args=args,
    )
    assert later.returncode == 1
    assert "group_not_synced" in later.stdout
    assert REPLY_GROUP in later.stdout
