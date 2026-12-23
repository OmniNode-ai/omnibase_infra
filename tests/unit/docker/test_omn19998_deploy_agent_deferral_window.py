# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: a deploy agent holding a deferred command is not a wedged group.

WHAT HAPPENED
-------------
On 2026-12-01 the dev agent took command 177c0789 at 18:43:49Z and deferred it
to the 19:00Z recreate window (``load gate deferred to the recreate window``).
A deferral seeks back onto the record and pauses the partition WITHOUT
committing, so the group ``onex-deploy-agent`` sat Stable, with one member,
behind by one record, at an unchanged committed offset for sixteen minutes.
The broker readiness probe's 300 s window read that as the wedge it was written
for, ``redpanda`` went unhealthy (``group_not_synced``), and it stayed so until
the window opened and the agent accepted the command at 19:00:02Z. The same
shape appears for every deferral in the agent's journal (2026-11-30 03:32,
06:06, 07:13, 09:30, 11:36, 13:59, 15:03, 16:12, 17:14; 2026-12-01 07:49,
13:43): the longest a deferral can hold is the recreate window, 3600 s.

THE FIX UNDER TEST
------------------
The declaration gives the deploy agent's groups a longer, declared bound -- the
recreate window plus the base window -- instead of exempting them. A group that
stays frozen past that bound is still NOT READY, so a real wedge of the agent
is still caught. These tests run the real probe against a stub ``rpk``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE = REPO_ROOT / "docker" / "redpanda" / "broker_readiness_probe.sh"
DECLARATION = REPO_ROOT / "docker" / "redpanda" / "broker_readiness_declaration.conf"
RUNTIME_POLICY = REPO_ROOT / "docker" / "runtime-policy.env"

PREFIX_KEY = "sync_deferral_group_prefix"
WINDOW_KEY = "sync_deferral_window_seconds"

_HEAD = r"""#!/usr/bin/env bash
case "$1 $2" in
  "cluster health") echo "Healthy:                     true"; exit 0 ;;
  "topic list")
    echo "NAME                PARTITIONS  REPLICAS"
    echo "__consumer_offsets  16          1"
    exit 0 ;;
  "topic describe")
    echo "PARTITION  LEADER  EPOCH  REPLICAS  LOG-START-OFFSET  HIGH-WATERMARK"
    echo "0          0       179    [0]       0                 28101324"
    exit 0 ;;
  "group describe")
    cat <<'EOF'
"""
_TAIL = "EOF\n    exit 0 ;;\nesac\nexit 0\n"


def _group(name: str, topic: str, current: int, end: int) -> str:
    """One ``rpk group describe`` block: Stable, one member, behind by the gap."""
    lag = end - current
    return f"""GROUP        {name}
COORDINATOR  0
STATE        Stable
BALANCER     range
MEMBERS      1
TOTAL-LAG    {lag}

TOPIC  PARTITION  CURRENT-OFFSET  LOG-START-OFFSET  LOG-END-OFFSET  LAG  MEMBER-ID  CLIENT-ID  HOST
{topic}  0  {current}  0  {end}  {lag}  kafka-python-2.3.2-x  kafka-python-2.3.2  agent-host
"""


DEPLOY_TOPIC = "onex.cmd.deploy.rebuild-requested.v1"
DEFERRED_AGENT = _group("onex-deploy-agent", DEPLOY_TOPIC, 56998, 56999)
DEFERRED_AGENT_SECOND = _group(
    "onex-deploy-agent-second-instance", DEPLOY_TOPIC, 56998, 56999
)
FROZEN_RUNTIME = _group(
    "local.omnimarket.pr_lifecycle_fix_effect.consume.1.0.0",
    "onex.cmd.omnimarket.occ-autobind.v1",
    7473,
    7478,
)


def _stub(*blocks: str) -> str:
    return _HEAD + "\n".join(blocks) + _TAIL


def _declared(key: str) -> str:
    for line in DECLARATION.read_text().splitlines():
        if line.strip().startswith(f"{key}="):
            return line.strip().split("=", 1)[1].strip()
    raise AssertionError(f"{key} is not declared in {DECLARATION}")


def _policy(key: str) -> int:
    for line in RUNTIME_POLICY.read_text().splitlines():
        if line.startswith(f"{key}="):
            return int(line.split("=", 1)[1])
    raise AssertionError(f"{key} is not set in {RUNTIME_POLICY}")


def _run(
    tmp_path: Path,
    stub: str,
    *,
    now: int,
    state: Path,
    declaration: Path = DECLARATION,
) -> subprocess.CompletedProcess[str]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    rpk = bindir / "rpk"
    rpk.write_text(stub)
    rpk.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        [
            "bash",
            str(PROBE),
            "--declaration",
            str(declaration),
            "--state",
            str(state),
            "--now",
            str(now),
            # The windows bound the consumer check, not readiness (OMN-27797).
            "--consumers",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def _declaration_with(tmp_path: Path, **values: str | None) -> Path:
    """The real declaration with each key replaced, or removed when ``None``."""
    lines = []
    for line in DECLARATION.read_text().splitlines():
        key = line.split("=", 1)[0]
        if key in values:
            if values[key] is None:
                continue
            line = f"{key}={values[key]}"
        lines.append(line)
    path = tmp_path / "declaration.conf"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("stub_blocks", [(DEFERRED_AGENT,), (DEFERRED_AGENT_SECOND,)])
def test_deferred_agent_group_is_ready_for_the_whole_recreate_window(
    tmp_path: Path, stub_blocks: tuple[str, ...]
) -> None:
    """The incident: frozen for the length of the recreate window, behind by one."""
    state = tmp_path / "state"
    stub = _stub(*stub_blocks)
    _run(tmp_path, stub, now=1_000_000, state=state)
    window = _policy("DEV_RECREATE_WINDOW_SECONDS")
    later = _run(tmp_path, stub, now=1_000_000 + window, state=state)
    assert later.returncode == 0, (
        "a deploy agent holding a command deferred to the recreate window is "
        f"not wedged.\nstdout={later.stdout}\nstderr={later.stderr}"
    )


def test_deferred_agent_group_is_not_ready_past_its_declared_bound(
    tmp_path: Path,
) -> None:
    """Positive control: the longer bound is a bound, not an exemption."""
    state = tmp_path / "state"
    stub = _stub(DEFERRED_AGENT)
    _run(tmp_path, stub, now=1_000_000, state=state)
    bound = int(_declared(WINDOW_KEY))
    inside = _run(tmp_path, stub, now=1_000_000 + bound, state=state)
    assert inside.returncode == 0, inside.stdout + inside.stderr
    past = _run(tmp_path, stub, now=1_000_000 + bound + 1, state=state)
    assert past.returncode != 0
    assert "group_not_synced" in past.stdout + past.stderr
    assert "onex-deploy-agent@56998" in past.stdout + past.stderr


def test_every_other_group_keeps_the_base_window_beside_the_agent_group(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    stub = _stub(DEFERRED_AGENT, FROZEN_RUNTIME)
    _run(tmp_path, stub, now=1_000_000, state=state)
    base = int(_declared("sync_window_seconds"))
    later = _run(tmp_path, stub, now=1_000_000 + base + 1, state=state)
    assert later.returncode != 0
    verdict = later.stdout + later.stderr
    assert "group_not_synced" in verdict
    assert "pr_lifecycle_fix_effect" in verdict
    assert "onex-deploy-agent" not in verdict


def test_agent_group_is_judged_at_the_base_window_without_the_override(
    tmp_path: Path,
) -> None:
    """Positive control for the first test: point the prefix elsewhere and it goes red."""
    declaration = _declaration_with(tmp_path, **{PREFIX_KEY: "onex-no-such-prefix"})
    state = tmp_path / "state"
    stub = _stub(DEFERRED_AGENT)
    base = int(_declared("sync_window_seconds"))
    _run(tmp_path, stub, now=1_000_000, state=state, declaration=declaration)
    later = _run(
        tmp_path, stub, now=1_000_000 + base + 1, state=state, declaration=declaration
    )
    assert later.returncode != 0
    assert "group_not_synced" in later.stdout + later.stderr


def test_declared_bound_covers_the_recreate_window_plus_the_base_window() -> None:
    base = int(_declared("sync_window_seconds"))
    window = _policy("DEV_RECREATE_WINDOW_SECONDS")
    assert int(_declared(WINDOW_KEY)) >= window + base, (
        "a deferral can hold the offset for a whole recreate window; the bound "
        "must outlast it by at least the base window"
    )
    assert _declared(PREFIX_KEY) == "onex-deploy-agent"


@pytest.mark.parametrize("key", [PREFIX_KEY, WINDOW_KEY])
def test_probe_fails_closed_when_a_deferral_key_is_not_declared(
    tmp_path: Path, key: str
) -> None:
    result = _run(
        tmp_path,
        _stub(DEFERRED_AGENT),
        now=1_000_000,
        state=tmp_path / "state",
        declaration=_declaration_with(tmp_path, **{key: None}),
    )
    assert result.returncode != 0
    assert "declaration_missing_key" in result.stdout + result.stderr
    assert key in result.stdout + result.stderr


@pytest.mark.parametrize("window", ["six", "60s", "-5", "1.5", "6 0"])
def test_probe_rejects_a_non_numeric_deferral_window(
    tmp_path: Path, window: str
) -> None:
    result = _run(
        tmp_path,
        _stub(DEFERRED_AGENT),
        now=1_000_000,
        state=tmp_path / "state",
        declaration=_declaration_with(tmp_path, **{WINDOW_KEY: window}),
    )
    assert result.returncode != 0
    assert WINDOW_KEY in result.stdout + result.stderr


@pytest.mark.parametrize("prefix", ["a b", "a\tb", ",a", "a,"])
def test_probe_rejects_a_malformed_deferral_prefix(tmp_path: Path, prefix: str) -> None:
    result = _run(
        tmp_path,
        _stub(DEFERRED_AGENT),
        now=1_000_000,
        state=tmp_path / "state",
        declaration=_declaration_with(tmp_path, **{PREFIX_KEY: prefix}),
    )
    assert result.returncode != 0
    assert "declaration_invalid_value" in result.stdout + result.stderr
    assert PREFIX_KEY in result.stdout + result.stderr
