# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A consumer that is slow by design is judged against its own bound (OMN-27797).

The dev broker went ``unhealthy`` with ``group_not_synced`` at 2026-12-18
06:58Z, recovered at 07:00Z, and went unhealthy again at 07:35:57Z. The reason
printed by the health check named one group:

    local.omnimarket.dod_verify.consume.1.0.0.__i.runtime-main.__t.onex.cmd.
    omnimarket.dod-verify-start.v1@131774/546s

That group is the DoD verification node in ``omninode-runtime``. One
``dod-verify-start`` command makes it build a lock-exact environment per
repository and run every declared check with a per-check budget, so one
command takes minutes on a host at load 24 to 30. It commits after the command
completes, so its committed offset sits still for longer than the base 300 s
window while its lag is 1240. The group read ``Stable``, one member, behind, at
131778 and then at 131778 again 45 s later, and the broker itself served every
partition read: ``READY`` 30 s after the ``NOT_READY``. The check was judging a
slow consumer by the window it uses for a fast one.

The remedy is the one OMN-19998 took for the deploy agent: a longer bound for a
named group, never an exemption. A group frozen past the bound is still
``NOT READY``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.docker.test_omn19998_deploy_agent_deferral_window import (
    FROZEN_RUNTIME,
    _declaration_with,
    _declared,
    _run,
    _stub,
)

pytestmark = [pytest.mark.unit]

PREFIX_KEY = "sync_slow_group_prefix"
WINDOW_KEY = "sync_slow_window_seconds"

DOD_VERIFY_GROUP = (
    "local.omnimarket.dod_verify.consume.1.0.0.__i.runtime-main."
    "__t.onex.cmd.omnimarket.dod-verify-start.v1"
)


def _group(name: str, topic: str, current: int, end: int) -> str:
    lag = end - current
    return f"""GROUP        {name}
COORDINATOR  0
STATE        Stable
BALANCER     roundrobin
MEMBERS      1
TOTAL-LAG    {lag}

TOPIC  PARTITION  CURRENT-OFFSET  LOG-START-OFFSET  LOG-END-OFFSET  LAG  MEMBER-ID  CLIENT-ID  HOST
{topic}  0  {current}  0  {end}  {lag}  member-1  rdkafka  runtime-host
"""


SLOW_DOD_VERIFY = _group(
    DOD_VERIFY_GROUP, "onex.cmd.omnimarket.dod-verify-start.v1", 131778, 133018
)


def test_dod_verify_group_is_ready_while_one_command_runs_past_the_base_window(
    tmp_path: Path,
) -> None:
    """The incident: unchanged for 546 s, behind by 1240, broker serving reads."""
    state = tmp_path / "state"
    stub = _stub(SLOW_DOD_VERIFY)
    _run(tmp_path, stub, now=1_000_000, state=state)
    later = _run(tmp_path, stub, now=1_000_000 + 546, state=state)
    assert later.returncode == 0, (
        "a DoD verification command takes minutes on a loaded host; its group "
        f"holding one offset for 546 s is not a wedged broker.\n"
        f"stdout={later.stdout}\nstderr={later.stderr}"
    )


def test_dod_verify_group_is_not_ready_past_its_declared_bound(
    tmp_path: Path,
) -> None:
    """Positive control: the longer bound is a bound, not an exemption."""
    state = tmp_path / "state"
    stub = _stub(SLOW_DOD_VERIFY)
    _run(tmp_path, stub, now=1_000_000, state=state)
    bound = int(_declared(WINDOW_KEY))
    inside = _run(tmp_path, stub, now=1_000_000 + bound, state=state)
    assert inside.returncode == 0, inside.stdout + inside.stderr
    past = _run(tmp_path, stub, now=1_000_000 + bound + 1, state=state)
    assert past.returncode != 0
    assert "group_not_synced" in past.stdout + past.stderr
    assert "dod_verify" in past.stdout + past.stderr


def test_every_other_group_keeps_the_base_window_beside_the_slow_group(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    stub = _stub(SLOW_DOD_VERIFY, FROZEN_RUNTIME)
    _run(tmp_path, stub, now=1_000_000, state=state)
    base = int(_declared("sync_window_seconds"))
    later = _run(tmp_path, stub, now=1_000_000 + base + 1, state=state)
    assert later.returncode != 0
    verdict = later.stdout + later.stderr
    assert "group_not_synced" in verdict
    assert "pr_lifecycle_fix_effect" in verdict
    assert "dod_verify" not in verdict


def test_dod_verify_group_is_judged_at_the_base_window_without_the_override(
    tmp_path: Path,
) -> None:
    """Positive control for the first test: point the prefix elsewhere and it goes red."""
    declaration = _declaration_with(tmp_path, **{PREFIX_KEY: "no-such-prefix."})
    state = tmp_path / "state"
    stub = _stub(SLOW_DOD_VERIFY)
    base = int(_declared("sync_window_seconds"))
    _run(tmp_path, stub, now=1_000_000, state=state, declaration=declaration)
    later = _run(
        tmp_path, stub, now=1_000_000 + base + 1, state=state, declaration=declaration
    )
    assert later.returncode != 0
    assert "group_not_synced" in later.stdout + later.stderr


def test_declared_slow_bound_outlasts_the_base_window_and_names_the_dod_group() -> None:
    base = int(_declared("sync_window_seconds"))
    assert int(_declared(WINDOW_KEY)) > base
    assert DOD_VERIFY_GROUP.startswith(_declared(PREFIX_KEY))


@pytest.mark.parametrize("key", [PREFIX_KEY, WINDOW_KEY])
def test_probe_fails_closed_when_a_slow_group_key_is_not_declared(
    tmp_path: Path, key: str
) -> None:
    result = _run(
        tmp_path,
        _stub(SLOW_DOD_VERIFY),
        now=1_000_000,
        state=tmp_path / "state",
        declaration=_declaration_with(tmp_path, **{key: None}),
    )
    assert result.returncode != 0
    assert "declaration_missing_key" in result.stdout + result.stderr
    assert key in result.stdout + result.stderr


@pytest.mark.parametrize("window", ["six", "60s", "-5", "1.5", "6 0"])
def test_probe_rejects_a_non_numeric_slow_window(tmp_path: Path, window: str) -> None:
    result = _run(
        tmp_path,
        _stub(SLOW_DOD_VERIFY),
        now=1_000_000,
        state=tmp_path / "state",
        declaration=_declaration_with(tmp_path, **{WINDOW_KEY: window}),
    )
    assert result.returncode != 0
    assert WINDOW_KEY in result.stdout + result.stderr


@pytest.mark.parametrize("prefix", ["a b", "a\tb", ",a", "a,"])
def test_probe_rejects_a_malformed_slow_prefix(tmp_path: Path, prefix: str) -> None:
    result = _run(
        tmp_path,
        _stub(SLOW_DOD_VERIFY),
        now=1_000_000,
        state=tmp_path / "state",
        declaration=_declaration_with(tmp_path, **{PREFIX_KEY: prefix}),
    )
    assert result.returncode != 0
    assert "declaration_invalid_value" in result.stdout + result.stderr
    assert PREFIX_KEY in result.stdout + result.stderr
