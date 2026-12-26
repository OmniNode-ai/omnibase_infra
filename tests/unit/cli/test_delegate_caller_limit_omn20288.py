# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How long a delegate command may wait in its caller's shell (OMN-20288)."""

from __future__ import annotations

import pytest

from omnibase_infra.handlers.store_delegate_caller_limit import (
    AGENT_SHELL_ENV,
    ProcessRow,
    _age_seconds,
    read_caller_limit,
    timeout_command_seconds,
)

pytestmark = pytest.mark.unit

_AGENT = {AGENT_SHELL_ENV: "1"}
_SHELL, _WRAPPER, _COMMAND = 10, 20, 30


def _table(
    wrapper: str, *, shell_age: float = 12.0, wrapper_age: float = 5.0
) -> dict[int, ProcessRow]:
    """An agent's shell, one wrapper in it, and the command itself."""
    return {
        1: ProcessRow(0, 1, 9000.0, ("init",)),
        _SHELL: ProcessRow(1, _SHELL, shell_age, ("bash", "-c", "x")),
        _WRAPPER: ProcessRow(_SHELL, _SHELL, wrapper_age, tuple(wrapper.split())),
        _COMMAND: ProcessRow(_WRAPPER, _SHELL, 1.0, ("python", "delegate")),
    }


@pytest.mark.parametrize(
    ("command", "seconds"),
    [
        ("timeout 60 python x.py 5", 60),
        ("/usr/bin/timeout -k 5 1.5m python x.py", 90),
        ("gtimeout --signal KILL --foreground 2h bash", 7200),
        ("timeout --kill-after=5 35s bash", 35),
        ("timeout 0 bash", None),
        ("timeout nonsense bash", None),
        ("timeout", None),
        ("python timeout 60", None),
    ],
)
def test_the_duration_of_a_timeout_command(command: str, seconds: float | None) -> None:
    assert timeout_command_seconds(command.split()) == seconds


@pytest.mark.parametrize(
    ("elapsed", "seconds"), [("00:07", 7), ("02:03:04", 7384), ("1-00:00:01", 86401)]
)
def test_the_age_of_a_process(elapsed: str, seconds: float) -> None:
    assert _age_seconds(elapsed) == seconds


def test_a_timeout_command_leaves_what_it_has_not_used() -> None:
    """60 s, less an age of up to 6 s, less the up to 2 s this command took."""
    limit = read_caller_limit(pid=_COMMAND, environ={}, table=_table("timeout 60 bash"))
    assert limit == (52.0, True)


def test_a_spent_timeout_command_leaves_nothing() -> None:
    limit = read_caller_limit(pid=_COMMAND, environ={}, table=_table("timeout 6 bash"))
    assert limit == (0.0, True)


def test_a_limit_that_can_be_read_is_used_and_not_the_stored_one() -> None:
    limit = read_caller_limit(
        pid=_COMMAND,
        environ=_AGENT,
        table=_table("timeout 200 bash"),
        stored_wait=lambda: pytest.fail("the store was read"),
    )
    assert limit.seconds_left == 192.0


def test_the_stored_time_counts_from_the_start_of_the_shell() -> None:
    limit = read_caller_limit(
        pid=_COMMAND,
        environ=_AGENT,
        table=_table("bash onex"),
        stored_wait=lambda: 30.0,
    )
    assert limit == (18.0, True)


def test_a_shell_older_than_the_stored_time_has_a_longer_limit() -> None:
    limit = read_caller_limit(
        pid=_COMMAND,
        environ=_AGENT,
        table=_table("bash onex", shell_age=31.0),
        stored_wait=lambda: 30.0,
    )
    assert limit == (None, True)


def test_a_program_in_an_agent_shell_that_gave_the_command_its_own_group() -> None:
    table = _table("python step.py")
    table[_COMMAND] = table[_COMMAND]._replace(group=_COMMAND)
    limit = read_caller_limit(
        pid=_COMMAND,
        environ=_AGENT,
        table=table,
        stored_wait=lambda: pytest.fail("the store was read"),
    )
    assert limit == (None, False)


def test_outside_an_agent_shell_the_stored_time_is_not_asked_for() -> None:
    limit = read_caller_limit(
        pid=_COMMAND,
        environ={},
        table=_table("bash onex"),
        stored_wait=lambda: pytest.fail("the store was read"),
    )
    assert limit == (None, False)


def test_a_stored_time_that_cannot_be_read_is_said_and_costs_no_answer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _unread() -> float | None:
        raise RuntimeError("store down")

    limit = read_caller_limit(
        pid=_COMMAND, environ=_AGENT, table={}, stored_wait=_unread
    )
    assert limit == (None, True)
    assert "could not be read (RuntimeError)" in capsys.readouterr().err
