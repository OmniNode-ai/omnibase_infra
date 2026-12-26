# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-19179: C13 reads which database a name-service connect asked for.

glibc connects to the nscd socket before it reads ANY of its databases, the
local account file included, and nothing is sent when no nscd runs. The
database is told apart by the file the same thread opens next. An account
lookup (``passwd``, ``group``) never leaves the machine; a host lookup does.

The traces in ``recorded_nss_lookups.json`` are recorded ``strace -f`` output
of real lookups on a lab host with glibc 2.39, filtered to the two syscalls the
probe reads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import c13_customer_local_probe as probe

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "omn19179"
RECORDED: dict[str, str] = json.loads(
    (FIXTURES / "recorded_nss_lookups.json").read_text()
)
NSCD = 'connect(3, {sa_family=AF_UNIX, sun_path="/var/run/nscd/socket"}, 110) = -1 ENOENT\n'


def _observations() -> dict[str, Any]:
    obs: dict[str, Any] = json.loads(
        (FIXTURES / "observations_lab_pass.json").read_text()
    )
    return obs


def _kinds(trace: str) -> list[str]:
    return [c.kind for c in probe.parse_connects(trace, model_port=18731)]


def _reasons(obs: dict[str, Any]) -> list[str]:
    return probe.grade_zero_provider(obs).reasons


@pytest.mark.unit
@pytest.mark.live_contact("tests/fixtures/omn19179/recorded_nss_lookups.json")
def test_recorded_glibc_lookups_read_as_what_they_asked_for(
    recorded_response: dict[str, object],
) -> None:
    for case, account in (
        ("account_passwd", True),
        ("account_group", True),
        ("host_getaddrinfo", False),
        ("host_gethostbyname", False),
    ):
        kinds = set(_kinds(str(recorded_response[case])))
        assert ("account_lookup" in kinds) is account, case
        assert ("name_lookup" in kinds) is not account, case


@pytest.mark.unit
@pytest.mark.parametrize("case", ["account_passwd", "account_group"])
def test_an_account_lookup_is_not_a_name_lookup(case: str) -> None:
    assert _kinds(RECORDED[case]) == ["account_lookup", "account_lookup"]


@pytest.mark.unit
@pytest.mark.parametrize("step", ["unconfigured", "configured"])
def test_a_delegation_that_reads_its_own_account_passes(step: str) -> None:
    obs = _observations()
    obs["steps"][step]["strace"] += RECORDED["account_passwd"]
    assert _reasons(obs) == []


@pytest.mark.unit
@pytest.mark.parametrize("case", ["host_getaddrinfo", "host_gethostbyname"])
def test_a_real_host_lookup_still_fails(case: str) -> None:
    obs = _observations()
    obs["steps"]["configured"]["strace"] += RECORDED[case]
    assert any("name lookup" in r for r in _reasons(obs))


@pytest.mark.unit
def test_a_name_service_connect_with_no_database_read_fails_closed() -> None:
    assert _kinds("7 " + NSCD + "7 " + NSCD) == ["name_lookup", "name_lookup"]


@pytest.mark.unit
def test_another_threads_account_read_does_not_clear_a_lookup() -> None:
    trace = "7 " + NSCD + '8 openat(AT_FDCWD, "/etc/passwd", O_RDONLY) = 3\n'
    assert _kinds(trace) == ["name_lookup"]


@pytest.mark.unit
def test_a_host_lookup_after_an_account_lookup_stays_a_name_lookup() -> None:
    trace = RECORDED["account_passwd"] + RECORDED["account_passwd"].replace(
        "/etc/passwd", "/etc/hosts"
    )
    assert _kinds(trace) == ["account_lookup"] * 2 + ["name_lookup"] * 2


@pytest.mark.unit
def test_an_account_read_after_another_connect_does_not_clear_a_lookup() -> None:
    trace = (
        "7 "
        + NSCD
        + '7 connect(4, {sa_family=AF_UNIX, sun_path="/run/other"}, 110) = 0\n'
        + '7 openat(AT_FDCWD, "/etc/passwd", O_RDONLY) = 3\n'
    )
    assert _kinds(trace) == ["name_lookup", "unix_local"]


@pytest.mark.unit
@pytest.mark.parametrize("control", ["name_lookup_control", "account_lookup_control"])
def test_a_missing_lookup_control_is_an_unproven_zero(control: str) -> None:
    obs = _observations()
    del obs["steps"][control]
    assert any(control in r for r in _reasons(obs))


@pytest.mark.unit
def test_a_name_control_read_as_an_account_lookup_fails() -> None:
    obs = _observations()
    obs["steps"]["name_lookup_control"]["strace"] = RECORDED["account_passwd"]
    assert any("name_lookup_control" in r for r in _reasons(obs))


@pytest.mark.unit
def test_an_account_control_read_as_a_name_lookup_fails() -> None:
    obs = _observations()
    obs["steps"]["account_lookup_control"]["strace"] = RECORDED["host_getaddrinfo"]
    assert any("account_lookup_control" in r for r in _reasons(obs))


@pytest.mark.unit
def test_the_tracer_records_the_database_files() -> None:
    argv = probe._traced("strace", Path("t"), ["onex"])
    assert "trace=connect,openat" in argv
    kept = probe.keep_read_syscalls(
        RECORDED["account_passwd"]
        + '9 openat(AT_FDCWD, "/usr/lib/python3.12/os.py", O_RDONLY) = 3\n'
    )
    assert kept == RECORDED["account_passwd"]


@pytest.mark.unit
def test_a_lookup_a_daemon_answered_is_not_explained_by_a_later_account_read() -> None:
    account = RECORDED["account_passwd"]
    answered = account.splitlines()[0].replace(
        "-1 ENOENT (No such file or directory)", "0"
    )
    kinds = _kinds(f"{answered}\n{account}")
    assert kinds.count("name_lookup") == 1
    assert kinds.count("account_lookup") == 2
