# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A joined cluster agent starts while the settings store is down (OMN-28167).

The store may run in the cluster the agent belongs to. After a power stop it stayed down,
and agents that read their join token from it stayed out of the cluster with it.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_host_store_env as host_store,
)

pytestmark = pytest.mark.unit

CA = b"synthetic public ca"
ADDR = "http://store.invalid:8880"


def _start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, answers: bool, flag: bool = True
) -> tuple[int, str | None]:
    """Start a stand-in command through the reader; its exit and the token it saw."""

    def call(method: str, url: str, *_rest: object) -> dict[str, object]:
        if not answers:
            raise ConnectionRefusedError
        if method == "POST":
            return {"accessToken": "synthetic"}
        return {"secret": {"secretValue": "from-the-store"}}

    def stand_in(command: Sequence[str], environ: Mapping[str, str]) -> int:
        # The real hand-over replaces the calling process, here the test runner.
        return subprocess.run(list(command), env=dict(environ), check=False).returncode

    monkeypatch.setattr(host_store, "_call", call)
    monkeypatch.setattr(host_store, "_exec", stand_in)
    identity = tmp_path / "identity"
    identity.write_text(
        "".join(
            f"{name}={ADDR if name == 'INFISICAL_ADDR' else 'synthetic'}\n"
            for name in host_store.IDENTITY_NAMES
        )
    )
    seen = tmp_path / "seen"
    script = "import os, sys; open(sys.argv[1], 'w').write(os.environ['K3S_TOKEN'])"
    own = [str(identity), "--folder", "/f", "--timeout-seconds", "1"]
    if flag:
        own += ["--k3s-agent-dir", str(tmp_path / "agent")]
    code = host_store.main(
        [*own, "K3S_TOKEN", "--", sys.executable, "-c", script, str(seen)], environ={}
    )
    return code, seen.read_text() if seen.exists() else None


def _join(tmp_path: Path, *, without: str = "") -> None:
    agent = tmp_path / "agent"
    agent.mkdir()
    for name, content in (
        ("client-kubelet.crt", b"cert"),
        ("client-kubelet.key", b"key"),
        ("server-ca.crt", CA),
    ):
        (agent / name).write_bytes(b"" if name == without else content)


def test_the_store_answer_is_used_when_there_is_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _join(tmp_path)
    assert _start(tmp_path, monkeypatch, answers=True) == (0, "from-the-store")


def test_a_joined_node_starts_with_a_token_that_holds_no_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _join(tmp_path)
    code, seen = _start(tmp_path, monkeypatch, answers=False)
    assert code == 0
    assert seen == f"K10{hashlib.sha256(CA).hexdigest()}::node:node-certificate"
    err = capsys.readouterr().err
    assert "HOST_STORE_ENV_FAILED store sign-in failed: ConnectionRefusedError" in err
    assert "HOST_STORE_ENV_NODE_CERTIFICATE" in err


@pytest.mark.parametrize(
    "absent", ["client-kubelet.crt", "client-kubelet.key", "server-ca.crt"]
)
def test_a_node_without_its_whole_certificate_does_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absent: str
) -> None:
    _join(tmp_path, without=absent)
    assert _start(tmp_path, monkeypatch, answers=False) == (1, None)


def test_a_node_that_never_joined_does_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _start(tmp_path, monkeypatch, answers=False) == (1, None)


def test_without_the_flag_nothing_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _join(tmp_path)
    assert _start(tmp_path, monkeypatch, answers=False, flag=False) == (1, None)


# --- the kubelet memory reservation (OMN-28287) --------------------------------

RESERVED_KEY = "K3S_SYSTEM_RESERVED_MEMORY_H1"
RECORD_LINE = "HOST_STORE_ENV_RESERVATION"


def _start_reserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    record: object = None,
    store_down: bool = False,
) -> tuple[int, list[str] | None]:
    """Start a stand-in agent with a store that holds ``record`` for the reservation key.

    ``record`` is the stored text, ``None`` for no record, or an exception the read raises.
    Returns the reader's exit and the arguments the stand-in was started with.
    """

    def call(method: str, url: str, *_rest: object) -> dict[str, object]:
        if store_down:
            raise ConnectionRefusedError
        if method == "POST":
            return {"accessToken": "t"}
        if f"/{RESERVED_KEY}?" not in url:
            return {"secret": {"secretValue": "from-the-store"}}
        if isinstance(record, BaseException):
            raise record
        if record is None:
            raise host_store.StoreStatusError(404)
        return {"secret": {"secretValue": record}}

    def stand_in(command: Sequence[str], environ: Mapping[str, str]) -> int:
        return subprocess.run(list(command), env=dict(environ), check=False).returncode

    monkeypatch.setattr(host_store, "_call", call)
    monkeypatch.setattr(host_store, "_exec", stand_in)
    identity = tmp_path / "identity"
    identity.write_text(
        "".join(
            f"{name}={ADDR if name == 'INFISICAL_ADDR' else 'synthetic'}\n"
            for name in host_store.IDENTITY_NAMES
        )
    )
    seen = tmp_path / "argv"
    script = "import json, sys; open(sys.argv[1], 'w').write(json.dumps(sys.argv[2:]))"
    own = [str(identity), "--folder", "/f", "--timeout-seconds", "1"]
    own += ["--k3s-agent-dir", str(tmp_path / "agent")]
    own += ["--k3s-reserved-memory", RESERVED_KEY]
    command = [sys.executable, "-c", script, str(seen), "--data-dir", "/d"]
    code = host_store.main([*own, "K3S_TOKEN", "--", *command], environ={})
    return code, json.loads(seen.read_text()) if seen.exists() else None


def _record_lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith(RECORD_LINE)
    ]


def test_the_stored_amount_reaches_the_kubelet_argument_omn28287(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, argv = _start_reserved(tmp_path, monkeypatch, record="3Gi")
    assert code == 0
    assert argv == ["--data-dir", "/d", "--kubelet-arg=system-reserved=memory=3Gi"]
    assert len(_record_lines(capsys)) == 1


def test_without_a_record_the_agent_starts_as_before_and_says_so_once_omn28287(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, argv = _start_reserved(tmp_path, monkeypatch)
    assert code == 0
    assert argv == ["--data-dir", "/d"]
    lines = _record_lines(capsys)
    assert len(lines) == 1
    assert f"no record key={RESERVED_KEY}" in lines[0]


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (ConnectionRefusedError(), "ConnectionRefusedError"),
        (TimeoutError(), "TimeoutError"),
        (host_store.http.client.IncompleteRead(b""), "IncompleteRead"),
        (ValueError(), "ValueError"),
        ("", "not a memory quantity"),
        ("lots", "not a memory quantity"),
        ("28", "not a memory quantity"),
        ("-1Gi", "not a memory quantity"),
        ("0Gi", "not a memory quantity"),
        ("999999Ti", "not below the memory of this host"),
    ],
)
def test_an_unusable_record_never_stops_the_agent_omn28287(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    record: object,
    reason: str,
) -> None:
    code, argv = _start_reserved(tmp_path, monkeypatch, record=record)
    assert code == 0
    assert argv == ["--data-dir", "/d"]
    lines = _record_lines(capsys)
    assert len(lines) == 1
    assert RESERVED_KEY in lines[0]
    assert reason in lines[0]


def test_a_store_that_answers_500_is_unreadable_not_absent_omn28287(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, argv = _start_reserved(
        tmp_path, monkeypatch, record=host_store.StoreStatusError(500)
    )
    assert (code, argv) == (0, ["--data-dir", "/d"])
    lines = _record_lines(capsys)
    assert len(lines) == 1
    assert "no record" not in lines[0]
    assert "HTTP 500" in lines[0]


def test_a_joined_node_with_the_store_down_names_the_unread_reservation_omn28287(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _join(tmp_path)
    code, argv = _start_reserved(tmp_path, monkeypatch, store_down=True)
    assert (code, argv) == (0, ["--data-dir", "/d"])
    lines = _record_lines(capsys)
    assert len(lines) == 1
    assert "store not read" in lines[0]
