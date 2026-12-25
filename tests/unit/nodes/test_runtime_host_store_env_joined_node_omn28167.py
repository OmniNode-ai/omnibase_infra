# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A joined cluster agent starts while the settings store is down (OMN-28167).

The store may run in the cluster the agent belongs to. After a power stop it stayed down,
and agents that read their join token from it stayed out of the cluster with it.
"""

from __future__ import annotations

import hashlib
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
