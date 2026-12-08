# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The host store reader starts a command with the store's values (OMN-24239).

A systemd unit or a compose bring-up that used to load a host env file starts its
command through ``runtime_host_store_env.py ... NAME[=KEY] ... -- COMMAND ...``: the
reader reads the names from the store and replaces itself with the command, the
values added to its environment, so no file and no shell ``eval`` holds them. Every
value here is synthetic.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_host_store_env as host_store,
)

pytestmark = pytest.mark.unit

IDENTITY = (
    "INFISICAL_ADDR=http://store.invalid:8880\n"
    "INFISICAL_PROJECT_ID=00000000-0000-4000-8000-000000000000\n"
    "INFISICAL_ENVIRONMENT_SLUG=dev\n"
    "INFISICAL_CLIENT_ID=synthetic-id\n"
    "INFISICAL_CLIENT_SECRET=synthetic-client-secret\n"
    "LINEAR_API_KEY=synthetic-linear\n"
)
ARGS = ("--folder", "/shared/env", "--timeout-seconds", "7")
HELD = {"H202_CLAUDE_CODE_OAUTH_TOKEN": "synthetic-oauth"}


def _fake_call(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> dict[str, Any]:
    if url.endswith("/api/v1/auth/universal-auth/login"):
        return {"accessToken": "synthetic-access"}
    key = url.split("/api/v3/secrets/raw/", 1)[1].split("?", 1)[0]
    if key not in HELD:
        raise OSError("store answered HTTP 404")
    return {"secret": {"secretKey": key, "secretValue": HELD[key]}}


class _Exec:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, command: Sequence[str], environ: Mapping[str, str]) -> int:
        self.calls.append((list(command), dict(environ)))
        return 0


@pytest.fixture
def identity_file(tmp_path: Path) -> Path:
    path = tmp_path / "bootstrap.env"
    path.write_text(IDENTITY, encoding="utf-8")
    return path


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> _Exec:
    monkeypatch.setattr(host_store, "_call", _fake_call)
    fake = _Exec()
    monkeypatch.setattr(host_store, "_exec", fake)
    return fake


def test_the_command_starts_with_the_store_value_and_nothing_is_printed(
    started: _Exec, identity_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = host_store.main(
        [
            str(identity_file),
            *ARGS,
            "CLAUDE_CODE_OAUTH_TOKEN=H202_CLAUDE_CODE_OAUTH_TOKEN",
            "--",
            "uv",
            "run",
            "python",
            "-m",
            "probe",
        ],
        environ={"HOME": "/home/lab"},
    )
    out, err = capsys.readouterr()
    assert rc == 0
    assert out == ""
    assert started.calls == [
        (
            ["uv", "run", "python", "-m", "probe"],
            {"HOME": "/home/lab", "CLAUDE_CODE_OAUTH_TOKEN": "synthetic-oauth"},
        )
    ]
    assert "resolved=CLAUDE_CODE_OAUTH_TOKEN" in err
    assert "synthetic" not in err


def test_the_command_never_starts_when_a_name_is_unanswered(
    started: _Exec, identity_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = host_store.main(
        [str(identity_file), *ARGS, "LOCAL_LLM_SHARED_SECRET", "--", "true"],
        environ={},
    )
    out, err = capsys.readouterr()
    assert (rc, out, started.calls) == (1, "", [])
    assert "LOCAL_LLM_SHARED_SECRET" in err


def test_the_identity_file_lends_nothing_but_the_sign_in(
    started: _Exec, identity_file: Path
) -> None:
    """The other lines of the bootstrap file never reach the command's environment."""
    host_store.main(
        [
            str(identity_file),
            *ARGS,
            "CLAUDE_CODE_OAUTH_TOKEN=H202_CLAUDE_CODE_OAUTH_TOKEN",
            "--",
            "true",
        ],
        environ={},
    )
    (_command, environ) = started.calls[0]
    assert "LINEAR_API_KEY" not in environ
    assert not any(name.startswith("INFISICAL_") for name in environ)


def test_a_separator_with_no_command_is_a_usage_error(
    started: _Exec, identity_file: Path
) -> None:
    rc = host_store.main([str(identity_file), *ARGS, "CLAUDE_CODE_OAUTH_TOKEN", "--"])
    assert (rc, started.calls) == (64, [])


def test_the_started_process_sees_the_value_through_a_real_exec(
    identity_file: Path, tmp_path: Path
) -> None:
    """By path with the system interpreter, the reader replaces itself with the command."""
    copy = tmp_path / "runtime_host_store_env.py"
    copy.write_text(
        Path(host_store.__file__).read_text(encoding="utf-8"), encoding="utf-8"
    )
    shown = subprocess.run(
        [
            sys.executable,
            "-I",
            str(copy),
            str(identity_file),
            *ARGS,
            "--only-unset",
            "PRESET",
            "--",
            sys.executable,
            "-c",
            "import os; print(os.environ['PRESET'])",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={"PRESET": "kept-from-the-environment"},
    )
    assert shown.returncode == 0, shown.stderr
    assert shown.stdout == "kept-from-the-environment\n"
