# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The host store reader starts a command with the store's values (OMN-24239).

A systemd unit or a compose bring-up that used to load a host env file starts its
command through ``runtime_host_store_env.py ... NAME[=KEY] ... -- COMMAND ...``: the
reader reads the names from the store and runs the command, the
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
    """By path with the system interpreter, the reader runs the command and returns its exit."""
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


# --------------------------------------------------------------------------
# OMN-27053: the dev deploy agent's unit starts through the reader, no env file.
# --------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEV_UNIT = (
    _REPO_ROOT / "scripts" / "deploy-agent" / "deploy" / "deploy-agent-dev.service"
)
_SIGNING_NAME = "DEPLOY_AGENT_HMAC_SECRET"
_SIGNING_KEY = "DEPLOY_AGENT_DEV_HMAC_SECRET"


def _unit_directives(name: str) -> list[str]:
    prefix = f"{name}="
    return [
        line[len(prefix) :]
        for line in _DEV_UNIT.read_text(encoding="utf-8").splitlines()
        if line.startswith(prefix)
    ]


def _unit_exec_start() -> list[str]:
    import shlex

    (line,) = _unit_directives("ExecStart")
    return shlex.split(line.replace("%h", "UNIT_HOME"))


def test_the_dev_agent_unit_declares_no_environment_file() -> None:
    assert _unit_directives("EnvironmentFile") == []
    assert _unit_directives("EnvironmentFile") == _unit_directives("-EnvironmentFile")


def test_the_dev_agent_unit_starts_its_program_through_the_reader() -> None:
    words = _unit_exec_start()
    assert words[0].endswith("python3")
    assert words[1].endswith("/runtime_host_store_env.py")
    assert words[2] == "UNIT_HOME/.omnibase/.env"
    assert "--" in words
    asked = words[3 : words.index("--")]
    assert f"{_SIGNING_NAME}={_SIGNING_KEY}" in asked
    program = words[words.index("--") + 1 :]
    assert program[0].endswith("/deploy-agent-launch.sh")


_MERGE_BUILD_NAMES = (
    "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX",
    "DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES",
    # OMN-27595: the lab shadow roll's kubeconfig path and lab names.
    "DEPLOY_AGENT_LAB_KUBECONFIG",
    "DEPLOY_AGENT_LAB_SHADOW_NAMESPACE",
    "DEPLOY_AGENT_LAB_SHADOW_APPLY_SCRIPT",
    "DEPLOY_AGENT_LAB_SHADOW_API_REPOSITORY",
    "DEPLOY_AGENT_LAB_SHADOW_CLOUD_MIGRATE_REPOSITORY",
    # OMN-27641: the registry push identity (user, and the store key naming the secret).
    "DEPLOY_AGENT_LAB_REGISTRY_PUSH_USER",
    "DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET_KEY",
)


def test_the_dev_agent_unit_asks_the_store_for_every_held_name() -> None:
    words = _unit_exec_start()
    asked = words[3 : words.index("--")]
    for name in _MERGE_BUILD_NAMES:
        assert name in asked


def test_the_dev_agent_unit_starts_with_the_store_key_and_starts_nothing_without_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    words = _unit_exec_start()
    identity = tmp_path / "bootstrap.env"
    identity.write_text(IDENTITY, encoding="utf-8")
    argv = [str(identity), *words[3:]]
    fake = _Exec()
    monkeypatch.setattr(host_store, "_exec", fake)

    monkeypatch.setattr(host_store, "_call", _fake_call)
    monkeypatch.setitem(HELD, _SIGNING_KEY, "synthetic-dev-signing")
    # OMN-27641: the merge build's prefix and per-lane images are read the same way.
    for name in _MERGE_BUILD_NAMES:
        monkeypatch.setitem(HELD, name, f"synthetic-{name.lower()}")
    assert host_store.main(argv, environ={"HOME": "/home/lab"}) == 0
    ((started, environ),) = fake.calls
    assert started[0].endswith("/deploy-agent-launch.sh")
    assert environ[_SIGNING_NAME] == "synthetic-dev-signing"
    for name in _MERGE_BUILD_NAMES:
        assert environ[name] == f"synthetic-{name.lower()}"
    assert "synthetic" not in capsys.readouterr().err

    fake.calls.clear()
    monkeypatch.delitem(HELD, _SIGNING_KEY)
    rc = host_store.main(argv, environ={"HOME": "/home/lab"})
    err = capsys.readouterr().err
    assert (rc, fake.calls) == (1, [])
    assert _SIGNING_KEY in err
