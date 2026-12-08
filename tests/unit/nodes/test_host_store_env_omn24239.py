# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A host process reads its settings from the settings store at start (OMN-24239).

``runtime_host_store_env.py`` replaces the host env files the operator ruled out on
2026-12-08: it signs in with the identity in the host's bootstrap file and prints
``export`` lines for the names asked for. Every value here is synthetic, and no test
lets a value reach stderr.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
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
    "export INFISICAL_ENVIRONMENT_SLUG=dev\n"
    "INFISICAL_CLIENT_ID='synthetic-id'\n"
    'INFISICAL_CLIENT_SECRET="synthetic-client-secret"\n'
    "SLACK_BOT_TOKEN=synthetic-file-token-never-read\n"
)
ARGS = ("--folder", "/shared/env", "--timeout-seconds", "7")
HELD = {
    "SLACK_BOT_TOKEN": "synthetic-store-token",
    "DEV_MEMBER_H053_GH_TOKEN": "synthetic gh 'token'",
}


class _FakeStore:
    """Answers the sign-in and the reads the module sends; records every request."""

    def __init__(self, held: dict[str, str]) -> None:
        self.held = held
        self.requests: list[str] = []

    def __call__(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> dict[str, Any]:
        assert timeout == 7.0
        self.requests.append(url)
        if url.endswith("/api/v1/auth/universal-auth/login"):
            assert method == "POST"
            assert json.loads(body or b"{}") == {
                "clientId": "synthetic-id",
                "clientSecret": "synthetic-client-secret",
            }
            return {"accessToken": "synthetic-access"}
        assert (method, headers["Authorization"]) == ("GET", "Bearer synthetic-access")
        assert "secretPath=%2Fshared%2Fenv" in url
        assert "environment=dev" in url
        key = url.split("/api/v3/secrets/raw/", 1)[1].split("?", 1)[0]
        if key not in self.held:
            raise OSError("store answered HTTP 404")
        return {"secret": {"secretKey": key, "secretValue": self.held[key]}}


@pytest.fixture
def identity_file(tmp_path: Path) -> Path:
    path = tmp_path / "bootstrap.env"
    path.write_text(IDENTITY, encoding="utf-8")
    return path


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> _FakeStore:
    fake = _FakeStore(dict(HELD))
    monkeypatch.setattr(host_store, "_call", fake)
    return fake


def _exports(text: str) -> dict[str, str]:
    """Run the printed lines through a real shell and read back what they set."""
    names = [
        line.split("=", 1)[0].removeprefix("export ") for line in text.splitlines()
    ]
    script = text + "".join(f'printf "%s\\0" "${n}"\n' for n in names)
    out = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    ).stdout
    return dict(zip(names, out.split("\0")[:-1], strict=True))


def test_the_identity_file_gives_only_the_five_identity_names() -> None:
    identity = host_store.parse_identity(IDENTITY)
    assert set(identity) == set(host_store.IDENTITY_NAMES)
    assert identity["INFISICAL_CLIENT_SECRET"] == "synthetic-client-secret"


def test_an_identity_file_lacking_a_name_refuses_by_name() -> None:
    with pytest.raises(host_store.HostStoreError, match="INFISICAL_ENVIRONMENT_SLUG"):
        host_store.parse_identity(
            IDENTITY.replace("export INFISICAL_ENVIRONMENT_SLUG=dev\n", "")
        )


def test_a_name_is_read_into_itself_or_from_a_named_key(
    store: _FakeStore, identity_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = host_store.main(
        [
            str(identity_file),
            *ARGS,
            "SLACK_BOT_TOKEN",
            "GH_TOKEN=DEV_MEMBER_H053_GH_TOKEN",
        ],
        environ={},
    )
    out, err = capsys.readouterr()
    assert rc == 0
    assert _exports(out) == {
        "GH_TOKEN": HELD["DEV_MEMBER_H053_GH_TOKEN"],
        "SLACK_BOT_TOKEN": HELD["SLACK_BOT_TOKEN"],
    }
    assert "resolved=GH_TOKEN,SLACK_BOT_TOKEN" in err
    assert "synthetic" not in err


def test_only_unset_leaves_a_name_the_environment_sets(
    store: _FakeStore, identity_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = host_store.main(
        [str(identity_file), *ARGS, "--only-unset", "SLACK_BOT_TOKEN"],
        environ={"SLACK_BOT_TOKEN": "already-set"},
    )
    out, err = capsys.readouterr()
    assert (rc, out) == (0, "")
    assert "kept=SLACK_BOT_TOKEN" in err
    assert store.requests == []


def test_one_unanswered_name_prints_nothing_and_names_it(
    store: _FakeStore, identity_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = host_store.main(
        [str(identity_file), *ARGS, "SLACK_BOT_TOKEN", "LOCAL_LLM_SHARED_SECRET"],
        environ={},
    )
    out, err = capsys.readouterr()
    assert (rc, out) == (1, "")
    assert "HOST_STORE_ENV_FAILED" in err
    assert "LOCAL_LLM_SHARED_SECRET" in err
    assert "synthetic" not in err


def test_a_failed_sign_in_prints_nothing_and_no_value(
    monkeypatch: pytest.MonkeyPatch,
    identity_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse(*args: object) -> dict[str, Any]:
        raise OSError("connection refused synthetic-client-secret")

    monkeypatch.setattr(host_store, "_call", refuse)
    rc = host_store.main([str(identity_file), *ARGS, "SLACK_BOT_TOKEN"], environ={})
    out, err = capsys.readouterr()
    assert (rc, out) == (1, "")
    assert "sign-in failed" in err
    assert "synthetic" not in err


def test_a_malformed_name_is_a_usage_error(
    store: _FakeStore, identity_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host_store.main([str(identity_file), *ARGS, "NOT A NAME"], environ={}) == 64
    assert store.requests == []


def test_the_module_runs_with_no_installed_package(tmp_path: Path) -> None:
    """The runner and standby hosts run it by path with the system python3."""
    copy = tmp_path / "runtime_host_store_env.py"
    copy.write_text(
        Path(host_store.__file__).read_text(encoding="utf-8"), encoding="utf-8"
    )
    shown = subprocess.run(
        ["python3", "-I", str(copy), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert shown.returncode == 0, shown.stderr
    assert "--only-unset" in shown.stdout
