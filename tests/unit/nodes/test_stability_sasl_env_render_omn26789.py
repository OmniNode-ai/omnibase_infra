# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26789: the stability SASL passwords are rendered by a declared path.

The stability overlay reads one fail-closed ``STABILITY_TEST_KAFKA_SASL_PASSWORD_<SERVICE>``
reference per broker client. Until this renderer existed each value was a hand step
(generate, seed, append to the operator env). The renderer reads the references from the
overlay, generates a password for a name the store lacks, writes it to the store, and
renders every value into a 0600 env file the refresh sources. No value is printed.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.handlers.util_runtime_lane_store import (
    STORE_LANE_ID,
    overlay_home_lane_env_declaration,
)
from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_stability_sasl_env as renderer,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
OVERLAY = next(
    path
    for path in sorted((ROOT / "docker").glob("docker-compose.stability*.yml"))
    if "omninode-runtime" in path.read_text("utf-8")
)
REFRESH = ROOT / "scripts" / "runtime_build" / "refresh_stability_lane.sh"
CLIENT_SET_TEST = ROOT / "tests" / "unit" / "docker" / "test_stability_sasl_omn25927.py"


def _clients() -> frozenset[str]:
    spec = importlib.util.spec_from_file_location("client_set_test", CLIENT_SET_TEST)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clients: frozenset[str] = module.STABILITY_KAFKA_CLIENTS
    return clients


def _var(service: str) -> str:
    return "STABILITY_TEST_KAFKA_SASL_PASSWORD_" + service.upper().replace("-", "_")


class FakeStore:
    def __init__(self, held: dict[str, str] | None = None, fail: bool = False) -> None:
        self.held = dict(held or {})
        self.writes: list[str] = []
        self.fail = fail

    async def get_secret(self, key: str) -> str | None:
        if self.fail:
            raise ConnectionError("store unreachable")
        return self.held.get(key)

    async def delete_secret(self, key: str) -> bool:
        return self.held.pop(key, None) is not None

    async def list_keys(self, prefix: str | None = None) -> list[str]:
        return sorted(k for k in self.held if k.startswith(prefix or ""))

    async def health_check(self) -> bool:
        return not self.fail

    async def close(self, timeout_seconds: float | None = None) -> None:
        return None

    async def set_secret(self, key: str, value: str) -> bool:
        self.held[key] = value
        self.writes.append(key)
        return True


def test_declared_variables_cover_every_stability_kafka_client() -> None:
    declared = set(renderer.declared_password_vars(OVERLAY.read_text("utf-8")))
    assert {_var(name) for name in _clients()} <= declared


def test_absent_names_are_generated_stored_and_exported() -> None:
    store = FakeStore()
    names = (
        "STABILITY_TEST_KAFKA_SASL_PASSWORD_A",
        "STABILITY_TEST_KAFKA_SASL_PASSWORD_B",
    )
    result, values = asyncio.run(renderer.resolve(names, store))
    assert result.generated == names and result.reused == ()
    assert sorted(store.writes) == sorted(names)
    assert len(set(values.values())) == 2
    assert all(len(v) >= 32 for v in values.values())
    sourced = subprocess.run(
        [
            "bash",
            "-c",
            f"set -a; source <(printf '%s' {shlex.quote(renderer.shell_exports(values))}); env",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for name in names:
        assert f"{name}={store.held[name]}" in sourced


def test_present_names_are_reused_never_overwritten() -> None:
    name = "STABILITY_TEST_KAFKA_SASL_PASSWORD_A"
    store = FakeStore({name: "already-there-value-0123456789abcdef"})
    result, values = asyncio.run(renderer.resolve((name,), store))
    assert result.reused == (name,) and result.generated == ()
    assert store.writes == []
    assert values[name] == "already-there-value-0123456789abcdef"


def test_no_value_reaches_the_summary() -> None:
    store = FakeStore()
    name = "STABILITY_TEST_KAFKA_SASL_PASSWORD_A"
    result, values = asyncio.run(renderer.resolve((name,), store))
    text = renderer.summary(result)
    assert values[name] not in text and values[name] not in repr(result)
    assert name in text


def test_unreachable_store_yields_nothing() -> None:
    with pytest.raises(ConnectionError):
        asyncio.run(
            renderer.resolve(
                ("STABILITY_TEST_KAFKA_SASL_PASSWORD_A",), FakeStore(fail=True)
            )
        )


def test_second_run_is_idempotent() -> None:
    store = FakeStore()
    names = ("STABILITY_TEST_KAFKA_SASL_PASSWORD_A",)
    _, first = asyncio.run(renderer.resolve(names, store))
    again, second = asyncio.run(renderer.resolve(names, store))
    assert again.generated == () and second == first
    assert len(store.writes) == 1


def test_refresh_renders_the_passwords_in_the_lane_env_statement() -> None:
    text = REFRESH.read_text("utf-8")
    statement = next(
        line for line in text.splitlines() if line.startswith("LANE_ENV_EXPORTS=")
    )
    assert "runtime_stability_sasl_env.py" in statement
    assert statement.rstrip().endswith("exit 64; }")
    assert text.index(statement) < text.index(
        "onex-runtime-deploy", text.index(statement)
    )


def test_operator_env_file_is_parsed_without_a_shell() -> None:
    parsed = renderer.parse_dotenv(
        "# c\nexport A=one\nB='two words'\nC=\"three\"\n\nnotaline\n"
    )
    assert parsed == {"A": "one", "B": "two words", "C": "three"}


def test_store_build_names_what_is_missing_and_never_a_value() -> None:
    with pytest.raises(RuntimeError) as raised:
        renderer.build_store({"INFISICAL_CLIENT_SECRET": "s3cr3t-value"})
    assert "STABILITY_TEST_SASL_STORE_HOST" in str(raised.value)
    assert "s3cr3t-value" not in str(raised.value)


def test_main_refuses_an_unreadable_operator_env_and_prints_no_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = renderer.main([str(OVERLAY), str(tmp_path / "absent.env"), "execute"])
    assert code == 1
    assert "export " not in capsys.readouterr().out


def test_plan_mode_touches_no_store(capsys: pytest.CaptureFixture[str]) -> None:
    assert renderer.main([str(OVERLAY), "/nonexistent/operator.env", "plan"]) == 0
    assert capsys.readouterr().out == ""


_ADDRESS = {
    "STABILITY_TEST_SASL_STORE_HOST": "http://store.invalid:8880",
    "STABILITY_TEST_SASL_STORE_PROJECT_ID": "00000000-0000-4000-8000-000000000000",
    "STABILITY_TEST_SASL_STORE_ENVIRONMENT": "dev",
    "STABILITY_TEST_SASL_STORE_PATH": "/shared/env",
}


def _git(clone: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(clone), *args],
        env=scrub_git_location_env(),
        capture_output=True,
        check=True,
    )


def _overlay_home(tmp_path: Path) -> Path:
    """An overlay home whose origin/main declares the stability lane's store address."""
    declared = overlay_home_lane_env_declaration(renderer._PROVISION_CONTRACT)
    clone = tmp_path / "overlay-home"
    overlay = clone / str(declared["overlay_path"])
    overlay.parent.mkdir(parents=True)
    overlay.write_text(
        f"schema_version: runtime_lane_env.v1\nlanes:\n  {STORE_LANE_ID}:\n    env:\n"
        + "".join(f"      {name}: {value}\n" for name, value in _ADDRESS.items()),
        encoding="utf-8",
    )
    _git(clone, "init", "--quiet")
    _git(clone, "add", str(overlay.relative_to(clone)))
    _git(
        clone,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "--quiet",
        "-m",
        "declare stability store location",
    )
    _git(clone, "update-ref", "refs/remotes/origin/main", "HEAD")
    return clone


def test_main_takes_the_store_address_from_the_declared_overlay_not_the_host_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """OMN-26044: a host whose operator env holds only the store identity renders the passwords.

    The four address names are declared in the overlay home's runtime_lane_env overlay, the
    source the deploy agent already reads; the refresh render read them from the operator env
    and refused ``operator env lacks: STABILITY_TEST_SASL_STORE_HOST`` on a host that held none.
    """
    identity = {
        "INFISICAL_CLIENT_ID": "synthetic-client",
        "INFISICAL_CLIENT_SECRET": "synthetic-secret-value",
    }
    operator_env = tmp_path / "operator.env"
    operator_env.write_text(
        "".join(f"{k}={v}\n" for k, v in identity.items()), encoding="utf-8"
    )
    monkeypatch.setenv("DEPLOY_AGENT_OVERLAY_HOME_CLONE", str(_overlay_home(tmp_path)))
    store = FakeStore()
    opened: list[dict[str, str]] = []

    def build(env: dict[str, str]) -> FakeStore:
        opened.append(dict(env))
        return store

    monkeypatch.setattr(renderer, "build_store", build)
    assert renderer.main([str(OVERLAY), str(operator_env), "execute"]) == 0
    assert opened == [{**identity, **_ADDRESS}]
    assert len(store.writes) == len(
        renderer.declared_password_vars(OVERLAY.read_text())
    )
    assert "synthetic-secret-value" not in capsys.readouterr().err


def test_main_without_an_overlay_home_names_the_missing_address(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    operator_env = tmp_path / "operator.env"
    operator_env.write_text(
        "INFISICAL_CLIENT_ID=a\nINFISICAL_CLIENT_SECRET=b\n", encoding="utf-8"
    )
    monkeypatch.delenv("DEPLOY_AGENT_OVERLAY_HOME_CLONE", raising=False)
    assert renderer.main([str(OVERLAY), str(operator_env), "execute"]) == 1
    captured = capsys.readouterr()
    assert "STABILITY_TEST_SASL_STORE_HOST" in captured.err
    assert "export " not in captured.out
