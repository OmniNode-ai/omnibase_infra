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
import shlex
import subprocess
from pathlib import Path

import pytest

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


_STORE_KEYS = (
    "STABILITY_TEST_SASL_STORE_HOST",
    "STABILITY_TEST_SASL_STORE_PROJECT_ID",
    "STABILITY_TEST_SASL_STORE_ENVIRONMENT",
    "STABILITY_TEST_SASL_STORE_PATH",
)


def test_main_reads_declared_store_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """OMN-26424: the four store lines come from the overlay-declared lane env, not the operator env."""
    import sys
    from types import SimpleNamespace

    declared_location = dict.fromkeys(_STORE_KEYS, "declared")
    lane_env = SimpleNamespace(declaration=lambda execution: {"clone_env": "X"})
    executor = SimpleNamespace(
        _LANE_ENV="lane_env", load_dev_boot_guard=lambda name: lane_env
    )
    package = SimpleNamespace(executor=executor)
    monkeypatch.setitem(sys.modules, "deploy_agent", package)
    monkeypatch.setitem(sys.modules, "deploy_agent.executor", executor)
    monkeypatch.setattr(
        renderer,
        "stability_store_location",
        lambda environ, *, declared: declared_location,
    )
    seen: dict[str, str] = {}
    store = FakeStore()

    def fake_build_store(operator_env: dict[str, str]) -> FakeStore:
        seen.update(operator_env)
        return store

    monkeypatch.setattr(renderer, "build_store", fake_build_store)
    operator_file = tmp_path / "operator.env"
    operator_file.write_text("INFISICAL_CLIENT_ID=synthetic\n", encoding="utf-8")
    for key in _STORE_KEYS:
        monkeypatch.delenv(key, raising=False)

    code = renderer.main([str(OVERLAY), str(operator_file), "execute"])

    assert code == 0
    assert all(seen.get(key) == "declared" for key in _STORE_KEYS)
    assert "export " in capsys.readouterr().out
