# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The gateway store wrapper runs docker compose with the store values (OMN-27052)."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

WRAPPER_DIR = (
    Path(__file__).parents[3]
    / "src/omnibase_infra/nodes/node_setup_local_provision_effect"
)
DIGEST = "sha256:" + "a" * 64


@pytest.fixture
def wrapper(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WRAPPER_DIR))
    sys.modules.pop("runtime_gateway_store_compose", None)
    module = importlib.import_module("runtime_gateway_store_compose")
    yield module
    sys.modules.pop("runtime_gateway_store_compose", None)


def _run(wrapper, monkeypatch, tmp_path, args, image=DIGEST):
    identity = tmp_path / "identity"
    identity.write_text("x", encoding="utf-8")
    values = dict.fromkeys(wrapper.GATEWAY_NAMES, "v")
    values["GATEWAY_IMAGE"] = image
    monkeypatch.setattr(wrapper.store, "parse_identity", lambda _text: object())
    monkeypatch.setattr(wrapper.store, "read_host_store", lambda *_a: values)
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(argv, env, check):
        calls.append((argv, env))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(wrapper.subprocess, "run", fake_run)
    code = wrapper.main(
        args,
        {
            "GATEWAY_STORE_IDENTITY_FILE": str(identity),
            "GATEWAY_STORE_FOLDER": "/shared/env/",
        },
    )
    return code, calls


def test_reload_passes_the_unit_wait_timeout_and_store_values(
    wrapper, monkeypatch, tmp_path
) -> None:
    code, calls = _run(
        wrapper, monkeypatch, tmp_path, ["reload", "--wait-timeout", "90"]
    )
    assert code == 0
    argv, env = calls[0]
    assert "--force-recreate" in argv
    assert argv[argv.index("--wait-timeout") + 1] == "90"
    assert env["GATEWAY_IMAGE"] == DIGEST


def test_a_non_digest_image_is_refused_before_docker_runs(
    wrapper, monkeypatch, tmp_path
) -> None:
    code, calls = _run(
        wrapper, monkeypatch, tmp_path, ["up", "--wait-timeout", "120"], image="latest"
    )
    assert code == 1
    assert calls == []


def test_up_without_the_unit_wait_timeout_is_a_usage_error(
    wrapper, monkeypatch, tmp_path
) -> None:
    code, calls = _run(wrapper, monkeypatch, tmp_path, ["up"])
    assert code == 64
    assert calls == []


def test_wrapper_imports_as_a_package_member_with_its_sibling_reader() -> None:
    """Installed as part of omnibase_infra the sibling is not a top-level module."""
    package = "omnibase_infra.nodes.node_setup_local_provision_effect"
    sys.modules.pop("runtime_host_store_env", None)
    module = importlib.import_module(f"{package}.runtime_gateway_store_compose")
    assert module.store.__name__ == f"{package}.runtime_host_store_env"
    assert "runtime_host_store_env" not in sys.modules


def test_wrapper_runs_as_a_script_from_the_host_directory(tmp_path: Path) -> None:
    """The unit runs the file by path: the host directory is on sys.path."""
    result = subprocess.run(
        [sys.executable, str(WRAPPER_DIR / "runtime_gateway_store_compose.py"), "up"],
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert "ModuleNotFoundError" not in result.stderr
    assert result.returncode != 0
