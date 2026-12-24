# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239 AC29: the main runner fleet file's own names come from the settings store.

The real store reader runs against a local stand-in store, and a recording ``docker`` on ``PATH`` shows what each
Compose command of the main fleet file would have started with. A read that fails must stop the command and name the
missing name, because the probe's four store identity names default to empty in Compose.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
POLICY = ModelRunnerLabHostTablePolicy()
DEPLOY_SCRIPT = ROOT / "scripts" / "deploy-runners.sh"
MONITOR_SCRIPT = ROOT / "docker" / "runners" / "runner-monitor.sh"
MAIN_COMPOSE = ROOT / "docker" / "docker-compose.runners.yml"
READER_SOURCE = (
    ROOT
    / "src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py"
)
NAMES = {
    "DEPLOY_RUNNER_OMNI_HOME": "DEPLOY_RUNNER_OMNI_HOME",
    "DEPLOY_RUNNER_OPERATOR_ENV_FILE": "DEPLOY_RUNNER_OPERATOR_ENV_FILE",
    "OMNI_PYPI_CACHE_INDEX": "OMNI_PYPI_CACHE_INDEX",
    "INFISICAL_ADDR": "ENV_INFISICAL_ADDR",
    "INFISICAL_PROJECT_ID": "ENV_INFISICAL_PROJECT_ID",
    "INFISICAL_CLIENT_ID": "ENV_INFISICAL_CLIENT_ID",
    "INFISICAL_CLIENT_SECRET": "ENV_INFISICAL_CLIENT_SECRET",
}
MAIN_COMMAND = "docker compose -f /srv/docker/docker-compose.runners.yml up -d"


class Store:
    """A settings store that answers for ``keys``; anything else is a 404."""

    def __init__(self, keys: dict[str, str]) -> None:
        self.keys = keys
        self.asked: list[str] = []
        store = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self, status: int, body: dict[str, object]) -> None:
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self._answer(200, {"accessToken": "t"})

            def do_GET(self) -> None:
                key = urllib.parse.urlsplit(self.path).path.rsplit("/", 1)[1]
                store.asked.append(key)
                if key not in store.keys:
                    self._answer(404, {})
                    return
                self._answer(200, {"secret": {"secretValue": store.keys[key]}})

            def log_message(self, *args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def _full(prefix: str = "H201") -> dict[str, str]:
    return {f"{prefix}_{key}": f"value-of-{name}" for name, key in NAMES.items()}


@pytest.fixture
def store() -> Iterator[Store]:
    running = Store(_full())
    yield running
    running.server.shutdown()
    running.server.server_close()


class Host:
    """A temporary runner host: the reader at its installed path, a bootstrap file and a recording ``docker``."""

    def __init__(self, root: Path, port: int, *, host_name: str = "h201") -> None:
        self.home = root / "home"
        reader = self.home / POLICY.store_reader_home_relative
        reader.parent.mkdir(parents=True)
        reader.write_bytes(READER_SOURCE.read_bytes())
        bootstrap = self.home / POLICY.bootstrap_home_relative
        bootstrap.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"INFISICAL_ADDR=http://127.0.0.1:{port}",
            "INFISICAL_PROJECT_ID=p",
            "INFISICAL_ENVIRONMENT_SLUG=dev",
            "INFISICAL_CLIENT_ID=host-identity",
            "INFISICAL_CLIENT_SECRET=host-secret",
        ]
        if host_name:
            lines.append(f"ONEX_LEDGER_HOST_NAME={host_name}")
        bootstrap.write_text("\n".join(lines) + "\n", encoding="utf-8")
        shim = root / "bin"
        shim.mkdir()
        self.record = root / "docker.env"
        (shim / "docker").write_text(
            f'#!/bin/sh\necho "$@" >"{self.record}.argv"\nenv >"{self.record}"\n',
            encoding="utf-8",
        )
        (shim / "docker").chmod(0o755)
        self.environ = {
            "PATH": f"{shim}:{os.environ['PATH']}",
            "HOME": str(self.home),
        }

    def run(self, script: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-c", script],
            env=self.environ,
            capture_output=True,
            text=True,
            check=False,
        )

    def seen(self) -> dict[str, str]:
        text = self.record.read_text(encoding="utf-8")
        return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def _fleet_read() -> str:
    return POLICY.fleet.read_fragment(
        reader=POLICY.home_path(POLICY.store_reader_home_relative),
        bootstrap=POLICY.home_path(POLICY.bootstrap_home_relative),
        folder=POLICY.store_folder,
        timeout_seconds=POLICY.store_timeout_seconds,
    )


def _installer_prefix() -> str:
    found = re.search(
        r"^REMOTE_STORE_ENV='([^']*)'$",
        DEPLOY_SCRIPT.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert found is not None
    return found.group(1)


def _monitor_reads() -> str:
    (line,) = [
        text
        for text in MONITOR_SCRIPT.read_text(encoding="utf-8").splitlines()
        if text.startswith("RUNNER_MONITOR_STORE_READER=")
    ]
    return line


def test_the_policy_declares_each_fleet_name_with_its_store_key() -> None:
    assert dict(POLICY.fleet.setting_keys) == NAMES


def test_the_installer_carries_the_policys_fleet_read_word_for_word() -> None:
    assert _fleet_read() in _installer_prefix()


def test_the_main_fleet_files_pool_prefix_carries_the_fleet_read() -> None:
    prefix = POLICY.pool_env_prefix(MAIN_COMPOSE.read_text(encoding="utf-8"))
    assert _fleet_read() in prefix
    assert _fleet_read() not in POLICY.pool_env_prefix("x: ${RUNNER_STORE_READER}\n")


def test_an_installer_compose_command_starts_with_every_name_from_its_store_key(
    tmp_path: Path, store: Store
) -> None:
    host = Host(tmp_path, store.server.server_port)

    done = host.run(f"set -euo pipefail; {_fleet_read()}{MAIN_COMMAND}")

    assert done.returncode == 0, done.stderr
    seen = host.seen()
    for name in NAMES:
        assert seen[name] == f"value-of-{name}"
    assert sorted(store.asked) == sorted(_full())


@pytest.mark.parametrize("missing", sorted(NAMES))
def test_an_installer_compose_command_is_refused_naming_the_missing_name(
    tmp_path: Path, store: Store, missing: str
) -> None:
    del store.keys[f"H201_{NAMES[missing]}"]
    host = Host(tmp_path, store.server.server_port)

    done = host.run(f"set -euo pipefail; {_fleet_read()}{MAIN_COMMAND}")

    assert done.returncode != 0
    assert missing in done.stderr
    assert not host.record.exists()


def test_a_host_that_declares_no_name_is_refused_saying_so(
    tmp_path: Path, store: Store
) -> None:
    host = Host(tmp_path, store.server.server_port, host_name="")

    done = host.run(f"{_fleet_read()}{MAIN_COMMAND}")

    assert done.returncode != 0
    assert "ONEX_LEDGER_HOST_NAME" in done.stderr
    assert not host.record.exists()


def test_another_pools_compose_command_and_a_plain_docker_command_read_nothing(
    tmp_path: Path, store: Store
) -> None:
    store.keys.clear()
    host = Host(tmp_path, store.server.server_port)

    for command in (
        "docker compose -p x -f docker-compose.runners-hp051-ci-runner.yml up -d",
        "docker ps",
    ):
        done = host.run(f"set -euo pipefail; {_fleet_read()}{command}")
        assert done.returncode == 0, done.stderr

    assert store.asked == []


def test_the_monitor_exports_every_name_from_its_store_key(
    tmp_path: Path, store: Store
) -> None:
    store.keys.update(
        SLACK_BOT_TOKEN="t", SLACK_CHANNEL_ID="c", LOCAL_LLM_SHARED_SECRET="s"
    )
    host = Host(tmp_path, store.server.server_port)

    done = host.run(f"set -euo pipefail\n{_monitor_reads()}\ndocker compose config")

    assert done.returncode == 0, done.stderr
    seen = host.seen()
    for name in NAMES:
        assert seen[name] == f"value-of-{name}"


def test_a_monitor_read_that_fails_blanks_the_required_tree_path_and_names_the_name(
    tmp_path: Path, store: Store
) -> None:
    """Compose refuses an empty ``:?`` name, so no command of the tick can recreate a runner without its identity."""
    store.keys.update(
        SLACK_BOT_TOKEN="t", SLACK_CHANNEL_ID="c", LOCAL_LLM_SHARED_SECRET="s"
    )
    del store.keys["H201_ENV_INFISICAL_CLIENT_SECRET"]
    host = Host(tmp_path, store.server.server_port)
    host.environ["DEPLOY_RUNNER_OMNI_HOME"] = "/kept/by/the/environment"

    done = host.run(f"set -euo pipefail\n{_monitor_reads()}\ndocker compose config")

    assert "INFISICAL_CLIENT_SECRET" in done.stderr
    assert host.seen()["DEPLOY_RUNNER_OMNI_HOME"] == ""
    assert "DEPLOY_RUNNER_OMNI_HOME:?" in MAIN_COMPOSE.read_text(encoding="utf-8")


def test_the_env_file_counts_the_fleet_names_as_served_and_asks_their_keys(
    tmp_path: Path, store: Store
) -> None:
    content = "".join(f"{name}=x\n" for name in NAMES)
    held = POLICY.held_names(content)
    assert held == tuple(sorted(NAMES))
    host = Host(tmp_path, store.server.server_port)

    done = host.run(POLICY.store_answer_script(held))

    assert done.stdout.strip() == "STORE-OK", done.stderr
    assert sorted(store.asked) == sorted(_full())
    del store.keys["H201_DEPLOY_RUNNER_OMNI_HOME"]
    assert host.run(POLICY.store_answer_script(held)).stdout.strip() == "STORE-NO"


def test_no_compose_comment_sends_the_probe_identity_to_an_env_file() -> None:
    text = MAIN_COMPOSE.read_text(encoding="utf-8")
    assert ".env beside this file" not in text
