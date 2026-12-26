# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: the second host's verify runner reads its probe identity from the settings store.

``docker-compose.runners-omnipc2-verify-runner.yml`` interpolates only the four store identity names, and until now
took them from the hand-placed ``docker/.env`` beside it. The installer's env-file cleanup removes that file once the
store answers for every name in it, so without a store read of its own the runner would be recreated with an empty
identity. Seam held here: the names the verify Compose file interpolates against the names its arm of the fragment
reads, and the fragment against the text in ``scripts/deploy-runners.sh``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    ModelRunnerFleetConfig,
)
from tests.unit.handlers.test_runner_fleet_settings_from_store_omn24239 import (
    MAIN_COMPOSE,
    POLICY,
    ROOT,
    Host,
    Store,
    _installer_prefix,
)
from tests.unit.handlers.test_runner_fleet_settings_from_store_omn24239 import (
    store as _store_fixture,
)

pytestmark = pytest.mark.unit

FLEET_CONFIG = ROOT / "config" / "runner_fleet.yaml"
#: The second host: its fleet row is declared by address, and ``hostname`` answers none of the rows' names.
SECOND_HOST_MACHINE = "address-declared-runner"
(SECOND_HOST_ADDRESS,) = [
    row["host"]
    for row in yaml.safe_load(FLEET_CONFIG.read_text(encoding="utf-8"))["hosts"]
    if row.get("compose_file") == "docker-compose.runners-omnipc2-verify-runner.yml"
]
#: An address no fleet row declares (RFC 5737 documentation range).
OTHER_ADDRESS = "203.0.113.9"

store = _store_fixture  # the sibling file's stand-in store, registered in this module

VERIFY_FILE = "docker-compose.runners-omnipc2-verify-runner.yml"
VERIFY_COMPOSE = ROOT / "docker" / VERIFY_FILE
COMMAND = f"docker compose -p verify -f {VERIFY_FILE} up -d"
IDENTITY = (
    "INFISICAL_ADDR",
    "INFISICAL_PROJECT_ID",
    "INFISICAL_CLIENT_ID",
    "INFISICAL_CLIENT_SECRET",
)


def _prefix() -> str:
    return POLICY.pool_env_prefix(VERIFY_COMPOSE.read_text(encoding="utf-8"))


def _fragment() -> str:
    return POLICY.fleet_read_fragment()


def _keys(*without: str) -> dict[str, str]:
    return {
        f"H202_ENV_{name}": f"value-of-{name}"
        for name in IDENTITY
        if name not in without
    }


def _env_file(host: Host, **override: str) -> None:
    path = host.home / POLICY.env_file_home_relative
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {name: f"file-{name}" for name in IDENTITY} | override
    path.write_text(
        "".join(f"{name}={value}\n" for name, value in values.items()),
        encoding="utf-8",
    )


def _host(tmp_path: Path, store: Store) -> Host:
    return Host(tmp_path, store.server.server_port, host_name="h202")


def test_the_verify_pool_starts_from_the_hosts_store_keys(
    tmp_path: Path, store: Store
) -> None:
    store.keys.clear()
    store.keys.update(_keys())
    host = _host(tmp_path, store)

    done = host.run(f"set -euo pipefail; {_prefix()}{COMMAND}")

    assert done.returncode == 0, done.stderr
    seen = host.seen()
    for name in IDENTITY:
        assert seen[name] == f"value-of-{name}"
    assert sorted(store.asked) == sorted(_keys())


def test_a_name_neither_the_store_nor_the_env_file_holds_refuses_the_command(
    tmp_path: Path, store: Store
) -> None:
    store.keys.clear()
    store.keys.update(_keys("INFISICAL_CLIENT_ID"))
    host = _host(tmp_path, store)

    done = host.run(f"set -euo pipefail; {_prefix()}{COMMAND}")

    assert done.returncode != 0
    assert "INFISICAL_CLIENT_ID" in done.stderr
    assert not host.record.exists()


def test_an_env_file_still_holding_all_four_names_lets_compose_read_it(
    tmp_path: Path, store: Store
) -> None:
    """Before the store holds the keys the host file is still the source; the missing key is still named."""
    store.keys.clear()
    store.keys.update(_keys("INFISICAL_CLIENT_ID"))
    host = _host(tmp_path, store)
    _env_file(host)

    done = host.run(f"set -euo pipefail; {_prefix()}{COMMAND}")

    assert done.returncode == 0, done.stderr
    assert "H202_ENV_INFISICAL_CLIENT_ID" in done.stderr
    assert host.record.exists()
    assert "file-INFISICAL" not in done.stderr + done.stdout


@pytest.mark.parametrize("empty", ["", '""'])
def test_an_env_file_with_an_empty_name_is_no_source(
    tmp_path: Path, store: Store, empty: str
) -> None:
    store.keys.clear()
    store.keys.update(_keys("INFISICAL_CLIENT_ID"))
    host = _host(tmp_path, store)
    _env_file(host, INFISICAL_CLIENT_ID=empty)

    done = host.run(f"set -euo pipefail; {_prefix()}{COMMAND}")

    assert done.returncode != 0
    assert not host.record.exists()


def test_the_main_fleet_file_takes_nothing_from_the_env_file(
    tmp_path: Path, store: Store
) -> None:
    store.keys.clear()
    host = _host(tmp_path, store)
    _env_file(host)

    done = host.run(
        f"set -euo pipefail; {_fragment()}docker compose -f {MAIN_COMPOSE} up -d"
    )

    assert done.returncode != 0
    assert not host.record.exists()


def test_every_name_the_cleanup_may_remove_for_this_pool_is_read_by_its_arm() -> None:
    interpolated = set(
        re.findall(
            r"\$\{(INFISICAL_[A-Z_]+)", VERIFY_COMPOSE.read_text(encoding="utf-8")
        )
    )
    assert interpolated == set(IDENTITY)
    content = "LLM_ENDPOINT_CIDR_ALLOWLIST=x\n" + "".join(
        f"{name}=x\n" for name in sorted(interpolated)
    )
    assert POLICY.held_names(content) is not None
    arm = _prefix().split(f"*{VERIFY_FILE}\\ *)", 1)[1].split(";;", 1)[0]
    for name in interpolated:
        assert f'"{name}=${{p}}_ENV_{name}"' in arm
    assert "DEPLOY_RUNNER_OMNI_HOME" not in arm


def test_the_installer_carries_the_fragment_with_the_verify_arm_word_for_word() -> None:
    assert VERIFY_FILE in _fragment()
    assert _fragment() in _prefix()
    assert _fragment() in _installer_prefix()


def _undeclared_host(tmp_path: Path, store: Store, *addresses: str) -> Host:
    """A host declaring no name, carrying the repo's fleet config and holding ``addresses``."""
    host = Host(tmp_path, store.server.server_port, host_name="")
    deployed = host.home / POLICY.fleet.fleet_config_home_relative
    deployed.parent.mkdir(parents=True, exist_ok=True)
    deployed.write_bytes(FLEET_CONFIG.read_bytes())
    shim = tmp_path / "bin" / "hostname"
    shim.write_text(
        f'#!/bin/sh\nif [ "$1" = "-I" ]; then echo "{" ".join(addresses)}"; '
        f"else echo {SECOND_HOST_MACHINE}; fi\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    return host


def test_a_host_declared_by_address_reads_under_its_own_fleet_rows_name(
    tmp_path: Path, store: Store
) -> None:
    store.keys.clear()
    store.keys.update(_keys())
    host = _undeclared_host(tmp_path, store, OTHER_ADDRESS, SECOND_HOST_ADDRESS)

    done = host.run(f"set -euo pipefail; {_prefix()}{COMMAND}")

    assert done.returncode == 0, done.stderr
    assert sorted(store.asked) == sorted(_keys())


def test_a_machine_holding_no_declared_address_takes_no_name(
    tmp_path: Path, store: Store
) -> None:
    store.keys.clear()
    store.keys.update(_keys())
    host = _undeclared_host(tmp_path, store, OTHER_ADDRESS)

    done = host.run(f"set -euo pipefail; {_prefix()}{COMMAND}")

    assert done.returncode != 0
    assert "NO_ONEX_LEDGER_HOST_NAME_DECLARED" in done.stderr
    assert not any(key.startswith("H202_") for key in store.asked)
    assert not host.record.exists()


@pytest.mark.parametrize(
    ("missing", "answer"),
    [((), "STORE-OK"), (("INFISICAL_CLIENT_ID",), "STORE-NO")],
)
def test_the_env_file_cleanup_asks_an_address_declared_hosts_own_keys(
    tmp_path: Path, store: Store, missing: tuple[str, ...], answer: str
) -> None:
    """The cleanup removes the host file only on ``STORE-OK``, so the second host must resolve its own prefix."""
    store.keys.clear()
    store.keys.update(_keys(*missing) | {"LLM_ENDPOINT_CIDR_ALLOWLIST": "range"})
    host = _undeclared_host(tmp_path, store, SECOND_HOST_ADDRESS)
    content = "LLM_ENDPOINT_CIDR_ALLOWLIST=x\n" + "".join(
        f"{name}=file-{name}\n" for name in IDENTITY
    )
    names = POLICY.held_names(content)
    assert names is not None

    done = host.run(POLICY.store_answer_script(names))

    assert done.stdout.strip().splitlines()[-1] == answer, done.stderr
    assert "value-of-" not in done.stdout + done.stderr


def test_the_fleet_config_names_the_verify_hosts_store_key_prefix() -> None:
    """The seam: the second host's row carries the name its store keys are filed under."""
    config = ModelRunnerFleetConfig.model_validate(
        yaml.safe_load(FLEET_CONFIG.read_text(encoding="utf-8"))
    )
    (row,) = [host for host in config.hosts if host.compose_file == VERIFY_FILE]
    assert (row.host, row.short_name) == (SECOND_HOST_ADDRESS, "h202")
