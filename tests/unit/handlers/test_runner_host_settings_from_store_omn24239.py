# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: a runner host's ``docker/.env`` holds nothing; the installer serves what the pool composes read.

Operator rulings 2026-12-08T13:10:12Z and 13:15:15Z: every host env file moves into the settings store and is removed, a
host keeps only its bootstrap file. The host drift check reports ``env-file-placed:host-env`` for ``docker/.env``. Two
things filled it: the installer's own ``RUNNER_LAB_HOST_TABLE`` write (OMN-26098) and the settings the pool composes
read from it by hand. Both now reach the compose process by environment: the settings by a store read of their own,
the table path by an export from where the deploy puts the copy.

Seams held here: the policy's fragment against the text in ``scripts/deploy-runners.sh`` (either side changing shape
fails), the fragment run under bash against a stand-in reader, and the fragment's presence in the compose commands of the
deploy effect and the secondary pool roll.
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)
from tests.unit.handlers.test_handler_deploy_runners_lab_host_table_omn26098 import (
    COMPOSE_WITH_TABLE,
    KEY,
    LocalHost,
    LocalHostHandler,
    LocalHostRoll,
    _projection,
    _request,
    _roll_request,
)
from tests.unit.handlers.test_handler_deploy_runners_lab_host_table_omn26098 import (
    lab as _lab_fixture,
)

pytestmark = pytest.mark.unit

lab = (
    _lab_fixture  # the sibling file's temporary-host fixture, registered in this module
)

ROOT = Path(__file__).resolve().parents[3]
POLICY = ModelRunnerLabHostTablePolicy()
DEPLOY_SCRIPT = ROOT / "scripts" / "deploy-runners.sh"
COMPOSES = sorted((ROOT / "docker").glob("docker-compose.runners-hp05*.yml"))
READER = ".omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py"


def _shell_store_env() -> str:
    """The text ``deploy-runners.sh`` assigns to ``REMOTE_STORE_ENV``, the prefix of every remote command it runs."""
    found = re.search(
        r"^REMOTE_STORE_ENV='(?P<text>[^']*)'$",
        DEPLOY_SCRIPT.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert found is not None, "deploy-runners.sh assigns no REMOTE_STORE_ENV"
    return found.group("text")


def test_the_installer_shell_runs_the_policys_store_read_and_table_export_verbatim() -> (
    None
):
    shell = _shell_store_env()
    assert shell.endswith(POLICY.compose_env_prefix())
    assert (
        "LOCAL_LLM_SHARED_SECRET" in shell
    )  # the signing key keeps its own read, ahead of the settings read


def test_the_seam_fails_when_the_policy_changes_a_setting_name_or_the_copy_path() -> (
    None
):
    """Failing control: the same comparison, against a policy that moved either half, is not equal."""
    shell = _shell_store_env()
    renamed = POLICY.model_copy(update={"store_setting_names": ("OTHER_SETTING",)})
    moved = POLICY.model_copy(update={"copy_home_relative": ".omnibase/elsewhere.yaml"})
    assert not shell.endswith(renamed.compose_env_prefix())
    assert not shell.endswith(moved.compose_env_prefix())


def test_the_settings_the_installer_reads_from_the_store_are_the_three_the_pools_took_from_docker_env() -> (
    None
):
    assert POLICY.store_setting_names == (
        "GITHUB_ORG_URL",
        "LLM_ENDPOINT_CIDR_ALLOWLIST",
        "UV_HTTP_TIMEOUT",
    )
    assert (
        POLICY.env_key not in POLICY.store_setting_names
    )  # the table path is exported, never read from the store


def _run_prefix(tmp_path: Path, reader_body: str) -> tuple[int, dict[str, str], str]:
    """The fragment under bash with a stand-in reader at the reader's path; returns exit, environment, argv log."""
    home = tmp_path / "home"
    reader = home / READER
    reader.parent.mkdir(parents=True)
    reader.write_text(reader_body, encoding="utf-8")
    log = tmp_path / "argv.log"
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "ARGV_LOG": str(log)}
    done = subprocess.run(
        ["bash", "-c", "set -eu; " + POLICY.compose_env_prefix() + "env -0"],
        env=env,
        capture_output=True,
        check=False,
    )
    seen = dict(
        item.split("=", 1) for item in done.stdout.decode().split("\0") if "=" in item
    )
    return done.returncode, seen, log.read_text() if log.exists() else ""


STANDIN_OK = (
    "import os, sys\n"
    "open(os.environ['ARGV_LOG'], 'w').write(' '.join(sys.argv[1:]))\n"
    "for name in sys.argv[sys.argv.index('--only-unset') + 2:]:\n"
    "    print(f'export {name}=value-of-{name}')\n"
)
STANDIN_REFUSES = (
    "import os, sys\n"
    "open(os.environ['ARGV_LOG'], 'w').write(' '.join(sys.argv[1:]))\n"
    "print('HOST_STORE_ENV_FAILED /shared/env does not answer for: UV_HTTP_TIMEOUT', file=sys.stderr)\n"
    "sys.exit(1)\n"
)


def test_the_fragment_exports_every_setting_from_the_store_and_the_table_path(
    tmp_path: Path,
) -> None:
    code, seen, argv = _run_prefix(tmp_path, STANDIN_OK)
    assert code == 0
    for name in POLICY.store_setting_names:
        assert seen[name] == f"value-of-{name}"
    home = tmp_path / "home"
    assert seen[KEY] == str(home / POLICY.copy_home_relative)
    # Names only on the command line, the bootstrap file as the identity, only-unset so the environment wins.
    assert "--folder /shared/env" in argv
    assert "--only-unset" in argv
    assert str(home / ".omnibase/.env") in argv
    assert argv.endswith(" ".join(POLICY.store_setting_names))


def test_a_store_that_cannot_answer_exports_no_setting_and_still_the_table_path(
    tmp_path: Path,
) -> None:
    """Control for the all-or-nothing reader: a refusal leaves compose to name the unset setting; nothing half-applies."""
    code, seen, _ = _run_prefix(tmp_path, STANDIN_REFUSES)
    assert code == 0
    assert not any(name in seen for name in POLICY.store_setting_names)
    assert seen[KEY] == str(tmp_path / "home" / POLICY.copy_home_relative)


class RecordingDeploy(LocalHostHandler):
    """The deploy effect on the temporary host that keeps every command the preflight renders with."""

    seen: list[str]

    async def _remote(self, host: str, command: str, timeout: int) -> str:
        if not hasattr(self, "seen"):
            self.seen = []
        self.seen.append(command)
        return await super()._remote(host, command, timeout)


def test_the_deploy_preflight_of_a_compose_that_mounts_the_table_starts_from_the_store(
    lab: LocalHostHandler,
    tmp_path: Path,
) -> None:
    deploy = RecordingDeploy(lab.home, tmp_path / "shim")
    compose = tmp_path / "compose.yml"
    compose.write_text(COMPOSE_WITH_TABLE, encoding="utf-8")
    _projection(lab.home)

    result = asyncio.run(deploy.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    (config,) = [c for c in deploy.seen if " config " in c and "docker compose" in c]
    assert POLICY.compose_env_prefix() in config
    assert config.index(POLICY.compose_env_prefix()) < config.index("docker compose")


def test_the_deploy_preflight_of_a_compose_without_the_table_reads_no_store(
    lab: LocalHostHandler,
    tmp_path: Path,
) -> None:
    deploy = RecordingDeploy(lab.home, tmp_path / "shim")
    compose = tmp_path / "plain.yml"
    compose.write_text(COMPOSE_WITH_TABLE.replace(KEY, "OTHER"), encoding="utf-8")

    result = asyncio.run(deploy.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    (config,) = [c for c in deploy.seen if " config " in c and "docker compose" in c]
    assert "runtime_host_store_env.py" not in config
    assert KEY not in config


class RecordingRoll(LocalHostRoll):
    def __init__(self, host: LocalHost) -> None:
        super().__init__(host)
        self.seen: list[str] = []

    async def _remote(
        self, host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        self.seen.append(script)
        return 0, "x-1\n"


def test_the_secondary_pool_roll_renders_and_recreates_from_the_store_for_a_pool_that_mounts_the_table(
    lab: LocalHostHandler,
    tmp_path: Path,
) -> None:
    roll = RecordingRoll(lab.host)
    request = _roll_request(tmp_path, COMPOSE_WITH_TABLE)
    assert roll._compose_env(request) == POLICY.compose_env_prefix()

    asyncio.run(roll._verify_compose(request, ("x-1",), ("RUNNER_TOKEN_X",)))

    assert POLICY.compose_env_prefix() in roll.seen[0]
    plain = _roll_request(tmp_path / "plain", COMPOSE_WITH_TABLE.replace(KEY, "OTHER"))
    assert roll._compose_env(plain) == ""


def test_every_compose_command_of_the_roll_starts_from_the_prefix() -> None:
    """The render check, the drift probe and the recreate each build a compose command line; none may skip it."""
    source = (
        ROOT / "src/omnibase_infra/handlers/handler_runner_image_roll.py"
    ).read_text(encoding="utf-8")
    compose_commands = source.count("{self._compose(request)}")
    assert compose_commands >= 3
    assert source.count("{self._compose_env(request") == compose_commands
    assert issubclass(RecordingRoll, HandlerRunnerImageRoll)


HAND_PLACED = re.compile(
    r"\b(?:put|go in|placed? in|in the host's)\b[^\n]*docker/\.env|\(runner host docker/\.env",
    re.IGNORECASE,
)


def test_the_hand_placed_wording_predicate_flags_the_old_text() -> None:
    """Failing control for the compose wording check below."""
    assert HAND_PLACED.search(
        "# put LOCAL_LLM_SHARED_SECRET and LLM_ENDPOINT_CIDR_ALLOWLIST in ~/.omnibase/runners/docker/.env (mode 600)."
    )
    assert HAND_PLACED.search("UV_HTTP_TIMEOUT must be set (runner host docker/.env)")
    assert not HAND_PLACED.search(
        "UV_HTTP_TIMEOUT must be set (settings store /shared/env, read by the installer)"
    )


@pytest.mark.parametrize("compose", COMPOSES, ids=lambda path: path.name)
def test_no_runner_compose_sends_an_operator_to_docker_env_for_a_setting_the_installer_serves(
    compose: Path,
) -> None:
    served = (*POLICY.store_setting_names, POLICY.env_key, "LOCAL_LLM_SHARED_SECRET")
    for line in compose.read_text(encoding="utf-8").splitlines():
        if any(name in line for name in served):
            assert HAND_PLACED.search(line) is None, line


MQ_COMPOSE = (
    COMPOSE_WITH_TABLE
    + "      LOCAL_LLM_SHARED_SECRET: ${LOCAL_LLM_SHARED_SECRET:?must be set}\n"
    + "      RUNNER_GROUP: ${MQ_RUNNER_GROUP:?must be set}\n"
)


def test_omn20266_the_script_reads_the_merge_queue_group_between_the_key_and_the_shared_settings() -> (
    None
):
    shell = _shell_store_env()
    group = POLICY.store_read_fragment((POLICY.mq_group_setting,))
    assert group + POLICY.compose_env_prefix() == shell[shell.index(group) :]
    assert shell.index("LOCAL_LLM_SHARED_SECRET") < shell.index(group)
    assert POLICY.mq_group_setting not in POLICY.store_setting_names
    other = POLICY.store_read_fragment(("OTHER_SETTING",))
    assert other not in shell  # failing control


def test_omn20266_a_pool_prefix_reads_each_name_its_compose_names_in_a_call_of_its_own() -> (
    None
):
    prefix = POLICY.pool_env_prefix(MQ_COMPOSE)
    assert POLICY.store_read_fragment((POLICY.signing_key_setting,)) in prefix
    assert POLICY.store_read_fragment((POLICY.mq_group_setting,)) in prefix
    assert prefix.endswith(POLICY.compose_env_prefix())
    assert POLICY.pool_env_prefix(COMPOSE_WITH_TABLE) == POLICY.compose_env_prefix()
    assert POLICY.pool_env_prefix("services: {}\n") == ""


def test_omn27700_a_pool_mounting_only_the_store_reader_and_identity_gets_the_exports() -> (
    None
):
    compose = (
        f"x-store-reader: ${{{POLICY.reader_env_key}:?unset}}\n"
        f"x-store-bootstrap: ${{{POLICY.bootstrap_env_key}:?unset}}\n"
    )
    assert POLICY.env_key not in compose
    assert POLICY.pool_env_prefix(compose) == POLICY.compose_env_prefix()
    assert POLICY.pool_env_prefix("services: {}\n") == ""


def test_omn20266_both_merge_queue_composes_name_the_group_and_the_key_the_prefix_reads() -> (
    None
):
    mq = sorted((ROOT / "docker").glob("docker-compose.runners-hp05*-ci-mq-runner.yml"))
    assert len(mq) == 2
    for path in mq:
        prefix = POLICY.pool_env_prefix(path.read_text(encoding="utf-8"))
        assert POLICY.mq_group_setting in prefix
        assert POLICY.signing_key_setting in prefix


def test_omn20266_the_deploy_preflight_of_the_merge_queue_pool_reads_the_key_and_the_group_first(
    lab: LocalHostHandler,
    tmp_path: Path,
) -> None:
    deploy = RecordingDeploy(lab.home, tmp_path / "shim")
    compose = tmp_path / "mq.yml"
    compose.write_text(MQ_COMPOSE, encoding="utf-8")
    _projection(lab.home)

    result = asyncio.run(deploy.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    (config,) = [c for c in deploy.seen if " config " in c and "docker compose" in c]
    assert "LOCAL_LLM_SHARED_SECRET)" in config
    assert "MQ_RUNNER_GROUP)" in config
    assert config.index("MQ_RUNNER_GROUP)") < config.index("docker compose")
