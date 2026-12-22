# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: the installer carries the merge-queue group and the org URL from its own environment to the host.

The settings store holds both names, and the store host was down when two new hosts needed a merge-queue pool. The
installer's environment now supplies them when it sets them: each is exported ahead of the store read, and the reader
leaves a name the environment already holds (``--only-unset``), so the store still answers whenever it is up. No default
is baked in, and the signing key is never forwarded, because the remote command string is an ssh argv.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)
from tests.unit.handlers.test_handler_deploy_runners_lab_host_table_omn26098 import (
    LocalHostHandler,
    _request,
)
from tests.unit.handlers.test_handler_deploy_runners_lab_host_table_omn26098 import (
    lab as _lab_fixture,
)
from tests.unit.handlers.test_runner_host_settings_from_store_omn24239 import (
    RecordingDeploy,
)

pytestmark = pytest.mark.unit

lab = _lab_fixture

POLICY = ModelRunnerLabHostTablePolicy()
GROUP = "private-queue-group"
ORG = "https://example.invalid/an-org"
COMPOSE = (
    "services:\n  a:\n    environment:\n"
    "      GITHUB_ORG_URL: ${GITHUB_ORG_URL:?must be set}\n"
    "      RUNNER_GROUP: ${MQ_RUNNER_GROUP:?must be set}\n"
    "      RUNNER_TOKEN: ${RUNNER_TOKEN}\n"
)


def test_the_environment_values_are_exported_ahead_of_the_store_reads() -> None:
    prefix = POLICY.pool_env_prefix(
        COMPOSE, environ={"MQ_RUNNER_GROUP": GROUP, "GITHUB_ORG_URL": ORG}
    )
    exports = f"export MQ_RUNNER_GROUP={GROUP}; export GITHUB_ORG_URL={ORG}; "
    assert prefix.startswith(exports)
    assert prefix.endswith(POLICY.store_read_fragment((POLICY.mq_group_setting,)))


def test_nothing_is_exported_when_the_environment_sets_nothing() -> None:
    assert "export " not in POLICY.pool_env_prefix(COMPOSE, environ={})
    assert POLICY.pool_env_prefix(COMPOSE) == POLICY.pool_env_prefix(
        COMPOSE, environ={}
    )
    assert "export " not in POLICY.pool_env_prefix(
        COMPOSE, environ={"MQ_RUNNER_GROUP": "", "GITHUB_ORG_URL": ""}
    )


def test_only_a_name_the_compose_names_is_exported() -> None:
    prefix = POLICY.pool_env_prefix(
        "RUNNER_GROUP: ${MQ_RUNNER_GROUP:?x}\n",
        environ={"MQ_RUNNER_GROUP": GROUP, "GITHUB_ORG_URL": ORG},
    )
    assert "export MQ_RUNNER_GROUP=" in prefix
    assert "GITHUB_ORG_URL" not in prefix


def test_the_signing_key_and_other_names_are_never_forwarded() -> None:
    prefix = POLICY.pool_env_prefix(
        COMPOSE + "      LOCAL_LLM_SHARED_SECRET: ${LOCAL_LLM_SHARED_SECRET:?x}\n",
        environ={
            "LOCAL_LLM_SHARED_SECRET": "marker-not-a-secret",
            "UV_HTTP_TIMEOUT": "1",
            "MQ_RUNNER_GROUP": GROUP,
        },
    )
    assert "marker-not-a-secret" not in prefix
    assert "export UV_HTTP_TIMEOUT" not in prefix
    assert f"export MQ_RUNNER_GROUP={GROUP}; " in prefix


def test_a_value_is_one_shell_word() -> None:
    prefix = POLICY.pool_env_prefix(
        COMPOSE, environ={"MQ_RUNNER_GROUP": "a b; touch /x"}
    )
    assert "export MQ_RUNNER_GROUP='a b; touch /x'; " in prefix


def test_the_deploy_preflight_renders_the_compose_with_the_environment_values(
    lab: LocalHostHandler,
    tmp_path: Path,
) -> None:
    deploy = RecordingDeploy(lab.home, tmp_path / "shim")
    compose = tmp_path / "pool.yml"
    compose.write_text(COMPOSE, encoding="utf-8")

    request = _request(lab.home, compose).model_copy(
        update={
            "forwarded_environment": {"MQ_RUNNER_GROUP": GROUP, "GITHUB_ORG_URL": ORG}
        }
    )

    result = asyncio.run(deploy.handle(request))

    assert result.success is True, result.error_message
    (config,) = [c for c in deploy.seen if " config " in c and "docker compose" in c]
    assert f"export MQ_RUNNER_GROUP={GROUP}; " in config
    assert config.index("export MQ_RUNNER_GROUP=") < config.index("docker compose")
