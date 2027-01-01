# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: the installer deletes a host's ``docker/.env`` once everything left in it is store-served.

Operator rulings 2026-12-08T13:10:12Z and 13:15:15Z: a host keeps only its bootstrap file. OMN-26098 stripped the
table key from ``docker/.env`` but left the file; the drift check still flags it. Now the converge also asks the store
whether it serves every name the file still assigns and removes the file when it does. A file holding any other line
(a hand-placed value the store does not serve), a store that cannot answer, and a store reader that is not installed
yet each leave the file in place, key stripped, bytes otherwise untouched.

A file that stays because it holds some other line still loses its signing-key line once the store answers for that
key (drift cause host-drift:h202:env-file:host-env: a verify runner's store identity lines beside the key kept the
key on the host for good). Every other line keeps its bytes.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)
from tests.unit.handlers.test_handler_deploy_runners_lab_host_table_omn26098 import (
    COMPOSE_WITH_TABLE,
    STALE,
    LocalHostHandler,
    _env_file,
    _projection,
    _request,
)
from tests.unit.handlers.test_handler_deploy_runners_lab_host_table_omn26098 import (
    compose as _compose_fixture,
)
from tests.unit.handlers.test_handler_deploy_runners_lab_host_table_omn26098 import (
    lab as _lab_fixture,
)

pytestmark = pytest.mark.unit

lab = (
    _lab_fixture  # the sibling file's temporary-host fixture, registered in this module
)
compose = _compose_fixture  # and its Compose file that mounts the table

POLICY = ModelRunnerLabHostTablePolicy()
READER = ".omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py"
ENV_FILE = ".omnibase/runners/docker/.env"
SERVED_TEXT = (
    "GITHUB_ORG_URL=https://github.example/org\n"
    "LLM_ENDPOINT_CIDR_ALLOWLIST=allowed-range-a\n"
    "UV_HTTP_TIMEOUT=300\n"
)
READER_OK = "print('export X=1')\n"
READER_REFUSES = "import sys\nsys.exit(1)\n"


def _reader(home: Path, body: str) -> Path:
    path = home / READER
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def test_a_file_of_served_names_and_the_stale_key_is_removed_when_the_store_answers(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_OK)
    _env_file(lab.home, SERVED_TEXT + STALE)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert not (lab.home / ENV_FILE).exists()
    assert any(command.startswith("rm -f -- ") for command in lab.commands)


def test_the_env_file_stays_when_the_store_refuses_to_answer_for_a_name(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_REFUSES)
    env = _env_file(lab.home, SERVED_TEXT + STALE)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == SERVED_TEXT


def test_the_env_file_stays_when_the_store_reader_is_not_installed(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    env = _env_file(lab.home, SERVED_TEXT + STALE)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == SERVED_TEXT


def test_the_env_file_with_a_hand_placed_line_stays_and_the_store_is_never_asked(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_OK)
    env = _env_file(lab.home, "A=1\n" + SERVED_TEXT)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == "A=1\n" + SERVED_TEXT
    assert not any(READER in command for command in lab.commands)


def test_held_names_is_none_when_any_line_is_not_a_served_assignment() -> None:
    assert POLICY.held_names("A=1\n") is None
    assert POLICY.held_names("UV_HTTP_TIMEOUT=30\nMY_TOKEN=x\n") is None
    assert POLICY.held_names("not an assignment\n") is None
    assert POLICY.held_names("export A=1\n") is None


def test_held_names_is_empty_for_comments_and_blank_lines_only() -> None:
    assert POLICY.held_names("") == ()
    assert POLICY.held_names("# a comment\n\n   \n") == ()


def test_held_names_is_the_sorted_distinct_served_names_and_never_a_value() -> None:
    content = (
        "UV_HTTP_TIMEOUT=300\n"
        "export GITHUB_ORG_URL=https://github.example/org\n"
        "MQ_RUNNER_GROUP=ci-mq\n"
        "GITHUB_ORG_URL=https://github.example/again\n"
        "# LOCAL_LLM_SHARED_SECRET=hunter2 in a comment is no assignment\n"
        "LOCAL_LLM_SHARED_SECRET=hunter2\n"
    )
    held = POLICY.held_names(content)
    assert held == (
        "GITHUB_ORG_URL",
        "LOCAL_LLM_SHARED_SECRET",
        "MQ_RUNNER_GROUP",
        "UV_HTTP_TIMEOUT",
    )
    assert POLICY.held_names("LLM_ENDPOINT_CIDR_ALLOWLIST=allowed-range-b\n") == (
        "LLM_ENDPOINT_CIDR_ALLOWLIST",
    )
    assert not any("hunter2" in name or "github.example" in name for name in held)


def test_an_absent_env_file_is_still_a_no_op_and_no_rm_runs(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_OK)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert not (lab.home / ENV_FILE).exists()
    assert not any("rm -f" in command for command in lab.commands)


def test_the_value_the_reader_prints_never_reaches_the_commands_or_the_result(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_OK)
    _env_file(lab.home, SERVED_TEXT + STALE)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert all("export X=1" not in command for command in lab.commands)
    assert "export X=1" not in (result.error_message or "")


#: The shape h202 held on 2026-12-21: the signing key beside a verify runner's store identity lines. Values are fake.
SECRET_LINE = "LOCAL_LLM_SHARED_SECRET=hunter2\n"
KEPT_BEFORE = "LLM_ENDPOINT_CIDR_ALLOWLIST=allowed-range-a\n# verify runner reader\n"
KEPT_AFTER = "INFISICAL_ADDR=http://store.example\nINFISICAL_CLIENT_ID=id-a"
#: Answers only a read that asks the store folder for the signing key and nothing else.
READER_ONLY_SIGNING_KEY = (
    "import sys\n"
    "names = [a for a in sys.argv[1:] if a.isupper()]\n"
    "sys.exit(0 if names == ['LOCAL_LLM_SHARED_SECRET'] else 1)\n"
)


@pytest.mark.parametrize("prefix", ["", "export ", "  "])
def test_the_signing_key_line_leaves_a_file_that_keeps_other_lines(
    lab: LocalHostHandler, compose: Path, prefix: str
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_ONLY_SIGNING_KEY)
    env = _env_file(lab.home, KEPT_BEFORE + prefix + SECRET_LINE + KEPT_AFTER)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == KEPT_BEFORE + KEPT_AFTER
    assert not any("rm -f" in command for command in lab.commands)
    assert all("hunter2" not in command for command in lab.commands)


@pytest.mark.parametrize("reader", [READER_REFUSES, None], ids=["refuses", "absent"])
def test_the_signing_key_line_stays_when_the_store_does_not_answer(
    lab: LocalHostHandler, compose: Path, reader: str | None
) -> None:
    _projection(lab.home)
    if reader is not None:
        _reader(lab.home, reader)
    env = _env_file(lab.home, KEPT_BEFORE + SECRET_LINE + KEPT_AFTER + "\n" + STALE)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == KEPT_BEFORE + SECRET_LINE + KEPT_AFTER + "\n"


def test_a_commented_signing_key_is_no_assignment_and_the_store_is_never_asked(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_OK)
    env = _env_file(lab.home, "A=1\n# " + SECRET_LINE)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == "A=1\n# " + SECRET_LINE
    assert not any(READER in command for command in lab.commands)


# Drift cause host-drift:h201:env-file-placed:host-env: h201's file held a registration token from 2026-11-23 beside
# names the store serves, so no converge could ever remove it. The installer hands a fresh token to every command that
# needs one on stdin, and GitHub expires a registration token after an hour.
TOKEN_LINE = "RUNNER_TOKEN=registration-token-a\n"


def test_a_stale_registration_token_does_not_keep_the_file(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_OK)
    _env_file(
        lab.home,
        TOKEN_LINE + "DEPLOY_RUNNER_TOKEN=registration-token-b\n" + SERVED_TEXT,
    )

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert not (lab.home / ENV_FILE).exists()


def test_a_token_line_stays_with_the_file_when_the_store_does_not_answer(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_REFUSES)
    env = _env_file(lab.home, TOKEN_LINE + SERVED_TEXT)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == TOKEN_LINE + SERVED_TEXT


def test_a_token_line_does_not_carry_a_hand_placed_line_away(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_OK)
    env = _env_file(lab.home, TOKEN_LINE + "A=1\n")

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == TOKEN_LINE + "A=1\n"


def test_held_names_leaves_out_the_installer_supplied_token_names() -> None:
    assert POLICY.held_names(TOKEN_LINE + "export DEPLOY_RUNNER_TOKEN=y\n") == ()
    assert POLICY.held_names(TOKEN_LINE + "UV_HTTP_TIMEOUT=30\n") == (
        "UV_HTTP_TIMEOUT",
    )
    assert POLICY.held_names("OTHER_RUNNER_TOKEN=z\n") is None
