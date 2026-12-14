# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: the installer removes a host's ``docker/.env`` through real shell commands and a real store reader process.

The converge runs its commands in a real shell on a temporary home and asks a real reader script
(its own interpreter process) whether the store answers for every name the file still holds.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.unit.handlers.test_handler_deploy_runners_lab_host_table_omn26098 import (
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
from tests.unit.handlers.test_runner_env_file_removed_omn24239 import (
    ENV_FILE,
    READER_OK,
    READER_REFUSES,
    SERVED_TEXT,
    _reader,
)

pytestmark = pytest.mark.integration

lab = _lab_fixture
compose = _compose_fixture


def test_env_file_removed_when_the_real_reader_answers(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_OK)
    _env_file(lab.home, SERVED_TEXT + STALE)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert not (lab.home / ENV_FILE).exists()


def test_env_file_kept_when_the_real_reader_refuses(
    lab: LocalHostHandler, compose: Path
) -> None:
    _projection(lab.home)
    _reader(lab.home, READER_REFUSES)
    env = _env_file(lab.home, SERVED_TEXT + STALE)

    result = asyncio.run(lab.handle(_request(lab.home, compose)))

    assert result.success is True, result.error_message
    assert env.read_bytes().decode() == SERVED_TEXT
