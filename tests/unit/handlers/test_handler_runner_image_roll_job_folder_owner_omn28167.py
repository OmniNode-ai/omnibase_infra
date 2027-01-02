# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28167: a roll prepares each job folder of a runner owned by the runner user before it stops the runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import _job_folder_commands

pytestmark = pytest.mark.unit

_COMPOSE = """
x-env: &env
  TMPDIR: ${RUNNER_USER_HOME:-/home/runner}/tmp
services:
  pool-1:
    environment:
      !!merge <<: *env
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock
      - /drive/1/tmp:${RUNNER_USER_HOME:-/home/runner}/tmp
      - pool-1-work:${RUNNER_USER_HOME:-/home/runner}/actions-runner/_work
      - pool-1-toolcache:/opt/hostedtoolcache
      - pool-1-creds:${RUNNER_USER_HOME:-/home/runner}/.runner-creds
volumes:
  pool-1-work:
    driver_opts: {type: none, o: bind, device: /drive/1/work}
  pool-1-toolcache:
    driver_opts: {type: none, o: bind, device: /drive/1/toolcache}
  pool-1-creds: {}
"""


def _commands(tmp_path: Path) -> str:
    compose = tmp_path / "compose.yml"
    compose.write_text(_COMPOSE)
    return _job_folder_commands(compose, "pool-1")


def test_volume_folders_and_tmpdir_are_installed_for_the_runner_user(
    tmp_path: Path,
) -> None:
    lines = _commands(tmp_path).splitlines()
    assert [line for line in lines if line.startswith("sudo ")] == [
        "sudo -n install -d -o 1001 -m 1777 -- /drive/1/tmp",
        "sudo -n install -d -o 1001 -m 755 -- /drive/1/toolcache",
        "sudo -n install -d -o 1001 -m 755 -- /drive/1/work",
    ]


def test_a_symlinked_folder_is_refused_before_it_is_changed(tmp_path: Path) -> None:
    lines = _commands(tmp_path).splitlines()
    for number, line in enumerate(lines):
        if line.startswith("sudo "):
            assert lines[number - 1] == f"test ! -L {line.rsplit(' ', 1)[1]}"


def test_a_service_with_no_host_folder_gets_no_command(tmp_path: Path) -> None:
    compose = tmp_path / "compose.yml"
    compose.write_text("services:\n  pool-1:\n    volumes: []\n")
    assert _job_folder_commands(compose, "pool-1") == ""
