# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The rollback capture finds the serving runtime beside a leftover (OMN-27586).

Recorded on the dev runtime host (job 552bf285): the stability project held a
``Created`` leftover of a recreate beside the running ``omninode-runtime``, so the
capture read "no unique container" and the deploy was refused. The handler is the
real one; only ``docker ps`` is replaced by the recorded listing.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable

import pytest

from omnibase_infra.handlers.handler_stability_rollback_waiver import (
    compose_service_container,
)

pytestmark = pytest.mark.integration

_PROJECT = "example-compose-project"
_SERVING = "a1" * 32
_LEFTOVER = "b2" * 32


def _docker_ps(
    *, every: list[str], running: list[str]
) -> Callable[[list[str], int], subprocess.CompletedProcess[str]]:
    def run(argv: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        ids = every if "--all" in argv else running
        return subprocess.CompletedProcess(argv, 0, "\n".join(ids), "")

    return run


def test_leftover_beside_one_running_container_resolves_to_the_running_one() -> None:
    found = compose_service_container(
        _PROJECT,
        "omninode-runtime",
        by_name=False,
        run=_docker_ps(every=[_LEFTOVER, _SERVING], running=[_SERVING]),
        timeout=5,
    )
    assert found == _SERVING


def test_two_running_containers_stay_unresolved() -> None:
    found = compose_service_container(
        _PROJECT,
        "omninode-runtime",
        by_name=False,
        run=_docker_ps(every=[_LEFTOVER, _SERVING], running=[_LEFTOVER, _SERVING]),
        timeout=5,
    )
    assert found == ""
