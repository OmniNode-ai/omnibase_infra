# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev container reader ignores a stray container that copies the service's labels (OMN-26703).

On 2026-11-29 the observer on the dev host read no container for two days: an exited probe
container (``q-tkt26709-cloud-health``) carried the compose project and service labels but
no ``oneoff`` label, so ``docker ps -aq`` listed two ids for ``omninode-runtime`` and the
reader returned ``None``, publishing no ``dev_build_health`` event. The fake docker here
applies the ``--filter label=k=v`` arguments it is given, as docker does.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest

from omnibase_infra.nodes.node_dev_roll_events_effect import runtime_dev_roll_events

pytestmark = pytest.mark.unit

_PROJECT = "omnibase-infra"
_SERVICE = "omninode-runtime"
_BASE = {
    "com.docker.compose.project": _PROJECT,
    "com.docker.compose.service": _SERVICE,
}
_CONTAINERS = {
    "stray": {**_BASE},
    "real": {**_BASE, "com.docker.compose.oneoff": "False"},
}


def _docker(containers: dict[str, dict[str, str]]) -> Any:
    def run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        def done(out: str) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 0, out, "")

        if cmd[:3] == ["docker", "ps", "-aq"]:
            wanted = [
                tuple(cmd[i + 1].removeprefix("label=").split("=", 1))
                for i, arg in enumerate(cmd)
                if arg == "--filter"
            ]
            return done(
                "\n".join(
                    cid
                    for cid, labels in containers.items()
                    if all(labels.get(k) == v for k, v in wanted)
                )
            )
        if cmd[:3] == ["docker", "image", "inspect"]:
            return done("9f77818ea0c96bc05ecffcbbfb621204bed0e6fa\n")
        if cmd[:2] == ["docker", "inspect"]:
            return done(
                json.dumps(
                    [
                        {
                            "Name": "/omninode-runtime",
                            "Id": "c" * 64,
                            "RestartCount": 0,
                            "Image": "sha256:" + "a" * 64,
                            "Config": {"Image": "omnibase-infra-omninode-runtime"},
                            "State": {
                                "StartedAt": "2026-11-29T14:15:07.593263565Z",
                                "ExitCode": 0,
                                "Health": {"Status": "healthy", "Log": []},
                            },
                        }
                    ]
                )
            )
        raise AssertionError(cmd)

    return run


def test_a_stray_container_with_the_service_labels_does_not_hide_the_real_one() -> None:
    reading = runtime_dev_roll_events.read_container(
        _PROJECT, _SERVICE, run=_docker(_CONTAINERS)
    )
    assert reading is not None
    assert reading.container == "omninode-runtime"
    assert reading.health_status == "healthy"


def test_known_bad_two_compose_managed_containers_are_still_no_reading() -> None:
    two = {
        "a": {**_BASE, "com.docker.compose.oneoff": "False"},
        "b": {**_BASE, "com.docker.compose.oneoff": "False"},
    }
    assert (
        runtime_dev_roll_events.read_container(_PROJECT, _SERVICE, run=_docker(two))
        is None
    )


def _health_log(count: int, *, first_passes: bool = True) -> dict[str, Any]:
    return {
        "Status": "healthy",
        "Log": [
            {
                "End": f"2026-11-29T15:00:{10 + i:02d}Z",
                "ExitCode": 0 if (i > 0 or first_passes) else 1,
            }
            for i in range(count)
        ],
    }


def test_a_full_health_log_whose_oldest_result_passes_names_no_first_pass() -> None:
    """Docker keeps five results: the first pass of a 45 minute old build is gone."""
    reading = runtime_dev_roll_events._health_reading({"Health": _health_log(5)})
    assert reading["health_status"] == "healthy"
    assert reading["first_healthy_at"] is None


def test_known_good_a_young_log_names_its_first_pass() -> None:
    reading = runtime_dev_roll_events._health_reading({"Health": _health_log(3)})
    assert reading["first_healthy_at"] is not None


def test_known_good_a_full_log_that_starts_with_a_failure_names_the_first_pass() -> (
    None
):
    log = _health_log(5, first_passes=False)
    reading = runtime_dev_roll_events._health_reading({"Health": log})
    assert str(reading["first_healthy_at"]).startswith("2026-11-29 15:00:11")
