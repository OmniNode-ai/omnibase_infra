# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy probes of contracts/OMN-26594.yaml read the runtime container on its own host.

The ``omninode-runtime`` container exists only on the dev runtime host. A probe that ran
``docker inspect omninode-runtime`` on whichever lab host evaluates the Done gate exited 1 with
"no such object" on every other host, so the Done write was refused although the dev log held
none of the failure lines. Each probe now reaches the runtime host through the ssh target the
lane environment names (``ONEX_RUNTIME_SSH_HOST``, required with ``:?`` so an unset value fails
loudly) and runs the container check and the log read there. A host with no container, or an
unreachable one, still fails the probe: nothing is weakened.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit]

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26594.yaml"
PROBES = (
    "dod-omn26594-ac3-deploy-probe",
    "dod-omn26594-ac5-deploy-probe",
    "dod-omn26594-ac7-deploy-probe",
)
TARGET = '"${ONEX_RUNTIME_SSH_HOST:?}"'


def _command(item_id: str) -> str:
    items = [
        i
        for i in yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))["dod_evidence"]
        if i["id"] == item_id
    ]
    assert len(items) == 1, item_id
    return str(items[0]["checks"][0]["check_value"])


def _problems(command: str) -> list[str]:
    found: list[str] = []
    words = shlex.split(command.replace("${ONEX_RUNTIME_SSH_HOST:?}", "runtime-host"))
    if words[:1] != ["ssh"]:
        found.append("does not reach the runtime host through ssh")
        return found
    if TARGET not in command:
        found.append("does not name the host by ONEX_RUNTIME_SSH_HOST with :?")
    if "omni-201" in command:
        found.append("names a host a lab machine cannot resolve")
    remote = words[-1]
    if not remote.startswith("docker inspect omninode-runtime"):
        found.append("remote side does not require the runtime container first")
    if "BatchMode=yes" not in command or "ConnectTimeout=" not in command:
        found.append("ssh may prompt or hang instead of failing")
    return found


@pytest.mark.parametrize("item_id", PROBES)
def test_probe_reads_the_runtime_container_on_its_host(item_id: str) -> None:
    assert _problems(_command(item_id)) == []


def test_check_rejects_the_local_docker_form() -> None:
    bad = "docker inspect omninode-runtime >/dev/null && ! docker logs omninode-runtime"
    assert _problems(bad) == ["does not reach the runtime host through ssh"]


def test_check_rejects_the_unresolvable_host_name() -> None:
    bad = "ssh -o BatchMode=yes omni-201 'docker inspect omninode-runtime'"
    assert "names a host a lab machine cannot resolve" in _problems(bad)
