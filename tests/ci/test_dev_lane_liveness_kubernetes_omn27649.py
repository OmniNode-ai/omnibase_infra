# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lane liveness gate over a Kubernetes namespace (OMN-27649).

Drives the real ``scripts/system_health_check.sh`` with stand-in ``kubectl`` and
``curl``. Every red case is a control against the green one.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.ci

GATE = Path(__file__).resolve().parents[2] / "scripts" / "system_health_check.sh"
HEALTH = json.dumps(
    {"details": {"event_bus": {"bootstrap_servers": "bus.ns.svc.cluster.local:9092"}}}
)


def _deploy(name: str, ready: int) -> dict[str, Any]:
    return {
        "kind": "Deployment",
        "metadata": {"name": name},
        "spec": {"replicas": 1},
        "status": {"readyReplicas": ready},
    }


def _run(
    tmp_path: Path,
    items: list[dict[str, Any]],
    *,
    broker: str = "Healthy:  true",
    code: str = "200",
) -> tuple[int, dict[str, str]]:
    listing = tmp_path / "listing.json"
    listing.write_text(json.dumps({"items": items}), encoding="utf-8")
    ready = {
        i["metadata"]["name"]: i["status"].get("readyReplicas", "")
        for i in items
        if i["kind"] == "Deployment"
    }
    cases = "".join(f'    *"get deploy {n} "*) echo {r} ;;\n' for n, r in ready.items())
    stubs = {
        "kubectl": 'case "$*" in\n'
        f'    *"get deploy,jobs"*) cat "{listing}" ;;\n'
        f"{cases}"
        '    *"get svc"*) echo 10.0.0.1:1 ;;\n'
        f'    "-n ns exec deploy/bus -- rpk cluster health") echo "{broker}" ;;\n'
        "    *) exit 1 ;;\n"
        "esac",
        "curl": 'while [ "$1" != -o ]; do shift; done\n'
        f"echo '{HEALTH}' > \"$2\"; printf {code}",
    }
    for name, body in stubs.items():
        stub = tmp_path / name
        stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)
    result = subprocess.run(
        ["bash", str(GATE), "--lane", "--ci", "--kubernetes-namespace", "onex-dev"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
    )
    checks = json.loads(result.stdout)["checks"]
    return result.returncode, {c["name"]: c["status"] for c in checks}


HEALTHY = [
    _deploy("omninode-runtime", 1),
    _deploy("omninode-runtime-effects", 1),
]


def test_a_healthy_namespace_is_green(tmp_path: Path) -> None:
    rc, checks = _run(tmp_path, HEALTHY)
    assert rc == 0, checks
    assert set(checks.values()) == {"green"}


@pytest.mark.parametrize(
    ("items", "broker", "code", "red"),
    [
        ([], "Healthy:  true", "200", "dev_lane_liveness"),
        ([*HEALTHY, _deploy("other", 0)], "Healthy:  true", "200", "dev_lane_liveness"),
        (HEALTHY, "Healthy:  true", "503", "dev_lane_liveness"),
        (HEALTHY, "Healthy:  false", "200", "redpanda"),
        (HEALTHY[:1], "Healthy:  true", "200", "runtime_containers"),
        (
            [
                *HEALTHY,
                {
                    "kind": "Job",
                    "metadata": {"name": "migrate"},
                    "status": {"conditions": [{"type": "Failed", "status": "True"}]},
                },
            ],
            "Healthy:  true",
            "200",
            "dev_lane_liveness",
        ),
    ],
)
def test_each_failure_is_red(
    tmp_path: Path,
    items: list[dict[str, Any]],
    broker: str,
    code: str,
    red: str,
) -> None:
    rc, checks = _run(tmp_path, items, broker=broker, code=code)
    assert rc == 1
    assert checks[red] == "red"
