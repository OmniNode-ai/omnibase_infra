# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27468 — the boot gate boots the runtime family the way the deploy does.

The staging deploy migrates the databases and provisions the contract topics
BEFORE it applies the runtime overlay, so every runtime pod's first boot meets a
migrated schema and a provisioned broker. The gate applied the overlay first and
migrated and provisioned afterwards. On delivery run 49024561532 that cost the
candidate the whole wait: ``omninode-runtime`` spent four of its five declared
boots on ``SchemaFingerprintMismatchError`` while the migration Job was still
running, its fifth boot (21:15:05Z) attached against a broker with 2626 topics
missing, its bounded NOT_READY reconciliation ran out while the provisioner Job
was still creating them (21:17:01Z to 21:19:32Z), and ``/ready`` answered 503
for the next thirty minutes. The gate reported that as a candidate defect.

These tests run the committed step scripts against a fake ``kubectl`` on PATH,
so no cluster is needed:

* the reboot step deletes the pods of every Deployment that runs the runtime
  image and declares replicas, so their ReplicaSets start fresh pods (with a
  fresh boot-failure ledger) against the migrated, provisioned lane; the lane's
  stand-ins are left alone, a failed delete fails the step, and an empty set
  fails closed;
* the reboot step runs after the migration and the topic provisioner and before
  the wait;
* the readiness step prints each Running-but-unready pod's own ``/ready`` answer
  into the step log, so the next red run names the blocking term instead of a
  bare 503 the runtime logs only on a transition.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DELIVER = REPO_ROOT / ".github" / "workflows" / "deliver-dev-candidate-to-staging.yml"
NS = "lane-a"
RUNTIME_IMAGE = "123.dkr.ecr.us-east-1.amazonaws.com/omninode-runtime@sha256:" + (
    "a" * 64
)

FAKE_KUBECTL = """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_KUBECTL_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
if args[:2] == ["get", "deployments"]:
    sys.stdout.write(open(os.environ["FAKE_DEPLOYMENTS"], encoding="utf-8").read())
    sys.exit(0)
if args[:2] == ["get", "pods"]:
    sys.stdout.write(open(os.environ["FAKE_PODS"], encoding="utf-8").read())
    sys.exit(0)
if args[:2] == ["delete", "pods"]:
    sys.exit(int(os.environ.get("FAKE_DELETE_RC", "0")))
if args[:1] == ["exec"]:
    sys.stdout.write("503\\n" + os.environ.get("FAKE_READY_BODY", ""))
    sys.exit(0)
sys.exit(3)
"""


def _deployment(name: str, image: str, replicas: int) -> dict[str, Any]:
    return {
        "metadata": {"name": name},
        "spec": {
            "replicas": replicas,
            "selector": {"matchLabels": {"app.kubernetes.io/name": name}},
            "template": {"spec": {"containers": [{"name": name, "image": image}]}},
        },
    }


ALL_DEPLOYMENTS = [
    _deployment("omninode-runtime", RUNTIME_IMAGE, 1),
    _deployment("omnimarket-tenant-projection-writer", RUNTIME_IMAGE, 1),
    _deployment("omnimarket-projection-api", RUNTIME_IMAGE, 1),
    # Scaled to zero by the manifests: nothing to reboot.
    _deployment("omninode-contract-resolver", RUNTIME_IMAGE, 0),
    # Not the runtime image: never touched.
    _deployment("keycloak", "quay.io/keycloak/keycloak:26.0", 1),
    _deployment("lane-broker", "redpandadata/redpanda:v24", 1),
]
REBOOTED = sorted(
    [
        "omnimarket-projection-api",
        "omnimarket-tenant-projection-writer",
        "omninode-runtime",
    ]
)


def _steps() -> list[dict[str, Any]]:
    workflow = yaml.safe_load(DELIVER.read_text(encoding="utf-8"))
    steps: list[dict[str, Any]] = workflow["jobs"]["candidate-boot-gate"]["steps"]
    return steps


def _step(step_id: str) -> dict[str, Any]:
    matches = [step for step in _steps() if step.get("id") == step_id]
    assert len(matches) == 1, f"exactly one step has id {step_id}"
    return matches[0]


def _run_step(
    step_id: str, tmp_path: Path, deployments: list[dict[str, Any]], **env: str
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    kubectl = bin_dir / "kubectl"
    kubectl.write_text(FAKE_KUBECTL, encoding="utf-8")
    kubectl.chmod(kubectl.stat().st_mode | stat.S_IEXEC)
    deployments_file = tmp_path / "fixture-deployments.json"
    deployments_file.write_text(json.dumps({"items": deployments}), encoding="utf-8")
    log = tmp_path / "kubectl.log"
    log.write_text("", encoding="utf-8")
    script = tmp_path / "step.sh"
    script.write_text(str(_step(step_id)["run"]), encoding="utf-8")
    result = subprocess.run(
        ["bash", "-e", str(script)],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "LAB_NAMESPACE": NS,
            "RUNNER_TEMP": str(tmp_path),
            "FAKE_KUBECTL_LOG": str(log),
            "FAKE_DEPLOYMENTS": str(deployments_file),
            "FAKE_PODS": str(tmp_path / "fixture-pods.json"),
            **env,
        },
    )
    calls = [json.loads(line) for line in log.read_text().splitlines() if line]
    return result, calls


def test_reboots_every_runtime_image_deployment_and_nothing_else(
    tmp_path: Path,
) -> None:
    result, calls = _run_step("reboot-runtime-family", tmp_path, ALL_DEPLOYMENTS)
    assert result.returncode == 0, result.stderr
    deletes = [call for call in calls if call[:2] == ["delete", "pods"]]
    for call in deletes:
        assert call[call.index("-n") + 1] == NS
        assert "--wait=false" in call
    rebooted = sorted(call[call.index("-l") + 1].split("=", 1)[1] for call in deletes)
    assert rebooted == REBOOTED


def test_a_failed_pod_delete_fails_the_step(tmp_path: Path) -> None:
    result, _calls = _run_step(
        "reboot-runtime-family", tmp_path, ALL_DEPLOYMENTS, FAKE_DELETE_RC="1"
    )
    assert result.returncode != 0


def test_no_runtime_image_deployment_fails_closed(tmp_path: Path) -> None:
    result, calls = _run_step("reboot-runtime-family", tmp_path, ALL_DEPLOYMENTS[-2:])
    assert result.returncode != 0
    assert not [call for call in calls if call[:2] == ["delete", "pods"]]


def test_the_gate_reboots_after_migrating_and_provisioning_and_before_waiting() -> None:
    ids = [step.get("id") for step in _steps()]
    reboot = ids.index("reboot-runtime-family")
    assert ids.index("migrate") < reboot
    assert ids.index("topic-provision") < reboot
    assert reboot < ids.index("boot-wait")


UNREADY_POD = {
    "metadata": {"name": "omninode-runtime-648-2sdfr"},
    "spec": {
        "containers": [
            {
                "name": "omninode-runtime",
                "ports": [{"name": "http", "containerPort": 8085}],
                "readinessProbe": {"httpGet": {"path": "/ready", "port": "http"}},
            }
        ]
    },
    "status": {
        "phase": "Running",
        "containerStatuses": [
            {
                "name": "omninode-runtime",
                "ready": False,
                "state": {"running": {"startedAt": "2026-12-12T21:15:05Z"}},
            }
        ],
    },
}
READY_POD = {
    "metadata": {"name": "omninode-runtime-worker-1"},
    "spec": UNREADY_POD["spec"],
    "status": {
        "phase": "Running",
        "containerStatuses": [
            {"name": "omninode-runtime", "ready": True, "state": {"running": {}}}
        ],
    },
}
READY_BODY = json.dumps(
    {
        "status": "unhealthy",
        "details": {
            "supplemental_readiness": {
                "contract_attach": {"ready": False, "summary": "2 not attached"}
            }
        },
    }
)


def test_an_unready_pod_has_its_own_readiness_answer_printed(tmp_path: Path) -> None:
    (tmp_path / "fixture-pods.json").write_text(
        json.dumps({"items": [UNREADY_POD, READY_POD]}), encoding="utf-8"
    )
    step = _step("readiness-answers")
    assert step.get("if") == "always()"
    result, calls = _run_step(
        "readiness-answers", tmp_path, [], FAKE_READY_BODY=READY_BODY
    )
    assert result.returncode == 0, result.stderr
    execs = [call for call in calls if call[:1] == ["exec"]]
    assert len(execs) == 1, "only the Running, unready pod is read"
    assert "omninode-runtime-648-2sdfr" in execs[0]
    assert execs[0][-2:] == ["8085", "/ready"]
    assert (
        "omninode-runtime-648-2sdfr omninode-runtime GET :8085/ready -> 503"
        in result.stdout
    )
    assert "2 not attached" in result.stdout
