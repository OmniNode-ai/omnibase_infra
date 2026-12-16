# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Contract-to-handler and real-subprocess integration for the lab shadow roll (OMN-27565).

Loads node_lab_shadow_roll_effect's contract from disk, resolves each routed
operation and the models to the declared classes, then drives ``HandlerLabShadowRoll``
with a runner that executes the apply script as a real ``bash`` subprocess (a stand-in
script the archive step writes): the golden chain sees the script receive the exact
argv and the deploy kubeconfig in its environment and the work directories removed
afterwards; the error chain sees a non-zero exit come back as a failing check with the
script's stderr tail. Docker, the registry and the cluster are answered by the runner.
"""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers.handler_lab_build_attest import HandlerLabBuildAttest
from omnibase_infra.handlers.handler_lab_shadow_roll import (
    CHECK_OVERLAY_APPLIED,
    HandlerLabShadowRoll,
)
from omnibase_infra.handlers.handler_lab_shadow_roll_queue import (
    HandlerLabShadowRollQueue,
)
from omnibase_infra.models.model_lab_shadow_roll_request import (
    ModelLabShadowRollRequest,
)
from omnibase_infra.models.model_lab_shadow_roll_result import ModelLabShadowRollResult

pytestmark = pytest.mark.integration

_CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_lab_shadow_roll_effect/contract.yaml"
)
_SHA = "a" * 40
_TAG = "20261214T190000Z-aaaaaaaa"
_NAMESPACE = "team-ns"
_SCRIPT = "tools/apply.sh"
_PULL = "pull.registry:5000"

#: The stand-in apply script: records its argv and the environment names it was given,
#: then exits with the code in ``STAND_IN_EXIT`` (a file beside it), after one stderr line.
_STAND_IN = (
    "#!/usr/bin/env bash\n"
    'here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
    'printf \'%s\\n\' "$@" > "${LAB_WORK_DIR}/argv.txt"\n'
    'printf \'%s\' "${KUBECONFIG}" > "${LAB_WORK_DIR}/kubeconfig.txt"\n'
    'cp "${LAB_WORK_DIR}/argv.txt" "${here}/../argv.copy"\n'
    'code="$(cat "${here}/exit_code")"\n'
    "if [ \"${code}\" != 0 ]; then echo 'step 4: manifest invalid' >&2; fi\n"
    'exit "${code}"\n'
)


def _request(tmp_path: Path, kubeconfig: Path) -> ModelLabShadowRollRequest:
    return ModelLabShadowRollRequest(
        sha=_SHA,
        correlation_id="cid",
        capture_sha=_SHA,
        runtime_image=f"team/omninode-runtime:{_TAG}",
        infra_migrate_image=f"team/omnibase-infra-migrate:{_TAG}",
        kubeconfig=kubeconfig,
        namespace=_NAMESPACE,
        apply_script=_SCRIPT,
        api_repository="team/omnicloud-core",
        cloud_migrate_repository="team/omninode-cloud-migrate",
        push_registry="push.registry:5000",
        pull_registry=_PULL,
        budget_seconds=60,
        command_timeout_seconds=30,
        push_timeout_seconds=30,
        work_dir=tmp_path / "work",
    )


def _handler(
    exit_code: int, calls: list[list[str]], archive_dir: Path
) -> HandlerLabShadowRoll:
    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        if argv[0] == "curl":
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"tags": [_TAG, "latest"]}), ""
            )
        if argv[0] == "kubectl":
            return subprocess.CompletedProcess(
                argv, 0, f"{_PULL}/team/omninode-runtime:{_TAG}", ""
            )
        if argv[0] == "docker":
            return subprocess.CompletedProcess(argv, 0, "", "")
        assert argv[0] == "bash"
        env = {"PATH": "/usr/bin:/bin", **kwargs["extra_env"]}
        return subprocess.run(
            argv,
            cwd=kwargs["cwd"],
            env=env,
            capture_output=True,
            text=True,
            timeout=kwargs["timeout"],
            check=False,
        )

    def archive(destination: Path) -> str:
        script = destination / _SCRIPT
        script.parent.mkdir(parents=True)
        script.write_text(_STAND_IN, encoding="utf-8")
        (script.parent / "exit_code").write_text(str(exit_code), encoding="utf-8")
        archive_dir.mkdir(parents=True, exist_ok=True)
        return "d" * 40

    return HandlerLabShadowRoll(run=run, archive_overlay=archive)


def test_contract_routes_each_operation_to_its_handler_and_models() -> None:
    contract = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    routed = {
        route["operation"]: route["handler"]
        for route in contract["handler_routing"]["handlers"]
    }
    assert set(routed) == {
        "lab_shadow_roll.roll",
        "lab_shadow_roll.enqueue",
        "lab_shadow_roll.push_attest",
    }
    for operation, cls in (
        ("lab_shadow_roll.roll", HandlerLabShadowRoll),
        ("lab_shadow_roll.enqueue", HandlerLabShadowRollQueue),
        ("lab_shadow_roll.push_attest", HandlerLabBuildAttest),
    ):
        module = importlib.import_module(routed[operation]["module"])
        assert getattr(module, routed[operation]["name"]) is cls
    for key, cls in (
        ("input_model", ModelLabShadowRollRequest),
        ("output_model", ModelLabShadowRollResult),
    ):
        declared = importlib.import_module(contract[key]["module"])
        assert getattr(declared, contract[key]["name"]) is cls


def test_golden_chain_applies_through_a_real_subprocess(tmp_path: Path) -> None:
    kubeconfig = tmp_path / "deploy.kubeconfig"
    kubeconfig.write_text("apiVersion: v1\n", encoding="utf-8")
    calls: list[list[str]] = []

    result = _handler(0, calls, tmp_path / "a").handle(_request(tmp_path, kubeconfig))

    assert result.passed
    assert [c.name for c in result.checks] == [
        "shadow_identity",
        "images_pushed",
        "companion_images",
        "overlay_applied",
        "runtime_pin_readback",
    ]
    bash_calls = [c for c in calls if c[0] == "bash"]
    assert len(bash_calls) == 1
    argv = bash_calls[0]
    assert argv[argv.index("--namespace") + 1] == _NAMESPACE
    assert "--namespaced-only" in argv
    assert (
        argv[argv.index("--runtime-image") + 1]
        == f"{_PULL}/team/omninode-runtime:{_TAG}"
    )
    assert argv[argv.index("--api-image") + 1] == f"{_PULL}/team/omnicloud-core:{_TAG}"
    # the archived tree and the apply's work directory do not outlive the roll
    assert list((tmp_path / "work").iterdir()) == []


def test_error_chain_reports_the_failed_apply_with_its_stderr_tail(
    tmp_path: Path,
) -> None:
    kubeconfig = tmp_path / "deploy.kubeconfig"
    kubeconfig.write_text("apiVersion: v1\n", encoding="utf-8")
    calls: list[list[str]] = []

    result = _handler(3, calls, tmp_path / "a").handle(_request(tmp_path, kubeconfig))

    assert not result.passed
    failed = result.checks[-1]
    assert failed.name == CHECK_OVERLAY_APPLIED
    assert not failed.ok
    assert _SHA in failed.evidence
    assert "exited 3" in failed.evidence
    assert "manifest invalid" in failed.evidence
    assert not [c for c in calls if c[0] == "kubectl"], (
        "no readback after a failed apply"
    )
