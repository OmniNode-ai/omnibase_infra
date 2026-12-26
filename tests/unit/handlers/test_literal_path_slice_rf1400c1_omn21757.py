# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The identity file and the agent unit file are named by the caller (OMN-21757, rf1400-c1)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pytest

from omnibase_infra.handlers import util_dev_lane_branch_install_args as install_args
from omnibase_infra.handlers.c16_credential_store import (
    ProbeInputError,
    add_store_arguments,
    store_ref_from_args,
)
from omnibase_infra.handlers.store_dev_lane_install import (
    DevLaneBranchInstallRefusedError,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SLICE_PATHS = (
    "src/omnibase_infra/handlers/c16_credential_store.py",
    "src/omnibase_infra/handlers/util_dev_lane_branch_install_args.py",
)


def _check(*paths: str) -> str:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "omnibase_core.nodes.node_validation_report_write_effect.runtime_validator_run",
            "omnibase_core.validation.validator_contracts_and_di:ValidatorContractsAndDi",
            *paths,
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0 or "Validation failed" in output, output
    assert "Traceback" not in output, output
    return output


def _probe_args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_store_arguments(parser)
    return parser.parse_args(list(argv))


def _register_args(*extra: str) -> argparse.Namespace:
    return install_args.build_parser().parse_args(
        [
            "register",
            "--lane=dev",
            "--repo=omnimarket",
            "--branch=b",
            "--head=" + "a" * 40,
            "--ticket=OMN-21757",
            "--registered-by=test",
            "--service=omninode-runtime",
            "--file=/app/x.py=x.py",
            "--expires-in-hours=1",
            *extra,
        ]
    )


@pytest.mark.unit
def test_contracts_and_di_reports_no_literal_path_on_the_slice(tmp_path: Path) -> None:
    control = tmp_path / "control.py"
    control.write_text('TARGET = "/etc/onex/control.json"\n', encoding="utf-8")
    assert "literal_path" in _check(str(control))
    assert "literal_path" not in _check(*_SLICE_PATHS)


@pytest.mark.unit
def test_a_store_key_needs_a_named_identity_file() -> None:
    args = _probe_args("--credential-store-key", "STORE_KEY_NAME")
    with pytest.raises(ProbeInputError, match="--credential-identity-file"):
        store_ref_from_args(args)


@pytest.mark.unit
def test_the_named_identity_file_is_the_one_used(tmp_path: Path) -> None:
    identity = str(tmp_path / "identity.env")
    ref = store_ref_from_args(
        _probe_args(
            "--credential-store-key",
            "STORE_KEY_NAME",
            "--credential-identity-file",
            identity,
        )
    )
    assert ref is not None
    assert ref.identity_file == identity


@pytest.mark.unit
def test_no_store_key_needs_no_identity_file() -> None:
    assert store_ref_from_args(_probe_args()) is None


@pytest.mark.unit
def test_register_refuses_when_neither_env_nor_unit_file_is_named() -> None:
    with pytest.raises(DevLaneBranchInstallRefusedError, match="--agent-unit-file"):
        install_args.register_state_dir(_register_args(), {})


@pytest.mark.unit
def test_register_reads_the_state_dir_from_the_named_unit_file(tmp_path: Path) -> None:
    unit = tmp_path / "agent.service"
    unit.write_text(
        f"Environment=DEPLOY_AGENT_STATE_DIR={tmp_path}\n", encoding="utf-8"
    )
    args = _register_args(f"--agent-unit-file={unit}")
    assert install_args.register_state_dir(args, {}) == tmp_path
