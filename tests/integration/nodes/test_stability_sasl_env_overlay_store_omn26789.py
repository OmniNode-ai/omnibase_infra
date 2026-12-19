# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26789: the real renderer process addresses the store from the overlay home.

Runs ``runtime_stability_sasl_env.py`` as the refresh script does, in a child process, with
an operator env that holds only the store identity and no overlay home. The render must refuse
by naming the missing store address and print no export on stdout.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[3]
RENDERER = (
    ROOT
    / "src"
    / "omnibase_infra"
    / "nodes"
    / "node_setup_local_provision_effect"
    / "runtime_stability_sasl_env.py"
)


def test_renderer_process_without_an_overlay_home_names_the_missing_address(
    tmp_path: Path,
) -> None:
    compose = next(
        path
        for path in sorted((ROOT / "docker").glob("docker-compose.stability*.yml"))
        if "omninode-runtime" in path.read_text("utf-8")
    )
    operator_env = tmp_path / "operator.env"
    operator_env.write_text(
        "INFISICAL_CLIENT_ID=a\nINFISICAL_CLIENT_SECRET=b\n", encoding="utf-8"
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "DEPLOY_AGENT_OVERLAY_HOME_CLONE"
        and not key.startswith("STABILITY_TEST_SASL_STORE_")
    }
    done = subprocess.run(
        [sys.executable, str(RENDERER), str(compose), str(operator_env), "execute"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 1
    assert "STABILITY_TEST_SASL_STORE_HOST" in done.stderr
    assert "export " not in done.stdout
