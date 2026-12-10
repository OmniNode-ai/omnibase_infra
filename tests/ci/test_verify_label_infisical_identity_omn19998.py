# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-19998 -- every `omnibase-verify` runner passes the stability identity names.

The chain canary job runs on the `omnibase-verify` label
(``vars.LAB_PROBE_RUNS_ON_JSON``). It reads the stability lane's secret store
through the four ``INFISICAL_*`` names, so a job that lands on a verify runner
that does not pass them has no stability identity. Names only live in compose;
the values come from the host's deployed ``.env`` beside the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.ci

ROOT = Path(__file__).resolve().parents[2]
VERIFY_LABEL = "omnibase-verify"
IDENTITY_NAMES = (
    "INFISICAL_ADDR",
    "INFISICAL_PROJECT_ID",
    "INFISICAL_CLIENT_ID",
    "INFISICAL_CLIENT_SECRET",
)


def _verify_services() -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for path in sorted((ROOT / "docker").glob("docker-compose.runners*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for name, service in (data.get("services") or {}).items():
            env = service.get("environment") or {}
            if VERIFY_LABEL in str(env.get("RUNNER_LABELS", "")).split(","):
                found[f"{path.name}:{name}"] = env
    return found


def test_every_verify_runner_is_found() -> None:
    """Positive control: the scan sees every declared verify runner."""
    assert len(_verify_services()) == 7


def test_every_verify_runner_passes_the_four_identity_names() -> None:
    missing = {
        name: [n for n in IDENTITY_NAMES if n not in env]
        for name, env in _verify_services().items()
        if any(n not in env for n in IDENTITY_NAMES)
    }
    assert not missing, missing
