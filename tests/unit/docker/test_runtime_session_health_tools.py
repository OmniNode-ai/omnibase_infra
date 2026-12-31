# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runtime image tool contract for session health probes."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

DOCKERFILE = Path(__file__).resolve().parents[3] / "docker" / "Dockerfile.runtime"


def test_runtime_image_installs_session_health_probe_tools() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")

    assert "# git is required by gh and session health repo probes." in dockerfile
    assert "\n    git \\\n" in dockerfile
    # OMN-25856: the verifier's GitHub shim applies --jq filters with this binary.
    runtime_stage = dockerfile.split(" AS runtime\n", 1)[1]
    assert "\n    jq \\\n" in runtime_stage
    # OMN-25856: checks that read the process table (ps) run in the verifier.
    assert "\n    procps \\\n" in runtime_stage
    assert "COPY --from=uv-bin /uv /uvx /usr/local/bin/" in dockerfile
