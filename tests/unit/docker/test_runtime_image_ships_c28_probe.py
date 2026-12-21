# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime image carries the C28 probe the consumer node runs (OMN-28024).

``node_c28_consumer_flow_effect`` runs ``scripts/ci/c28_consumer_flow_probe.py`` from the
image's working directory. The runtime stage copied no ``scripts/ci`` directory, so on the
lab dev bus every tick read could_not_run with "can't open file". This test holds the COPY,
that its source exists, and that the handler's default script path resolves to the copy.

Ticket: OMN-28024
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from omnibase_infra.models.model_c28_consumer_flow_request import (
    ModelC28ConsumerFlowRequest,
)

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]
_DOCKERFILE = _REPO / "docker" / "Dockerfile.runtime"
_WORKDIR = "/app"


def _copies() -> dict[str, str]:
    """Source to destination of every single-file COPY of the runtime Dockerfile."""
    text = _DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    found: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"^COPY\s+(?:--\S+\s+)*(\S+)\s+(\S+)\s*$", line.strip())
        if match:
            found[match.group(1)] = match.group(2)
    return found


def test_the_image_copies_the_probe_script_to_the_path_the_handler_runs() -> None:
    script = ModelC28ConsumerFlowRequest(timeout_seconds=1.0).probe_script

    destination = _copies().get(script)

    assert destination == f"{_WORKDIR}/{script}"


def test_the_copied_source_exists_and_the_image_does_not_ignore_it() -> None:
    assert (_REPO / "scripts/ci/c28_consumer_flow_probe.py").is_file()
    ignore = _REPO / ".dockerignore"
    if ignore.exists():
        patterns = [
            p.strip()
            for p in ignore.read_text(encoding="utf-8").splitlines()
            if p.strip()
        ]
        assert "scripts" not in patterns
        assert "scripts/ci" not in patterns
        assert "scripts/**" not in patterns
