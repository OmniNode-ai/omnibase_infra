# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-12965: the identity proof Dockerfile declares every variable it reads.

The proof builds need Docker and run only in the nightly suite. The guard they
slice out of ``docker/Dockerfile.runtime`` runs under ``set -eu``, so a variable
declared above the slice and not carried into the proof stops every build with
"parameter not set". This checks the same text without Docker.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.integration.docker.test_runtime_image_identity_build import (
    _write_proof_dockerfile,
)

pytestmark = pytest.mark.unit


def test_every_variable_the_proof_reads_is_declared(tmp_path: Path) -> None:
    text = _write_proof_dockerfile(tmp_path).read_text(encoding="utf-8")
    declared = set(re.findall(r"^(?:ARG|ENV)\s+([A-Z][A-Z0-9_]*)", text, re.MULTILINE))
    read = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)\}", text))

    assert read - declared == set()
