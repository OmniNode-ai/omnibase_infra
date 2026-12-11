# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime image carries no bundled npm (OMN-15796).

npm ships its own copy of node-tar under /usr/lib/node_modules/npm. Trivy flags
that copy (HIGH, fixed 8.0.0) and the pack-over-bundle patch loop only chases
one CVE at a time. Nothing at runtime needs npm: codex and claude are installed
as global packages at build time and run on node alone. The image therefore
deletes npm after the CLI install instead of patching its bundle.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_DOCKERFILE = Path(__file__).resolve().parents[2] / "docker" / "Dockerfile.runtime"


def _code() -> str:
    raw = _DOCKERFILE.read_text(encoding="utf-8")
    code = "\n".join(
        line for line in raw.splitlines() if not line.lstrip().startswith("#")
    )
    return re.sub(r"\\\n\s*", " ", code)


@pytest.mark.unit
def test_no_pack_over_npm_bundle() -> None:
    code = _code()
    assert "npm pack" not in code
    assert "npm install -g npm@" not in code


@pytest.mark.unit
def test_npm_removed_after_cli_install() -> None:
    code = _code()
    install = code.index("@anthropic-ai/claude-code@")
    removal = code.index("rm -rf /usr/lib/node_modules/npm")
    assert removal > install
    assert "/usr/bin/npm" in code[removal:]
    assert "/usr/bin/npx" in code[removal:]


@pytest.mark.unit
def test_build_asserts_npm_gone_and_clis_present() -> None:
    code = _code()
    assert "test ! -e /usr/lib/node_modules/npm" in code
    assert "which codex" in code and "which claude" in code
