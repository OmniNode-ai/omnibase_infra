# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The verifier can start the pinned pre-commit CLI from the runtime image."""

from __future__ import annotations

import re
from pathlib import Path

from packaging.version import Version

DOCKERFILE = Path(__file__).resolve().parents[2] / "docker" / "Dockerfile.runtime"


def test_runtime_image_has_pre_commit_on_path() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    runtime = dockerfile.split(" AS runtime\n", 1)[1].split("\nFROM ", 1)[0]
    runtime = runtime.replace("\\\n", "")

    install = re.search(
        r"^RUN .*UV_TOOL_BIN_DIR=/usr/local/bin +uv tool install "
        r"(?:\S+ )*pre-commit==(\d+\.\d+\.\d+)$",
        runtime,
        re.MULTILINE,
    )
    assert install, "The runtime stage must install an exact pre-commit pin on PATH"
    assert Version("4.3") <= Version(install[1]) < Version("5")

    # The build must resolve the bare command as the non-root runtime user.
    assert "\nRUN gosu omniinfra pre-commit --version\n" in runtime[install.end() :]
