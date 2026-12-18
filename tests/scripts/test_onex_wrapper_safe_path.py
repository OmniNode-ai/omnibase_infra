# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The wrapper starts the CLI with a safe import path (OMN-27877).

``python -m`` puts the caller's folder first on ``sys.path``, so a stray file
named like a dependency (``attr.py``) in that folder ran in place of the
library and the command died before it started. The wrapper passes ``-P``
(Python 3.11+, safe path) so the caller's folder never joins ``sys.path``.

The fake dispatch interpreter here forwards the flags that precede ``-m`` to
a real interpreter that runs ``import attr``; without ``-P`` that import
finds the planted file.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.scripts.test_onex_wrapper import _Workspace

pytestmark = pytest.mark.unit

_FAKE_INTERPRETER = """#!/usr/bin/env bash
flags=()
while [[ $# -gt 0 && "$1" != "-m" ]]; do
  flags+=("$1")
  shift
done
exec "{python}" "${{flags[@]}}" -c 'import attr; print(attr.__file__)'
"""


def test_planted_attr_file_in_caller_folder_never_shadows_the_library(
    tmp_path: Path,
) -> None:
    workspace = _Workspace(tmp_path / "ws")
    # Provision the CLI marker the wrapper checks, then swap in the forwarder.
    workspace.write_entrypoint("exit 0\n")
    workspace.entrypoint.write_text(
        _FAKE_INTERPRETER.format(python=sys.executable), encoding="utf-8"
    )
    workspace.entrypoint.chmod(0o755)

    caller = tmp_path / "caller"
    caller.mkdir()
    (caller / "attr.py").write_text(
        'raise RuntimeError("planted attr.py was imported")\n', encoding="utf-8"
    )

    env = {
        **os.environ,
        "PATH": f"{workspace.shim_bin}:/usr/bin:/bin",
        "OMNIBASE_PATH": str(workspace.root),
    }
    env.pop("OMNI_HOME", None)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [str(workspace.wrapper), "ticket", "read", "OMN-1"],
        capture_output=True,
        text=True,
        env=env,
        cwd=caller,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "planted" not in result.stderr
    assert str(caller) not in result.stdout
    assert result.stdout.strip().endswith("attr/__init__.py"), result.stdout
