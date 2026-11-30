# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The stability renderer reads its store location from a real overlay home clone (OMN-26789).

Runs the real ``git show`` against a real repository whose ``origin/main`` ref holds a
``runtime_lane_env`` overlay, with no operator env file in play.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_stability_sasl_env as renderer,
)

pytestmark = pytest.mark.integration

_LANE = "stability"
_LOCATION = {
    "STABILITY_TEST_SASL_STORE_HOST": "https://store.example.invalid",
    "STABILITY_TEST_SASL_STORE_PROJECT_ID": "00000000-0000-0000-0000-000000000001",
    "STABILITY_TEST_SASL_STORE_ENVIRONMENT": "dev",
    "STABILITY_TEST_SASL_STORE_PATH": "/stability",
}
_OVERLAY_PATH = renderer._declared_overlay_home()["overlay_path"]


def _git(clone: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(clone), *args],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(os.environ),
    )


def _overlay_text(env: dict[str, str]) -> str:
    lines = ["lanes:", f"  {_LANE}:", "    env:"]
    lines += [f'      {name}: "{value}"' for name, value in env.items()]
    return "\n".join(lines) + "\n"


def _overlay_home(tmp_path: Path, env: dict[str, str]) -> Path:
    clone = tmp_path / "overlay-home"
    (clone / _OVERLAY_PATH).parent.mkdir(parents=True)
    (clone / _OVERLAY_PATH).write_text(_overlay_text(env), encoding="utf-8")
    _git(tmp_path, "init", "-q", str(clone))
    _git(clone, "add", _OVERLAY_PATH)
    _git(
        clone,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-q",
        "-m",
        "overlay",
    )
    _git(clone, "update-ref", "refs/remotes/origin/main", "HEAD")
    return clone


def test_location_is_read_from_the_clone_ref_through_a_real_git_show(
    tmp_path: Path,
) -> None:
    clone = _overlay_home(tmp_path, _LOCATION)
    home = renderer._declared_overlay_home()
    environ = {home["clone_env"]: str(clone)}
    assert renderer.read_store_location(environ, _LANE) == _LOCATION


def test_location_missing_a_name_is_refused_by_name_never_by_value(
    tmp_path: Path,
) -> None:
    partial = {
        k: v for k, v in _LOCATION.items() if k != "STABILITY_TEST_SASL_STORE_PATH"
    }
    clone = _overlay_home(tmp_path, partial)
    home = renderer._declared_overlay_home()
    with pytest.raises(RuntimeError) as raised:
        renderer.read_store_location({home["clone_env"]: str(clone)}, _LANE)
    assert "STABILITY_TEST_SASL_STORE_PATH" in str(raised.value)
    assert "store.example.invalid" not in str(raised.value)
