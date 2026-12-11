# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""``preflight_dev_images`` refuses a dev roll onto a malformed contract route (OMN-26883).

The guard's own ``preflight_dev_images`` runs end to end. Only the ``docker compose run``
launch is replaced: the ``python -c`` payload it would hand the candidate image runs in a
real subprocess against a candidate tree, so the refusal reason is what the real script
printed, not an injected string.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from deploy_agent import executor as executor_mod

pytestmark = pytest.mark.integration

guard_mod = executor_mod.load_dev_boot_guard()

_VALID = """\
handler:
  module: omnibase_infra.handlers.handler_x
  name: HandlerX
http_routes:
  - operation: receive
    methods: [POST]
    path: /v1/thing
    auth: anonymous
"""

_OLD_DIALECT = """\
handler:
  module: omnibase_infra.handlers.handler_x
  name: HandlerX
http_route:
  method: POST
  path: /v1/thing
  authorization: bearer
"""


def _execution(candidate_root: Path) -> SimpleNamespace:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        script = argv[argv.index("-c") + 1]
        env = {**os.environ}
        env.pop("BIFROST_CONTRACT_PATH", None)
        env.pop("ONEX_ACTIVE_RUNTIME_PACKAGES", None)
        return subprocess.run(
            [sys.executable, "-c", script, str(candidate_root)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    @contextlib.contextmanager
    def no_files(_lane: object, _service: str) -> Iterator[list[str]]:
        yield []

    return SimpleNamespace(
        EnumRuntimeLane=executor_mod.EnumRuntimeLane,
        lane_config_for=executor_mod.lane_config_for,
        candidate_probe_file_args=no_files,
        IMAGE_PREFLIGHT_SCRIPT=executor_mod.IMAGE_PREFLIGHT_SCRIPT,
        _run=run,
        _compose_env=dict,
    )


def _node(root: Path, name: str, text: str) -> Path:
    path = root / name / "contract.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    return path


def test_old_dialect_candidate_refuses_the_roll_naming_the_contract(
    tmp_path: Path,
) -> None:
    bad = _node(tmp_path, "node_bad", _OLD_DIALECT)
    _node(tmp_path, "node_good", _VALID)
    with pytest.raises(guard_mod.DevBootFailedError) as refused:
        guard_mod.preflight_dev_images(
            executor_mod.EnumRuntimeLane.DEV,
            list(guard_mod.DEV_BOOT_SERVICES),
            execution=_execution(tmp_path),
        )
    assert "HTTP_ROUTE_CONTRACT" in str(refused.value)
    assert str(bad) in str(refused.value)


def test_valid_candidate_is_accepted(tmp_path: Path) -> None:
    _node(tmp_path, "node_good", _VALID)
    guard_mod.preflight_dev_images(
        executor_mod.EnumRuntimeLane.DEV,
        list(guard_mod.DEV_BOOT_SERVICES),
        execution=_execution(tmp_path),
    )
