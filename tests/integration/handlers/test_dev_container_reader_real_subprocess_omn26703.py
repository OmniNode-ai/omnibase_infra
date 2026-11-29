# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev container reader runs a real ``docker`` executable and skips a stray container (OMN-26703).

No injected runner: ``read_container`` launches ``docker`` through the real subprocess
machinery against an executable on ``PATH`` that applies the ``--filter label=k=v``
arguments it receives, as docker does.
"""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from omnibase_infra.nodes.node_dev_roll_events_effect import runtime_dev_roll_events

pytestmark = pytest.mark.integration

_PROJECT = "omnibase-infra"
_SERVICE = "omninode-runtime"

_SHIM = r"""#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
base = {
    "com.docker.compose.project": "omnibase-infra",
    "com.docker.compose.service": "omninode-runtime",
}
containers = {"stray": dict(base), "real": {**base, "com.docker.compose.oneoff": "False"}}
if args[:2] == ["ps", "-aq"]:
    wanted = [
        tuple(args[i + 1].removeprefix("label=").split("=", 1))
        for i, a in enumerate(args)
        if a == "--filter"
    ]
    print("\n".join(c for c, l in containers.items() if all(l.get(k) == v for k, v in wanted)))
elif args[:2] == ["image", "inspect"]:
    print("9f77818ea0c96bc05ecffcbbfb621204bed0e6fa")
elif args[:1] == ["inspect"]:
    print(json.dumps([{
        "Name": "/omninode-runtime", "Id": "c" * 64, "RestartCount": 0,
        "Image": "sha256:" + "a" * 64,
        "Config": {"Image": "omnibase-infra-omninode-runtime"},
        "State": {"StartedAt": "2026-11-29T14:15:07.593263565Z", "ExitCode": 0,
                  "Health": {"Status": "healthy", "Log": []}},
    }]))
else:
    sys.exit(2)
"""


def test_real_docker_executable_stray_container_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim = tmp_path / "docker"
    shim.write_text(_SHIM)
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    reading = runtime_dev_roll_events.read_container(_PROJECT, _SERVICE)
    assert reading is not None
    assert reading.container == "omninode-runtime"
    assert reading.health_status == "healthy"
