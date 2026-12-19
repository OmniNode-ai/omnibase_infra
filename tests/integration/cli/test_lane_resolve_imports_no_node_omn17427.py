# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427: a lane resolve through the installed package, in a fresh interpreter, loads no
node machinery and still answers the lane's broker.

The reader's own call (omnimarket point_read_adapters.resolve_bus_session_config) runs end to
end against a real lane declaration on disk: the config root, the YAML parse and the binding.
A work-ledger point read from a runtime pod spent 4.2 to 4.4 s of its 4.4 to 5.6 s here before
the node_chain_canary_effect package exported its node lazily.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

#: Modules a lane resolve must not load: the node class and the core node framework.
_NODE_MACHINERY = (
    "omnibase_infra.nodes.node_chain_canary_effect.node",
    "omnibase_core.nodes.node_effect",
    "omnibase_core.infrastructure",
)

_LANES = """\
default: inmemory
lanes:
  dev:
    broker: "broker.invalid:9092"
    security_protocol: PLAINTEXT
"""


def _loaded_after(code: str, env: dict[str, str] | None = None) -> dict[str, object]:
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=None if env is None else {**os.environ, **env},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    out = done.stdout
    result: dict[str, object] = json.loads(out.strip().splitlines()[-1])
    return result


def test_lane_resolve_loads_no_node_machinery(tmp_path: Path) -> None:
    (tmp_path / "config" / "lab").mkdir(parents=True)
    (tmp_path / "config" / "lab" / "ci_bus_lanes.yaml").write_text(
        _LANES, encoding="utf-8"
    )
    # The reader's call (omnimarket point_read_adapters.resolve_bus_session_config):
    # the lane, the process environment, the config root it names.
    code = f"""
import json, sys
from omnibase_infra.cli.delegate_lane_credentials import resolve_lane_binding
selection, _ = resolve_lane_binding("dev", environ={{"OMNI_HOME": {str(tmp_path)!r}}})
print(json.dumps({{
    "broker": selection.bootstrap_servers,
    "loaded": [m for m in {list(_NODE_MACHINERY)!r} if m in sys.modules],
}}))
"""
    result = _loaded_after(code, {"ONEX_WORKSPACE_CONFIG_ROOT": str(tmp_path)})
    assert result["broker"] == "broker.invalid:9092"
    assert result["loaded"] == []
