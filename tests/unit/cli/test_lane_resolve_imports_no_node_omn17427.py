# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427: resolving a lane's broker imports no node machinery.

A work-ledger point read from a runtime pod spent 4.2 to 4.4 s of its 4.4 to 5.6 s in
``resolve_lane_binding`` (measured 2026-12-18 in a runtime pod): the bus
round trip itself, publish to reply consumed, was 22 to 101 ms. The lane declaration
reader ``load_lane_transport`` lives in ``node_chain_canary_effect``, whose package
``__init__`` imported the node class and with it ``omnibase_core.nodes.node_effect``
(the container, fastapi, redis and dependency_injector), only to parse one YAML file.
The package now exports its node lazily, so a lane resolve loads none of it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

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


def test_lane_transport_import_loads_no_node_machinery() -> None:
    code = f"""
import json, sys
import omnibase_infra.nodes.node_chain_canary_effect.lane_transport
print(json.dumps({{"loaded": [m for m in {list(_NODE_MACHINERY)!r} if m in sys.modules]}}))
"""
    assert _loaded_after(code)["loaded"] == []


def test_the_node_class_is_still_exported_by_its_package() -> None:
    from omnibase_infra.nodes.node_chain_canary_effect import NodeChainCanaryEffect
    from omnibase_infra.nodes.node_chain_canary_effect.node import (
        NodeChainCanaryEffect as Direct,
    )

    assert NodeChainCanaryEffect is Direct
