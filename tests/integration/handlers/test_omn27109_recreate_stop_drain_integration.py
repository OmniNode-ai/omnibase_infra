# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27109 AC4: the contract-declared drain read over a real process boundary.

The handler is loaded from the node contract on disk and run through the deploy
agent's own command runner. A ``docker`` executable on ``PATH`` stands in for the
daemon: it checks the ``exec`` shape and prints what the runtime would.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

import omnibase_infra

pytestmark = pytest.mark.integration

_CONTRACT = (
    Path(omnibase_infra.__file__).parent
    / "nodes"
    / "node_dev_roll_events_effect"
    / "contract.yaml"
)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [("drain_seconds=240.0", 240.0), ("drain_seconds=", None)],
    ids=["stored-bound", "no-record"],
)
def test_the_declared_handler_reads_the_bound_from_the_running_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    printed: str,
    expected: float | None,
) -> None:
    routing = yaml.safe_load(_CONTRACT.read_text())["handler_routing"]["handlers"]
    (entry,) = [e for e in routing if e["operation"] == "dev_roll.recreate_stop_drain"]
    handler_class = getattr(
        importlib.import_module(entry["handler"]["module"]), entry["handler"]["name"]
    )
    request_class = getattr(
        importlib.import_module(entry["event_model"]["module"]),
        entry["event_model"]["name"],
    )
    calls = tmp_path / "calls"
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f'echo "$1 $3 $4" >> "{calls}"\n'
        '[ "$1" = exec ] || exit 1\n'
        f"echo '{printed}'\n"
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")

    result = handler_class().handle(request_class(lane="dev"))

    assert result.drain_seconds == expected
    assert calls.read_text() == "exec python -c\n"
