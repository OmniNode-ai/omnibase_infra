# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration proof (OMN-26152): the run-step topic read parses installed contracts once.

The real handler reads this repository's real node contracts as the runtime's
ingress routes name them; a second delegation dispatch must parse none of them.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import omnibase_infra
from omnibase_infra.handlers.handler_delegation_dispatch_terminal import (
    _declared_run_step_event,
    _run_step_topic,
)
from omnibase_infra.runtime.runtime_local_ingress import (
    ModelRuntimeLocalIngressRoute,
)


@pytest.mark.integration
def test_second_dispatch_over_the_real_contracts_parses_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package_root = Path(omnibase_infra.__file__).parent
    contracts = sorted(str(p) for p in package_root.rglob("contract.yaml"))
    assert len(contracts) > 50
    routes = {
        f"r{index}": ModelRuntimeLocalIngressRoute(
            node_name=f"node_n{index}",
            contract_name=f"n{index}",
            command_topic=f"onex.cmd.omnibase_infra.n{index}.v1",
            event_type=f"omnibase_infra.n{index}",
            terminal_event=f"onex.evt.omnibase_infra.n{index}-completed.v1",
            terminal_events=(f"onex.evt.omnibase_infra.n{index}-completed.v1",),
            contract_path=path,
            package_name="omnibase_infra",
        )
        for index, path in enumerate(contracts)
    }
    _declared_run_step_event.cache_clear()
    reads = 0
    real_load = yaml.safe_load

    def counting_load(stream: str) -> object:
        nonlocal reads
        reads += 1
        return real_load(stream)

    monkeypatch.setattr(yaml, "safe_load", counting_load)

    _run_step_topic(routes, "omnibase_infra")
    first_pass = reads
    assert first_pass == len(contracts)
    _run_step_topic(routes, "omnibase_infra")
    assert reads == first_pass
