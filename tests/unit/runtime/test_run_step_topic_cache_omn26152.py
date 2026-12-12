# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26152: the run-step topic read holds the GIL only once per contract version.

The recorded profile of the saturated dev runtime
(``tests/fixtures/omn26152/runtime_gil_profile_20261211T1840Z.json``) puts 11.3% of
the samples that held the GIL in ``_run_step_topic``: it read every installed
contract of the engine's package with ``yaml.safe_load`` on every delegation
dispatch because the per-file cache held fewer entries than the package has
contracts, so a full pass over the contracts evicted each entry before its next use.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.handler_delegation_dispatch_terminal import (
    _declared_run_step_event,
    _run_step_topic,
)
from omnibase_infra.runtime.runtime_local_ingress import (
    ModelRuntimeLocalIngressRoute,
)

pytestmark = pytest.mark.unit

_FIXTURE = (
    Path(__file__).parents[2]
    / "fixtures"
    / "omn26152"
    / "runtime_gil_profile_20261211T1840Z.json"
)
_TOPIC = "onex.evt.omnimarket.delegation-run-step.v1"
_CONTRACTS = 900


def _route(index: int, contract_path: str) -> ModelRuntimeLocalIngressRoute:
    return ModelRuntimeLocalIngressRoute(
        node_name=f"node_n{index}",
        contract_name=f"n{index}",
        command_topic=f"onex.cmd.omnimarket.n{index}.v1",
        event_type=f"omnimarket.n{index}",
        terminal_event=f"onex.evt.omnimarket.n{index}-completed.v1",
        terminal_events=(f"onex.evt.omnimarket.n{index}-completed.v1",),
        contract_path=contract_path,
        package_name="omnimarket",
    )


def test_the_recorded_profile_names_the_run_step_read() -> None:
    profile = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    holder = next(h for h in profile["holders"] if "_run_step_topic" in h["holder"])
    assert holder["samples"] / profile["gil_samples"] > 0.10


def test_a_second_pass_over_more_contracts_than_the_old_cache_held_reads_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    routes: dict[str, ModelRuntimeLocalIngressRoute] = {}
    for index in range(_CONTRACTS):
        contract = tmp_path / f"n{index}" / "contract.yaml"
        contract.parent.mkdir()
        declared = (
            f"runtime_dispatch:\n  run_step_event: {_TOPIC}\n" if index == 0 else ""
        )
        contract.write_text(f"name: n{index}\n{declared}", encoding="utf-8")
        routes[f"r{index}"] = _route(index, str(contract))
    _declared_run_step_event.cache_clear()

    reads = 0
    real_load = yaml.safe_load

    def counting_load(stream: str) -> object:
        nonlocal reads
        reads += 1
        return real_load(stream)

    monkeypatch.setattr(yaml, "safe_load", counting_load)

    assert _run_step_topic(routes, "omnimarket") == _TOPIC
    first_pass = reads
    assert first_pass == _CONTRACTS
    assert _run_step_topic(routes, "omnimarket") == _TOPIC
    assert reads == first_pass
