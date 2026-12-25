# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-22392: the deploy agent has no gateway-deploy phase.

Nothing read in the lab needs the Docker gateway forwarder, and every dev
instance had the phase turned off (OMN-21588), so the deploy agent no longer
carries it. The lane flag mechanism stays for the phases that remain.
"""

from __future__ import annotations

import importlib.util
from typing import get_args

import pytest
from deploy_agent.events import EnumRuntimeLane, Scope, services_for_scope
from deploy_agent.executor import (
    DEFAULT_DEV_INSTANCE,
    DEV_INSTANCE_LANE_CONFIGS,
    DeployExecutor,
    EnumInstancePhase,
    lane_with_phases_off,
)
from deploy_agent.routing import (
    AGENT_CLONE_ROOT,
    ModelLaneFlags,
    PhaseName,
    RoutingTableError,
    lane_flags_for_instance,
    parse_lane_flags,
)

pytestmark = pytest.mark.unit

FORWARDER = "gateway-forwarder"
PHASES = {"lab-overlay", "onex-api-pin", "infisical-seed"}


def _table(block: str) -> str:
    return f"default_instance: x\ninstances:\n  x:\n    flags:\n      {block}\n"


class TestThereIsNoGatewayDeployPhase:
    def test_the_executor_phases_and_the_table_literal_omit_it(self) -> None:
        assert {p.value for p in EnumInstancePhase} == PHASES
        assert set(get_args(PhaseName)) == PHASES

    def test_the_executor_has_no_gateway_step_or_budget_module(self) -> None:
        assert not hasattr(DeployExecutor, "_deploy_gateway_lane")
        assert importlib.util.find_spec("deploy_agent.gateway_budget") is None

    @pytest.mark.parametrize("scope", list(Scope))
    def test_no_dev_scope_names_the_forwarder(self, scope: Scope) -> None:
        assert FORWARDER not in services_for_scope(scope, lane=EnumRuntimeLane.DEV)

    def test_no_instance_carries_a_gateway_service_entry(self) -> None:
        for name, config in DEV_INSTANCE_LANE_CONFIGS.items():
            assert FORWARDER not in config.disabled_services, name

    def test_a_table_naming_the_phase_is_refused(self) -> None:
        with pytest.raises(RoutingTableError, match="gateway-deploy"):
            parse_lane_flags(_table("disabled_phases: [gateway-deploy]"))

    def test_the_shipped_default_instance_turns_no_phase_off(self) -> None:
        flags = lane_flags_for_instance(AGENT_CLONE_ROOT, DEFAULT_DEV_INSTANCE)
        assert flags.disabled_phases == ()
        assert DEV_INSTANCE_LANE_CONFIGS[DEFAULT_DEV_INSTANCE].disabled_phases == (
            frozenset()
        )


class TestTheLaneFlagMechanismStays:
    def test_the_flag_unions_with_the_phases_a_composition_already_has(self) -> None:
        base = DEV_INSTANCE_LANE_CONFIGS[DEFAULT_DEV_INSTANCE].model_copy(
            update={"disabled_phases": frozenset({EnumInstancePhase.LAB_OVERLAY})}
        )
        merged = lane_with_phases_off(base, ("onex-api-pin",))
        assert merged.disabled_phases == frozenset(
            {EnumInstancePhase.LAB_OVERLAY, EnumInstancePhase.ONEX_API_PIN}
        )
        assert merged.disabled_services == base.disabled_services

    def test_an_unknown_phase_refuses_the_table(self) -> None:
        with pytest.raises(RoutingTableError, match="not-a-phase"):
            parse_lane_flags(_table("disabled_phases: [not-a-phase]"))

    def test_an_unknown_flag_key_refuses_the_table(self) -> None:
        with pytest.raises(RoutingTableError):
            parse_lane_flags(_table("disabled_phase: [lab-overlay]"))

    def test_the_flag_is_a_typed_tuple(self) -> None:
        flags = ModelLaneFlags(disabled_phases=("lab-overlay",))
        assert flags.disabled_phases == ("lab-overlay",)
        assert ModelLaneFlags().disabled_phases == ()
