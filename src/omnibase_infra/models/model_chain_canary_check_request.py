# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to run the end-to-end chain canary check (OMN-26963)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelChainCanaryCheckRequest(BaseModel):
    """The ``chain_canary`` skill's arguments, or a recorded receipt to grade.

    A ``replay_path`` grades one recorded receipt envelope; without one the skill
    the chain-canary workflow runs is invoked with the flags below. Every
    endpoint and DSN variable name comes from the deployment's store settings,
    never from this repository; an empty flag is left off the command.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    replay_path: str = ""
    probe_url: str = ""
    tenant: str = ""
    task_type: str = ""
    budget_ms: int = 0
    terminal_bootstrap_servers: str = ""
    quarantine_bootstrap_servers: str = ""
    projection_dsn_env: str = ""
    ledger_dsn_env: str = ""
    expected_ledger_hops: str = ""
    deploy_agent_url: str = ""
    deploy_wait_seconds: int = 0
    timeout_seconds: float = Field(
        description="Seconds the canary process may run; the schedule sets it."
    )
