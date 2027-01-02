# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What one deploy-agent self-check saw (OMN-26494)."""

from pydantic import BaseModel, ConfigDict


class ModelDevAgentSelfCheckResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Each tick that raised, with its traceback.
    failures: dict[str, str]
    #: The requester of every recreate the dry-run window announced, in order.
    announced: tuple[str, ...]
    #: How many jobs the ticks handed to the (dry) job path.
    dispatched: int
    #: The work each tick reached that is not a job, in order, against its stand-in.
    effects: tuple[str, ...]
    #: 1 when a tick raised, else 0: what the self-check process exits with.
    exit_code: int
