# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A lane's bindings, its unified-pool capacities and the limit between them.

A llama.cpp server under ``--kv-unified --parallel N`` shares one token pool
between its N slots, so a binding's ``max_tokens`` must fit in ``pool / N``
beside the prompt headroom (OMN-20490). ``ModelBifrostLaneOverlay`` extends
this model, so an overlay that breaks the limit does not load.
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from omnibase_infra.models.delegation.model_bifrost_lane_endpoint_capacity import (
    ModelBifrostLaneEndpointCapacity,
)
from omnibase_infra.runtime.models.model_bifrost_lane_backend_binding import (
    ModelBifrostLaneBackendBinding,
)


class ModelBifrostLanePoolBindings(BaseModel):
    """The bindings of one lane and the pool capacities they are held to."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    lane: str = Field(min_length=1)
    backends: tuple[ModelBifrostLaneBackendBinding, ...]
    #: The token capacity of each unified-pool endpoint this lane binds a
    #: backend to. The renderer does not write it into the rendered contract.
    endpoint_capacity: tuple[ModelBifrostLaneEndpointCapacity, ...] = ()

    @model_validator(mode="after")
    def _validate_pool_shares(self) -> Self:
        """Hold each ``max_tokens`` to its endpoint's share.

        Dark bindings are held too, so re-lighting one is safe.
        """
        for capacity in self.endpoint_capacity:
            for binding in self.backends:
                if (
                    capacity.serves(binding.endpoint_url)
                    and binding.max_tokens > capacity.max_output_tokens
                ):
                    raise ValueError(
                        f"lane {self.lane!r}: backend {binding.backend_key!r} on "
                        f"{capacity.endpoint} asks for "
                        f"max_tokens={binding.max_tokens}, over the "
                        f"{capacity.max_output_tokens} left of its per-slot share "
                        f"({capacity.pool_tokens} pool tokens / "
                        f"{capacity.parallel_slots} slots) after "
                        "prompt_headroom_tokens="
                        f"{capacity.prompt_headroom_tokens}"
                    )
        return self


__all__ = ["ModelBifrostLanePoolBindings"]
