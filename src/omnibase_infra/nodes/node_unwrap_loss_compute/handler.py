# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler of node_unwrap_loss_compute (OMN-28674)."""

from __future__ import annotations

from omnibase_infra.enums.enum_handler_type import EnumHandlerType
from omnibase_infra.enums.enum_handler_type_category import EnumHandlerTypeCategory
from omnibase_infra.enums.enum_unwrap_loss_verdict import EnumUnwrapLossVerdict
from omnibase_infra.models.dispatch.model_unwrap_loss_compute_request import (
    ModelUnwrapLossComputeRequest,
)
from omnibase_infra.models.dispatch.model_unwrap_loss_compute_result import (
    ModelUnwrapLossComputeResult,
)
from omnibase_infra.models.dispatch.model_unwrap_loss_level import ModelUnwrapLossLevel


class NodeUnwrapLossCompute:
    """Handler of the node."""

    @property
    def handler_type(self) -> EnumHandlerType:
        """This is a compute handler of one node."""
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Pure judgement: the same request gives the same answer."""
        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self,
        request: ModelUnwrapLossComputeRequest,
    ) -> ModelUnwrapLossComputeResult:
        judge_level_value = judge_level(
            outer_keys=request.outer_keys,
            inner_keys=request.inner_keys,
            envelope_field_names=request.envelope_field_names,
            wrapper_keys=request.wrapper_keys,
            marker_keys=request.marker_keys,
            registered_wire_keys=request.registered_wire_keys,
        )
        return ModelUnwrapLossComputeResult(
            judge_level=judge_level_value,
        )


def judge_level(
    outer_keys: frozenset[str],
    inner_keys: frozenset[str],
    envelope_field_names: frozenset[str],
    wrapper_keys: frozenset[str],
    marker_keys: frozenset[str],
    registered_wire_keys: frozenset[str] | None,
) -> ModelUnwrapLossLevel:
    """Say which keys of one peeled level would be lost. Names only, never values.

    outer_keys are the keys of the outer level without "payload"; inner_keys those of its
    immediate inner mapping. A key is transport when it is an envelope field, a declared
    wrapper key or a marker key. A key that is also a registered wire key is transport only
    when the inner mapping carries it too, else it is a domain key lost. A registered wire key
    that is no transport name and stands outside is a domain key lost. Every other key is
    unknown. The verdict is the first that holds of domain field lost, unknown field lost,
    nothing lost. registered_wire_keys is None when no model is registered.
    """
    transport_names = envelope_field_names | wrapper_keys | marker_keys

    transport_keys: set[str] = set()
    domain_keys_lost: set[str] = set()
    unknown_keys: set[str] = set()

    for key in outer_keys:
        is_registered = registered_wire_keys is not None and key in registered_wire_keys
        if key in transport_names:
            if is_registered and key not in inner_keys:
                domain_keys_lost.add(key)
            else:
                transport_keys.add(key)
        elif is_registered:
            domain_keys_lost.add(key)
        else:
            unknown_keys.add(key)

    if domain_keys_lost:
        verdict = EnumUnwrapLossVerdict.DOMAIN_FIELD_LOST
    elif unknown_keys:
        verdict = EnumUnwrapLossVerdict.UNKNOWN_FIELD_LOST
    else:
        verdict = EnumUnwrapLossVerdict.NOTHING_LOST

    return ModelUnwrapLossLevel(
        transport_keys=frozenset(transport_keys),
        domain_keys_lost=frozenset(domain_keys_lost),
        unknown_keys=frozenset(unknown_keys),
        verdict=verdict,
    )


__all__ = ["NodeUnwrapLossCompute"]
