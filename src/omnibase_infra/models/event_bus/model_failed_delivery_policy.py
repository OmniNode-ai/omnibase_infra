# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A contract's answer to "may a failed delivery be repeated?" (OMN-19260).

The bus can deliver a record again when its handler raised, or was cancelled
because the process was stopping. That is right only for a handler whose second
run changes nothing outside, and the contract has to say so (OMN-28311). Without
a ``failed_delivery`` block the answer is derived from
``descriptor.idempotent``: only ``true`` allows another delivery, for every kind
of node, because a second run of an orchestrator sends its commands again. A
block, a TOP-LEVEL key in ``contract.yaml``, decides either way::

    failed_delivery:
      redeliver: false
      reason: A second run posts a second comment.

Such a record is dead-lettered on its first failure and is not delivered again.
The declaration does not cover a process that dies: no code runs then, so the
broker delivers the uncommitted record again. Only the node itself can make that
safe, and a node that has can say ``descriptor.idempotent: true``.

The key is read here, by a loader beside its consumer, for the reason
``model_consume_concurrency`` gives. A malformed block, or an ``idempotent``
that is not a boolean, is refused, because a statement read as absent or as true
could repeat a write.
"""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "FAILED_DELIVERY_KEY",
    "ModelFailedDeliveryPolicy",
    "load_failed_delivery_policy",
]

FAILED_DELIVERY_KEY = "failed_delivery"


class ModelFailedDeliveryPolicy(BaseModel):
    """Whether a record whose delivery failed may be delivered again."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    redeliver: bool = Field(
        default=True,
        strict=True,
        description="False: dead-letter the record on its first failure.",
    )
    reason: str = Field(
        default="",
        description="Why a second run is refused. Required for false.",
    )
    derived: bool = Field(
        default=False,
        strict=True,
        description="True: no block said it; read from descriptor.idempotent.",
    )

    @model_validator(mode="after")
    def _single_delivery_says_why(self) -> Self:
        if not self.redeliver and not self.reason.strip():
            raise ValueError(
                f"{FAILED_DELIVERY_KEY}.redeliver is false without a reason; name "
                "the outside write a second run would repeat"
            )
        return self


def load_failed_delivery_policy(contract_path: Path) -> ModelFailedDeliveryPolicy:
    """Read a node contract's answer; a second run needs the contract's word.

    A path that is not on disk gives the default (deliver again), as
    ``load_consume_concurrency`` does for the same synthetic contracts: nothing
    was read from them.

    Raises:
        ValueError: The file is not a mapping, the block is malformed, or
            ``descriptor.idempotent`` is not a boolean.
    """
    if not contract_path.exists():
        return ModelFailedDeliveryPolicy()

    from omnibase_infra.contracts.contract_yaml import read_contract_yaml

    raw = read_contract_yaml(contract_path)
    if not isinstance(raw, dict):
        raise ValueError(f"{contract_path} must contain a mapping")
    if FAILED_DELIVERY_KEY in raw:
        block = raw[FAILED_DELIVERY_KEY]
        if isinstance(block, dict) and "derived" in block:
            raise ValueError(
                f"{contract_path}: {FAILED_DELIVERY_KEY} must not set 'derived'"
            )
        return ModelFailedDeliveryPolicy.model_validate(block)

    descriptor = raw.get("descriptor")
    if not isinstance(descriptor, dict) or "idempotent" not in descriptor:
        statement = "does not say descriptor.idempotent: true"
    else:
        idempotent = descriptor["idempotent"]
        if not isinstance(idempotent, bool):
            raise ValueError(
                f"{contract_path}: descriptor.idempotent must be a boolean, "
                f"got {type(idempotent).__name__}"
            )
        if idempotent:
            return ModelFailedDeliveryPolicy(derived=True)
        statement = "says descriptor.idempotent: false"
    return ModelFailedDeliveryPolicy(
        redeliver=False,
        derived=True,
        reason=(
            f"the contract has no {FAILED_DELIVERY_KEY} block and {statement}, "
            "so a second run is not known to be safe"
        ),
    )
