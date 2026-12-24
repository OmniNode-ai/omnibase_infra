# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A contract's answer to "may a failed delivery be repeated?" (OMN-19260).

The bus delivers a record again when its handler raised, or was cancelled
because the process was stopping. That is right for a handler whose second run
changes nothing outside. A node whose second run would send a second comment,
start a second job or merge twice declares it, as a TOP-LEVEL key in its
``contract.yaml``::

    failed_delivery:
      redeliver: false
      reason: A second run posts a second comment.

Such a record is dead-lettered on its first failure and is not delivered again.
The declaration does not cover a process that dies: no code runs then, so the
broker delivers the uncommitted record again. Only the node itself can make that
safe, and a node that has should drop the declaration.

The key is read here, by a loader beside its consumer, for the reason
``model_consume_concurrency`` gives. An absent key means redeliver. A malformed
one is refused, because a declaration read as absent would repeat the write.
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
        description="What a second run would repeat outside. Required for false.",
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
    """Read ``failed_delivery`` from a node contract; absent means redeliver.

    A path that is not on disk gives the default, as ``load_consume_concurrency``
    does for the same synthetic contracts.

    Raises:
        ValueError: The file is not a mapping, or the declaration is malformed.
    """
    if not contract_path.exists():
        return ModelFailedDeliveryPolicy()

    from omnibase_infra.contracts.contract_yaml import read_contract_yaml

    raw = read_contract_yaml(contract_path)
    if not isinstance(raw, dict):
        raise ValueError(f"{contract_path} must contain a mapping")
    if FAILED_DELIVERY_KEY not in raw:
        return ModelFailedDeliveryPolicy()
    return ModelFailedDeliveryPolicy.model_validate(raw[FAILED_DELIVERY_KEY])
