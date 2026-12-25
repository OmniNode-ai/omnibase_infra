# SPDX-FileCopyrightText: 2026 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""An ``event_bus`` subcontract that remembers which contract it was read from."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from omnibase_core.models.contracts.subcontracts import ModelEventBusSubcontract

__all__ = ["ModelLoadedEventBusSubcontract"]


class ModelLoadedEventBusSubcontract(ModelEventBusSubcontract):
    """What ``load_event_bus_subcontract`` returns (OMN-28337).

    The path lets the wiring read the rest of the contract's answers, such as
    whether a failed record may run again. It is set by the loader only; a YAML
    key of this name stays unsupported.
    """

    contract_path: Path = Field(description="The contract file that was read.")
