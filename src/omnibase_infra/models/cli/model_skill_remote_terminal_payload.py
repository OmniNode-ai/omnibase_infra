# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The terminal payload a deployed lane returned to ``onex skill`` (OMN-21110)."""

from __future__ import annotations

from pydantic import JsonValue, RootModel


class ModelSkillRemoteTerminalPayload(RootModel[dict[str, JsonValue]]):
    """The lane's reply payload as published, plus how it was dispatched.

    The CLI does not own the reply's model: the deployed node does, and this
    layer may not import a market package's result model.
    """


__all__ = ["ModelSkillRemoteTerminalPayload"]
