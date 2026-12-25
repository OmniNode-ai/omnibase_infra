# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Structural protocol for a bus that can be told not to redeliver (OMN-19260).

Declared by its own call before ``subscribe``, for the reason
``ProtocolConsumeConcurrencyDeclarer`` gives: ``subscribe`` is a core protocol
and this is a transport-local concern.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

__all__ = ["ProtocolFailedDeliveryDeclarer"]


@runtime_checkable
class ProtocolFailedDeliveryDeclarer(Protocol):
    """A bus that records whether a failed record may be delivered again."""

    def declare_failed_delivery(
        self, *, topic: str, group_id: str, redeliver: bool, reason: str = ""
    ) -> None:
        """Declare one ``(topic, group_id)``; call before its ``subscribe``.

        ``reason`` says why a second run is refused; the dead letter shows it.
        """
        ...
