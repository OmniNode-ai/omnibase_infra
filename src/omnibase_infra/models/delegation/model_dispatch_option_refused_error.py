# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The typed refusal of a dispatch option that a dispatch path does not carry."""

from __future__ import annotations

from omnibase_infra.errors.error_infra import ProtocolConfigurationError


class DispatchOptionRefusedError(ProtocolConfigurationError, ValueError):
    """Raised when a dispatch path does not carry an option the caller named.

    The delegation dispatch port raises it before it publishes anything
    (OMN-18925). ``refusal_code`` is what a consumer reports to its caller.
    """

    refusal_code = "dispatch_option_unsupported"
