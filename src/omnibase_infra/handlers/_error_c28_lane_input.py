# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C28 bus lane access could not look (OMN-28024)."""


class C28LaneInputError(RuntimeError):
    """Could not look: return read_ok=False, never a negative finding."""
