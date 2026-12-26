# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Materialization rejection reason enum for dynamic contract wiring (OMN-11244)."""

from enum import Enum


class EnumMaterializationRejection(str, Enum):
    VERSION_CONFLICT = "version_conflict"
    HASH_MISMATCH = "hash_mismatch"
    PROFILE_MISMATCH = "profile_mismatch"
    HANDLER_ALLOWLIST = "handler_allowlist"
    PARSE_FAILURE = "parse_failure"
    NO_SUBSCRIPTIONS = "no_subscriptions"
    NO_EVENT_BUS = "no_event_bus"
    WIRING_FAILED = "wiring_failed"
