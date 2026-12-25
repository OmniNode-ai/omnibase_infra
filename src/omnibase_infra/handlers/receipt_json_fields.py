# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Typed reads of single fields out of a stored workflow result."""

from __future__ import annotations

import logging
import uuid

from pydantic import JsonValue

logger = logging.getLogger(__name__)


def json_str(value: JsonValue) -> str:
    """Render a workflow-result field as a string, or "" when it is absent.

    Absence is reported as empty rather than as a placeholder like "unknown":
    a receipt written by a runtime that predates the field genuinely does not
    know, and inventing a value there would be the fabricated-claim shape this
    whole change exists to remove.
    """
    return value if isinstance(value, str) else ""


def json_uuid(value: JsonValue) -> uuid.UUID | None:
    """Parse a workflow-result field as a UUID, or ``None`` when it is not one.

    A malformed value is reported as absent rather than propagated: this field
    is a join key, and a receipt that carries an unparseable one invites a
    downstream query that silently matches nothing.
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        logger.warning(
            "receipt_mode: workflow_result.json declares a non-UUID "
            "wire_correlation_id (%r); reporting it as absent",
            value,
        )
        return None
