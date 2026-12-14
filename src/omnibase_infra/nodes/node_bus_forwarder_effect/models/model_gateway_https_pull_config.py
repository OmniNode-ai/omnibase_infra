# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Resolved config for the forwarder's INBOUND HTTPS pull leg (OMN-27600).

Ruling 2026-11-14T14:03:35Z: one forwarder on every edge, only the transport
differs, and the customer's machine starts every connection and pulls from a
cursor. This block selects that transport for ``mirror_topics.inbound``: the
forwarder calls ``GET <pull_url>`` with the batch-ingest bearer token and keeps
the opaque cursor the door returned in ``cursor_path``. A forwarder with this
block builds no Kafka client for the cloud.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelGatewayHttpsPullConfig(BaseModel):
    """The single HTTPS pull route for the inbound leg."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pull_url: str
    runtime_id: str = Field(min_length=1)
    cursor_path: Path
    wait_seconds: float = Field(default=20.0, ge=0)
    request_timeout_seconds: float = Field(default=30.0, gt=0)

    @field_validator("pull_url")
    @classmethod
    def _validate_pull_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme != "https":
            raise ValueError("gateway pull_url must use the https scheme")
        if not parsed.netloc:
            raise ValueError("gateway pull_url must carry a host")
        if not parsed.path or parsed.path == "/":
            raise ValueError("gateway pull_url must name the pull route path")
        return value


__all__ = ["ModelGatewayHttpsPullConfig"]
