# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Resolved config for the forwarder's INBOUND HTTPS pull leg (OMN-27600).

The machine starts every connection: it pulls its own commands from the cloud's
HTTPS entrance from a cursor, so a machine that cannot reach the cloud broker
still receives work. Only the transport differs from the Kafka inbound leg; the
envelope, the tenant check, the dedupe marker and the local publish are the same.

The credential is deliberately absent. The pull presents the same bearer token as
the outbound leg, so ``https_ingest.ingest_auth_ref`` names it for both.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_REFERENCE_PATTERN = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)+$")


class ModelGatewayHttpsInboundConfig(BaseModel):
    """The contract-declared HTTPS pull route and this machine's runtime id."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pull_url: str
    pull_url_ref: str
    # Which of the tenant's machines is asking: the ``edge_instance_id`` this
    # machine attached with. The cloud answers 403 runtime-not-in-tenant for any
    # other value, and for a machine whose attach session has lapsed.
    edge_instance: str = Field(alias="runtime_id", min_length=1, max_length=255)
    # OMN-28106: this machine's own OpenAI-compatible model endpoint. The attach
    # names the models it lists, so the cloud can address a request to this
    # machine. Absent, the attach names none.
    model_endpoint_url: str | None = None
    # The models to announce, when not all of them; each must be one the endpoint
    # lists, or the machine does not attach.
    served_models: tuple[str, ...] = ()
    max_batch_records: int = Field(ge=1)
    wait_seconds: int = Field(ge=1)
    request_timeout_seconds: float = Field(gt=0)

    @field_validator("pull_url")
    @classmethod
    def _validate_pull_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme != "https":
            raise ValueError(
                "gateway pull_url must use the https scheme; a cleartext pull "
                "would carry the bearer token and tenant commands unencrypted"
            )
        if not parsed.netloc or parsed.path in ("", "/"):
            raise ValueError("gateway pull_url must name a host and the route path")
        return value

    @field_validator("model_endpoint_url")
    @classmethod
    def _validate_model_endpoint_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("model_endpoint_url must be an http or https URL")
        if parsed.username or parsed.password:
            raise ValueError("model_endpoint_url must not carry a credential")
        return value

    @field_validator("pull_url_ref")
    @classmethod
    def _validate_reference(cls, value: str) -> str:
        if not _REFERENCE_PATTERN.match(value):
            raise ValueError("gateway pull_url_ref must be a dotted contract reference")
        return value

    @model_validator(mode="after")
    def _validate_request_outlasts_wait(self) -> ModelGatewayHttpsInboundConfig:
        if self.request_timeout_seconds <= self.wait_seconds:
            raise ValueError(
                "request_timeout_seconds must exceed wait_seconds, or every idle "
                "pull times out on the client before the cloud answers it"
            )
        return self

    @model_validator(mode="after")
    def _validate_served_models_have_a_source(self) -> ModelGatewayHttpsInboundConfig:
        if self.served_models and self.model_endpoint_url is None:
            raise ValueError(
                "served_models needs model_endpoint_url: a model is announced only "
                "when this machine's own endpoint lists it"
            )
        return self

    @property
    def model_list_url(self) -> str | None:
        """The endpoint's ``/v1/models``, whether or not its URL already ends in ``/v1``."""
        if self.model_endpoint_url is None:
            return None
        base = self.model_endpoint_url.rstrip("/").removesuffix("/v1")
        return f"{base}/v1/models"

    def session_url(self, route: str) -> str:
        """A session route (``attach``, ``heartbeat``, ``detach``) beside the pull route.

        The cloud serves the session routes under the same prefix and host as
        ``batch-pull``, so the one declared and validated pull URL names them
        all; no second URL is configured that could point at another host.
        """
        prefix, _, _ = self.pull_url.rpartition("/")
        return f"{prefix}/{route}"

    @property
    def pull_netloc(self) -> str:
        """Host and port of the resolved pull route."""
        return urlparse(self.pull_url).netloc


__all__ = ["ModelGatewayHttpsInboundConfig"]
