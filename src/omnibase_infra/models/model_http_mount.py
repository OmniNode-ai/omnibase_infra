# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Contract-declared ASGI mount served on the runtime's HTTP port (OMN-21288)."""

from __future__ import annotations

import re
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_FACTORY_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)
_PREFIX_PATTERN = re.compile(r"^/[A-Za-z0-9._~\-]+(/[A-Za-z0-9._~\-]+)*$")


class ModelHttpMount(BaseModel):
    """An ASGI application a contract asks the runtime to serve.

    Declared in a node ``contract.yaml`` as the top-level ``http_mount`` block::

        http_mount:
          factory: "package.module:create_app"
          path_prefix: "/api/v1"
          max_body_bytes: 1048576

    The factory returns an ASGI3 application. With ``inject_dependencies: true``,
    it receives the node's ``ModelResolvedDependencies`` at startup. Otherwise
    it takes no arguments. The runtime runs the application's lifespan and
    serves every request whose path is
    ``path_prefix`` or below it on the runtime's existing HTTP port. The
    application sees the request path unchanged and an empty ``root_path``, so
    an application that already owns absolute routes keeps them.

    A mount that cannot be built, or whose lifespan does not start, fails the
    runtime boot; it is never served partly.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    factory: str = Field(
        ...,
        description=(
            "ASGI application factory as '<module>:<callable>', resolved by import "
            "and called with no arguments unless inject_dependencies is set."
        ),
    )
    inject_dependencies: bool = Field(
        default=False,
        strict=True,
        description="Pass the node's resolved contract dependencies to the factory.",
    )
    path_prefix: str | None = Field(
        default=None,
        strict=True,
        description=(
            "Absolute URL path prefix served by the mounted application. Starts "
            "with '/', is never the root, and has no trailing slash."
        ),
    )
    path_prefix_dependency: str | None = Field(
        default=None,
        strict=True,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description=(
            "Contract-declared protocol dependency that resolves the prefix from "
            "settings. Exactly one of this field and path_prefix is required."
        ),
    )
    max_body_bytes: int | None = Field(
        default=None,
        ge=0,
        strict=True,
        description="Maximum request body bytes delivered to the app, if declared.",
    )

    @field_validator("factory")
    @classmethod
    def validate_factory(cls, value: str) -> str:
        """Require the '<module>:<callable>' import form."""
        if not _FACTORY_PATTERN.match(value):
            raise ValueError(
                f"http_mount.factory must be '<module>:<callable>', got {value!r}"
            )
        return value

    @field_validator("path_prefix")
    @classmethod
    def validate_path_prefix(cls, value: str | None) -> str | None:
        """Require an absolute, non-root prefix with no trailing slash."""
        if value is None:
            return None
        if not _PREFIX_PATTERN.match(value):
            raise ValueError(
                "http_mount.path_prefix must start with '/', name at least one "
                f"segment and carry no trailing slash, got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def require_one_prefix_source(self) -> Self:
        """A settings dependency never supplies a fallback for a literal path."""
        if (self.path_prefix is None) == (self.path_prefix_dependency is None):
            raise ValueError(
                "http_mount requires exactly one of path_prefix or path_prefix_dependency"
            )
        return self

    @property
    def resolved_path_prefix(self) -> str:
        """The validated effective prefix; unresolved mounts cannot be routed."""
        if self.path_prefix is None:
            raise ValueError("http_mount prefix dependency has not been resolved")
        return self.path_prefix

    @classmethod
    def from_contract_block(cls, raw: object) -> ModelHttpMount | None:
        """Parse the contract's ``http_mount`` block; ``None`` when undeclared."""
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError(f"http_mount must be a mapping, got {type(raw).__name__}")
        return cls.model_validate(raw)

    def covers(self, path: str) -> bool:
        """True when ``path`` is the prefix itself or lies below it."""
        prefix = self.resolved_path_prefix
        return path == prefix or path.startswith(f"{prefix}/")


__all__ = ["ModelHttpMount"]
