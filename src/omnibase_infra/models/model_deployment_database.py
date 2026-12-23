# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The physical database a deployment's projection bindings attest (OMN-28159).

A topology profile names one physical database per database resource, and
``ProjectionBindingConnections`` refuses a connection whose
``current_database()`` differs from the binding's. Cloud dev and cloud staging
share one topology profile but sit on one RDS instance, so they cannot both use
``omnidash_analytics``: staging does, and dev's database is
``omnidash_analytics_dev``.

A deployment names its own database through
``ONEX_APPLICATION_DATABASE_PHYSICAL_NAME``. Only an alternate listed here for
the topology's name is accepted; anything else fails validation when the
bindings are resolved at wiring time, so a typo stops the writer at boot
instead of pointing its check elsewhere. The check then requires exactly the
selected name, so a selection can only fail closed. With no setting the
topology's own name stands.

The setting names one database: the one it is listed as an alternate for. A
runtime resolves bindings on several databases (the main runtime also attaches
projection_infra_routing_decisions, on omnibase_infra), so a binding whose
topology name lists no alternates keeps that name and ignores the setting. Before
this, the setting was checked against every binding, and cloud dev's main runtime
failed every boot from 2026-12-22T12:29Z (OMN-28159).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEPLOYMENT_PHYSICAL_DATABASE_ENV = "ONEX_APPLICATION_DATABASE_PHYSICAL_NAME"

# topology physical name -> the other names a deployment may select for it.
DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES: Mapping[str, frozenset[str]] = (
    MappingProxyType({"omnidash_analytics": frozenset({"omnidash_analytics_dev"})})
)


class ModelDeploymentDatabase(BaseModel):
    """One database resource's physical name as this deployment selected it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    declared: str = Field(..., min_length=1, description="Topology physical name.")
    selected: str = Field(default="", description="The deployment's selection.")

    @model_validator(mode="after")
    def _selection_is_listed(self) -> ModelDeploymentDatabase:
        if not self.selected or self.selected == self.declared:
            return self
        allowed = DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES.get(
            self.declared, frozenset()
        )
        if self.selected not in allowed:
            raise ValueError(
                f"{DEPLOYMENT_PHYSICAL_DATABASE_ENV}={self.selected!r} is not an "
                f"allowed physical name in place of {self.declared!r}; allowed: "
                f"{sorted({self.declared, *allowed})!r}"
            )
        return self

    @property
    def physical_name(self) -> str:
        """The name the deployment's connections must attest."""
        return self.selected or self.declared

    @classmethod
    def from_environ(
        cls, declared: str, environ: Mapping[str, str] | None = None
    ) -> ModelDeploymentDatabase:
        """Read the selection from ``environ`` (default: the process environment)."""
        # The selection names the database it is an alternate for; any other
        # database keeps its topology name (OMN-28159, 2026-12-22 dev boot failure).
        if declared not in DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES:
            return cls(declared=declared)
        env = os.environ if environ is None else environ
        # Read by key, never ``.get``: a lookup that answers every name with one
        # value (a stubbed environment getter handing out a DSN) is no selection.
        key = DEPLOYMENT_PHYSICAL_DATABASE_ENV
        return cls(declared=declared, selected=env[key].strip() if key in env else "")

    @classmethod
    def resolve(cls, declared: str) -> str:
        """Return the physical name this process's bindings must attest."""
        return cls.from_environ(declared).physical_name


__all__ = [
    "DEPLOYMENT_PHYSICAL_DATABASE_ALTERNATES",
    "DEPLOYMENT_PHYSICAL_DATABASE_ENV",
    "ModelDeploymentDatabase",
]
