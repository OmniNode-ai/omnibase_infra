# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One service's published host port in a rendered compose file (OMN-19998).

A bundle's manifests fix each service's host port, and a bundle may override it
(``port_overrides``). A disposable proof stack rendered on a lab host that
already runs standing stacks cannot always take those ports: one neighbour
listening on the broker's host port kept the pre-merge pool's only isolated
host busy for 29 hours. ``ONEX_HOST_PORT_OFFSET`` moves every published host
port of one render by the same amount, so the whole stack moves to a block the
caller found free and its services keep their relative ports.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from omnibase_infra.docker.catalog.manifest_schema import CatalogManifest
    from omnibase_infra.docker.catalog.resolver import ResolvedStack

#: the render environment variable that moves every published host port
HOST_PORT_OFFSET_ENV = "ONEX_HOST_PORT_OFFSET"
#: the broker's host port in docker/catalog/services/redpanda.yaml, which it
#: advertises through ``REDPANDA_EXTERNAL_PORT``
REDPANDA_EXTERNAL_PORT = 19092
MAX_PORT = 65535


class ModelPublishedPort(BaseModel):
    """The host port mapping the generator writes for one service."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @staticmethod
    def offset(environment: Mapping[str, str]) -> int:
        """The render's host port offset: 0 unless the environment names one."""
        raw = environment.get(HOST_PORT_OFFSET_ENV, "").strip()
        if not raw:
            return 0
        if not raw.isdigit() or int(raw) > MAX_PORT:
            raise ValueError(
                f"{HOST_PORT_OFFSET_ENV}={raw!r} is not a port offset (0 to {MAX_PORT})"
            )
        return int(raw)

    @staticmethod
    def exports(offset: int) -> list[str]:
        """Shell lines that move a render and its broker's advertised port by ``offset``.

        The pool driver appends them to the env file its on-host script sources,
        so the catalog CLI's ``generate`` and ``up`` both render the moved stack.
        """
        if not offset:
            return []
        return [
            f"export {HOST_PORT_OFFSET_ENV}={offset}",
            f"export REDPANDA_EXTERNAL_PORT={REDPANDA_EXTERNAL_PORT + offset}",
        ]

    @staticmethod
    def of(
        name: str, manifest: CatalogManifest, resolved: ResolvedStack, offset: int
    ) -> str:
        """``[publish_host:]host:container`` for a service that publishes a port."""
        if manifest.ports is None:
            raise ValueError(f"{name} publishes no port")
        external = resolved.port_overrides.get(name, manifest.ports.external) + offset
        if external > MAX_PORT:
            raise ValueError(
                f"{HOST_PORT_OFFSET_ENV}={offset} moves {name}'s host port past {MAX_PORT}"
            )
        port = f"{external}:{manifest.ports.internal}"
        return f"{resolved.publish_host}:{port}" if resolved.publish_host else port
