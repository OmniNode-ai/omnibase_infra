# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One INFO line per dispatched command, naming the code that handles it (OMN-26867).

A handler change merged into a runtime package could not be read running: the
runtime logged nothing that tied a command's correlation id to a node and an
installed package. The line carries the node, the correlation id, the handling
package, its installed version and its commit. It never carries the payload or a
setting value. Events write no line: they carry the runtime's log volume
(OMN-26152).

This leaf helper imports enums and the runtime-identity reader only, so the
dispatch engine and auto-wiring can both use it without an import cycle.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import cache
from uuid import UUID

from omnibase_core.enums import EnumMessageCategory
from omnibase_infra.runtime_identity import collect_runtime_identity

_HANDLING_MODULE_ATTR = "_onex_handling_module"
_UNRECORDED = "unrecorded"


def bind_handling_module[F: Callable[..., object]](
    dispatcher: F, handler_module: str
) -> F:
    """Record on a dispatcher the module whose handler it runs.

    An auto-wired dispatcher is a closure defined in this package, so its own
    ``__module__`` names the wiring and not the handler. ``functools.wraps``
    carries the attribute through later wrappers.
    """
    setattr(dispatcher, _HANDLING_MODULE_ATTR, handler_module)
    return dispatcher


@cache
def _installed_package(package: str) -> tuple[str, str]:
    """Return ``(version, commit)`` of an installed package, read once."""
    identity = collect_runtime_identity(packages=(package,)).packages[package]
    return identity.version or _UNRECORDED, identity.commit or _UNRECORDED


def log_dispatch_run_line(
    logger: logging.Logger,
    *,
    category: EnumMessageCategory,
    dispatcher: Callable[..., object],
    node_name: str,
    correlation_id: UUID | str,
) -> None:
    """Write the run line when ``category`` is a command; otherwise nothing."""
    if category is not EnumMessageCategory.COMMAND:
        return
    module = getattr(dispatcher, _HANDLING_MODULE_ATTR, None) or getattr(
        dispatcher, "__module__", None
    )
    package = str(module or "").partition(".")[0]
    installed_version, commit = (
        _installed_package(package) if package else (_UNRECORDED, _UNRECORDED)
    )
    logger.info(
        "Command dispatched: node=%s correlation_id=%s package=%s version=%s "
        "revision=%s",
        node_name,
        correlation_id,
        package or _UNRECORDED,
        installed_version,
        commit,
    )


__all__ = ["bind_handling_module", "log_dispatch_run_line"]
