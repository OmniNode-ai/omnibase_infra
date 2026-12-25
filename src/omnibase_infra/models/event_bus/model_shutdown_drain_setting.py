# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The bound of the shutdown drain, as the settings store holds it (OMN-27109)."""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from omnibase_spi.protocols.storage import ProtocolOverlayStore

__all__ = ["ModelShutdownDrainSetting"]

logger = logging.getLogger(__name__)

_OVERLAY_ID = "runtime_shutdown_drain"
# The process input that declares a settings store; without it there is none.
_STORE_KIND_INPUT = "ONEX_SETTINGS_STORE_KIND"
# The declared-store resolver lives a layer above, so it is loaded by name, and
# only in a process that has it.
_DECLARED_SOURCE = "omnimarket.handlers.overlay_store.declared_source"


class ModelShutdownDrainSetting(BaseModel):
    """The settings store record ``runtime_shutdown_drain``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    drain_seconds: float = Field(..., ge=0.0, le=300.0)

    @classmethod
    async def read(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        store: ProtocolOverlayStore | None = None,
    ) -> ModelShutdownDrainSetting | None:
        """The stored setting, or ``None`` when there is none to read.

        ``None`` leaves the bus on its configured bound: no store is declared,
        the store holds no record, or it did not answer (logged). A record that
        is there and invalid raises.
        """
        environ = os.environ if environ is None else environ
        if store is None and not environ.get(_STORE_KIND_INPUT, "").strip():
            return None
        try:
            if store is None:
                source = importlib.import_module(_DECLARED_SOURCE)
                store = source.resolve_declared_overlay_store(
                    environ,
                    bootstrap_overlay=False,
                )
        except ModuleNotFoundError:
            return None
        except (OSError, RuntimeError, ValueError) as exc:
            cls._log_unread(exc)
            return None
        if store is None:
            return None
        # A store client raises its own error types, so the read's outcome is
        # taken as a value: a store that does not answer never stops the boot.
        outcomes: list[object] = await asyncio.gather(
            store.read_current(_OVERLAY_ID), return_exceptions=True
        )
        record = outcomes[0]
        if isinstance(record, BaseException):
            cls._log_unread(record)
            return None
        if record is None:
            return None
        return cls.model_validate(
            record.get("document") if isinstance(record, Mapping) else None
        )

    @staticmethod
    def _log_unread(error: BaseException) -> None:
        """Name the failure by type only; its message may carry an address."""
        logger.warning(
            "shutdown_drain_setting_unread overlay=%s error=%s -- the configured "
            "bound stays in force (OMN-27109)",
            _OVERLAY_ID,
            type(error).__name__,
        )
