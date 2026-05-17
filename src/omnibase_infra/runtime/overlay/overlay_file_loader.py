# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OverlayFileLoader: loads and validates overlay YAML files."""

from __future__ import annotations

import logging
import stat
from pathlib import Path

import yaml
from pydantic import ValidationError

from omnibase_core.models.overlay.model_overlay_file import ModelOverlayFile
from omnibase_infra.runtime.overlay.errors import (
    OverlayNotFoundError,
    OverlayPermissionError,
    OverlaySchemaInvalidError,
)
from omnibase_infra.utils import sanitize_error_message, sanitize_secret_path

logger = logging.getLogger(__name__)

_ONBOARDING_MSG = (
    "Overlay file not found at '{path}'. "
    "Run onboarding to generate your overlay file: `onex-infra onboard`."
)

# group-read, group-write, other-read, other-write
_OPEN_PERMISSION_MASK = stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH


def _safe_path(path: Path) -> str:
    return sanitize_secret_path(str(path)) or "<overlay>"


class OverlayFileLoader:
    """Loads and validates overlay YAML files into typed ModelOverlayFile instances.

    All overlay parsing goes through this loader — no direct yaml.safe_load elsewhere.
    """

    def __init__(self, *, require_restricted_permissions: bool = False) -> None:
        self._require_restricted_permissions = require_restricted_permissions

    def load(self, overlay_path: Path) -> ModelOverlayFile:
        """Load and validate an overlay YAML file.

        Args:
            overlay_path: Path to the overlay YAML file.

        Returns:
            Validated ModelOverlayFile instance.

        Raises:
            OverlayNotFoundError: File does not exist.
            OverlayPermissionError: File permissions too open (when require_restricted_permissions=True).
            OverlaySchemaInvalidError: YAML parse error or Pydantic validation failure.
        """
        safe_path = _safe_path(overlay_path)
        if not overlay_path.is_file():
            raise OverlayNotFoundError(_ONBOARDING_MSG.format(path=safe_path))

        try:
            self._check_permissions(overlay_path)
        except OverlayPermissionError:
            raise
        except OSError as exc:
            raise OverlaySchemaInvalidError(
                f"Failed to inspect overlay permissions at '{safe_path}': "
                f"{sanitize_error_message(exc)}"
            ) from exc

        try:
            raw_text = overlay_path.read_text()
        except OSError as exc:
            raise OverlaySchemaInvalidError(
                f"Failed to read overlay YAML at '{safe_path}': "
                f"{sanitize_error_message(exc)}"
            ) from exc

        try:
            raw = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise OverlaySchemaInvalidError(
                f"Failed to parse overlay YAML at '{safe_path}': "
                f"{sanitize_error_message(exc)}"
            ) from exc

        if not isinstance(raw, dict):
            raise OverlaySchemaInvalidError(
                f"Overlay file at '{safe_path}' must be a YAML mapping, "
                f"got {type(raw).__name__}"
            )

        try:
            return ModelOverlayFile.model_validate(raw)
        except ValidationError as exc:
            raise OverlaySchemaInvalidError(
                f"Overlay schema validation failed for '{safe_path}': "
                f"{sanitize_error_message(exc)}"
            ) from exc

    def _check_permissions(self, path: Path) -> None:
        safe_path = _safe_path(path)
        mode = path.stat().st_mode
        is_open = bool(mode & _OPEN_PERMISSION_MASK)
        if not is_open:
            return
        if self._require_restricted_permissions:
            raise OverlayPermissionError(
                f"Overlay file '{safe_path}' has permissions too open for a secret-containing file. "
                f"Run: chmod 600 '{safe_path}'"
            )
        logger.warning(
            "Overlay file '%s' has open permissions (mode=%s). "
            "Run `chmod 600 '%s'` to restrict access.",
            safe_path,
            oct(mode & 0o777),
            safe_path,
        )
