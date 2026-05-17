# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OverlayWriter: writes ModelOverlayFile to disk as YAML with atomic write and chmod 600."""

from __future__ import annotations

import logging
import os
import re
import stat
import tempfile
from pathlib import Path

import yaml

from omnibase_core.models.overlay.model_overlay_file import ModelOverlayFile

logger = logging.getLogger(__name__)

_SECRET_KEY_PATTERN = re.compile(r"(PASSWORD|SECRET|TOKEN|CREDENTIAL)", re.IGNORECASE)


def _has_secret_keys(overlay: ModelOverlayFile) -> bool:
    for key in overlay.secrets:
        if _SECRET_KEY_PATTERN.search(key):
            return True
    for transport_vals in overlay.transports.values():
        for key in transport_vals:
            if _SECRET_KEY_PATTERN.search(key):
                return True
    return False


class OverlayWriter:
    """Writes ModelOverlayFile instances to YAML files.

    Uses atomic write (tempfile + rename) and sets chmod 600 on the output file.
    Logs a WARNING when the overlay contains secret-pattern keys.
    """

    def write(self, overlay: ModelOverlayFile, target: Path) -> None:
        """Write overlay to target path atomically with chmod 600.

        Args:
            overlay: The overlay to write.
            target: Destination path. Parent directories are created if needed.
        """
        target.parent.mkdir(parents=True, exist_ok=True)

        if _has_secret_keys(overlay):
            logger.warning(
                "Writing overlay to '%s' which contains secret-pattern keys. "
                "Ensure the file has chmod 600 and is excluded from version control.",
                target,
            )

        data = overlay.model_dump(mode="json")
        yaml_content = yaml.safe_dump(data, sort_keys=True, default_flow_style=False)

        tmp_fd, tmp_path_str = tempfile.mkstemp(
            dir=target.parent, prefix=".overlay_tmp_"
        )
        tmp_path = Path(tmp_path_str)
        try:
            with os.fdopen(tmp_fd, "w") as f:
                f.write(yaml_content)
            tmp_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
            tmp_path.replace(target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


__all__ = ["OverlayWriter"]
