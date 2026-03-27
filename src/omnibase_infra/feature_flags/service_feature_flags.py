# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Feature Flag Resolution Service.

Resolves feature flags with priority chain:
  Infisical > environment variable > flags.yaml default.

Each resolved flag includes source attribution so callers know
where the value came from.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Protocol

import yaml


class InfisicalClientProtocol(Protocol):
    """Protocol for Infisical client — get_secret returns a string or None."""

    def get_secret(self, path: str) -> str | None: ...


from onex_change_control.enums.enum_feature_flag_source import EnumFeatureFlagSource
from onex_change_control.models.model_feature_flag_entry import ModelFeatureFlagEntry
from onex_change_control.models.model_feature_flag_registry import (
    ModelFeatureFlagRegistry,
)


class FeatureFlagResolver:
    """Resolves feature flags from Infisical, env vars, and flags.yaml.

    Resolution priority:
      1. Infisical (if INFISICAL_ADDR is set and client is available)
      2. Environment variable (from process environment)
      3. Default from flags.yaml
    """

    def __init__(
        self,
        flags_yaml_path: Path | None = None,
        infisical_client: InfisicalClientProtocol | None = None,
        environment: str = "local",
    ) -> None:
        self._flags_yaml_path = flags_yaml_path or (
            Path(__file__).parent / "flags.yaml"
        )
        self._infisical_client = infisical_client
        self._environment = environment
        self._flag_defs = self._load_flag_definitions()

    def _load_flag_definitions(self) -> list[dict[str, str]]:
        """Load flag definitions from flags.yaml."""
        raw = yaml.safe_load(
            self._flags_yaml_path.read_text(encoding="utf-8"),
        )
        return raw.get("flags", []) if raw else []

    def get_flag(self, name: str) -> ModelFeatureFlagEntry:
        """Resolve a single feature flag by name.

        Args:
            name: The flag name (e.g., 'ENABLE_PATTERN_ENFORCEMENT').

        Returns:
            Resolved flag entry with source attribution.

        Raises:
            KeyError: If the flag is not defined in flags.yaml.

        """
        flag_def = self._find_flag_def(name)
        if flag_def is None:
            msg = f"Flag '{name}' not defined in flags.yaml"
            raise KeyError(msg)

        default_value = flag_def.get("default", "false")
        description = flag_def.get("description", "")
        category = flag_def.get("category", "")
        infisical_path = flag_def.get("infisical_path", "")

        # Resolution chain: Infisical > env var > default
        value, source = self._resolve_value(name, infisical_path, default_value)

        return ModelFeatureFlagEntry(
            name=name,
            description=description,
            default_value=default_value,
            current_value=value,
            source=source,
            category=category,
        )

    def get_all_flags(self) -> ModelFeatureFlagRegistry:
        """Resolve all defined feature flags.

        Returns:
            Registry with all flags and their current resolved values.

        """
        entries = tuple(self.get_flag(flag_def["name"]) for flag_def in self._flag_defs)
        return ModelFeatureFlagRegistry(
            flags=entries,
            snapshot_time=datetime.now(tz=UTC),
            environment=self._environment,
        )

    def is_enabled(self, name: str) -> bool:
        """Check if a boolean flag is enabled.

        Args:
            name: The flag name.

        Returns:
            True if the flag's current value is 'true' (case-insensitive).

        """
        entry = self.get_flag(name)
        return entry.current_value.lower() == "true"

    def _find_flag_def(self, name: str) -> dict[str, str] | None:
        """Find a flag definition by name."""
        for flag_def in self._flag_defs:
            if flag_def.get("name") == name:
                return flag_def
        return None

    def _resolve_value(
        self,
        name: str,
        infisical_path: str,
        default: str,
    ) -> tuple[str, EnumFeatureFlagSource]:
        """Resolve a flag value through the priority chain.

        Returns:
            Tuple of (resolved_value, source).

        """
        # 1. Try Infisical
        if self._infisical_client is not None and infisical_path:
            try:
                value = self._infisical_client.get_secret(infisical_path)
                if value is not None:
                    return (str(value), EnumFeatureFlagSource.INFISICAL)
            except Exception:  # noqa: BLE001
                pass  # Fall through to env var

        # 2. Try environment variable
        env_value = os.environ.get(name)
        if env_value is not None:
            return (env_value, EnumFeatureFlagSource.ENV_FILE)

        # 3. Use default from flags.yaml
        return (default, EnumFeatureFlagSource.DEFAULT)
