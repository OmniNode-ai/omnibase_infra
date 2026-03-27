# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Tests for FeatureFlagResolver."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from onex_change_control.enums.enum_feature_flag_source import EnumFeatureFlagSource

from omnibase_infra.feature_flags.service_feature_flags import FeatureFlagResolver


@pytest.fixture
def flags_yaml(tmp_path: Path) -> Path:
    """Create a test flags.yaml."""
    flags_file = tmp_path / "flags.yaml"
    flags_file.write_text(
        yaml.dump(
            {
                "flags": [
                    {
                        "name": "ENABLE_TEST_FLAG",
                        "description": "A test flag",
                        "default": "false",
                        "category": "test",
                        "infisical_path": "/shared/feature_flags/ENABLE_TEST_FLAG",
                    },
                    {
                        "name": "ENABLE_ANOTHER_FLAG",
                        "description": "Another test flag",
                        "default": "true",
                        "category": "runtime",
                        "infisical_path": "/shared/feature_flags/ENABLE_ANOTHER_FLAG",
                    },
                ],
            },
        ),
    )
    return flags_file


class TestFeatureFlagResolver:
    """Tests for FeatureFlagResolver resolution chain."""

    def test_resolve_from_default(self, flags_yaml: Path) -> None:
        """When no env var or Infisical, resolves from default."""
        service = FeatureFlagResolver(flags_yaml_path=flags_yaml)
        entry = service.get_flag("ENABLE_TEST_FLAG")
        assert entry.current_value == "false"
        assert entry.source == EnumFeatureFlagSource.DEFAULT

    def test_resolve_from_env_var(
        self,
        flags_yaml: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When env var is set, resolves from env."""
        monkeypatch.setenv("ENABLE_TEST_FLAG", "true")
        service = FeatureFlagResolver(flags_yaml_path=flags_yaml)
        entry = service.get_flag("ENABLE_TEST_FLAG")
        assert entry.current_value == "true"
        assert entry.source == EnumFeatureFlagSource.ENV_FILE

    def test_resolve_from_infisical(self, flags_yaml: Path) -> None:
        """When Infisical client returns a value, resolves from Infisical."""
        mock_client = MagicMock()
        mock_client.get_secret.return_value = "true"
        service = FeatureFlagResolver(
            flags_yaml_path=flags_yaml,
            infisical_client=mock_client,
        )
        entry = service.get_flag("ENABLE_TEST_FLAG")
        assert entry.current_value == "true"
        assert entry.source == EnumFeatureFlagSource.INFISICAL

    def test_infisical_fallback_to_env(
        self,
        flags_yaml: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When Infisical fails, falls back to env var."""
        mock_client = MagicMock()
        mock_client.get_secret.side_effect = ConnectionError("Infisical down")
        monkeypatch.setenv("ENABLE_TEST_FLAG", "true")
        service = FeatureFlagResolver(
            flags_yaml_path=flags_yaml,
            infisical_client=mock_client,
        )
        entry = service.get_flag("ENABLE_TEST_FLAG")
        assert entry.current_value == "true"
        assert entry.source == EnumFeatureFlagSource.ENV_FILE

    def test_infisical_returns_none_fallback(
        self,
        flags_yaml: Path,
    ) -> None:
        """When Infisical returns None, falls back to default."""
        mock_client = MagicMock()
        mock_client.get_secret.return_value = None
        service = FeatureFlagResolver(
            flags_yaml_path=flags_yaml,
            infisical_client=mock_client,
        )
        entry = service.get_flag("ENABLE_TEST_FLAG")
        assert entry.current_value == "false"
        assert entry.source == EnumFeatureFlagSource.DEFAULT

    def test_unknown_flag_raises(self, flags_yaml: Path) -> None:
        """Unknown flag name raises KeyError."""
        service = FeatureFlagResolver(flags_yaml_path=flags_yaml)
        with pytest.raises(KeyError, match="NONEXISTENT"):
            service.get_flag("NONEXISTENT")

    def test_get_all_flags(self, flags_yaml: Path) -> None:
        """get_all_flags returns all defined flags."""
        service = FeatureFlagResolver(flags_yaml_path=flags_yaml)
        registry = service.get_all_flags()
        assert len(registry.flags) == 2
        names = {f.name for f in registry.flags}
        assert names == {"ENABLE_TEST_FLAG", "ENABLE_ANOTHER_FLAG"}

    def test_is_enabled_true(
        self,
        flags_yaml: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """is_enabled returns True when flag value is 'true'."""
        monkeypatch.setenv("ENABLE_TEST_FLAG", "true")
        service = FeatureFlagResolver(flags_yaml_path=flags_yaml)
        assert service.is_enabled("ENABLE_TEST_FLAG") is True

    def test_is_enabled_false(self, flags_yaml: Path) -> None:
        """is_enabled returns False when flag value is 'false'."""
        service = FeatureFlagResolver(flags_yaml_path=flags_yaml)
        assert service.is_enabled("ENABLE_TEST_FLAG") is False

    def test_is_enabled_case_insensitive(
        self,
        flags_yaml: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """is_enabled is case-insensitive for the value."""
        monkeypatch.setenv("ENABLE_TEST_FLAG", "TRUE")
        service = FeatureFlagResolver(flags_yaml_path=flags_yaml)
        assert service.is_enabled("ENABLE_TEST_FLAG") is True

    def test_source_attribution_accuracy(self, flags_yaml: Path) -> None:
        """Source attribution is accurate for all resolution paths."""
        service = FeatureFlagResolver(flags_yaml_path=flags_yaml)
        # Default source for flag with default=true
        entry = service.get_flag("ENABLE_ANOTHER_FLAG")
        assert entry.source == EnumFeatureFlagSource.DEFAULT
        assert entry.current_value == "true"

    def test_environment_field(self, flags_yaml: Path) -> None:
        """Registry includes the environment field."""
        service = FeatureFlagResolver(
            flags_yaml_path=flags_yaml,
            environment="cloud",
        )
        registry = service.get_all_flags()
        assert registry.environment == "cloud"
