# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2026 OmniNode Team
"""Unit tests for bifrost delegation config overlay merge semantics (OMN-10717).

Covers:
- Overlay absent → default config returned unchanged
- Overlay present → endpoint_url fields applied to matching backends
- Overlay backend IDs not in default are silently ignored
- Overlay with invalid YAML mapping → default returned with warning
- Merged config passes full schema validation
- Default endpoint_url fields remain empty when no matching overlay exists
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from omnibase_infra.nodes.node_llm_inference_effect.handlers.bifrost.config_loader_bifrost_delegation import (
    load_bifrost_delegation_config_with_overlay,
)
from omnibase_infra.nodes.node_llm_inference_effect.handlers.bifrost.model_bifrost_delegation_config import (
    ModelBifrostDelegationConfig,
)

_MINIMAL_DEFAULT = {
    "config_version": "1.0.0",
    "schema_version": "bifrost_delegation.v1",
    "backends": [
        {
            "backend_id": "local-qwen",
            "base_url_env": "LLM_CODER_URL",
            "endpoint_url": "",
            "model_name": "qwen3-coder-30b",
            "tier": "local",
            "timeout_ms": 30000,
            "capabilities": ["code_generation"],
        },
        {
            "backend_id": "cloud-sonnet",
            "endpoint_url": "",
            "model_name": "claude-sonnet-4-6",
            "tier": "frontier_api",
            "timeout_ms": 60000,
            "capabilities": ["code_generation", "reasoning"],
        },
    ],
    "routing_rules": [
        {
            "rule_id": "aaaaaaaa-0001-4000-8000-000000000001",
            "priority": 10,
            "task_class": "code_generation",
            "task_class_contract_version": "1.0.0",
            "backend_policy_version": "1.0.0",
            "match_operation_types": ["chat_completion"],
            "match_capabilities": ["code_generation"],
            "backend_ids": ["local-qwen", "cloud-sonnet"],
            "fallback_policy": {
                "action": "escalate_to_next_tier",
                "max_retries": 2,
                "on_exhaust": "return_error",
            },
            "shadow_policy_id": "bbbbbbbb-0001-4000-8000-000000000001",
        },
    ],
    "default_backends": ["local-qwen", "cloud-sonnet"],
    "circuit_breaker": {"failure_threshold": 5, "window_seconds": 30},
    "failover": {"max_attempts": 3, "backoff_base_ms": 500},
}


def _write_default(tmp_path: Path, data: dict | None = None) -> Path:
    path = tmp_path / "bifrost_delegation.yaml"
    path.write_text(yaml.dump(data or _MINIMAL_DEFAULT), encoding="utf-8")
    return path


@pytest.mark.unit
class TestOverlayAbsent:
    """When no overlay file exists, the default config is returned as-is."""

    def test_returns_default_when_overlay_absent(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay_path = tmp_path / "nonexistent_overrides.yaml"

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        assert isinstance(config, ModelBifrostDelegationConfig)
        assert config.config_version == "1.0.0"

    def test_endpoint_url_empty_when_no_overlay(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay_path = tmp_path / "nonexistent_overrides.yaml"

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        for backend in config.backends:
            assert backend.endpoint_url == "", (
                f"backend {backend.backend_id} should have empty endpoint_url without overlay"
            )

    def test_routing_rules_preserved_when_no_overlay(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay_path = tmp_path / "nonexistent_overrides.yaml"

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        assert len(config.routing_rules) == 1
        assert config.routing_rules[0].task_class == "code_generation"


@pytest.mark.unit
class TestOverlayApplied:
    """When overlay is present, endpoint_url values are applied to matching backends."""

    def test_overlay_populates_endpoint_url(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay = {
            "backends": [
                {
                    "backend_id": "local-qwen",
                    "endpoint_url": "http://192.168.86.201:8000",
                }
            ]
        }
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        qwen = next(b for b in config.backends if b.backend_id == "local-qwen")
        assert qwen.endpoint_url == "http://192.168.86.201:8000"

    def test_overlay_applies_only_to_matching_backends(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay = {
            "backends": [
                {
                    "backend_id": "local-qwen",
                    "endpoint_url": "http://192.168.86.201:8000",
                }
            ]
        }
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        sonnet = next(b for b in config.backends if b.backend_id == "cloud-sonnet")
        assert sonnet.endpoint_url == "", (
            "cloud-sonnet endpoint_url should remain empty — not in overlay"
        )

    def test_overlay_applies_multiple_backends(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay = {
            "backends": [
                {
                    "backend_id": "local-qwen",
                    "endpoint_url": "http://192.168.86.201:8000",
                },
                {
                    "backend_id": "cloud-sonnet",
                    "endpoint_url": "https://api.anthropic.com",
                },
            ]
        }
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        qwen = next(b for b in config.backends if b.backend_id == "local-qwen")
        sonnet = next(b for b in config.backends if b.backend_id == "cloud-sonnet")
        assert qwen.endpoint_url == "http://192.168.86.201:8000"
        assert sonnet.endpoint_url == "https://api.anthropic.com"

    def test_routing_rules_unchanged_after_overlay(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay = {
            "backends": [
                {
                    "backend_id": "local-qwen",
                    "endpoint_url": "http://192.168.86.201:8000",
                }
            ],
            "routing_rules": [
                {
                    "rule_id": "ffffffff-0001-4000-8000-000000000001",
                    "priority": 99,
                    "task_class": "injected_class",
                    "task_class_contract_version": "1.0.0",
                    "backend_policy_version": "1.0.0",
                    "backend_ids": ["local-qwen"],
                    "fallback_policy": {"action": "return_error"},
                    "shadow_policy_id": "eeeeeeee-0001-4000-8000-000000000001",
                }
            ],
        }
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        # Routing rules come exclusively from the default — overlay rules ignored.
        assert len(config.routing_rules) == 1
        assert config.routing_rules[0].task_class == "code_generation"


@pytest.mark.unit
class TestOverlayUnknownBackends:
    """Overlay backend IDs not present in the default are silently dropped."""

    def test_unknown_overlay_backend_is_ignored(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay = {
            "backends": [
                {
                    "backend_id": "phantom-backend",
                    "endpoint_url": "http://ghost:9999",
                }
            ]
        }
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        backend_ids = {b.backend_id for b in config.backends}
        assert "phantom-backend" not in backend_ids, (
            "Overlay-only backend 'phantom-backend' must not appear in merged config"
        )
        assert len(config.backends) == 2

    def test_mix_of_known_and_unknown_overlay_backends(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay = {
            "backends": [
                {
                    "backend_id": "local-qwen",
                    "endpoint_url": "http://192.168.86.201:8000",
                },
                {
                    "backend_id": "ghost-backend",
                    "endpoint_url": "http://ghost:9999",
                },
            ]
        }
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        backend_ids = {b.backend_id for b in config.backends}
        assert "ghost-backend" not in backend_ids
        qwen = next(b for b in config.backends if b.backend_id == "local-qwen")
        assert qwen.endpoint_url == "http://192.168.86.201:8000"


@pytest.mark.unit
class TestOverlayMalformed:
    """Malformed overlay YAML falls back to default config without raising."""

    def test_non_mapping_overlay_falls_back_to_default(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text("- item1\n- item2\n", encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        assert config.config_version == "1.0.0"
        for backend in config.backends:
            assert backend.endpoint_url == ""

    def test_empty_backends_list_in_overlay_is_harmless(self, tmp_path: Path) -> None:
        default_path = _write_default(tmp_path)
        overlay = {"backends": []}
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        assert len(config.backends) == 2

    def test_overlay_backend_with_empty_endpoint_url_is_noop(
        self, tmp_path: Path
    ) -> None:
        default_path = _write_default(tmp_path)
        overlay = {
            "backends": [
                {
                    "backend_id": "local-qwen",
                    "endpoint_url": "",
                }
            ]
        }
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=default_path,
            overlay_path=overlay_path,
        )

        qwen = next(b for b in config.backends if b.backend_id == "local-qwen")
        assert qwen.endpoint_url == "", (
            "Empty endpoint_url in overlay should not overwrite default empty value"
        )


@pytest.mark.unit
class TestOverlayMissingDefault:
    """FileNotFoundError when the default config path is missing."""

    def test_raises_when_default_absent(self, tmp_path: Path) -> None:
        missing_default = tmp_path / "nonexistent_default.yaml"
        overlay_path = tmp_path / "bifrost_overrides.yaml"

        with pytest.raises(FileNotFoundError, match="not found"):
            load_bifrost_delegation_config_with_overlay(
                default_path=missing_default,
                overlay_path=overlay_path,
            )


@pytest.mark.unit
class TestOverlayCanonicalDefault:
    """Overlay loader works against the real repo-shipped bifrost_delegation.yaml."""

    _CONFIGS_DIR = (
        Path(__file__).parent.parent.parent.parent.parent.parent.parent
        / "src"
        / "omnibase_infra"
        / "configs"
    )
    _CANONICAL_CONFIG = _CONFIGS_DIR / "bifrost_delegation.yaml"

    def test_canonical_config_loads_without_overlay(self, tmp_path: Path) -> None:
        """Canonical bifrost_delegation.yaml loads without an overlay."""
        if not self._CANONICAL_CONFIG.exists():
            pytest.skip(f"Canonical config not found at {self._CANONICAL_CONFIG}")

        overlay_path = tmp_path / "nonexistent_overrides.yaml"
        config = load_bifrost_delegation_config_with_overlay(
            default_path=self._CANONICAL_CONFIG,
            overlay_path=overlay_path,
        )
        assert isinstance(config, ModelBifrostDelegationConfig)
        assert len(config.backends) >= 1
        assert len(config.routing_rules) >= 1

    def test_overlay_populates_local_backend_on_canonical(self, tmp_path: Path) -> None:
        """Overlay endpoint_url is applied to a real backend in the canonical config."""
        if not self._CANONICAL_CONFIG.exists():
            pytest.skip(f"Canonical config not found at {self._CANONICAL_CONFIG}")

        raw = yaml.safe_load(self._CANONICAL_CONFIG.read_text())
        first_backend_id = raw["backends"][0]["backend_id"]

        overlay = {
            "backends": [
                {
                    "backend_id": first_backend_id,
                    "endpoint_url": "http://test-host:9999",
                }
            ]
        }
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(yaml.dump(overlay), encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=self._CANONICAL_CONFIG,
            overlay_path=overlay_path,
        )

        first = next(b for b in config.backends if b.backend_id == first_backend_id)
        assert first.endpoint_url == "http://test-host:9999"

    def test_overlay_install_script_format(self, tmp_path: Path) -> None:
        """Validates that the overlay format expected from install-delegation.sh works."""
        if not self._CANONICAL_CONFIG.exists():
            pytest.skip(f"Canonical config not found at {self._CANONICAL_CONFIG}")

        # This is the exact format install-delegation.sh --apply writes.
        overlay_yaml = textwrap.dedent("""\
            # Written by install-delegation.sh --apply
            # Only endpoint_url fields are populated here; all other config
            # comes from the default contract shipped in the omnibase_infra package.
            backends:
              - backend_id: local-qwen-coder-30b
                endpoint_url: "http://192.168.86.201:8000"
              - backend_id: local-deepseek-r1-14b
                endpoint_url: "http://192.168.86.201:8001"
        """)
        overlay_path = tmp_path / "bifrost_overrides.yaml"
        overlay_path.write_text(overlay_yaml, encoding="utf-8")

        config = load_bifrost_delegation_config_with_overlay(
            default_path=self._CANONICAL_CONFIG,
            overlay_path=overlay_path,
        )

        assert isinstance(config, ModelBifrostDelegationConfig)
        backend_ids = {b.backend_id for b in config.backends}
        assert "local-qwen-coder-30b" in backend_ids
