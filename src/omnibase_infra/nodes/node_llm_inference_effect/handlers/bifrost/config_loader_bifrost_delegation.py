# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2026 OmniNode Team
"""Loader for bifrost_delegation.yaml delegation routing config.

Reads and validates the delegation routing config from disk.
The config maps Claude Code task classes to bifrost backend policies.

Overlay merge semantics (OMN-10717):
    The repo ships a default contract with empty ``endpoint_url`` fields.
    The installer writes a minimal ``bifrost_overrides.yaml`` containing only
    user-populated ``backends[].endpoint_url`` values. At load time the loader
    deep-merges default + overlay: overlay ``endpoint_url`` values overwrite the
    default, all other fields come from the default. New backend IDs that appear
    only in the overlay are ignored to prevent drift.

Related:
    - OMN-10637: Bifrost routing rules for delegation task classes
    - OMN-10717: Bifrost contract overlay pattern
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import yaml
from pydantic import ValidationError

from omnibase_infra.decorators.allow_any import allow_any
from omnibase_infra.nodes.node_llm_inference_effect.handlers.bifrost.model_bifrost_delegation_config import (
    ModelBifrostDelegationConfig,
)

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = (
    Path(__file__).parent.parent.parent.parent.parent
    / "configs"
    / "bifrost_delegation.yaml"
)

_DEFAULT_OVERLAY_PATH = (
    Path.home() / ".omninode" / "delegation" / "bifrost_overrides.yaml"
)


def load_bifrost_delegation_config(
    config_path: Path | None = None,
) -> ModelBifrostDelegationConfig:
    """Load and validate the bifrost delegation routing config from disk.

    Args:
        config_path: Path to the YAML config file. Defaults to the
            canonical ``src/omnibase_infra/configs/bifrost_delegation.yaml``.

    Returns:
        A validated ``ModelBifrostDelegationConfig`` instance.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the YAML cannot be parsed or fails schema validation.
    """
    resolved = config_path or _DEFAULT_CONFIG_PATH

    if not resolved.exists():
        msg = f"Bifrost delegation config not found at {resolved}"
        raise FileNotFoundError(msg)

    raw = resolved.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    if not isinstance(data, dict):
        msg = f"Expected YAML mapping at root, got {type(data).__name__}"
        raise ValueError(msg)

    return _validate_and_cross_check(data)


def load_bifrost_delegation_config_with_overlay(
    default_path: Path | None = None,
    overlay_path: Path | None = None,
) -> ModelBifrostDelegationConfig:
    """Load the default config and deep-merge an optional overlay.

    The default contract ships with the repo and has empty ``endpoint_url``
    fields. The overlay (written by the installer) contains only the user's
    populated ``endpoint_url`` values. The merge produces a single config
    where overlay backend ``endpoint_url`` values override the defaults while
    all routing rules and gateway settings come exclusively from the default.

    Overlay backend IDs that do not exist in the default are silently ignored
    so that installer upgrades with new backends in the default are picked up
    automatically without requiring overlay changes.

    Args:
        default_path: Path to the default (repo-shipped) YAML. Defaults to
            ``src/omnibase_infra/configs/bifrost_delegation.yaml``.
        overlay_path: Path to the user overlay YAML. Defaults to
            ``~/.omninode/delegation/bifrost_overrides.yaml``. When the file
            does not exist, the default config is returned as-is.

    Returns:
        A validated ``ModelBifrostDelegationConfig`` with overlay values merged.

    Raises:
        FileNotFoundError: If the default config file does not exist.
        ValueError: If either YAML cannot be parsed or fails schema validation.
    """
    resolved_default = default_path or _DEFAULT_CONFIG_PATH
    resolved_overlay = overlay_path or _DEFAULT_OVERLAY_PATH

    if not resolved_default.exists():
        msg = f"Bifrost delegation default config not found at {resolved_default}"
        raise FileNotFoundError(msg)

    default_data = yaml.safe_load(resolved_default.read_text(encoding="utf-8"))
    if not isinstance(default_data, dict):
        msg = f"Expected YAML mapping at root in default, got {type(default_data).__name__}"
        raise ValueError(msg)

    if not resolved_overlay.exists():
        logger.debug(
            "No bifrost overlay found at %s; using default config only",
            resolved_overlay,
        )
        return _validate_and_cross_check(default_data)

    overlay_raw = yaml.safe_load(resolved_overlay.read_text(encoding="utf-8"))
    if not isinstance(overlay_raw, dict):
        logger.warning(
            "Bifrost overlay at %s is not a YAML mapping; ignoring it", resolved_overlay
        )
        return _validate_and_cross_check(default_data)

    merged = _merge_overlay(default_data, overlay_raw)

    logger.info(
        "Loaded bifrost delegation config with overlay from %s", resolved_overlay
    )
    return _validate_and_cross_check(merged)


@allow_any(
    "YAML-deserialized data is heterogeneous (str/int/list/dict); narrowed by isinstance guards before use"
)
def _merge_overlay(default: dict, overlay: dict) -> dict:  # type: ignore[type-arg]
    """Deep-merge overlay into default, returning a new dict.

    Only ``backends[].endpoint_url`` values are taken from the overlay.
    Routing rules, gateway settings, and all other fields come from the default.
    Overlay backends whose ``backend_id`` does not appear in the default are
    silently dropped.
    """
    merged = copy.deepcopy(default)

    overlay_backends = overlay.get("backends", [])
    if not isinstance(overlay_backends, list):
        return merged

    # Index overlay backends by backend_id for O(1) lookup.
    overlay_by_id: dict[str, dict] = {}  # type: ignore[type-arg]
    for entry in overlay_backends:
        if isinstance(entry, dict):
            bid = entry.get("backend_id", "")
            if bid:
                overlay_by_id[bid] = entry

    if not overlay_by_id:
        return merged

    # Apply overlay endpoint_url values to matching default backends only.
    default_backends = merged.get("backends", [])
    if not isinstance(default_backends, list):
        return merged

    for backend in default_backends:
        if not isinstance(backend, dict):
            continue
        bid = backend.get("backend_id", "")
        if bid and bid in overlay_by_id:
            overlay_entry = overlay_by_id[bid]
            endpoint_url = overlay_entry.get("endpoint_url", "")
            if endpoint_url:
                backend["endpoint_url"] = endpoint_url

    return merged


@allow_any(
    "YAML-deserialized dict passed to Pydantic model_validate; shape is checked by ValidationError"
)
def _validate_and_cross_check(data: dict) -> ModelBifrostDelegationConfig:  # type: ignore[type-arg]
    """Validate data against the schema and run cross-field consistency checks."""
    try:
        config = ModelBifrostDelegationConfig.model_validate(data)
    except ValidationError as exc:
        msg = f"Bifrost delegation config schema validation failed: {exc}"
        raise ValueError(msg) from exc

    declared_backend_ids = {b.backend_id for b in config.backends}

    unknown_defaults = set(config.default_backends) - declared_backend_ids
    if unknown_defaults:
        msg = f"default_backends references undeclared backend(s): {sorted(unknown_defaults)}"
        raise ValueError(msg)

    for rule in config.routing_rules:
        unknown_rule_backends = set(rule.backend_ids) - declared_backend_ids
        if unknown_rule_backends:
            msg = (
                f"Rule {rule.rule_id!s} ({rule.task_class!r}) references "
                f"undeclared backend(s): {sorted(unknown_rule_backends)}"
            )
            raise ValueError(msg)

    rule_ids = [rule.rule_id for rule in config.routing_rules]
    if len(rule_ids) != len(set(rule_ids)):
        counts: dict[object, int] = {}
        for rid in rule_ids:
            counts[rid] = counts.get(rid, 0) + 1
        duplicates = [rid for rid, count in counts.items() if count > 1]
        msg = f"Duplicate rule_id(s) detected: {duplicates}"
        raise ValueError(msg)

    logger.info(
        "Loaded bifrost delegation config v%s: %d backends, %d rules",
        config.config_version,
        len(config.backends),
        len(config.routing_rules),
    )
    return config


__all__: list[str] = [
    "load_bifrost_delegation_config",
    "load_bifrost_delegation_config_with_overlay",
]
