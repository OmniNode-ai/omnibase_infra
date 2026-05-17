# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""overlay_from_env_dict: classify env key-value pairs into ModelOverlayFile sections."""

from __future__ import annotations

from typing import Literal, overload

from omnibase_core.enums.enum_overlay_scope import EnumOverlayScope
from omnibase_core.models.overlay.model_overlay_file import ModelOverlayFile
from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.runtime.config_discovery.transport_config_map import (
    TransportConfigMap,
)

# Prefix-based fallback classification for keys not in the canonical map.
# These cover common real-world keys that are known transport-affiliated but
# not in the strict Infisical fetch set (e.g., KAFKA_BOOTSTRAP_SERVERS).
_PREFIX_TO_TRANSPORT: dict[str, EnumInfraTransportType] = {
    "POSTGRES_": EnumInfraTransportType.DATABASE,
    "KAFKA_": EnumInfraTransportType.KAFKA,
    "VALKEY_": EnumInfraTransportType.VALKEY,
    "REDIS_": EnumInfraTransportType.VALKEY,
    "INFISICAL_": EnumInfraTransportType.INFISICAL,
    "HTTP_": EnumInfraTransportType.HTTP,
    "GRPC_": EnumInfraTransportType.GRPC,
    "MCP_": EnumInfraTransportType.MCP,
    "QDRANT_": EnumInfraTransportType.QDRANT,
    "GRAPH_": EnumInfraTransportType.GRAPH,
    "LLM_": EnumInfraTransportType.LLM,
    "FS_": EnumInfraTransportType.FILESYSTEM,
}


def _build_reverse_key_map() -> dict[str, EnumInfraTransportType]:
    """Build exact-key → transport map from TransportConfigMap canonical keys."""
    result: dict[str, EnumInfraTransportType] = {}
    for transport in EnumInfraTransportType:
        for key in TransportConfigMap.keys_for_transport(transport):
            result[key] = transport
    return result


_EXACT_KEY_MAP: dict[str, EnumInfraTransportType] = _build_reverse_key_map()


def _classify_key(key: str) -> EnumInfraTransportType | None:
    """Classify a single env key into a transport type.

    First checks the canonical exact-key map, then falls back to prefix matching.
    Returns None if unclassified.
    """
    if key in _EXACT_KEY_MAP:
        return _EXACT_KEY_MAP[key]
    for prefix, transport in _PREFIX_TO_TRANSPORT.items():
        if key.startswith(prefix):
            return transport
    return None


@overload
def overlay_from_env_dict(
    env_dict: dict[str, str],
    *,
    environment: str = ...,
    scope: EnumOverlayScope = ...,
    allow_unclassified: bool = ...,
    return_warnings: Literal[False] = ...,
) -> ModelOverlayFile:
    pass


@overload
def overlay_from_env_dict(
    env_dict: dict[str, str],
    *,
    environment: str = ...,
    scope: EnumOverlayScope = ...,
    allow_unclassified: bool = ...,
    return_warnings: Literal[True],
) -> tuple[ModelOverlayFile, list[str]]:
    pass


def overlay_from_env_dict(
    env_dict: dict[str, str],
    *,
    environment: str = "dev",
    scope: EnumOverlayScope = EnumOverlayScope.ENV,
    allow_unclassified: bool = False,
    return_warnings: bool = False,
) -> ModelOverlayFile | tuple[ModelOverlayFile, list[str]]:
    """Classify env key-value pairs into a ModelOverlayFile.

    Transport section keys use EnumInfraTransportType.value (e.g. "db", "kafka").
    Classification uses TransportConfigMap.keys_for_transport() for exact matches,
    then falls back to key prefix heuristics for common real-world keys.

    Args:
        env_dict: Dict of env key→value pairs to classify.
        environment: Overlay environment label (e.g. "dev", "prod").
        scope: Overlay scope tier.
        allow_unclassified: When True, place unclassified keys in services.unclassified.
            When False, collect them as warnings (returned if return_warnings=True).
        return_warnings: When True, return tuple of (overlay, warnings_list).

    Returns:
        ModelOverlayFile, or tuple[ModelOverlayFile, list[str]] when return_warnings=True.
    """
    transports: dict[str, dict[str, str]] = {}
    services: dict[str, dict[str, str]] = {}
    warnings: list[str] = []

    for key, value in env_dict.items():
        transport = _classify_key(key)
        if transport is not None:
            section = transport.value
            if section not in transports:
                transports[section] = {}
            transports[section][key] = value
        elif allow_unclassified:
            if "unclassified" not in services:
                services["unclassified"] = {}
            services["unclassified"][key] = value
        else:
            warnings.append(
                f"Key '{key}' could not be classified into any transport section. "
                "It will be omitted from the overlay. Pass allow_unclassified=True "
                "to place it in services.unclassified."
            )

    overlay = ModelOverlayFile.model_validate(
        {
            "overlay_version": "1.0.0",
            "environment": environment,
            "scope": scope.value,
            "transports": transports,
            "services": services,
        }
    )

    if return_warnings:
        return overlay, warnings
    return overlay


__all__ = ["overlay_from_env_dict"]
