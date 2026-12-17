# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Strict Infisical resolver for the forwarder's HTTPS credential (OMN-16459)."""

from __future__ import annotations

import json
from pathlib import Path

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.handlers.handler_infisical import HandlerInfisical
from omnibase_infra.models.security import ModelInfisicalConfig
from omnibase_infra.runtime.models.model_secret_resolver_config import (
    ModelSecretResolverConfig,
)
from omnibase_infra.runtime.secret_resolver import SecretResolver


async def build_gateway_https_secret_resolver(
    *,
    bootstrap_path: Path,
    resolver_config_path: Path,
    required_ref: str,
) -> SecretResolver:
    """Build the HTTPS-only strict Infisical resolver from mounted artifacts.

    The gateway does not inherit bootstrap credentials through its environment.
    The deploy agent writes the two root-owned artifacts atomically and compose
    mounts them read-only. A direct-MSK deployment never calls this function.
    """
    try:
        bootstrap_raw = json.loads(bootstrap_path.read_text(encoding="utf-8"))
        resolver_raw = json.loads(resolver_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "gateway HTTPS ingest requires valid mounted Infisical bootstrap and "
            "secret-resolver configuration"
        ) from exc
    if (
        not isinstance(bootstrap_raw, dict)
        or bootstrap_raw.get("environment_slug") != "dev"
    ):
        raise ValueError(
            "gateway HTTPS ingest bootstrap must explicitly select the dev environment"
        )
    try:
        ModelInfisicalConfig.model_validate(bootstrap_raw)
        resolver_config = ModelSecretResolverConfig.model_validate(resolver_raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "gateway HTTPS ingest requires valid mounted Infisical bootstrap and "
            "secret-resolver configuration"
        ) from exc

    expected_mapping = next(
        (
            mapping
            for mapping in resolver_config.mappings
            if mapping.logical_name == required_ref
        ),
        None,
    )
    if (
        resolver_config.required_secrets != [required_ref]
        or resolver_config.enable_convention_fallback
        or expected_mapping is None
        or expected_mapping.source.source_type != "infisical"
    ):
        raise ValueError(
            "gateway HTTPS ingest resolver must strictly declare its required "
            "Infisical credential reference"
        )

    # HandlerInfisical validates this same parsed JSON mapping again. Passing the
    # original mapping preserves the two SecretStr source values for its auth
    # boundary; serializing the typed model in JSON mode would mask both values.
    handler_config = {str(key): value for key, value in bootstrap_raw.items()}
    handler = HandlerInfisical(ModelONEXContainer())
    await handler.initialize(handler_config)
    resolver = SecretResolver(config=resolver_config, infisical_handler=handler)
    resolver.validate_required_secrets()
    return resolver


async def resolve_gateway_https_secret(
    resolver: SecretResolver, logical_name: str
) -> str | None:
    """Expose the strict resolver's secret value only at the HTTP auth boundary."""
    resolved = await resolver.get_secret_async(logical_name)
    if resolved is None:
        return None
    return resolved.get_secret_value()


__all__ = ["build_gateway_https_secret_resolver", "resolve_gateway_https_secret"]
