# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Boot guard: a discovery skip may not take a live topic's consumer away (OMN-28028).

The discovery gate (``_contract_targets_active_runtime_packages``) skips a contract
that publishes into a package domain the runtime does not activate. It logs one INFO
line and moves on. On 2026-12-21 at 05:13Z cloud dev rolled to a build whose
``node_delegation_orchestrator`` contract had gained one publish topic in the
omniintelligence domain (omnimarket#8237). Dev activates omnibase_infra and omnimarket
only, so every runtime pod skipped the orchestrator (34 skips, against 33 on the build
before), ``onex.cmd.omnibase-infra.delegation-request.v1`` lost its consumer, and every
delegation request went to the DLQ for three hours. Nothing failed at boot.

This guard reads the skips discovery recorded and each skipped contract's own
``event_bus.subscribe_topics``. A skip whose contract consumes a topic in an active
domain is a *serving skip*: the topic keeps its producers and loses its consumer.
Under ``ONEX_WIRING_STRICT_MODE`` (on in every cloud runtime) a serving skip that is
not acknowledged below fails boot; without it the runtime logs it at ERROR. The fix
for a new one is the contract's ``compatibility_publish_topics`` (the topic it
publishes into an inactive domain) or activating that domain, never this list.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Final

from omnibase_infra.contracts.contract_yaml import read_contract_yaml
from omnibase_infra.errors import RuntimeHostError
from omnibase_infra.models.model_serving_skip import ModelServingSkip
from omnibase_infra.runtime.auto_wiring.models import ModelAutoWiringManifest
from omnibase_infra.utils.util_runtime_packages import (
    ENV_ACTIVE_RUNTIME_PACKAGES,
    get_active_runtime_packages,
    is_runtime_topic_active,
)

logger = logging.getLogger(__name__)

SERVING_SKIP_MARKER: Final = "DISCOVERY_SKIP_LEAVES_TOPIC_WITHOUT_CONSUMER"
_STRICT_ENV: Final = "ONEX_WIRING_STRICT_MODE"

# Serving skips already present when this guard landed, measured with
# discover_contracts() inside the dev runtime image (sha256:d7a0a44f) and the staging
# one (sha256:b6a4e169) on 2026-12-21, under both package sets a cloud runtime declares
# (omnibase_infra,omnimarket and omnibase_infra). Each is a topic that has had no
# consumer on those runtimes. Shrink-only: remove an entry in the change that fixes it.
ACKNOWLEDGED_SERVING_SKIPS: Final[Mapping[str, str]] = {
    "node_llm_inference_effect": (
        "consumes onex.cmd.omnibase-infra.llm-inference-request.v1, publishes into omniintelligence"
    ),
    "emit_daemon": (
        "consumes onex.cmd.omnimarket.emit-daemon-lifecycle.v1, publishes into omniclaude and omniintelligence"
    ),
    "node_filesystem_crawler_effect": (
        "consumes onex.cmd.omnimarket.filesystem-crawl-start.v1, publishes into omnimemory"
    ),
    "pattern_b_broker": (
        "consumes onex.evt.omnimarket.pattern-b-dispatch-completed.v1, publishes into omniclaude"
    ),
}


def _consumer_side(raw: object, fallback_name: str) -> tuple[str, tuple[str, ...]]:
    """A contract's declared name and subscribe topics, from its parsed YAML."""
    if not isinstance(raw, dict):
        return fallback_name, ()
    name = raw.get("name")
    event_bus = raw.get("event_bus")
    topics = event_bus.get("subscribe_topics") if isinstance(event_bus, dict) else None
    return (
        name if isinstance(name, str) and name else fallback_name,
        tuple(t for t in topics if isinstance(t, str))
        if isinstance(topics, list)
        else (),
    )


def find_serving_skips(
    manifest: ModelAutoWiringManifest,
    active_packages: frozenset[str] | None,
) -> tuple[ModelServingSkip, ...]:
    """Every inactive-domain skip whose contract consumes a topic in an active domain."""
    found: list[ModelServingSkip] = []
    for skip in manifest.skips:
        if skip.reason != "inactive_runtime_package":
            continue
        name, topics = _consumer_side(
            read_contract_yaml(skip.contract_path), skip.contract_path.parent.name
        )
        active_topics = tuple(
            t for t in topics if is_runtime_topic_active(t, active_packages)
        )
        if active_topics:
            found.append(
                ModelServingSkip(
                    contract_name=name,
                    contract_path=skip.contract_path,
                    active_subscribe_topics=active_topics,
                )
            )
    return tuple(found)


def enforce_serving_skip_guard(
    manifest: ModelAutoWiringManifest,
    environ: Mapping[str, str] | None = None,
) -> tuple[ModelServingSkip, ...]:
    """Fail boot (strict mode) or log at ERROR for each serving skip not acknowledged.

    Returns the unacknowledged serving skips. Raises :class:`RuntimeHostError` when
    ``ONEX_WIRING_STRICT_MODE`` is on and there is at least one.
    """
    env = os.environ if environ is None else environ
    active = get_active_runtime_packages(env.get(ENV_ACTIVE_RUNTIME_PACKAGES, ""))
    new = tuple(
        s
        for s in find_serving_skips(manifest, active)
        if s.contract_name not in ACKNOWLEDGED_SERVING_SKIPS
    )
    if not new:
        return new
    detail = "; ".join(
        f"{s.contract_name} ({s.contract_path}) consumes "
        f"{', '.join(s.active_subscribe_topics)}"
        for s in new
    )
    message = (
        f"{SERVING_SKIP_MARKER}: discovery skipped {len(new)} contract(s) that publish "
        f"into an inactive runtime package domain but consume topics in an active one, "
        f"so those topics have no consumer on this runtime: {detail}. Put each inactive "
        f"publish topic in the contract's compatibility_publish_topics, or activate its "
        f"domain in {ENV_ACTIVE_RUNTIME_PACKAGES}."
    )
    logger.error(message)
    if env.get(_STRICT_ENV, "").lower() in ("1", "true"):
        raise RuntimeHostError(message)
    return new


__all__ = [
    "ACKNOWLEDGED_SERVING_SKIPS",
    "SERVING_SKIP_MARKER",
    "enforce_serving_skip_guard",
    "find_serving_skips",
]
