# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The overlay home's ``runtime_lane_env`` overlay as a second source of a lane's env (OMN-22634).

The host deploy agent builds a lane's compose environment from the operator store and, for the dev
lane, the lane's deployment fragment. The overlay home (the private repository of deployment overlays)
holds ``overlays/runtime_lane_env/overlay.yaml``: a schema version and, per runtime lane id, the env that
lane's deploys take. The agent reads it from the clone its unit names in ``DEPLOY_AGENT_OVERLAY_HOME_CLONE``
at the clone's ``origin/main``, never its working tree, and puts each lane's env through the fragment
parser it passes in, so both sources share one allowlist and one set of line rules.

The variable has no default: a unit that names no clone reads no overlay-home source, and a unit that
names a clone the agent cannot read refuses, because a clone that cannot be read is not the same as an
overlay that holds nothing. A key the two sources set to different values is refused by name, never
resolved by picking one.

Loaded by path by the standalone agent (``executor.load_dev_boot_guard``), so it imports the standard
library, pyyaml and omnibase_core only.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

from omnibase_infra.handlers.util_runtime_lane_store import (
    FragmentParser,
    OverlayHomeLaneEnvError,
    overlay_home_clone,
    overlay_home_lane_env_declaration,
    parse_overlay_home_lane_env,
    read_overlay_home_lane_env,
)

__all__ = [
    "LoggedLaneEnv",
    "OverlayHomeLaneEnvError",
    "declaration",
    "lane_env_with_overlay_home",
    "merge_lane_env_sources",
    "overlay_home_clone",
    "parse_overlay_home_lane_env",
    "read_overlay_home_lane_env",
]

logger = logging.getLogger(__name__)


def declaration(execution: ModuleType) -> Mapping[str, object]:
    """The node contract's ``config.overlay_home_lane_env``: clone variable, ref, overlay path, read timeout.

    ``execution`` is the deploy agent's executor module, which locates the agent's checkout, as for
    the estimator build's settings.
    """
    module_file = execution.__file__
    if not module_file:
        raise OverlayHomeLaneEnvError(
            "the overlay home source needs the deploy agent source location"
        )
    contract = (
        Path(module_file).resolve().parents[3]
        / "src/omnibase_infra/nodes/node_setup_local_provision_effect/contract.yaml"
    )
    return overlay_home_lane_env_declaration(contract)


def merge_lane_env_sources(
    fragment: Mapping[str, str], overlay_home: Mapping[str, str]
) -> dict[str, str]:
    """The two sources' env as one, refusing a key they set to different values."""
    conflicts = sorted(
        key
        for key in fragment.keys() & overlay_home.keys()
        if fragment[key] != overlay_home[key]
    )
    if conflicts:
        raise OverlayHomeLaneEnvError(
            f"{', '.join(conflicts)} set to different values by the deployment fragment and "
            "the overlay home's runtime_lane_env overlay; set each key in one source, "
            "or the same value in both"
        )
    return {**fragment, **overlay_home}


class LoggedLaneEnv:
    """The env last logged, so a change is logged once, not per compose command."""

    last: dict[str, str] | None = None


def lane_env_with_overlay_home(
    execution: ModuleType,
    fragment_env: Mapping[str, str],
    environ: Mapping[str, str],
    *,
    lane_id: str,
    fragment_clone: Path,
    parse_fragment: FragmentParser,
) -> dict[str, str]:
    """``fragment_env`` plus the overlay home's env for ``lane_id``, when the unit names a clone.

    Logs the merged env once per change: names and values of non-secret lane settings, the
    same line the agent logged for the fragment alone.
    """
    declared = declaration(execution)
    clone = overlay_home_clone(environ, declared)
    overlay = dict(fragment_env)
    if clone is not None:
        overlay = merge_lane_env_sources(
            fragment_env,
            read_overlay_home_lane_env(
                clone, lane_id, declared=declared, parse_fragment=parse_fragment
            ),
        )
    if overlay != LoggedLaneEnv.last:
        logger.info(
            "lane env fragment for %s from %s%s: %s",
            lane_id,
            fragment_clone,
            f" and {clone}" if clone is not None else "",
            ", ".join(f"{k}={v}" for k, v in sorted(overlay.items())) or "none",
        )
        LoggedLaneEnv.last = dict(overlay)
    return overlay
