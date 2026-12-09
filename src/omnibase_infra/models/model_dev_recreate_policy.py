# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The declared dev recreate window (OMN-25912)."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

ENV_WINDOW_SECONDS = "DEV_RECREATE_WINDOW_SECONDS"
ENV_OFFSET_SECONDS = "DEV_RECREATE_WINDOW_OFFSET_SECONDS"
ENV_GRACE_SECONDS = "DEV_RECREATE_START_GRACE_SECONDS"
ENV_PINNED_PREFIXES = "DEV_RECREATE_PINNED_FIX_REQUESTER_PREFIXES"
ENV_RELEASED_PREFIXES = "DEV_RECREATE_RELEASED_REQUESTER_PREFIXES"
ENV_RELEASED_MIN_GAP_SECONDS = "DEV_RECREATE_RELEASED_MIN_GAP_SECONDS"


def _prefixes(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


class ModelDevRecreatePolicy(BaseModel):
    """The declared window. Every value is read from runtime-policy.env, none is a literal."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    window_seconds: int = Field(ge=1)
    offset_seconds: int = Field(ge=0)
    start_grace_seconds: int = Field(ge=0)
    pinned_fix_requester_prefixes: tuple[str, ...] = ()
    #: OMN-26703: requesters a build the agent itself judged overdue asks as. They recreate
    #: off the hour, but never twice inside one window.
    released_requester_prefixes: tuple[str, ...] = ()
    #: OMN-26703: the least time between two recreates when the later one is a released
    #: request; ``None`` holds it a whole window. The operator ruling of 2026-11-17T23:39:55Z
    #: allows one batched dev restart per 30 minutes, so a released build is never held longer.
    released_min_gap_seconds: int | None = Field(default=None, ge=1)

    def released_gap_seconds(self) -> int:
        """The gap a released request waits after the last recreate."""
        if self.released_min_gap_seconds is None:
            return self.window_seconds
        return min(self.released_min_gap_seconds, self.window_seconds)

    def render_env(self) -> dict[str, str]:
        """The policy as the env names the deploy agent reads."""
        return {
            ENV_WINDOW_SECONDS: str(self.window_seconds),
            ENV_OFFSET_SECONDS: str(self.offset_seconds),
            ENV_GRACE_SECONDS: str(self.start_grace_seconds),
            ENV_PINNED_PREFIXES: ",".join(self.pinned_fix_requester_prefixes),
            ENV_RELEASED_PREFIXES: ",".join(self.released_requester_prefixes),
            ENV_RELEASED_MIN_GAP_SECONDS: (
                ""
                if self.released_min_gap_seconds is None
                else str(self.released_min_gap_seconds)
            ),
        }

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> ModelDevRecreatePolicy:
        """Read the policy; an absent or malformed value refuses, there is no fallback."""
        missing = [
            name
            for name in (ENV_WINDOW_SECONDS, ENV_OFFSET_SECONDS, ENV_GRACE_SECONDS)
            if not env.get(name, "").strip()
        ]
        if missing:
            raise ValueError(
                "the dev recreate window policy is not declared: " + ", ".join(missing)
            )
        prefixes = _prefixes(env.get(ENV_PINNED_PREFIXES, ""))
        return cls(
            window_seconds=int(env[ENV_WINDOW_SECONDS]),
            offset_seconds=int(env[ENV_OFFSET_SECONDS]),
            start_grace_seconds=int(env[ENV_GRACE_SECONDS]),
            pinned_fix_requester_prefixes=prefixes,
            released_requester_prefixes=_prefixes(env.get(ENV_RELEASED_PREFIXES, "")),
            released_min_gap_seconds=(
                int(env[ENV_RELEASED_MIN_GAP_SECONDS])
                if env.get(ENV_RELEASED_MIN_GAP_SECONDS, "").strip()
                else None
            ),
        )
