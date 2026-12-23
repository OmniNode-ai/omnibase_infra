# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Declarative ``onex skill`` → backing-node mapping model (OMN-13097).

Phase 4a of the skill-output-suppression slice
(``docs/plans/2026-06-12-skill-output-suppression-plan.md`` Phase 4 item 1).

``onex skill <name> [args]`` is the single-command dispatch surface that
replaces the 24 hand-written dispatch shims. The skill→node mapping is
DECLARATIVE DATA — it lives in ``skill_mapping.yaml`` beside this module and
is loaded into these frozen, typed models; it is NEVER hardcoded as Python
branching in the command (ticket deliverable 2). Each entry declares:

- the backing ONEX node (resolved via the ``onex.nodes`` entry-point group,
  exactly like ``onex node``),
- how the skill's CLI arguments map onto fields of the node's contract input
  model (name, type, default, required),
- optionally, which payload fields carry a task class resolved by the
  task-class contract through the registry (the delegate skill's
  ``task_type``; OMN-19407 replaced the keyword classifier that was here),
- static payload fields the node requires regardless of args.

.. versionadded:: OMN-13097
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from omnibase_infra.cli.model_skill_arg_spec import ModelSkillArgSpec
from omnibase_infra.cli.model_skill_task_class_resolution import (
    ModelSkillTaskClassResolution,
)
from omnibase_infra.models.cli.model_skill_remote_dispatch import (
    ModelSkillRemoteDispatch,
)

__all__ = ["ModelSkillMapping"]


class ModelSkillMapping(BaseModel):
    """One ``onex skill <name>`` → backing node mapping."""

    model_config = ConfigDict(frozen=True, extra="forbid", regex_engine="python-re")

    skill_name: str = Field(
        ...,
        min_length=1,
        description="Skill name as invoked: 'onex skill <skill_name>'.",
    )
    node_name: str = Field(
        ...,
        min_length=1,
        description=(
            "Backing node registered under the 'onex.nodes' entry-point group."
        ),
    )
    result_model: str | None = Field(
        default=None,
        min_length=1,
        pattern=r"^(?!omnimarket\.)",
        description=(
            "OPTIONAL FQN of a core or infra result model; a market package is "
            "refused (OMN-23143), the receipt stamps the handler's own model."
        ),
    )
    event_bus: str = Field(
        default="inmemory",
        description="event_bus backend override for the dispatch.",
    )
    publish_terminal_to_lane: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "OMN-19152: a declared lane id. After the in-memory dispatch has "
            "returned, the node's returned result is published to the "
            "contract's terminal_event topic on this lane's broker. Fail-soft: "
            "a failed publish never changes the result or the exit code. None "
            "publishes nothing."
        ),
    )
    remote_dispatch: ModelSkillRemoteDispatch | None = Field(
        default=None,
        description=(
            "OMN-21110: when set, the command is published to this lane and the "
            "correlated reply awaited, with no handler hosted in this process. "
            "None dispatches in this process on ``event_bus``."
        ),
    )
    timeout: int = Field(
        default=300,
        gt=0,
        description="Max dispatch execution time in seconds.",
    )
    args: tuple[ModelSkillArgSpec, ...] = Field(
        default=(),
        description="Declarative CLI-arg → payload-field specs.",
    )
    static_payload: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Payload fields injected regardless of supplied args.",
    )
    task_class: ModelSkillTaskClassResolution | None = Field(
        default=None,
        description=(
            "When set, the task class is resolved by the task-class contract "
            "read through the registry, as `onex delegate` resolves it."
        ),
    )

    @model_validator(mode="after")
    def _validate_single_positional(self) -> ModelSkillMapping:
        positionals = [a for a in self.args if a.positional]
        if len(positionals) > 1:
            raise ValueError(
                f"skill '{self.skill_name}': at most one positional arg allowed, "
                f"got {len(positionals)}"
            )
        return self
