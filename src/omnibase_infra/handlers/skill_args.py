# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""``onex skill`` arguments to the backing node's input payload (OMN-13097)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import cast

import click
from pydantic import JsonValue

from omnibase_infra.cli.enum_skill_arg_type import EnumSkillArgType
from omnibase_infra.cli.model_skill_arg_spec import ModelSkillArgSpec
from omnibase_infra.models.cli.model_skill_mapping import ModelSkillMapping

# Internal scratch for the constructed input payload lives under the state
# root, NEVER /tmp (feedback_no_tmp_use_workspace.md). run_id-suffixed names
# avoid collisions between parallel dispatches.
_TMP_DIR_NAME = "tmp"


def coerce_value(spec: ModelSkillArgSpec, raw: str) -> JsonValue:
    """Coerce a raw CLI string to the spec's declared type. Fail fast."""
    if spec.arg_type is EnumSkillArgType.STRING:
        return raw
    if spec.arg_type is EnumSkillArgType.INTEGER:
        try:
            return int(raw)
        except ValueError as exc:
            raise click.ClickException(
                f"--{spec.name} expects an integer, got {raw!r}"
            ) from exc
    if spec.arg_type is EnumSkillArgType.STRING_LIST:
        return [item.strip() for item in raw.split(",") if item.strip()]
    if spec.arg_type is EnumSkillArgType.JSON:
        try:
            return cast("JsonValue", json.loads(raw))
        except json.JSONDecodeError as exc:
            raise click.ClickException(
                f"--{spec.name} expects valid JSON, got {raw!r}: {exc}"
            ) from exc
    # BOOLEAN is a presence flag and never reaches value coercion.
    raise click.ClickException(
        f"--{spec.name}: value coercion not supported for {spec.arg_type}"
    )


def parse_skill_args(
    mapping: ModelSkillMapping, extra: tuple[str, ...]
) -> dict[str, JsonValue]:
    """Parse trailing ``onex skill`` tokens into a node-input payload.

    Boolean specs are presence flags (``--dry-run``); typed specs take the
    next token (``--repos a,b``). A single positional spec collects all
    non-flag trailing tokens, joined with spaces.

    Raises:
        click.ClickException: on unknown flags, missing values, missing
            required args, or coercion failure.
    """
    by_flag = {spec.name: spec for spec in mapping.args if not spec.positional}
    positional_spec = next((s for s in mapping.args if s.positional), None)

    payload: dict[str, JsonValue] = dict(mapping.static_payload)
    positional_tokens: list[str] = []
    seen: set[str] = set()

    tokens = list(extra)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--"):
            flag = token[2:]
            spec = by_flag.get(flag)
            if spec is None:
                raise click.ClickException(
                    f"Unknown argument '--{flag}' for skill '{mapping.skill_name}'."
                )
            if spec.arg_type is EnumSkillArgType.BOOLEAN:
                payload[spec.payload_field] = True
                seen.add(spec.name)
                i += 1
                continue
            if i + 1 >= len(tokens):
                raise click.ClickException(f"--{flag} requires a value.")
            payload[spec.payload_field] = coerce_value(spec, tokens[i + 1])
            seen.add(spec.name)
            i += 2
            continue
        positional_tokens.append(token)
        i += 1

    if positional_tokens:
        if positional_spec is None:
            raise click.ClickException(
                f"Skill '{mapping.skill_name}' takes no positional arguments; "
                f"got {positional_tokens!r}."
            )
        payload[positional_spec.payload_field] = " ".join(positional_tokens)
        seen.add(positional_spec.name)

    # Apply defaults for unset, non-required args; enforce required args.
    for spec in mapping.args:
        if spec.name in seen:
            continue
        if spec.required:
            label = "positional argument" if spec.positional else f"--{spec.name}"
            raise click.ClickException(
                f"Skill '{mapping.skill_name}' requires {label}."
            )
        if spec.arg_type is EnumSkillArgType.BOOLEAN and spec.default is not None:
            payload.setdefault(spec.payload_field, bool(spec.default))
        elif spec.default is not None:
            payload[spec.payload_field] = spec.default

    return payload


def write_skill_payload(
    state_root: Path, skill_name: str, payload: dict[str, JsonValue]
) -> Path:
    """Write the input payload to a run_id-suffixed file under the state root."""
    tmp_dir = state_root / _TMP_DIR_NAME
    tmp_dir.mkdir(parents=True, exist_ok=True)
    payload_path = tmp_dir / f"{skill_name}-{uuid.uuid4()}.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload_path
