# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""``onex skill <name> [args]`` — single-command dispatch surface (OMN-13097).

Phase 4a of the skill-output-suppression slice
(``docs/plans/2026-06-12-skill-output-suppression-plan.md`` Phase 4 item 1).

A dispatch skill IS one CLI call (user directive 2026-06-12). This command
replaces the 24 hand-written dispatch shims: it resolves the skill via the
declarative ``skill_mapping.yaml`` registry, builds the backing node's input
payload from the skill's CLI arguments, and dispatches through the proven
receipt-mode path (``run_receipt_mode``, OMN-13094). stdout carries exactly
one typed :class:`~omnibase_core.models.dispatch.model_skill_result.ModelSkillResult`
JSON with the FULL handler result; runtime logs go to the capture file.

The skill→node mapping is DECLARATIVE DATA in ``skill_mapping.yaml`` — never
hardcoded Python branching here (ticket deliverable 2). Adding a skill is a
YAML edit plus a fixture, not a code change.

.. versionadded:: OMN-13097
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import cast

import click
import yaml
from pydantic import JsonValue, ValidationError

from omnibase_infra.cli.cli_node import _resolve_packaged_contract
from omnibase_infra.cli.model_skill_mapping_registry import ModelSkillMappingRegistry
from omnibase_infra.cli.omnimarket_drift_guard import (
    DRIFT_OVERRIDE_ENV,
    OmnimarketDriftError,
    check_omnimarket_drift,
)
from omnibase_infra.cli.prod_dispatch_locality_guard import (
    enforce_prod_dispatch_locality,
)
from omnibase_infra.cli.receipt_mode import (
    create_receipt_artifact_store,
    default_emit_socket_path,
    run_receipt_mode,
)
from omnibase_infra.cli.skill_terminal_publish import (
    publish_skill_terminal_event,
    resolve_skill_terminal_target,
)
from omnibase_infra.cli.task_class_registry import (
    TaskClassContractError,
    load_task_class_authority,
    resolve_task_class,
)
from omnibase_infra.cli.workspace_reconcile import make_workspace_reconciler
from omnibase_infra.handlers.skill_args import coerce_value as _coerce_value
from omnibase_infra.handlers.skill_args import parse_skill_args as _parse_skill_args
from omnibase_infra.handlers.skill_args import write_skill_payload as _write_payload
from omnibase_infra.handlers.skill_remote_dispatch import run_skill_on_lane
from omnibase_infra.models.cli.model_skill_mapping import ModelSkillMapping

__all__ = [
    "MAPPING_FILENAME",
    "_coerce_value",
    "load_skill_registry",
    "run_skill_by_name",
]

logger = logging.getLogger(__name__)

# Declarative skill→node mapping ships beside this module.
MAPPING_FILENAME = "skill_mapping.yaml"


@lru_cache(maxsize=1)
def load_skill_registry() -> ModelSkillMappingRegistry:
    """Load and validate the declarative skill→node mapping registry.

    Raises:
        click.ClickException: when the mapping file is missing or invalid.
    """
    mapping_path = Path(__file__).parent / MAPPING_FILENAME
    if not mapping_path.is_file():
        raise click.ClickException(
            f"Skill mapping registry not found at {mapping_path}. "
            "This file is required for 'onex skill'."
        )
    raw = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))
    try:
        return ModelSkillMappingRegistry.model_validate(raw)
    except ValidationError as exc:
        raise click.ClickException(
            f"Invalid skill mapping registry at {mapping_path}: {exc}"
        ) from exc


def _resolve_task_class(
    mapping: ModelSkillMapping, payload: dict[str, JsonValue]
) -> None:
    """Resolve the mapping's task class through the task-class contract (OMN-19407).

    The same read and the same resolution ``onex delegate`` uses: an explicit
    value is checked against the contract (an internal class admitted, an
    unroutable one refused in the contract's words), and an unset one is
    chosen by the contract's selection and declared fallback. A registry that
    cannot be read is a refusal naming it.
    """
    declared = mapping.task_class
    if declared is None:
        return
    explicit = payload.get(declared.target_field)
    prompt = payload.get(declared.prompt_field)
    try:
        resolution = resolve_task_class(
            load_task_class_authority(),
            "" if prompt is None else str(prompt),
            explicit=None if explicit is None else str(explicit),
        )
    except TaskClassContractError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"task class: {resolution.task_type} "
        f"({resolution.resolution} — {resolution.reason})",
        err=True,
    )
    payload[declared.target_field] = resolution.task_type


@click.command(
    "skill",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
@click.argument("skill_name")
@click.option(
    "--state-root",
    type=click.Path(path_type=Path),
    default=".onex_state",
    show_default=True,
    help="Root directory for disk state and capture files.",
)
@click.option(
    "--timeout",
    type=int,
    default=None,
    help="Override the skill's default dispatch timeout (seconds).",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="Capture DEBUG-level runtime logging (still never on stdout).",
)
@click.option(
    "--emit-socket",
    "emit_socket",
    type=click.Path(path_type=Path),
    default=None,
    help="Unix socket of the emit daemon (default: ~/.claude/emit.sock).",
)
@click.option(
    "--omnibase-path",
    "omnibase_path",
    type=click.Path(path_type=Path),
    envvar="OMNIBASE_PATH",
    default=None,
    help=(
        "Workspace root for the local omnimarket drift check. Bound to "
        "$OMNIBASE_PATH (OMN-16855/OMN-16852; the binding itself is "
        "OMN-14531; spelled for the product by OMN-19197) -- without it the "
        "drift guard receives no root and never fires in normal usage, even "
        "when the root is exported, because callers never pass this flag "
        "explicitly. Optional; never required."
    ),
)
@click.option(
    "--allow-omnimarket-drift",
    "allow_omnimarket_drift",
    is_flag=True,
    envvar=DRIFT_OVERRIDE_ENV,
    default=False,
    help=(
        "Dispatch even when the omnimarket co-install has drifted from the "
        "canonical clone (OMN-13930). Refusal is the DEFAULT; this is the "
        "only supported way past it, and it is named in the refusal message. "
        "Bound to $" + DRIFT_OVERRIDE_ENV + ". Results produced under an "
        "override come from an UNVERIFIED build and are not evidence."
    ),
)
@click.argument("skill_args", nargs=-1, type=click.UNPROCESSED)
def run_skill_by_name(
    skill_name: str,
    state_root: Path,
    timeout: int | None,
    verbose: bool,
    emit_socket: Path | None,
    omnibase_path: Path | None,
    allow_omnimarket_drift: bool,
    skill_args: tuple[str, ...],
) -> None:
    """Dispatch a skill to its backing node and print one typed result.

    \b
    A dispatch skill is exactly one CLI call: this resolves the declarative
    skill→node mapping, builds the node-input payload from SKILL_ARGS, and
    runs the dispatch in receipt mode — stdout is exactly one
    ModelSkillResult JSON carrying the FULL handler result; runtime logs go
    to the capture file under the state root.

    \b
    Examples:
        onex skill compliance_sweep --repos omnibase_core,omnibase_infra
        onex skill dod_verify OMN-1234 --execution-audience hosted
        onex skill delegate "summarize this paragraph" --task-type document
    """
    try:
        check_omnimarket_drift(
            omni_home=str(omnibase_path) if omnibase_path else None,
            allow_drift=allow_omnimarket_drift,
            # OMN-17190: heal in-flight instead of handing a human a command to
            # type. Bound here rather than defaulted inside the guard so the
            # guard stays a pure function for every non-CLI caller.
            reconcile=make_workspace_reconciler(
                str(omnibase_path) if omnibase_path else None
            ),
        )
    except OmnimarketDriftError as exc:
        raise click.ClickException(str(exc)) from exc

    registry = load_skill_registry()
    mapping = registry.get(skill_name)
    if mapping is None:
        known = ", ".join(sorted(s.skill_name for s in registry.skills)) or "(none)"
        raise click.ClickException(
            f"Unknown skill '{skill_name}'. Known skills: {known}"
        )

    payload = _parse_skill_args(mapping, skill_args)
    _resolve_task_class(mapping, payload)
    enforce_prod_dispatch_locality(mapping.node_name, payload)

    if mapping.remote_dispatch is not None:
        raise SystemExit(
            run_skill_on_lane(
                mapping,
                mapping.remote_dispatch,
                contract_path=_resolve_packaged_contract(mapping.node_name),
                payload=payload,
                state_root=state_root,
                timeout=timeout if timeout is not None else mapping.timeout,
                verbose=verbose,
                emit_socket=emit_socket or default_emit_socket_path(),
                workspace_root=omnibase_path,
            )
        )

    contract_path = _resolve_packaged_contract(mapping.node_name)
    payload_path = _write_payload(state_root, skill_name, payload)

    # OMN-19152: the dispatch stays on the mapping's bus (in-memory for every
    # skill today); a mapping that names a lane has its node's RETURNED result
    # published there afterwards. The callback only keeps the receipt -- it
    # runs inside receipt mode, where a raise would change the exit code.
    receipts: list[object] = []
    exit_code = run_receipt_mode(
        node_name=mapping.node_name,
        contract_path=contract_path,
        input_path=payload_path,
        state_root=state_root,
        backend_overrides={"event_bus": mapping.event_bus},
        timeout=timeout if timeout is not None else mapping.timeout,
        verbose=verbose,
        emit_socket=emit_socket or default_emit_socket_path(),
        receipt_callback=(
            receipts.append if mapping.publish_terminal_to_lane is not None else None
        ),
    )
    if mapping.publish_terminal_to_lane is not None and receipts:
        report = publish_skill_terminal_event(
            receipt=receipts[-1],
            result_model=mapping.result_model,
            contract_path=contract_path,
            lane=mapping.publish_terminal_to_lane,
            artifact_store_factory=lambda: create_receipt_artifact_store(state_root),
            resolve_target=lambda lane: resolve_skill_terminal_target(
                lane, omni_home=omnibase_path
            ),
        )
        click.echo(report.render(), err=True)
    raise SystemExit(exit_code)
