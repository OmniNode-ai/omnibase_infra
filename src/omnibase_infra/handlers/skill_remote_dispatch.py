# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Dispatch one ``onex skill`` command to a deployed lane, hosting nothing (OMN-21110)."""

from __future__ import annotations

import functools
import os
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import click
from pydantic import JsonValue

from omnibase_infra.cli.delegate_lane_credentials import resolve_lane_binding
from omnibase_infra.cli.delegate_locus import (
    DelegateLocusRefusedError,
    rebind_wait_for_timeout,
    resolve_delegate_locus,
)
from omnibase_infra.cli.model_skill_terminal_publish_target import (
    ModelSkillTerminalPublishTarget,
)
from omnibase_infra.cli.receipt_mode import run_receipt_mode
from omnibase_infra.enums.enum_delegate_locus import EnumDelegateLocus
from omnibase_infra.event_bus.lane_client_transport_binding import (
    bind_lane_client_transport,
)
from omnibase_infra.handlers.skill_args import write_skill_payload
from omnibase_infra.handlers.skill_remote_runtime import SkillRemoteRequestRuntime
from omnibase_infra.models.cli.model_skill_mapping import ModelSkillMapping
from omnibase_infra.models.cli.model_skill_remote_dispatch import (
    ModelSkillRemoteDispatch,
)


def _lane_target(
    lane: str, workspace_root: Path | None
) -> ModelSkillTerminalPublishTarget:
    """The lane's declared broker and this machine's identity for it."""
    environ = dict(os.environ)
    if workspace_root is not None:
        environ["OMNIBASE_PATH"] = str(workspace_root)
    selection, transport = resolve_lane_binding(lane, environ=environ)
    return ModelSkillTerminalPublishTarget(
        lane=lane,
        bootstrap_servers=selection.bootstrap_servers,
        transport=transport,
    )


def run_skill_on_lane(
    mapping: ModelSkillMapping,
    remote: ModelSkillRemoteDispatch,
    *,
    contract_path: Path,
    payload: dict[str, JsonValue],
    state_root: Path,
    timeout: int,
    verbose: bool,
    emit_socket: Path,
    workspace_root: Path | None,
) -> int:
    """Publish the skill's command to its lane and print the reply's receipt.

    The lane must have a consumer bound to the command topic, else the run is
    refused before anything is published. Nothing falls back to this process.
    """
    # Why: deferred so every other skill does not load the delegate command.
    from omnibase_infra.cli.cli_delegate import resolve_delegate_tenant

    try:
        tenant_id = cast(
            "str",
            resolve_delegate_tenant(in_process=False, environ=os.environ),
        )
        target = _lane_target(remote.lane, workspace_root)
    except Exception as exc:
        raise click.ClickException(
            f"cannot dispatch '{mapping.skill_name}' to lane '{remote.lane}': {exc}"
        ) from exc
    binding = (
        bind_lane_client_transport(target.transport)
        if target.transport is not None
        else nullcontext()
    )
    with binding:
        try:
            decision = resolve_delegate_locus(
                requested=EnumDelegateLocus.DEPLOYED_LANE,
                bus="kafka",
                kafka_bootstrap=target.bootstrap_servers,
                contract_path=contract_path,
                shared_bus_value="kafka",
                rebind_wait_seconds=rebind_wait_for_timeout(timeout),
            )
        except DelegateLocusRefusedError as exc:
            raise click.ClickException(f"{exc} [lane '{remote.lane}']") from exc
        body: dict[str, JsonValue] = {
            remote.request_field: payload,
            remote.access_field: {"tenant_id": tenant_id},
        }
        return run_receipt_mode(
            node_name=mapping.node_name,
            contract_path=contract_path,
            input_path=write_skill_payload(state_root, mapping.skill_name, body),
            state_root=state_root,
            backend_overrides={
                "event_bus": "kafka",
                "kafka_bootstrap": target.bootstrap_servers,
            },
            timeout=timeout,
            verbose=verbose,
            emit_socket=emit_socket,
            host_handlers=False,
            locus_decision=decision,
            runtime_factory=functools.partial(
                SkillRemoteRequestRuntime,
                tenant_id=tenant_id,
                dispatch_record={
                    "handler_locus": "dispatched",
                    "lane": remote.lane,
                    "command_topic": decision.command_topic,
                    "consumer_groups": list(decision.lane_consumer_groups),
                },
            ),
        )
