# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The delegate request ``onex delegate`` sends, built from its flags.

Every optional field is set only when the caller supplied it: the consumer's
request model declares ``extra="forbid"``, so a null would be a shape change on
every existing caller's payload. Keys a released consumer may not declare ride
in the ``metadata`` map, which every released request consumer accepts.

Moved out of ``omnibase_infra.cli.cli_delegate`` when the session model joined
the metadata (OMN-20557), so the command line module only shrinks. The caller's
lane and session arrive as plain strings, so this module imports nothing from
the command line package, and every metadata write is collision-checked.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from pathlib import Path

import yaml

from omnibase_core.enums.enum_delegation_traffic_class import (
    EnumDelegationTrafficClass,
)
from omnibase_core.models.delegation.wire.model_delegation_provenance import (
    ModelDelegationProvenance,
)
from omnibase_infra.models.delegation.model_delegate_session_model import (
    ModelDelegateSessionModel,
)

__all__ = [
    "DELEGATE_CALLER_LANE_METADATA_KEY",
    "DELEGATE_TICKET_METADATA_KEY",
    "build_delegate_provenance",
    "build_delegate_request_payload",
    "load_flag_checked_probe_ladder",
    "load_probe_ladder",
]

#: The request ``metadata`` key that names the ticket a delegation works
#: (OMN-19514). omnimarket's delegate-skill handler reads the same key.
DELEGATE_TICKET_METADATA_KEY = "ticket_id"

#: The request ``metadata`` key naming the caller's lane (OMN-19860). The one
#: definition: ``omnibase_infra.cli.delegate_caller`` imports it from here, so
#: this module depends on nothing in the command line package and the key cannot
#: drift. omnimarket's delegate-skill handler and projection read the same key.
DELEGATE_CALLER_LANE_METADATA_KEY = "caller_lane"


def _merge_metadata(
    metadata: dict[str, str], entries: Mapping[str, str], source: str
) -> None:
    """Add ``entries`` to ``metadata``; refuse a key already written.

    Every metadata source goes through here, so ticket, caller lane, lineage,
    named tests and the session model are each written once, never overwritten.
    """
    clash = sorted(entries.keys() & metadata.keys())
    if clash:
        raise ValueError(
            f"request metadata already names {clash}; {source} is written once, "
            "never overwritten"
        )
    metadata.update(entries)


def build_delegate_provenance(
    *, source: str, traffic_class: str | None, source_surface: str | None
) -> dict[str, object] | None:
    """The typed provenance the traffic flags describe, or ``None`` when unset.

    Raises ``ValueError`` when the core provenance model refuses the pair, such
    as synthetic traffic with no ``source_surface`` (OMN-23163).
    """
    if traffic_class is None and source_surface is None:
        return None
    return ModelDelegationProvenance(
        source=source,
        traffic_class=EnumDelegationTrafficClass(
            traffic_class or EnumDelegationTrafficClass.UNCLASSIFIED
        ),
        source_surface=source_surface,
    ).model_dump(mode="json")


def load_probe_ladder(
    path: Path | None, *, traffic_class: str | None
) -> dict[str, object] | None:
    """The committed ladder file's mapping, or ``None`` when no file was named.

    A probe ladder forces a climb on purpose, so only synthetic traffic may
    carry one (OMN-23164). Raises ``ValueError`` when a file is named without
    ``--traffic-class synthetic``, or when the file is not a YAML or JSON
    mapping. The consumer's request model owns the ladder's own shape.
    """
    if path is None:
        return None
    if traffic_class != EnumDelegationTrafficClass.SYNTHETIC.value:
        raise ValueError("--probe-ladder is only valid with --traffic-class synthetic")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"--probe-ladder file {path} is unreadable: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"--probe-ladder file {path} must hold a mapping of rungs")
    return {str(key): value for key, value in loaded.items()}


def load_flag_checked_probe_ladder(
    path: Path | None, *, traffic_class: str | None, source_surface: str | None
) -> dict[str, object] | None:
    """Refuse a bad traffic flag pair, then load the probe ladder (OMN-23163).

    The command calls this while it validates its arguments, so synthetic
    traffic with no ``source_surface`` is refused before any host preflight.
    The source used here only satisfies the model: the request's own ``source``
    is stamped when the payload is built.
    """
    build_delegate_provenance(
        source="argument-check",
        traffic_class=traffic_class,
        source_surface=source_surface,
    )
    return load_probe_ladder(path, traffic_class=traffic_class)


def build_delegate_request_payload(
    *,
    prompt: str,
    task_type: str,
    source: str,
    max_tokens: int | None,
    correlation_id: uuid.UUID,
    acceptance_criteria: tuple[str, ...] = (),
    quality_contract_mode: str | None = None,
    response_contract: dict[str, object] | None = None,
    system_prompt: str | None = None,
    requested_timeout_seconds: int | None = None,
    backend_id: str | None = None,
    model: str | None = None,
    ticket_id: str | None = None,
    caller_lane: str | None = None,
    session_id: str | None = None,
    tenant_id: str | None = None,
    trace_id: uuid.UUID | None = None,
    span_id: uuid.UUID | None = None,
    lineage: Mapping[str, str] | None = None,
    named_tests: Mapping[str, str] | None = None,
    session_model: str | None = None,
    traffic_class: str | None = None,
    source_surface: str | None = None,
    probe_ladder: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build the delegate request, setting only the fields the caller supplied.

    ``traffic_class`` and ``source_surface`` (OMN-23163) are stamped on the
    request's typed ``provenance`` field, whose ``source`` is the request's own
    ``source``. The core provenance model owns the rule that synthetic traffic
    names its producer surface; its refusal surfaces here as a ``ValueError``,
    before anything is written or dispatched.
    """
    payload: dict[str, object] = {
        "prompt": prompt,
        "task_type": task_type,
        "source": source,
        "correlation_id": str(correlation_id),
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if acceptance_criteria:
        payload["acceptance_criteria"] = list(acceptance_criteria)
    if quality_contract_mode is not None:
        payload["quality_contract_mode"] = quality_contract_mode
    if response_contract is not None:
        payload["response_contract"] = response_contract
    if system_prompt is not None:
        payload["system_prompt"] = system_prompt
    if requested_timeout_seconds is not None:
        payload["requested_timeout_seconds"] = requested_timeout_seconds
    # OMN-19124: the caller's explicit rung pin, written under the field name
    # the node contract already declares. Omitted entirely when unset, like
    # every other optional field here, because ``ModelDelegateSkillRequest``
    # declares ``extra="forbid"`` and a null would be a shape change on every
    # existing caller's payload.
    if backend_id is not None:
        payload["backend_id"] = backend_id
    # OMN-20844: the model the customer's own provider key runs for this call,
    # written under the optional field the node contract declares. Omitted
    # entirely when unset, never null, because ``ModelDelegateSkillRequest``
    # declares ``extra="forbid"`` and existing callers keep their payload shape.
    if model is not None:
        payload["model"] = model
    # OMN-19514: the ticket this delegation works, in the request's metadata
    # map, which every released request consumer already accepts. Omitted
    # entirely when no ticket was named.
    metadata: dict[str, str] = {}
    if ticket_id is not None:
        metadata[DELEGATE_TICKET_METADATA_KEY] = ticket_id
    # OMN-19860: who issued the run. The lane rides in the same metadata map;
    # the session rides in the declared ``session_id`` field, only ever as a
    # UUID. Each is omitted entirely when unresolved.
    if caller_lane is not None:
        _merge_metadata(
            metadata,
            {DELEGATE_CALLER_LANE_METADATA_KEY: caller_lane},
            "the caller lane",
        )
    # OMN-20606: the delegation this run falls back or escalates from, already
    # validated by resolve_delegate_lineage. Omitted entirely when unnamed.
    if lineage:
        _merge_metadata(metadata, lineage, "the lineage")
    # OMN-17427: the tests a code answer is graded by, under the metadata keys
    # omnimarket's delegation port reads. Omitted entirely when none are named.
    if named_tests:
        _merge_metadata(metadata, named_tests, "the named tests")
    # OMN-20557: the caller's session model, the run's savings baseline, under
    # the metadata key omnimarket's handler reads. Omitted entirely when unset.
    checked_session_model = ModelDelegateSessionModel.from_flag(session_model)
    if checked_session_model is not None:
        _merge_metadata(
            metadata, checked_session_model.as_metadata(), "the session model"
        )
    if metadata:
        payload["metadata"] = metadata
    if session_id is not None:
        payload["session_id"] = session_id
    # OMN-23163: a probe or experiment marks its run as not a user's run. The
    # typed provenance is omitted entirely when neither flag was given, so an
    # existing caller's payload keeps its shape and stays unclassified.
    provenance = build_delegate_provenance(
        source=source, traffic_class=traffic_class, source_surface=source_surface
    )
    if provenance is not None:
        payload["provenance"] = provenance
    # OMN-23164: the committed ladder file's rungs, for a synthetic probe run.
    # Omitted entirely when no file was named, like every other optional field.
    if probe_ladder is not None:
        payload["probe_ladder"] = dict(probe_ladder)
    # OMN-17427: the tenant of the install the command runs under, written to
    # the ``tenant_id`` field the request model has declared since OMN-14058.
    # Omitted entirely when unresolved (the in-process first-delegation path),
    # like every other optional field here.
    if tenant_id is not None:
        payload["tenant_id"] = tenant_id
    # OMN-19437: the trace context the handler copies onto the terminal. Omitted
    # entirely when the contract's request model does not declare it yet.
    if trace_id is not None:
        payload["trace_id"] = str(trace_id)
    if span_id is not None:
        payload["span_id"] = str(span_id)
    return payload
