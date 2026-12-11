#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# trigger_rebuild_on_merge.py
#
# Publishes onex.cmd.omnimarket.redeploy-start.v1 (consumed by
# node_redeploy_orchestrator) when a merged PR contains runtime changes. Called
# from the runtime-rebuild-trigger GHA workflow on PR merge to dev or main.
#
# node_redeploy_orchestrator owns the deployment lifecycle (lane policy via the
# prod-gate compute, digest pinning, readiness, rollback) and its deploy
# publish-monitor EFFECT is the SOLE emitter of
# onex.cmd.deploy.rebuild-requested.v1 to the deploy agent. CI publishes a typed
# start command only; it never talks to the deploy agent directly.
#
# Triggers when:
#   - PR had the "runtime_change" label, OR
#   - The canonical deploy-gate classifier identifies a changed runtime path
#
# Lane policy (the triggering ref decides the lane — no hardcoded origin/main):
#   - merge to dev  -> runtime_lane=<the main lane>, source_branch=dev
#   - merge to main -> runtime_lane=stability-test, source_branch=main
#     (dev->main promotion proves the stability lane; prod deploys the
#      stability-proven digest later via node_redeploy_orchestrator, not from CI)
#   OMN-27238: the dev lane is lab stable, pinned by digest; no merge rebuilds it.
#
# Tickets: OMN-8917 (original auto-trigger), OMN-12573 (re-point to node_redeploy)
#
# Required inputs (when not --dry-run):
#   --bus-lane                -- control-bus lane declared by the overlay
#   --bus-overlay             -- checked-in config/ci_bus_lanes.yaml path
#   --consumer-model          -- canonical strict consumer model source
#
# Optional environment variables:
#   KAFKA_BOOTSTRAP_SERVERS   -- drift guard / from-secret broker only
#   KAFKA_SASL_USERNAME       -- SASL principal; REQUIRED when the lane the
#                                overlay declares uses a SASL_* security
#                                protocol, unused otherwise (OMN-18012)
#   KAFKA_SASL_PASSWORD       -- that principal's secret, same condition
#   RUNNER_ENVIRONMENT        -- GitHub Actions runner class, forwarded by the
#                                workflow as --runner-environment (OMN-17888)
#
# TRANSPORT IS DECLARED, NEVER INFERRED (OMN-18012): the lane overlay carries
# `security_protocol` (and `sasl_mechanism` for a SASL protocol) beside each
# lane's broker, and this publisher READS them. The previous body chose
# SASL_SSL/PLAIN whenever both SASL credentials happened to be present in the
# environment. Credential presence is not a statement about transport: when the
# .201 dev-lane Redpanda external listener began requiring SASL/SCRAM-SHA-256
# over PLAINTEXT on 2026-09-07 and the org KAFKA_SASL_* secrets were injected,
# that inference picked TLS against a listener that speaks none.
#
# RUNNER REACHABILITY (OMN-17888): the dev control-bus lane declares a LAN /
# tailnet broker. A GitHub-hosted runner is not on that network, so librdkafka
# cannot even resolve the name and the 30-second flush expires with the command
# undelivered. That is a ROUTING defect, not a broker outage, and it must say so
# in one line rather than as a DNS error buried under a flush timeout. This
# script therefore refuses to attempt a live publish from a github-hosted runner
# and names the remedy (route the job to the LAN fleet).
#
# Usage:
#   python scripts/trigger_rebuild_on_merge.py \
#     --changed-files "src/omnimarket/nodes/foo/handler.py,README.md" \
#     --labels "runtime_change,bug" \
#     --base-branch "dev" \
#     --source-sha "<merge_commit_sha>" \
#     [--dry-run]

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Literal, cast
from uuid import UUID

import click
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    field_validator,
    model_validator,
)

# CI publishes the node_redeploy_orchestrator start command; the orchestrator's
# deploy publish-monitor effect is the sole emitter of the deploy-agent rebuild
# command downstream.
TOPIC = "onex.cmd.omnimarket.redeploy-start.v1"

# Lane-declared transport vocabulary (OMN-18012). The overlay
# (the CI overlay lane table config/lab/ci_bus_lanes.yaml) declares `security_protocol` and, for a
# SASL protocol, `sasl_mechanism` beside each lane's broker. This publisher READS
# them; it never derives them from the shape of the environment. Credential
# PRESENCE is not a statement about transport -- inferring SASL_SSL from injected
# credentials is precisely what took every OCC companion mint down on 2026-09-07
# against a listener that speaks SASL over PLAINTEXT with no TLS.
_INMEMORY_BROKER = "inmemory"
_SASL_PROTOCOLS = frozenset({"SASL_PLAINTEXT", "SASL_SSL"})
_NON_SASL_PROTOCOLS = frozenset({"PLAINTEXT", "SSL"})
_VALID_SECURITY_PROTOCOLS = _SASL_PROTOCOLS | _NON_SASL_PROTOCOLS

# Lane-declared projection-readback reference (OMN-18060). The overlay declares
# the NAME of the environment variable the chain canary's link-2 Postgres DSN
# arrives under -- never the DSN. This publisher does not perform a readback and
# never reads the variable; it models the block so that `extra="forbid"` keeps
# meaning "unknown key" instead of "key this script has not learned yet".
# A NAME is spelled as an environment variable is spelled, which is also what
# mechanically excludes a value: a connection string carries `:`, `/`, `@` or
# `=`, none of which can appear here.
_ENV_VAR_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# Maps the merged PR's base branch to a runtime lane. Values match
# deploy_agent.events.EnumRuntimeLane (dev | stability-test | prod). prod is not
# triggerable from CI: production deploys the stability-proven digest through
# node_redeploy_orchestrator's promotion gate, never from a merge event. The dev
# lane is not triggerable either (OMN-27238): it is lab stable, pinned by digest
# to a released build, and only the promotion identity mutates it. Every merge
# rebuilds the integration lane, the one a main merge rebuilds.
_BASE_BRANCH_LANES: dict[str, str] = {
    "main": "stability-test",
}
_BASE_BRANCH_LANES["dev"] = _BASE_BRANCH_LANES["main"]


class ModelCiBusLaneDsnReference(BaseModel):
    """One lane's declared DSN *reference* — a NAME, never a value.

    The shape of both ``projection_readback`` (OMN-18060) and
    ``ledger_readback`` (OMN-16964). the CI overlay lane table ``config/lab/ci_bus_lanes.yaml``
    is committed, diffable, CODEOWNERS-reviewed config, which is what makes it
    the right home for a variable name and the wrong home for a credential;
    the value is injected into the job env from the lab store and is read by
    the chain canary
    (``omnibase_infra.nodes.node_chain_canary_effect.lane_transport``), never
    here.

    ONE shape class for both blocks, because this publisher is not a consumer
    of either: it never reads a DSN and never acts on either declaration, so
    the only property it needs from them is the shape. The two blocks are kept
    as SEPARATE FIELDS below rather than one, because they are two legs
    reading two relations for two links, and the consumer that does act on
    them keeps them apart for exactly that reason. Sharing the shape here and
    splitting the fields is the honest split: identical structure, distinct
    meaning.

    This publisher models these keys because the overlay is validated
    ``extra="forbid"``: a key this script has never learned is
    indistinguishable from a typo, and that indistinguishability has now taken
    every agent-path dev-lane rebuild red three separate times (see
    ``ModelCiBusLane`` below). Modelling the key is the fix; loosening the
    model is not.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    dsn_env: str
    #: OMN-26121: the ticket that authorizes a non-dev lane's read-only reader.
    #: Empty on the lane the canary may always read. A ticket id, never a
    #: credential.
    authorized_by: str = ""

    @field_validator("dsn_env")
    @classmethod
    def validate_dsn_env(cls, value: str) -> str:
        """Accept an environment-variable NAME, which refuses a DSN by shape."""
        if not value:
            raise ValueError("dsn_env must not be empty when declared")
        if not _ENV_VAR_NAME_PATTERN.match(value):
            # This message names the field and not the value. Note the honest
            # limit: `load_ci_bus_overlay` wraps pydantic's ValidationError,
            # whose rendering includes `input_value`, so a DSN committed here
            # still reaches the run log. The point of the refusal is that the
            # overlay never carries the value -- a credential in a committed,
            # reviewed file is disclosed by the commit, not by the error.
            raise ValueError(
                "dsn_env must be the NAME of an environment variable "
                "(matching [A-Za-z_][A-Za-z0-9_]*), never a DSN value"
            )
        return value


class ModelCiBusLaneBrokerTopology(BaseModel):
    """A lane's declared listener pair (OMN-18931), shape only.

    ``omnibase_infra.runtime.bounded_delegation_routes`` is the one component
    that acts on it. This publisher never does, so it keeps no policy here.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    external_bootstrap_servers: str
    internal_bootstrap_servers: str
    # OMN-18933. The environment the lane's runtime bus reports (the .201 dev
    # lane reports ``local``, not ``dev``). Shape only here, like the rest.
    runtime_environment: str | None = None


class ModelCiBusLaneDelegationRoute(BaseModel):
    """A lane's declared delegation consumer route (OMN-18931), shape only."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    consumer: str
    terminal_route: str
    repository_owner: str


class ModelCiBusLaneDelegationFaultRoute(BaseModel):
    """A dogfood lane's declared fixed-status fault backend (OMN-18931).

    Shape only. The admission policy lives in
    ``omnibase_infra.runtime.dogfood_delegation_fault_routes``, which is the
    component that acts on these rows.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    backend_id: str
    endpoint_url: str
    expected_http_status: int
    requested_timeout_seconds: int
    max_attempts: int
    no_escalation: bool


class ModelCiBusLaneSecretSource(BaseModel):
    """Where a lane's injected secret resolver reads one secret (OMN-20275), shape only."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_type: str
    source_path: str


class ModelCiBusLaneSecretMapping(BaseModel):
    """One logical secret name and its source (OMN-20275), shape only."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    logical_name: str
    source: ModelCiBusLaneSecretSource


class ModelCiBusLaneSecretNamespace(BaseModel):
    """A pattern-scoped secret source of a lane, shape only."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    namespace: str
    ref_pattern: str
    source_type: str
    source_path_template: str
    ttl_seconds: int | None = None


class ModelCiBusLaneSecretResolver(BaseModel):
    """A lane's injected secret resolver declaration (OMN-20275), shape only.

    Names and paths only. This publisher never resolves a secret, so it keeps
    no policy here; it models the block so that ``extra="forbid"`` keeps
    meaning "unknown key" instead of "key this script has not learned yet".
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    enable_convention_fallback: bool = False
    mappings: tuple[ModelCiBusLaneSecretMapping, ...] = ()
    namespaces: tuple[ModelCiBusLaneSecretNamespace, ...] = ()


class ModelCiBusLane(BaseModel):
    """One checked-in CI control-bus lane declaration.

    Carries the lane's broker AND its transport. The transport half is the
    OMN-18012 contract, documented in the overlay itself
    (the CI overlay lane table ``config/lab/ci_bus_lanes.yaml``) and enforced field-for-field here:

    * ``security_protocol`` -- one of PLAINTEXT | SSL | SASL_PLAINTEXT |
      SASL_SSL, spelled as librdkafka spells it. REQUIRED on any lane whose
      broker is a concrete ``host:port`` or ``from-secret``; an ``inmemory``
      lane publishes nothing cross-process, so it needs none.
    * ``sasl_mechanism`` -- REQUIRED when ``security_protocol`` is SASL_*, and
      contradictory (rejected) beside a non-SASL protocol or with no protocol
      at all.

    * ``projection_readback`` -- OPTIONAL, OMN-18060, and never read by this
      publisher; see ``ModelCiBusLaneDsnReference``.
    * ``ledger_readback`` -- OPTIONAL, OMN-16964, same shape, same silence:
      this publisher never reads it either.

    ``extra="forbid"`` stays: an unknown key in this overlay is a typo that
    would otherwise route a publisher to a default it never declared. That
    strictness is also why this model had to learn the two transport keys --
    once the overlay declared them, a model that knew only ``broker`` rejected
    the live overlay outright and took the dev-lane redeploy trigger red on
    every runtime PR (omnibase_infra run 34160709151). It happened a second
    time on 2026-09-09 with ``projection_readback``, added to the overlay by
    omnimarket#2420: the strict half of this contract lives in a different
    repository from the file it validates, so every key added there must be
    learned here in the same window or the dev-lane rebuild trigger is red for
    every runtime merge in between. That coupling is the real cost of the
    strictness and it is worth paying; what is not acceptable is paying it by
    relaxing to ``extra="allow"``, which would restore exactly the silent
    misroute this model exists to refuse.

    It happened a THIRD time on 2026-09-10 with ``ledger_readback``, added by
    omnimarket#2437 (``9d14eecf``, merged 04:17:04Z) and learned here under
    OMN-16964. The trigger went red on two unrelated branches within two
    minutes (omnibase_infra#3379 at 04:18:09Z and the OMN-18108 lane at
    04:19:24Z) while the last green run predated the merge at 02:08:49Z. Three
    occurrences of one shape is a structural gap, not three mistakes: nothing
    in omnimarket fails when a new key is added there, so the failure always
    lands on an unrelated omnibase_infra PR afterwards. The cross-repo parity
    gate that would move the failure to the PR that causes it is tracked
    separately; until it exists, this docstring is the standing warning.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    broker: str
    security_protocol: str | None = None
    sasl_mechanism: str | None = None
    # OMN-18060. Optional and unread by this publisher; see
    # ModelCiBusLaneDsnReference for why it is modelled rather than
    # ignored. The lane-scope rule (dev only) is enforced by the one component
    # that acts on the declaration, node_chain_canary_effect.lane_transport,
    # and is deliberately not duplicated here: two copies of a policy drift.
    projection_readback: ModelCiBusLaneDsnReference | None = None
    # OMN-16964. Optional and unread by this publisher, exactly like the
    # projection block above, and a SEPARATE field rather than a reuse of it:
    # two legs, two relations, two OMN-16025 links. The lane-scope rule (dev
    # only) is enforced by the one component that acts on the declaration,
    # node_chain_canary_effect.lane_transport, and is deliberately not
    # duplicated here: two copies of a policy drift.
    ledger_readback: ModelCiBusLaneDsnReference | None = None
    # OMN-18931. Optional and unread by this publisher, like the two blocks
    # above: omnimarket declares them for the bounded delegation lanes, and
    # omnibase_infra's runtime routing is the one component that acts on them.
    broker_topology: ModelCiBusLaneBrokerTopology | None = None
    delegation_routes: tuple[ModelCiBusLaneDelegationRoute, ...] = ()
    delegation_fault_routes: tuple[ModelCiBusLaneDelegationFaultRoute, ...] = ()
    # OMN-20275. Optional and unread by this publisher: the dev lane declares
    # the ordered fallback buses and the injected secret resolver for the
    # runtime bindings. Modelled so the strict overlay keeps validating.
    binding_fallback: tuple[str, ...] = ()
    secret_resolver: ModelCiBusLaneSecretResolver | None = None
    # OMN-23613 (step A1 of the HTTP API removal). Optional and unread by this
    # publisher: the tenant the chain canary stamps on the delegation it
    # publishes to the lane's bus. Modelled so the strict overlay keeps
    # validating once omnimarket declares it (omnimarket's parity gate reads this
    # model from the omnibase_infra release that repository pins, so this change
    # is released and pinned BEFORE the key is added there). The shape is checked
    # (UUID) by the one component that acts on it, node_chain_canary_effect.
    # lane_transport, not duplicated here: two copies of a policy drift.
    tenant_id: str | None = None

    @field_validator("broker")
    @classmethod
    def validate_broker(cls, value: str) -> str:
        """Reject empty broker declarations at the contract boundary."""
        if not value:
            raise ValueError("broker must not be empty")
        return value

    @field_validator("security_protocol")
    @classmethod
    def validate_security_protocol(cls, value: str | None) -> str | None:
        """Accept only a librdkafka security protocol, normalised to upper case."""
        if value is None:
            return None
        protocol = value.upper()
        if protocol not in _VALID_SECURITY_PROTOCOLS:
            raise ValueError(
                f"security_protocol {value!r} is not a librdkafka security "
                f"protocol; valid values: {sorted(_VALID_SECURITY_PROTOCOLS)}"
            )
        return protocol

    @field_validator("sasl_mechanism")
    @classmethod
    def validate_sasl_mechanism(cls, value: str | None) -> str | None:
        """Reject an empty mechanism declaration outright rather than ignoring it."""
        if value is None:
            return None
        if not value:
            raise ValueError("sasl_mechanism must not be empty when declared")
        return value

    @model_validator(mode="after")
    def validate_transport_declaration(self) -> ModelCiBusLane:
        """Enforce the overlay's own transport contract, never a guess."""
        publishes_cross_process = self.broker != _INMEMORY_BROKER
        if publishes_cross_process and self.security_protocol is None:
            raise ValueError(
                f"lane declares broker {self.broker!r} but no security_protocol; "
                f"declare one of {sorted(_VALID_SECURITY_PROTOCOLS)} beside it. "
                "Refusing to guess the transport (OMN-18012)"
            )
        if self.security_protocol in _SASL_PROTOCOLS and self.sasl_mechanism is None:
            raise ValueError(
                f"security_protocol {self.security_protocol} requires a "
                "sasl_mechanism (e.g. SCRAM-SHA-256); none was declared"
            )
        if self.security_protocol not in _SASL_PROTOCOLS and self.sasl_mechanism:
            raise ValueError(
                f"sasl_mechanism {self.sasl_mechanism!r} is declared beside "
                f"security_protocol {self.security_protocol!r}, which carries no "
                "SASL; fix the overlay rather than let the publisher pick a half"
            )
        return self


class ModelCiBusOverlay(BaseModel):
    """Typed contract for the authoritative lane-to-broker overlay."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    default: str
    lanes: dict[str, ModelCiBusLane]

    @field_validator("default")
    @classmethod
    def validate_default(cls, value: str) -> str:
        """The current overlay contract has an explicit in-memory default."""
        if value != "inmemory":
            raise ValueError("default must be 'inmemory'")
        return value

    @field_validator("lanes")
    @classmethod
    def validate_lanes(
        cls, value: dict[str, ModelCiBusLane]
    ) -> dict[str, ModelCiBusLane]:
        """A bus overlay without declared lanes cannot route a producer."""
        if not value:
            raise ValueError("lanes must not be empty")
        if any(not lane.strip() for lane in value):
            raise ValueError("lane names must not be empty")
        return value


# The script is also loaded directly from its file path by hermetic tests. Give
# Pydantic the explicit namespace so postponed annotations resolve without
# depending on the module having first been inserted into sys.modules.
_CI_BUS_TYPES_NAMESPACE = {
    "ModelCiBusLane": ModelCiBusLane,
    "ModelCiBusLaneDsnReference": ModelCiBusLaneDsnReference,
    "ModelCiBusLaneBrokerTopology": ModelCiBusLaneBrokerTopology,
    "ModelCiBusLaneDelegationRoute": ModelCiBusLaneDelegationRoute,
    "ModelCiBusLaneDelegationFaultRoute": ModelCiBusLaneDelegationFaultRoute,
    "ModelCiBusLaneSecretResolver": ModelCiBusLaneSecretResolver,
    "ModelCiBusLaneSecretMapping": ModelCiBusLaneSecretMapping,
    "ModelCiBusLaneSecretNamespace": ModelCiBusLaneSecretNamespace,
    "ModelCiBusLaneSecretSource": ModelCiBusLaneSecretSource,
}
ModelCiBusOverlay.model_rebuild(_types_namespace=_CI_BUS_TYPES_NAMESPACE)
ModelCiBusLane.model_rebuild(_types_namespace=_CI_BUS_TYPES_NAMESPACE)


class ModelRedeployStartCommandWire(BaseModel):
    """Strict producer-side subset of the redeploy orchestrator command."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    correlation_id: UUID
    scope: Literal["full"] = "full"
    git_ref: str
    runtime_lane: Literal["dev", "stability-test"]
    build_source: Literal["workspace", "release"]
    requested_by: str

    @field_validator("git_ref")
    @classmethod
    def validate_git_ref(cls, value: str) -> str:
        """The live trigger carries an exact hexadecimal merge commit SHA."""
        is_hex = all(character in "0123456789abcdef" for character in value)
        if not (7 <= len(value) <= 64) or not is_hex:
            raise ValueError(
                "git_ref must be a 7-64 character lowercase hex commit SHA"
            )
        return value

    @field_validator("requested_by")
    @classmethod
    def validate_requested_by(cls, value: str) -> str:
        if not value:
            raise ValueError("requested_by must not be empty")
        return value


ModelRedeployStartCommandWire.model_rebuild(
    _types_namespace={"Literal": Literal, "UUID": UUID}
)


def load_ci_bus_overlay(path: Path) -> ModelCiBusOverlay:
    """Load and strictly validate the checked-in CI bus overlay."""
    if not path.is_file():
        raise ValueError(f"CI bus overlay does not exist: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return ModelCiBusOverlay.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ValueError(f"Invalid CI bus overlay {path}: {exc}") from exc


def assert_declared_overlay_loads(bus_overlay: Path | None) -> None:
    # Validate the handed-in overlay on a path that will NOT publish (OMN-18060).
    #
    # WHY A NO-PUBLISH RUN VALIDATES ANYTHING. Until this existed, ``main()``
    # classified the merge and returned before it had looked at the overlay at
    # all: a merge with no runtime path and no ``runtime_change`` label printed
    # "No rebuild trigger" and exited 0 without parsing
    # ``config/ci_bus_lanes.yaml``. Those runs were green and PROVED NOTHING, so
    # the strict half of this cross-repo contract was only ever exercised on a
    # runtime merge -- and a producer-side key added in omnimarket therefore sat
    # undetected until whichever unrelated PR happened to touch runtime next.
    # On 2026-09-09 that gap was the whole failure: ``projection_readback``
    # landed in the overlay at 02:15Z, and every trigger run between then and the
    # first runtime merge reported success while carrying a skew it never read.
    #
    # The semantics this preserves are exactly the no-publish ones: nothing here
    # contacts a broker, resolves a lane, or produces a command. It is a parse of
    # a checked-in file, and the only outcome it can change is green to red.
    #
    # HONEST LIMIT. With no ``--bus-overlay`` there is nothing to validate and
    # the caller's early exit stays green. That is not a CI hole -- the workflow
    # always passes the flag, which
    # ``test_workflow_uses_authoritative_overlay_not_raw_kafka_secrets`` pins --
    # but a hand-run invocation without it is not a skew check, and saying so is
    # better than implying a guarantee the argument list does not carry.
    if bus_overlay is None:
        return
    load_ci_bus_overlay(bus_overlay)


def resolve_ci_bus_broker(
    *,
    overlay: ModelCiBusOverlay,
    lane: str,
    injected_broker: str,
) -> str:
    """Resolve one control-bus lane without allowing opaque target drift."""
    lane_key = lane.strip()
    if not lane_key:
        raise ValueError("CI bus lane must not be empty")
    declaration = overlay.lanes.get(lane_key)
    if declaration is None:
        raise ValueError(
            f"CI bus lane {lane_key!r} is not declared; "
            f"declared lanes: {sorted(overlay.lanes)}"
        )

    broker = declaration.broker
    if broker == "inmemory":
        raise ValueError(
            f"CI bus lane {lane_key!r} declares 'inmemory'; a post-merge "
            "redeploy command requires a cross-process broker"
        )
    if broker == "from-secret":
        if not injected_broker:
            raise ValueError(
                f"CI bus lane {lane_key!r} declares 'from-secret', but "
                "KAFKA_BOOTSTRAP_SERVERS is empty"
            )
        return injected_broker
    if injected_broker and injected_broker != broker:
        raise ValueError(
            "LANE BUS DRIFT: injected KAFKA_BOOTSTRAP_SERVERS does not match "
            f"the checked-in broker for lane {lane_key!r} ({broker})"
        )
    return broker


def resolve_ci_bus_security(
    *,
    overlay: ModelCiBusOverlay,
    lane: str,
) -> tuple[str, str]:
    """Resolve one lane's DECLARED ``(security_protocol, sasl_mechanism)``.

    OMN-18012. The transport is config, declared in the overlay beside the
    broker it belongs to -- the same "one reviewable source of truth" principle
    OMN-14801 applied to the broker, applied to the other half of the
    connection. This function reads the overlay and nothing else: it never
    consults the environment and never infers.

    Only meaningful on the lanes that actually publish; ``resolve_ci_bus_broker``
    has already refused an ``inmemory`` lane by the time this is called, and the
    model has already refused a publishing lane that declares no protocol.
    """
    lane_key = lane.strip()
    declaration = overlay.lanes.get(lane_key)
    if declaration is None:
        raise ValueError(
            f"CI bus lane {lane_key!r} is not declared; "
            f"declared lanes: {sorted(overlay.lanes)}"
        )
    protocol = declaration.security_protocol
    if protocol is None:
        raise ValueError(
            f"CI bus lane {lane_key!r} declares no security_protocol; a "
            "publishing lane must declare its transport (OMN-18012)"
        )
    return protocol, declaration.sasl_mechanism or ""


def build_kafka_producer_config(
    bootstrap_servers: str,
    username: str,
    password: str,
    security_protocol: str,
    sasl_mechanism: str,
) -> dict[str, str | int | float | bool]:
    """Build the producer transport from the LANE-DECLARED protocol (OMN-18012).

    ``security_protocol`` / ``sasl_mechanism`` are required arguments resolved
    from the overlay by :func:`resolve_ci_bus_security`. A default here would be
    the guess this function exists to delete: the body this replaced selected
    ``SASL_SSL`` / ``PLAIN`` whenever both SASL credentials happened to be
    present in the environment, and plaintext otherwise. On 2026-09-07 the .201
    dev-lane Redpanda EXTERNAL listener began requiring SASL/SCRAM-SHA-256 over
    PLAINTEXT -- no TLS at all -- while the KAFKA_SASL_* org secrets were
    injected, and that inference picked TLS against a listener that speaks none.
    """
    protocol = security_protocol.strip().upper()
    mechanism = sasl_mechanism.strip()
    if protocol not in _VALID_SECURITY_PROTOCOLS:
        raise ValueError(
            f"security_protocol {security_protocol!r} is not a librdkafka "
            f"security protocol; valid values: {sorted(_VALID_SECURITY_PROTOCOLS)}"
        )
    if bool(username) != bool(password):
        raise ValueError(
            "KAFKA_SASL_USERNAME and KAFKA_SASL_PASSWORD must both be set "
            "or both be empty"
        )

    config: dict[str, str | int | float | bool] = {
        "bootstrap.servers": bootstrap_servers,
        "security.protocol": protocol,
    }

    if protocol not in _SASL_PROTOCOLS:
        if username or password:
            # Not an error -- the declared transport is authoritative, and
            # dropping credentials it cannot carry is safe. It IS drift worth
            # naming, so say so rather than let a silently-unauthenticated
            # publish look identical to a correctly-configured one.
            click.echo(
                "WARNING: SASL credentials are present in this environment but "
                f"the lane declares security_protocol={protocol}, which carries "
                "none. Publishing unauthenticated per the lane declaration and "
                "IGNORING the injected credentials. If the broker now requires "
                "SASL, the overlay is stale -- fix the overlay, never the "
                "inference (OMN-18012).",
                err=True,
            )
        return config

    if not mechanism:
        raise ValueError(
            f"security_protocol {protocol} requires a sasl_mechanism; none was "
            "declared for this lane"
        )
    if not username or not password:
        raise ValueError(
            f"the lane declares security_protocol={protocol} / "
            f"sasl_mechanism={mechanism}, but KAFKA_SASL_USERNAME and/or "
            "KAFKA_SASL_PASSWORD are not set in this job's environment. A SASL "
            "lane cannot be published to without credentials: wire them through "
            "the workflow rather than downgrading the declared transport"
        )
    config.update(
        {
            "sasl.mechanisms": mechanism,
            "sasl.username": username,
            "sasl.password": password,
        }
    )
    return config


def _field_call_is_required(value: ast.expr | None) -> bool:
    """Return whether one annotated consumer field has no default."""
    if value is None:
        return True
    if not isinstance(value, ast.Call):
        return False
    if value.args and isinstance(value.args[0], ast.Constant):
        if value.args[0].value is Ellipsis:
            return True
    for keyword in value.keywords:
        if keyword.arg == "default" and isinstance(keyword.value, ast.Constant):
            return keyword.value.value is Ellipsis
    return False


def _class_declares_extra_forbid(node: ast.ClassDef) -> bool:
    for statement in node.body:
        if not isinstance(statement, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "model_config"
            for target in statement.targets
        ):
            continue
        if not isinstance(statement.value, ast.Call):
            return False
        return any(
            keyword.arg == "extra"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value == "forbid"
            for keyword in statement.value.keywords
        )
    return False


def load_consumer_model_contract(
    model_path: Path,
) -> tuple[frozenset[str], frozenset[str]]:
    """Read field and required-field truth from the canonical consumer model."""
    if not model_path.is_file():
        raise ValueError(f"consumer model does not exist: {model_path}")
    try:
        tree = ast.parse(
            model_path.read_text(encoding="utf-8"), filename=str(model_path)
        )
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"invalid consumer model {model_path}: {exc}") from exc

    model_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "ModelRedeployStartCommand"
        ),
        None,
    )
    if model_node is None:
        raise ValueError(
            f"consumer model {model_path} does not define ModelRedeployStartCommand"
        )
    if not _class_declares_extra_forbid(model_node):
        raise ValueError(
            "ModelRedeployStartCommand must declare ConfigDict(extra='forbid')"
        )

    fields: set[str] = set()
    required: set[str] = set()
    for statement in model_node.body:
        if not isinstance(statement, ast.AnnAssign):
            continue
        if not isinstance(statement.target, ast.Name):
            continue
        name = statement.target.id
        fields.add(name)
        if _field_call_is_required(statement.value):
            required.add(name)
    if not fields:
        raise ValueError("ModelRedeployStartCommand declares no annotated fields")
    return frozenset(fields), frozenset(required)


def assert_consumer_model_accepts_payload(
    *, payload: dict[str, object], model_path: Path
) -> None:
    """Fail before publish if the strict consumer cannot accept these keys."""
    fields, required = load_consumer_model_contract(model_path)
    payload_fields = frozenset(payload)
    extras = sorted(payload_fields - fields)
    missing = sorted(required - payload_fields)
    if extras:
        raise ValueError(
            f"consumer rejects extra fields from producer payload: {extras}"
        )
    if missing:
        raise ValueError(f"producer payload misses required consumer fields: {missing}")


def build_redeploy_start_payload(
    *,
    runtime_lane: str,
    build_source: str,
    source_sha: str,
    correlation_id: str,
    requested_by: str,
) -> dict[str, object]:
    """Build exactly the strict command shape consumed by node_redeploy."""
    command = ModelRedeployStartCommandWire(
        correlation_id=correlation_id,
        scope="full",
        git_ref=source_sha,
        runtime_lane=runtime_lane,
        build_source=build_source,
        requested_by=requested_by,
    )
    return command.model_dump(mode="json")


# OMN-18664: the runtime-change path classifier -- the canonical deploy-gate
# loader, LANE_STATE_PATH_PATTERNS, the segment-wise matcher and the union --
# moved to scripts/runtime_change_classifier.py so the release train can ask the
# SAME question about a commit without importing this module.
#
# It cannot import this module: this one imports click and pydantic at module
# scope and runs under `uv run`, while the train is stdlib-plus-pyyaml on bare
# python3 before any project install. Two path lists would let the train inherit
# a lab-pass receipt across a commit this trigger considers runtime-affecting,
# which is a cut on a lane proof that does not describe the code being cut.
#
# Loaded by path rather than as `scripts.runtime_change_classifier` because this
# file is executed as a script (sys.path[0] is scripts/) AND imported as a
# package module by its tests (sys.path[0] is the repo root); only a path load
# resolves identically in both. Every name is re-exported below, so this
# module's own callers and tests are unchanged by the move.
_CLASSIFIER_PATH = Path(__file__).resolve().parent / "runtime_change_classifier.py"


def _load_runtime_change_classifier_module() -> object:
    module_name = "_omnibase_infra_runtime_change_classifier"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, _CLASSIFIER_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise RuntimeError(f"cannot load {_CLASSIFIER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_runtime_change_classifier = _load_runtime_change_classifier_module()

#: Re-exports. These ARE the objects defined in runtime_change_classifier, not
#: copies, so a test that monkeypatches one here and a caller that reads it
#: there still see one definition.
LANE_STATE_PATH_PATTERNS: tuple[str, ...] = (
    _runtime_change_classifier.LANE_STATE_PATH_PATTERNS  # type: ignore[attr-defined]
)
CANONICAL_CLASSIFIER_SOURCE: str = (
    _runtime_change_classifier.CANONICAL_CLASSIFIER_SOURCE  # type: ignore[attr-defined]
)
attribute_runtime_paths = _runtime_change_classifier.attribute_runtime_paths  # type: ignore[attr-defined]
format_runtime_path_attribution = (
    _runtime_change_classifier.format_runtime_path_attribution  # type: ignore[attr-defined]
)
_matches_pattern = _runtime_change_classifier._matches_pattern  # type: ignore[attr-defined]
find_lane_state_paths = _runtime_change_classifier.find_lane_state_paths  # type: ignore[attr-defined]
load_runtime_path_classifier = (
    _runtime_change_classifier.load_runtime_path_classifier  # type: ignore[attr-defined]
)
classify_runtime_paths = _runtime_change_classifier.classify_runtime_paths  # type: ignore[attr-defined]
inert_version_bump_paths = _runtime_change_classifier.inert_version_bump_paths  # type: ignore[attr-defined]
git_manifest_reader = _runtime_change_classifier.git_manifest_reader  # type: ignore[attr-defined]
is_not_runtime_path = _runtime_change_classifier.is_not_runtime_path  # type: ignore[attr-defined]


#: OMN-19318: the trigger's decision IS the shared runtime-affecting predicate
#: (the path rule unioned with the merged pull request's ``runtime_change``
#: label), the same function object the release train's proof-subject walk
#: calls. A local predicate here is what let the walk step past a label-only
#: merge this trigger rebuilt for; the test in
#: tests/scripts/test_runtime_affecting_predicate_shared_omn19318.py fails if
#: one comes back.
RUNTIME_CHANGE_LABEL: str = _runtime_change_classifier.RUNTIME_CHANGE_LABEL  # type: ignore[attr-defined]
should_trigger = _runtime_change_classifier.is_runtime_affecting  # type: ignore[attr-defined]


#: The repository whose working tree IS the runtime image's build context. The
#: deploy agent resets THIS clone with ``git reset --hard <git_ref>``
#: (``deploy_agent/executor.py`` ``_git_pull_locked``), so ``git_ref`` is only
#: ever a commit of this repository.
OWN_REPO = "omnibase_infra"


def resolve_publish_ref(
    *,
    source_repo: str,
    source_sha: str,
    primary_ref: str,
) -> str:
    # Decide the ``git_ref`` this publisher puts on the start command (OMN-18268).
    #
    # Two facts are in play and they are NOT interchangeable.
    #
    # ``source_sha`` is the merge commit of the repository whose PR fired the
    # trigger. ``git_ref`` is the ref the deploy agent resets its BUILD-CONTEXT
    # clone to, and that clone is always ``omnibase_infra``.
    #
    # For an ``omnibase_infra`` merge the two coincide, which is why the shape went
    # unnoticed for as long as there was only one publisher. For a sibling
    # repository -- omnimarket, whose sources the runtime image vendors through
    # ``stage_workspace.sh`` -- they do not: the sibling's merge SHA names no
    # commit in ``omnibase_infra``, so publishing it would fail every
    # sibling-triggered job at the git phase. That is the same failure OMN-17135
    # measured from the other direction, where an ``omnibase_infra`` SHA was handed
    # to the siblings (``ERROR: omnibase_core: cannot resolve ref '<infra sha>'``,
    # exit 4) and every CI-triggered rebuild failed by construction.
    #
    # So a sibling trigger supplies ``--primary-ref``: the ``omnibase_infra`` commit
    # the lane is rebuilt at. The sibling's own revision is resolved at staging
    # time by ``DEPLOY_SIBLING_FALLBACK_REF`` and recorded per repo in the image's
    # ``build-provenance.json``; the convergence guard asserts it there.
    #
    # Every ambiguous combination is refused rather than defaulted:
    #
    # * a sibling with no primary ref has no ref the deploy clone could reset to;
    # * ``omnibase_infra`` WITH a primary ref offers two candidates for one slot;
    # * a primary ref that is a branch ALIAS rather than a SHA is the OMN-18122
    #   defect class (``origin/main`` silently resolving somewhere stale), refused
    #   at the producer so it can never reach the agent's fence at all.
    repo = source_repo.strip()
    ref = primary_ref.strip()
    if not repo:
        raise ValueError("--source-repo must name the repository the PR merged in")
    if repo == OWN_REPO:
        if ref:
            raise ValueError(
                f"--primary-ref is only meaningful for a sibling repository; "
                f"--source-repo={OWN_REPO} already carries its own merge SHA as "
                "the build-context ref. Two candidate refs for one slot is "
                "ambiguity, not a convenience."
            )
        return source_sha
    if not ref:
        raise ValueError(
            f"--primary-ref is required when --source-repo={repo!r}: the deploy "
            f"agent resets its {OWN_REPO} build-context clone to the published "
            "git_ref, and a sibling merge SHA names no commit there. Pass the "
            f"{OWN_REPO} commit the lane should be rebuilt at."
        )
    is_hex = all(character in "0123456789abcdef" for character in ref)
    if not (7 <= len(ref) <= 64) or not is_hex:
        raise ValueError(
            f"--primary-ref={ref!r} is not a lowercase hex commit SHA. A branch "
            "alias silently resolves somewhere stale (OMN-18122); resolve it to "
            "a commit before publishing."
        )
    return ref


def assert_source_is_merged_ref(
    *, source_sha: str, pr_merged: str, pr_head_sha: str
) -> None:
    # Refuse a start command whose source is a PR head, not a merged ref (OMN-26637).
    #
    # Operator ruling 2026-11-24: the dev lane builds only merged dev-branch refs.
    # The deploy agent refuses an unmerged ref on its side (``not_a_merged_ref``);
    # this is the producer's half, so a PR head never reaches the queue. Both
    # values come from the workflow's own event (``pull_request.merged`` and
    # ``pull_request.head.sha``). A publish with neither is not a pull-request
    # event and the check does not apply; a value that is present must say merged,
    # and a source equal to the PR head is that head, whatever ``merged`` says.
    merged = pr_merged.strip().lower()
    head = pr_head_sha.strip().lower()
    if merged == "false":
        raise ValueError(
            f"--source-sha={source_sha!r} belongs to a pull request that is not "
            "merged. The dev lane builds merged refs only; prove a PR head on a "
            "pre-PR slot (OMN-26637)."
        )
    if head and head == source_sha.strip().lower():
        raise ValueError(
            f"--source-sha={source_sha!r} is the pull request's head commit, not "
            "its merge commit. The dev lane builds merged refs only; prove a PR "
            "head on a pre-PR slot (OMN-26637)."
        )


def lane_for_base_branch(base_branch: str) -> str:
    """Map a merged PR's base branch to a node_redeploy_orchestrator runtime lane.

    Fails closed on unmapped branches: a misconfigured trigger must not silently
    pick a default lane and rebuild the wrong runtime.
    """
    lane = _BASE_BRANCH_LANES.get(base_branch)
    if lane is None:
        allowed = ", ".join(sorted(_BASE_BRANCH_LANES))
        msg = (
            f"No runtime lane mapping for base branch {base_branch!r}; "
            f"allowed base branches: {allowed}"
        )
        raise ValueError(msg)
    return lane


def build_source_for_base_branch(base_branch: str) -> str:
    """Map branch lineage to the deploy agent's provenance mode."""
    if base_branch == "dev":
        return "workspace"
    if base_branch == "main":
        return "release"
    raise ValueError(f"No build source mapping for base branch {base_branch!r}")


def publish_redeploy_start_event(
    bootstrap_servers: str,
    username: str,
    password: str,
    security_protocol: str,
    sasl_mechanism: str,
    runtime_lane: str,
    build_source: str,
    source_sha: str,
    correlation_id: str,
    requested_by: str,
) -> tuple[int, str]:
    """Publish a strict redeploy-start command to node_redeploy_orchestrator.

    Returns ``(delivered, coordinates)`` where ``delivered`` is the number of
    commands the broker acknowledged (``1`` on success) and ``coordinates`` is
    the broker-assigned ``partition=<p> offset=<o>`` proof of that acceptance.
    Raises on any delivery failure so the caller can assert a non-zero emit
    count — a producer that delivers nothing must fail closed, never report
    success. A drained queue that produced no delivery callback is also a
    failure: with no broker-assigned offset there is no proof of publication
    (the OMN-17378 green-but-silent shape).
    """
    from confluent_kafka import Producer

    payload = build_redeploy_start_payload(
        runtime_lane=runtime_lane,
        build_source=build_source,
        source_sha=source_sha,
        correlation_id=correlation_id,
        requested_by=requested_by,
    )

    producer = Producer(
        build_kafka_producer_config(
            bootstrap_servers,
            username,
            password,
            security_protocol,
            sasl_mechanism,
        )
    )

    delivery_error: BaseException | None = None
    delivery_coordinates: str | None = None

    def _on_delivery(err: object, msg: object) -> None:
        nonlocal delivery_error, delivery_coordinates
        if err is not None:
            delivery_error = RuntimeError(str(err))
            return
        partition = getattr(msg, "partition", None)
        offset = getattr(msg, "offset", None)
        partition_value = partition() if callable(partition) else partition
        offset_value = offset() if callable(offset) else offset
        delivery_coordinates = f"partition={partition_value} offset={offset_value}"

    message = json.dumps(payload, default=str).encode("utf-8")
    key = f"gha-redeploy/{correlation_id}".encode()

    producer.produce(
        topic=TOPIC,
        key=key,
        value=message,
        on_delivery=_on_delivery,
    )
    remaining = producer.flush(timeout=30)

    if delivery_error is not None:
        raise RuntimeError(f"Kafka delivery failed: {delivery_error}") from None
    if remaining and remaining > 0:
        raise RuntimeError(
            f"Kafka delivery timed out: {remaining} message(s) remain "
            "undelivered after the 30 second flush"
        )
    if delivery_coordinates is None:
        raise RuntimeError(
            "Kafka flush drained without a delivery callback: no "
            "broker-assigned offset, so publication is unproven"
        )

    # Exactly one redeploy-start command was delivered; the caller asserts N>0.
    return 1, delivery_coordinates


def emit_github_output(
    published: bool,
    source_sha: str,
    runtime_lane: str,
    *,
    source_repo: str = OWN_REPO,
    sibling_sha: str = "",
    correlation_id: str = "",
) -> None:
    """Record the publish DECISION where a downstream job can read it (OMN-17888 AC4).

    AC4 asks that a delivered-but-not-applied redeploy surface as lane staleness.
    The convergence job that does that must only run when this script actually
    published a command — a no-op run has no redeploy to wait for. That fact
    lives here and nowhere else, so it is written out rather than re-derived by
    a second copy of the classifier.

    Additive and inert outside GitHub Actions: with GITHUB_OUTPUT unset this
    writes nothing and changes no exit code.
    """
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"published={str(published).lower()}\n")
        handle.write(f"source_sha={source_sha}\n")
        handle.write(f"runtime_lane={runtime_lane}\n")
        # OMN-18268: which repository's merge this was, and that repository's own
        # merge SHA. ``source_sha`` is the BUILD-CONTEXT ref and for a sibling
        # trigger it is an omnibase_infra commit, so it cannot answer "did the
        # lane pick up the omnimarket change" -- the convergence guard asserts
        # the sibling revision out of the image's build-provenance manifest and
        # needs to be told which repo and which SHA.
        handle.write(f"source_repo={source_repo}\n")
        handle.write(f"sibling_sha={sibling_sha}\n")
        # OMN-18573: the correlation id of the command that was published. The
        # convergence guard resolves the deploy agent's ACCEPTANCE of this
        # exact command and measures the lane's budget from that moment, so
        # the queue between the merge and the agent is no longer spent out of
        # the lane's clock. Written on every path, empty when nothing was
        # published: a guard handed an empty id reports INDETERMINATE, which is
        # the honest answer when there is no command to have been accepted.
        handle.write(f"correlation_id={correlation_id if published else ''}\n")


@click.command()
@click.option(
    "--changed-files",
    default="",
    help="Comma-separated list of changed file paths",
)
@click.option(
    "--labels",
    default="",
    help="Comma-separated list of PR label names",
)
@click.option(
    "--base-branch",
    required=True,
    help="Merged PR base branch (dev | main) — decides the runtime lane",
)
@click.option(
    "--source-sha",
    required=True,
    help="Merge commit SHA of the triggering PR (the ref node_redeploy_orchestrator rebuilds)",
)
@click.option(
    "--pr-merged",
    type=click.Choice(["", "true", "false"]),
    default="",
    help=(
        "The triggering pull request's merged state, from the event. Empty when "
        "the publish is not a pull-request event; 'false' is refused (OMN-26637)."
    ),
)
@click.option(
    "--pr-head-sha",
    default="",
    help=(
        "The triggering pull request's head commit, from the event. A "
        "--source-sha equal to it is a PR head and is refused (OMN-26637)."
    ),
)
@click.option(
    "--source-repo",
    default=OWN_REPO,
    help=(
        "Repository whose merged PR fired this trigger. Anything other than "
        f"{OWN_REPO} is a sibling vendored into the runtime image and requires "
        "--primary-ref (OMN-18268)."
    ),
)
@click.option(
    "--primary-ref",
    default="",
    help=(
        f"The {OWN_REPO} commit SHA the lane is rebuilt at. Required for a "
        "sibling --source-repo, refused for this repo's own merges."
    ),
)
@click.option(
    "--requested-by",
    default="gha-runtime-rebuild-trigger",
    help="Identifier for who is requesting the redeploy",
)
@click.option(
    "--correlation-id",
    default="",
    help="Correlation ID (auto-generated if not provided)",
)
@click.option(
    "--bus-lane",
    default="",
    help="Control-bus lane id declared by the CI bus overlay (normally 'dev')",
)
@click.option(
    "--bus-overlay",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to the authoritative checked-in config/ci_bus_lanes.yaml",
)
@click.option(
    "--consumer-model",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to omnimarket's canonical ModelRedeployStartCommand source",
)
@click.option(
    "--runtime-path-validator",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Path to omniclaude's canonical deploy-gate validator source",
)
@click.option(
    "--runner-environment",
    default="",
    help=(
        "GitHub Actions RUNNER_ENVIRONMENT of the executing job. "
        "'github-hosted' cannot reach the LAN control bus and is refused "
        "before a live publish is attempted (OMN-17888)."
    ),
)
@click.option(
    "--source-checkout",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=None,
    help=(
        "A clone of the source repository holding --source-sha and its first "
        "parent. With it, a root pyproject.toml/uv.lock change that is only a "
        "version-inert package's own version is not lane state (OMN-19375); "
        "without it, nothing is exempt."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Check trigger conditions and print decision without publishing",
)
def main(
    changed_files: str,
    labels: str,
    base_branch: str,
    source_sha: str,
    pr_merged: str,
    pr_head_sha: str,
    source_repo: str,
    primary_ref: str,
    requested_by: str,
    correlation_id: str,
    bus_lane: str,
    bus_overlay: Path | None,
    consumer_model: Path | None,
    runtime_path_validator: Path,
    runner_environment: str,
    source_checkout: Path | None,
    dry_run: bool,
) -> None:
    """Publish a node_redeploy_orchestrator start command if a PR contains runtime changes.

    Triggers when the PR had the runtime_change label or the canonical deploy
    gate classifies a changed path as runtime-scoped. The triggering base branch
    decides the runtime lane; the merge SHA is the ref node_redeploy_orchestrator rebuilds.
    """
    files: list[str] = (
        [f.strip() for f in changed_files.split(",") if f.strip()]
        if changed_files
        else []
    )
    label_list: list[str] = (
        [lb.strip() for lb in labels.split(",") if lb.strip()] if labels else []
    )

    corr_id = correlation_id or str(uuid.uuid4())

    runtime_lane = lane_for_base_branch(base_branch)
    build_source = build_source_for_base_branch(base_branch)

    try:
        assert_source_is_merged_ref(
            source_sha=source_sha, pr_merged=pr_merged, pr_head_sha=pr_head_sha
        )
    except ValueError as exc:
        click.echo(f"ERROR: {exc}", err=True)
        sys.exit(1)

    # OMN-18268: for this repo's own merge these are the same string; for a
    # sibling they are not, and conflating them publishes a ref the deploy
    # clone cannot resolve.
    try:
        publish_ref = resolve_publish_ref(
            source_repo=source_repo,
            source_sha=source_sha,
            primary_ref=primary_ref,
        )
    except ValueError as exc:
        click.echo(f"ERROR: {exc}", err=True)
        sys.exit(1)
    sibling_sha = "" if source_repo.strip() == OWN_REPO else source_sha

    manifest_reader = (
        git_manifest_reader(source_checkout, source_sha)
        if source_checkout is not None
        else None
    )
    if manifest_reader is not None:
        inert = inert_version_bump_paths(files, manifest_reader)
        if inert:
            click.echo(
                f"Version-only manifest change, not lane state (OMN-19375): "
                f"{', '.join(inert)}"
            )

    # OMN-19597: name what the merge changed that no rebuilt lane runs, so a
    # decline reads as a decision with its grounds rather than as a silence.
    not_runtime = [f for f in files if is_not_runtime_path(f, source_repo.strip())]
    if not_runtime:
        click.echo(
            f"Not runtime, never a rebuild (OMN-19597): {', '.join(not_runtime)}"
        )

    try:
        classifier = load_runtime_path_classifier(runtime_path_validator)
        runtime_paths = classify_runtime_paths(
            files,
            classifier,
            manifest_reader=manifest_reader,
            source_repo=source_repo.strip(),
        )
    except ValueError as exc:
        click.echo(f"ERROR: {exc}", err=True)
        sys.exit(1)

    if not should_trigger(runtime_paths, label_list):
        click.echo(
            "No rebuild trigger: no runtime_change label or runtime path changes detected."
        )
        emit_github_output(
            False,
            publish_ref,
            runtime_lane,
            source_repo=source_repo,
            sibling_sha=sibling_sha,
        )
        # OMN-18060 — fail closed on overlay skew even with nothing to publish.
        # This run is otherwise non-probative: see assert_declared_overlay_loads.
        try:
            assert_declared_overlay_loads(bus_overlay)
        except ValueError as exc:
            click.echo(f"ERROR: {exc}", err=True)
            sys.exit(1)
        sys.exit(0)

    # OMN-17888: this line records the DECISION, never the delivery. It is
    # emitted before a 30-second flush that can time out with the command
    # undelivered, so wording it as "Redeploy triggered" made an intent read as
    # a receipt. The only publication evidence is the final "Published
    # redeploy-start ..." line, which carries the broker-assigned coordinates.
    # OMN-18671: name the PATTERN, not only the file. A run log that says only
    # which files matched cannot answer why a merge was classified
    # runtime-affecting -- or, as in omnimarket#2629, settle why one was not.
    click.echo(
        f"Runtime change detected (delivery NOT yet confirmed): "
        f"runtime_lane={runtime_lane} source_branch={base_branch} "
        f"source_repo={source_repo} source_sha={source_sha} "
        f"git_ref={publish_ref} correlation_id={corr_id} labels={label_list} "
        f"files_matched={runtime_paths} "
        f"matched_by=[{format_runtime_path_attribution(attribute_runtime_paths(runtime_paths))}]"
    )

    if dry_run:
        click.echo("(dry-run: skipping Kafka publish)")
        emit_github_output(
            False,
            publish_ref,
            runtime_lane,
            source_repo=source_repo,
            sibling_sha=sibling_sha,
        )
        # OMN-18060 — --dry-run is the local skew check, so it reads the
        # overlay for the same reason the no-trigger exit above does. Without
        # this, the one invocation a person reaches for to ask "would this
        # merge publish?" answers without ever loading the contract that
        # decides whether it could.
        try:
            assert_declared_overlay_loads(bus_overlay)
        except ValueError as exc:
            click.echo(f"ERROR: {exc}", err=True)
            sys.exit(1)
        sys.exit(0)

    # A live publish targets the lane's LAN / tailnet broker. A github-hosted
    # runner is not on that network: the name does not resolve, the flush
    # expires, and the run reds 30 seconds later with a DNS error that reads
    # like a broker outage. Refuse first and name the real defect, so a runner
    # re-route (Operating Rule 14) cannot silently relocate this publisher off
    # the fleet again (OMN-17888, same class as OMN-17378).
    if runner_environment.strip() == "github-hosted":
        click.echo(
            "ERROR: refusing to publish from a github-hosted runner — the "
            f"{bus_lane or 'dev'} control-bus broker is LAN/tailnet-only and is "
            "unreachable from GitHub-hosted compute. Route this job to the "
            "self-hosted omnibase-ci fleet (OMNI_RUNTIME_REBUILD_RUNS_ON_JSON) "
            "rather than the shared trusted-CI runner seam.",
            err=True,
        )
        sys.exit(1)

    injected_broker = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "").strip()
    username = os.environ.get("KAFKA_SASL_USERNAME", "")
    password = os.environ.get("KAFKA_SASL_PASSWORD", "")

    if bus_overlay is None or not bus_lane.strip() or consumer_model is None:
        click.echo(
            "ERROR: --bus-lane, --bus-overlay, and --consumer-model are "
            "required for a live redeploy publish",
            err=True,
        )
        sys.exit(1)

    try:
        overlay = load_ci_bus_overlay(bus_overlay)
        bootstrap_servers = resolve_ci_bus_broker(
            overlay=overlay,
            lane=bus_lane,
            injected_broker=injected_broker,
        )
        # The transport is DECLARED by the lane, never inferred here (OMN-18012).
        security_protocol, sasl_mechanism = resolve_ci_bus_security(
            overlay=overlay,
            lane=bus_lane,
        )
        # Validate the transport pair before the producer is constructed.
        build_kafka_producer_config(
            bootstrap_servers,
            username,
            password,
            security_protocol,
            sasl_mechanism,
        )
        candidate_payload = build_redeploy_start_payload(
            runtime_lane=runtime_lane,
            build_source=build_source,
            source_sha=publish_ref,
            correlation_id=corr_id,
            requested_by=requested_by,
        )
        assert_consumer_model_accepts_payload(
            payload=candidate_payload,
            model_path=consumer_model,
        )
    except ValueError as exc:
        click.echo(f"ERROR: {exc}", err=True)
        sys.exit(1)

    # A runtime change was detected and this is not a dry run, so the job's
    # PURPOSE is now to publish exactly one redeploy-start command. If any
    # precondition for publishing is absent (resolved broker),
    # this producer CANNOT emit — that is zero output and MUST fail closed
    # (RT-5 / OMN-14467), never "skip publish" green. The dead-producer bug this
    # replaces printed "KAFKA_BOOTSTRAP_SERVERS is not set -- skipping publish"
    # and exited 0, so the deploy trigger was green-but-silent on every merge —
    # it had never published once (run 29189239291).
    from omnibase_infra.utils.util_producer_effect_assertion import (
        ProducerZeroOutputError,
        assert_producer_emitted,
        require_producer_preconditions,
    )

    try:
        require_producer_preconditions(
            artifact=TOPIC,
            preconditions={
                "CI_BUS_BROKER": bootstrap_servers,
            },
        )
    except ProducerZeroOutputError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)

    try:
        delivered, delivery_coordinates = publish_redeploy_start_event(
            bootstrap_servers=bootstrap_servers,
            username=username,
            password=password,
            security_protocol=security_protocol,
            sasl_mechanism=sasl_mechanism,
            runtime_lane=runtime_lane,
            build_source=build_source,
            source_sha=publish_ref,
            correlation_id=corr_id,
            requested_by=requested_by,
        )
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Delivery error: {exc}", err=True)
        sys.exit(1)

    # "Produced N>0, and here it is": a completed publish that delivered zero
    # commands is a silent-producer failure and must go red, not report success.
    try:
        assert_producer_emitted(
            delivered, artifact=TOPIC, detail=f"correlation_id={corr_id}"
        )
    except ProducerZeroOutputError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)

    click.echo(
        f"Published redeploy-start to {TOPIC} "
        f"(correlation_id={corr_id}, delivered={delivered}, "
        f"{delivery_coordinates})"
    )

    # Only reached once the broker has ACKed the command. Publication is the
    # ONLY thing this records; whether the lane then applies it is the question
    # the downstream convergence job answers (OMN-17888 AC4).
    emit_github_output(
        True,
        publish_ref,
        runtime_lane,
        source_repo=source_repo,
        sibling_sha=sibling_sha,
        correlation_id=corr_id,
    )


if __name__ == "__main__":
    main()
