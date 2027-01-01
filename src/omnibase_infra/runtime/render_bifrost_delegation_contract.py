# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Render the deployed Bifrost contract from its typed lane overlay.

The lane overlay is configuration data, not a dotenv template.  In particular,
this module never reads endpoint or model bindings from the process environment.

OMN-17099: the overlay may ADD a backend the base contract does not declare,
when the binding carries the full declaration (provider, tier, credential). The
added backend is appended to the rendered contract after every base backend, so
it never displaces a rung the base declared. A binding that names an undeclared
backend without that declaration, or a base backend WITH it, fails the render —
never a silent drop and never a default.
The overlay's served model always wins over the base contract's model. Cloud
overlays may rebind or add non-local backends while every local rung stays
disabled (OMN-17502).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

import yaml
from pydantic import ValidationError

from omnibase_infra.enums.enum_bifrost_lane_overlay_source import (
    EnumBifrostLaneOverlaySource,
)
from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.models.delegation.model_bifrost_render_outcome import (
    ModelBifrostRenderOutcome,
)
from omnibase_infra.runtime.config_provenance import (
    build_config_provenance,
    write_provenance_sidecar,
)
from omnibase_infra.runtime.dogfood_delegation_fault_routes import (
    load_dogfood_delegation_fault_routes,
)
from omnibase_infra.runtime.models.enum_bifrost_endpoint_probe_failure_kind import (
    EnumBifrostEndpointProbeFailureKind,
)
from omnibase_infra.runtime.models.enum_bifrost_lane_locale import (
    EnumBifrostLaneLocale,
)
from omnibase_infra.runtime.models.model_bifrost_endpoint_probe_failure import (
    ModelBifrostEndpointProbeFailure,
)
from omnibase_infra.runtime.models.model_bifrost_lane_backend_binding import (
    LOCAL_TIER,
    NEW_BACKEND_DECLARATION_FIELDS,
    ModelBifrostLaneBackendBinding,
)
from omnibase_infra.runtime.models.model_bifrost_lane_overlay import (
    ModelBifrostLaneOverlay,
)
from omnibase_spi.protocols.services import ProtocolSecretStore

_DEFAULT_TARGET_PATH = Path("/app/data/delegation/bifrost_delegation.yaml")
_BASE_CONTRACT_PATH_ENV = "BIFROST_BASE_CONTRACT_PATH"
_LANE_OVERLAY_PATH_ENV = "BIFROST_LANE_OVERLAY_PATH"
_LANE_ENV = "ONEX_ENVIRONMENT"
#: OMN-19214: a lane's overlay row in the config store is the same
#: ``bifrost_lane_overlay.v3`` document the mounted file holds, keyed per lane.
LANE_OVERLAY_STORE_KEY_PREFIX = "delegation.bifrost.lane_overlay."
_CHAT_COMPLETIONS_PATH_SUFFIX = "/chat/completions"
#: OMN-17099: the embedding backend's real endpoint is OpenAI-embeddings-shaped,
#: not chat-completions-shaped (live probe 2026-09-27: .201:8002/v1/chat/completions
#: 404s; .201:8002/v1/embeddings returns real vectors). ``ModelBifrostLaneBackendBinding``
#: accepts the same two suffixes; this module's own completeness gate must agree.
_EMBEDDINGS_PATH_SUFFIX = "/embeddings"
_COMPLETE_ENDPOINT_SUFFIXES = (_CHAT_COMPLETIONS_PATH_SUFFIX, _EMBEDDINGS_PATH_SUFFIX)
_DEFAULT_ENDPOINT_PROBE_TIMEOUT_SECONDS = 3.0
#: OMN-19432: the base contract's own declaration that a backend answers TYPED
#: DECISIONS on its provider's own schema (TypeSafe Jev's System One API)
#: rather than OpenAI chat completions. Such a backend is never a rung: no
#: routing rule or tier ladder names it, so it is not an "active endpoint" for
#: delegation, and its complete URL names its own operation instead of ending
#: in the chat path.
_TYPED_DECISION_TIER = "typed_decision"
#: A last path segment that is only an API version (``v1``, ``v1beta``) marks a
#: bare base, which OMN-12815 forbids: nothing downstream appends a path.
_BARE_VERSION_SEGMENT = re.compile(r"^v\d+(?:(?:alpha|beta)\d*)?$")

EndpointProbe = Callable[[str, str, float], ModelBifrostEndpointProbeFailure | None]


def _resolve_canonical_source_path(env: Mapping[str, str]) -> Path:
    """Resolve the deploy-provided base contract at BIFROST_BASE_CONTRACT_PATH."""
    configured = env.get(_BASE_CONTRACT_PATH_ENV, "").strip()
    if not configured:
        raise ProtocolConfigurationError(
            f"{_BASE_CONTRACT_PATH_ENV} is unset or blank; there is no default: "
            "the deploy (the omnimarket composed image or the lane's compose) "
            "provides the base contract. Fail fast."
        )
    candidate = Path(configured)
    if not candidate.is_file():
        raise ProtocolConfigurationError(
            f"{_BASE_CONTRACT_PATH_ENV} is not an existing file: {candidate}"
        )
    return candidate


def _load_mapping(path: Path, *, label: str) -> dict[str, object]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProtocolConfigurationError(f"{label} not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ProtocolConfigurationError(
            f"{label} is malformed: {path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ProtocolConfigurationError(f"{label} must have a mapping root: {path}")
    return {str(key): value for key, value in raw.items()}


def _load_lane_overlay(path: Path) -> ModelBifrostLaneOverlay:
    try:
        return ModelBifrostLaneOverlay.model_validate(
            _load_mapping(path, label="Bifrost lane overlay")
        )
    except ValidationError as exc:
        raise ProtocolConfigurationError(
            f"Bifrost lane overlay is invalid: {path}: {exc}"
        ) from exc


def _load_routing_ladder_rungs(path: Path, *, backend_key: str) -> dict[str, set[str]]:
    """Read tier and rung names from the runtime's pinned ladder (OMN-19215)."""
    label = f"Routing ladder for backend {backend_key!r} placement"
    try:
        ladder = _load_mapping(path, label=label)
    except (ProtocolConfigurationError, OSError, UnicodeError) as exc:
        raise ProtocolConfigurationError(f"{label}: {exc} (OMN-19215)") from exc
    tiers = ladder.get("tiers")
    if not isinstance(tiers, list):
        raise ProtocolConfigurationError(
            f"{label} must declare a tiers list: {path} (OMN-19215)"
        )
    rungs_by_tier: dict[str, set[str]] = {}
    for tier in tiers:
        if not isinstance(tier, dict) or not isinstance(tier.get("name"), str):
            continue
        rungs = rungs_by_tier.setdefault(tier["name"], set())
        models = tier.get("models")
        if isinstance(models, list):
            for model in models:
                if isinstance(model, dict):
                    rung = model.get("backend_id") or model.get("backend_ref")
                    if isinstance(rung, str):
                        rungs.add(rung)
    return rungs_by_tier


def _validate_lane_placements(
    overlay: ModelBifrostLaneOverlay, *, env: Mapping[str, str]
) -> None:
    """Refuse invalid placements before publishing the rendered contract."""
    configured = env.get("DELEGATION_ROUTING_TIERS_PATH", "").strip()
    bindings = [
        binding for binding in overlay.backends if binding.placement is not None
    ]
    if not configured or not bindings:
        return
    rungs_by_tier = _load_routing_ladder_rungs(
        Path(configured), backend_key=bindings[0].backend_key
    )
    for binding in bindings:
        placement = binding.placement
        assert placement is not None
        label = f"Backend {binding.backend_key!r} placement"
        if placement.tier not in rungs_by_tier:
            raise ProtocolConfigurationError(
                f"{label} names unknown tier {placement.tier!r}; "
                f"ladder tiers: {sorted(rungs_by_tier)} (OMN-19215)"
            )
        rungs = rungs_by_tier[placement.tier]
        if binding.backend_key in rungs:
            raise ProtocolConfigurationError(
                f"{label} tier {placement.tier!r} already declares the added "
                "backend as a rung (OMN-19215)"
            )
        for rung in placement.fallback_for:
            if rung not in rungs:
                raise ProtocolConfigurationError(
                    f"{label} names unknown fallback_for rung {rung!r} in tier "
                    f"{placement.tier!r}; tier rungs: {sorted(rungs)} (OMN-19215)"
                )


def lane_overlay_store_key(lane: str) -> str:
    """The config-store key holding ``lane``'s overlay document (OMN-19214)."""
    stripped = lane.strip()
    if not stripped:
        raise ProtocolConfigurationError(
            "a lane overlay store key needs a non-empty lane name"
        )
    return f"{LANE_OVERLAY_STORE_KEY_PREFIX}{stripped}"


def _read_store_row(store: ProtocolSecretStore, key: str) -> str | None:
    """Read one store row from the synchronous render, whatever loop is running.

    The read runs on a worker thread with its own event loop, so a render
    started inside a running loop does not nest one. A store that cannot be
    read fails the render naming the key; it never reads as "row absent".
    """
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(store.get_secret(key))).result()
    except Exception as exc:
        raise ProtocolConfigurationError(
            f"Bifrost lane overlay store key {key!r} could not be read: {exc}"
        ) from exc


def _parse_store_overlay(raw: str, *, key: str, lane: str) -> ModelBifrostLaneOverlay:
    """Validate a store row exactly as the mounted file is validated."""
    try:
        document = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ProtocolConfigurationError(
            f"Bifrost lane overlay store key {key!r} is malformed: {exc}"
        ) from exc
    if not isinstance(document, dict):
        raise ProtocolConfigurationError(
            f"Bifrost lane overlay store key {key!r} must hold a mapping document"
        )
    try:
        overlay = ModelBifrostLaneOverlay.model_validate(document)
    except ValidationError as exc:
        raise ProtocolConfigurationError(
            f"Bifrost lane overlay store key {key!r} is invalid: {exc}"
        ) from exc
    if overlay.lane != lane:
        raise ProtocolConfigurationError(
            f"Bifrost lane overlay store key {key!r} declares lane "
            f"{overlay.lane!r}, not {lane!r}: a row may never bind another "
            "lane's routing."
        )
    return overlay


def _resolve_lane_overlay(
    *,
    overlay_path: Path | None,
    env: Mapping[str, str],
    store: ProtocolSecretStore | None,
    lane: str | None,
) -> tuple[ModelBifrostLaneOverlay, EnumBifrostLaneOverlaySource, str]:
    """Resolve the lane overlay: the store row when present, else the file.

    Precedence is explicit (OMN-19214): a store row for the lane wins over the
    mounted file. An ABSENT row (``None``) falls back to the file, and the
    caller records which source it got. A row that is present is never dropped:
    a blank, malformed, invalid or wrong-lane row fails the render naming the
    store key instead of falling back to the file.
    """
    if store is not None:
        resolved_lane = (lane or env.get(_LANE_ENV, "")).strip()
        if not resolved_lane:
            raise ProtocolConfigurationError(
                "a lane overlay store needs the lane name: pass lane= or bind "
                f"{_LANE_ENV}."
            )
        key = lane_overlay_store_key(resolved_lane)
        raw = _read_store_row(store, key)
        if raw is not None:
            return (
                _parse_store_overlay(raw, key=key, lane=resolved_lane),
                EnumBifrostLaneOverlaySource.STORE,
                key,
            )
    path = _resolve_overlay_path(overlay_path=overlay_path, env=env)
    return _load_lane_overlay(path), EnumBifrostLaneOverlaySource.FILE, str(path)


def _resolve_overlay_path(*, overlay_path: Path | None, env: Mapping[str, str]) -> Path:
    """Resolve the lane overlay from the explicit argument or the lane's env pin.

    There is deliberately NO default path. The overlay is where a lane's
    endpoint, model, and local operational bindings come from, so a fallback
    to a fixed filename is a fallback to *another lane's* routing config: the
    previous hardcoded default named the dev lane's overlay file, sending
    every lane that did not mount its own overlay through the dev lane's file
    — silently when the file happened to be present, and with a dev-named
    error on lanes that never mounted it (OMN-17150, found on the first cold
    boot of the collaborator lane). Each lane's compose contract now pins its
    own overlay path next to the mount that provides the file, and a lane
    that renders without a pin fails loudly here, naming the lane.
    """
    if overlay_path is not None:
        return overlay_path
    configured = env.get(_LANE_OVERLAY_PATH_ENV, "").strip()
    if not configured:
        lane = env.get("ONEX_ENVIRONMENT", "").strip() or "<ONEX_ENVIRONMENT unset>"
        raise ProtocolConfigurationError(
            f"{_LANE_OVERLAY_PATH_ENV} is not bound for lane {lane!r}: a lane "
            "that renders the Bifrost delegation contract must pin its own "
            "typed overlay path alongside the mount that provides the file. "
            "There is no default — falling through to another lane's overlay "
            "would bind this lane's delegation routing to that lane's "
            "backends (OMN-17150)."
        )
    return Path(configured)


def _resolve_target_path(
    *, target_path: Path | None, env: Mapping[str, str]
) -> Path | None:
    if target_path is not None:
        return target_path
    configured_path = env.get("BIFROST_CONTRACT_PATH")
    if configured_path is None:
        raise ProtocolConfigurationError(
            "BIFROST_CONTRACT_PATH is not bound; pass target_path explicitly or "
            "bind the deployed contract path."
        )
    stripped_path = configured_path.strip()
    return Path(stripped_path) if stripped_path else None


def _probe_openai_model_endpoint(
    endpoint_url: str, model_name: str, timeout_seconds: float
) -> ModelBifrostEndpointProbeFailure | None:
    parsed = urlsplit(endpoint_url)
    path = parsed.path.rstrip("/")
    matched_suffix = next(
        (suffix for suffix in _COMPLETE_ENDPOINT_SUFFIXES if path.endswith(suffix)),
        None,
    )
    models_path = (
        f"{path[: -len(matched_suffix)]}/models"
        if matched_suffix is not None
        else f"{path}/v1/models"
    )
    endpoint = urlunsplit((parsed.scheme, parsed.netloc, models_path, "", ""))
    try:
        request = Request(endpoint, headers={"accept": "application/json"})  # noqa: S310
        with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ModelBifrostEndpointProbeFailure(
            kind=EnumBifrostEndpointProbeFailureKind.REFUSED,
            detail=f"{endpoint} is not a readable model endpoint: {exc}",
        )
    except OSError as exc:
        return ModelBifrostEndpointProbeFailure(
            kind=EnumBifrostEndpointProbeFailureKind.UNREACHABLE,
            detail=f"{endpoint} is unreachable: {exc}",
        )
    data = payload.get("data") if isinstance(payload, dict) else None
    model_ids = (
        {item.get("id") for item in data if isinstance(item, dict)}
        if isinstance(data, list)
        else set()
    )
    if model_name not in model_ids:
        return ModelBifrostEndpointProbeFailure(
            kind=EnumBifrostEndpointProbeFailureKind.REFUSED,
            detail=(
                f"{endpoint} does not list required model {model_name!r}; "
                f"it serves {sorted(str(i) for i in model_ids)}"
            ),
        )
    return None


def _index_base_backends(base: dict[str, object]) -> dict[str, dict[object, object]]:
    backends = base.get("backends")
    if not isinstance(backends, list):
        raise ProtocolConfigurationError("Bifrost base contract must declare backends")
    by_id: dict[str, dict[object, object]] = {}
    for backend in backends:
        if not isinstance(backend, dict):
            raise ProtocolConfigurationError(
                "Bifrost base contract backend must be a mapping"
            )
        backend_id = backend.get("backend_id")
        if (
            not isinstance(backend_id, str)
            or not backend_id.strip()
            or backend_id in by_id
        ):
            raise ProtocolConfigurationError(
                "Bifrost base contract has duplicate or blank backend_id"
            )
        by_id[backend_id] = backend
    return by_id


def _is_local_backend(backend: dict[object, object]) -> bool:
    """Whether the contract declares this backend as lab-served (its ``tier``)."""
    return backend.get("tier") == LOCAL_TIER


def _is_typed_decision_backend(backend: dict[object, object]) -> bool:
    """Whether the contract declares this backend a typed-decision one (OMN-19432)."""
    return backend.get("tier") == _TYPED_DECISION_TIER


def _typed_decision_endpoint_is_complete(endpoint_url: str) -> bool:
    """A typed-decision endpoint is complete when it is an absolute https URL
    whose last path segment names the operation, never a bare version base.

    It is posted verbatim, exactly as a chat endpoint is (OMN-12815); only the
    operation it names differs.
    """
    parsed = urlsplit(endpoint_url.strip())
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    segments = [segment for segment in parsed.path.split("/") if segment]
    return bool(segments) and not _BARE_VERSION_SEGMENT.match(segments[-1])


def _routed_local_backend_ids(
    base: dict[str, object], by_id: dict[str, dict[object, object]]
) -> set[str]:
    """Every local backend the BASE contract routes to.

    A lab lane must bind each of these (OMN-16833: an omitted rung silently
    degrades its task classes to the metered ceiling). The set is read from the
    base contract's own routing surface — ``routing_rules[].backend_ids`` and
    ``default_backends`` — never from a list shipped in this module (OMN-17099).
    """
    routed: set[str] = set()
    rules = base.get("routing_rules")
    if isinstance(rules, list):
        for rule in rules:
            if isinstance(rule, dict) and isinstance(rule.get("backend_ids"), list):
                routed.update(str(item) for item in rule["backend_ids"])
    defaults = base.get("default_backends")
    if isinstance(defaults, list):
        routed.update(str(item) for item in defaults)
    return {
        backend_id
        for backend_id in routed
        if backend_id in by_id and _is_local_backend(by_id[backend_id])
    }


def _append_dogfood_fault_backends(
    base: dict[str, object], *, overlay: ModelBifrostLaneOverlay
) -> None:
    """Materialize dogfood fault routes from their single packaged authority.

    The ci bus-lane resource owns fault endpoint, status, and one-hop policy.
    The dogfood Bifrost overlay chooses the lane; it never repeats those values.
    These backends exist only in the rendered dogfood artifact, not the shipped
    normal/prod Bifrost contract.
    """
    if overlay.lane != "dogfood":
        return
    backends = base.get("backends")
    if not isinstance(backends, list):
        raise ProtocolConfigurationError("Bifrost base contract must declare backends")
    existing = _index_base_backends(base)
    for route in load_dogfood_delegation_fault_routes():
        if route.backend_key in existing:
            raise ProtocolConfigurationError(
                f"dogfood fault route {route.backend_key!r} collides with a base backend"
            )
        backends.append(
            {
                "backend_id": route.backend_key,
                "provider": "dogfood_fault",
                "endpoint_url": route.endpoint_url,
                "model_name": route.backend_key,
                "tier": "dogfood_fault",
                "timeout_ms": route.requested_timeout_seconds * 1000,
                "capabilities": [],
            }
        )


def _disable_local_backends(by_id: dict[str, dict[object, object]]) -> None:
    """Write a cloud lane's absent local rungs into the artifact (OMN-17502).

    The entries are DISABLED, never deleted. ``load_bifrost_delegation_config``
    (omnimarket, OMN-15628) refuses a contract whose ``routing_rules`` or
    ``default_backends`` name a backend the contract does not declare, and the
    base contract's ``code_generation`` rule and ``default_backends`` both name
    ``local-coder``. A null ``endpoint_url`` is the shape the reducer's
    ``_load_bifrost_endpoints`` skips, so the chain of responders never offers a
    local rung while the routing table stays internally consistent.
    """
    for backend in by_id.values():
        if _is_local_backend(backend):
            backend["endpoint_url"] = None


def _added_backend_entry(
    binding: ModelBifrostLaneBackendBinding,
) -> dict[object, object]:
    """The complete base-contract entry for a backend the lane overlay adds."""
    # The binding model guarantees the declaration is all-or-none; the caller
    # has already established it is present.
    assert binding.provider is not None
    assert binding.tier is not None
    assert binding.credential is not None
    entry: dict[object, object] = {
        "backend_id": binding.backend_key,
        "provider": binding.provider,
        "endpoint_url": binding.endpoint_url if binding.serving else None,
        "model_name": binding.advertised_model,
        "tier": binding.tier,
        "timeout_ms": binding.timeout_ms,
        "secret_ref": binding.credential.secret_ref,
        "capabilities": list(binding.capabilities),
    }
    # OMN-19215: passed through for the routing authority, which checks the
    # tier and rung names against the ladder it loads. Absent means absent, so
    # an added backend with no placement renders exactly as it did before.
    if binding.placement is not None:
        # AC4: ``mode`` is written only when it is not the default, so a
        # fallback placement renders byte-identical to the pre-mode shape.
        entry["placement"] = binding.placement.model_dump(
            mode="json", exclude_defaults=True
        )
    return entry


def _render_dark(
    backend: dict[object, object], binding: ModelBifrostLaneBackendBinding
) -> None:
    """Write the declared-but-dark shape: no endpoint, binding kept in place."""
    backend["endpoint_url"] = None
    backend["model_name"] = binding.advertised_model
    backend["timeout_ms"] = binding.timeout_ms


def _merge_lane_overlay(
    *,
    base: dict[str, object],
    overlay: ModelBifrostLaneOverlay,
    verify: bool,
    endpoint_probe: EndpointProbe,
) -> dict[str, object]:
    _append_dogfood_fault_backends(base, overlay=overlay)
    by_id = _index_base_backends(base)

    if overlay.locale is EnumBifrostLaneLocale.CLOUD:
        _disable_local_backends(by_id)
    else:
        bound = {binding.backend_key for binding in overlay.backends}
        unbound = sorted(_routed_local_backend_ids(base, by_id) - bound)
        if unbound:
            raise ProtocolConfigurationError(
                f"Bifrost lane overlay for lane {overlay.lane!r} declares locale "
                f"{EnumBifrostLaneLocale.LAB.value!r} but does not bind the "
                f"local backend(s) {unbound} that the base contract routes to. "
                "A lab lane that omits a routed rung silently degrades those "
                "task classes to the metered ceiling (OMN-16833); bind it, or "
                "bind it with serving: false if its endpoint is dark."
            )

    added: list[dict[object, object]] = []
    for binding in overlay.backends:
        backend = by_id.get(binding.backend_key)
        base_model: object = None
        if backend is None:
            if not binding.declares_new_backend:
                raise ProtocolConfigurationError(
                    f"Bifrost lane overlay backend {binding.backend_key!r} is not "
                    "declared by the base contract, and the binding does not "
                    f"declare it either: an added backend must declare "
                    f"{list(NEW_BACKEND_DECLARATION_FIELDS)} (OMN-17099). A "
                    "misspelled id of a base backend fails here too."
                )
            backend = _added_backend_entry(binding)
            added.append(backend)
        else:
            if binding.declares_new_backend:
                raise ProtocolConfigurationError(
                    f"Bifrost lane overlay backend {binding.backend_key!r} is "
                    f"declared by the base contract, which owns its "
                    f"{list(NEW_BACKEND_DECLARATION_FIELDS)}: a lane may rebind "
                    "its endpoint and served id, never rewrite its provider, "
                    "tier or credential (OMN-17099)."
                )
            if "model_name" not in backend:
                raise ProtocolConfigurationError(
                    f"Bifrost base backend {binding.backend_key!r} must declare model_name"
                )
            base_model = backend["model_name"]
        if overlay.locale is EnumBifrostLaneLocale.CLOUD and _is_local_backend(backend):
            raise ProtocolConfigurationError(
                f"Bifrost lane overlay for lane {overlay.lane!r} declares locale "
                f"{EnumBifrostLaneLocale.CLOUD.value!r} but binds local-tier "
                f"backend {binding.backend_key!r}: a cloud lane must reach no "
                "lab endpoint (OMN-17502)."
            )
        if base_model is not None and base_model != binding.advertised_model:
            sys.stdout.write(
                f"[entrypoint] Bifrost backend {binding.backend_key!r} "
                f"model_name {base_model!r} overridden by lane overlay "
                f"{overlay.lane!r} served_model_id {binding.advertised_model!r}\n"
            )
        if not binding.serving:
            # OMN-16999: a DECLARED-but-dark rung. Write the disabled shape —
            # the same ``endpoint_url: null`` a cloud lane's local backends get
            # — so ``_load_bifrost_endpoints`` skips it and routing never offers
            # it, while ``routing_rules``/``default_backends`` naming this
            # backend stay resolvable. The overlay's served model is written
            # below, so the binding survives in the artifact and
            # the rung is restored by flipping one flag, not by reconstructing
            # it. The probe is skipped for the obvious reason: probing an
            # endpoint already proven dark would only fail the render.
            _render_dark(backend, binding)
            continue
        if verify:
            failure = endpoint_probe(
                binding.endpoint_url,
                binding.advertised_model,
                _DEFAULT_ENDPOINT_PROBE_TIMEOUT_SECONDS,
            )
            if failure is not None:
                if failure.kind is EnumBifrostEndpointProbeFailureKind.UNREACHABLE:
                    # OMN-19455: nothing answered, so there is no served id to
                    # contradict. Mark the rung dark and keep booting.
                    sys.stdout.write(
                        f"[entrypoint] Bifrost backend {binding.backend_key!r} "
                        f"unreachable, marked dark: {failure.detail}\n"
                    )
                    _render_dark(backend, binding)
                    continue
                raise ProtocolConfigurationError(
                    f"Bifrost lane binding {binding.backend_key!r} failed "
                    f"verification: {failure.detail}"
                )
        backend["endpoint_url"] = binding.endpoint_url
        backend["model_name"] = binding.advertised_model
        backend["timeout_ms"] = binding.timeout_ms

    # Endpoint/model env wiring is forbidden in the rendered contract.  This
    # strips stale source hints even for disabled backends such as local-reasoner.
    for backend in by_id.values():
        backend.pop("endpoint_url_env", None)
        backend.pop("required", None)
    if added:
        backends = base["backends"]
        assert isinstance(backends, list)
        backends.extend(added)
    return base


def _validate_rendered_contract(
    data: dict[str, object], *, overlay: ModelBifrostLaneOverlay
) -> None:
    backends = data.get("backends")
    if not isinstance(backends, list):
        raise ProtocolConfigurationError(
            "Rendered Bifrost contract must declare backends"
        )
    active = 0
    local_with_endpoint: list[str] = []
    for backend in backends:
        if not isinstance(backend, dict):
            raise ProtocolConfigurationError(
                "Rendered Bifrost backend must be a mapping"
            )
        if "endpoint_url_env" in backend:
            raise ProtocolConfigurationError(
                "Rendered Bifrost contract must not contain endpoint_url_env"
            )
        endpoint_url = backend.get("endpoint_url")
        if (
            isinstance(endpoint_url, str)
            and endpoint_url.strip()
            and _is_typed_decision_backend(backend)
        ):
            # OMN-19432: not a delegation rung, so it neither needs the chat
            # path nor counts toward the contract's active endpoints.
            if not _typed_decision_endpoint_is_complete(endpoint_url):
                raise ProtocolConfigurationError(
                    "Rendered Bifrost typed-decision endpoint must be a complete "
                    f"https URL naming its operation: {endpoint_url!r}"
                )
            continue
        if isinstance(endpoint_url, str) and endpoint_url.strip():
            if not endpoint_url.rstrip("/").endswith(_COMPLETE_ENDPOINT_SUFFIXES):
                raise ProtocolConfigurationError(
                    f"Rendered Bifrost endpoint must be complete: {endpoint_url!r}"
                )
            active += 1
            backend_id = backend.get("backend_id")
            if isinstance(backend_id, str) and _is_local_backend(backend):
                local_with_endpoint.append(backend_id)
    if active == 0:
        raise ProtocolConfigurationError(
            "Rendered Bifrost contract has no active endpoint"
        )
    if overlay.locale is EnumBifrostLaneLocale.CLOUD and local_with_endpoint:
        raise ProtocolConfigurationError(
            f"Lane {overlay.lane!r} renders with locale "
            f"{EnumBifrostLaneLocale.CLOUD.value!r} but the rendered contract "
            f"still binds local backend(s) {sorted(local_with_endpoint)} — a "
            "cloud lane must reach no lab endpoint (OMN-17502)"
        )


def render_bifrost_delegation_contract_with_source(
    *,
    source_path: Path | None = None,
    overlay_path: Path | None = None,
    target_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    verify_endpoints: bool | None = None,
    endpoint_probe: EndpointProbe | None = None,
    overlay_store: ProtocolSecretStore | None = None,
    lane: str | None = None,
) -> ModelBifrostRenderOutcome:
    """Render the base contract merged with the required typed lane overlay.

    The overlay comes from the lane's row in ``overlay_store`` when one is given
    and the row exists, otherwise from the mounted file (OMN-19214). The outcome
    records which source supplied it. ``lane`` names the store row and defaults
    to ``ONEX_ENVIRONMENT``; it is read only when a store is given.

    ``environ`` supplies the deploy-provided base contract path
    (``BIFROST_BASE_CONTRACT_PATH``), the target path, the lane's overlay path pin
    (``BIFROST_LANE_OVERLAY_PATH``), the routing ladder path pin
    (``DELEGATION_ROUTING_TIERS_PATH``), and the endpoint-verification flag;
    endpoint, model, and local operational bindings always come from the
    resolved overlay file, never from the environment.

    The overlay's execution locale decides what "merged" means (OMN-17502): a
    ``lab`` lane binds every local backend the base contract routes to and may
    add fully declared backends of its own (OMN-17099), while a ``cloud``
    lane may rebind base cloud backends or add fully declared non-local backends
    with every local rung explicitly disabled. Each binding's served model
    overrides the base model in either locale.

    OMN-18925: the render writes no output limit into any row. A binding's
    ``max_tokens`` is validated and never copied, and a value the base contract
    declares is left as the base wrote it.
    """
    env = environ if environ is not None else os.environ
    target = _resolve_target_path(target_path=target_path, env=env)
    if target is None:
        return ModelBifrostRenderOutcome(
            path=None, overlay_source=None, overlay_source_ref=None
        )
    source = source_path or _resolve_canonical_source_path(env)
    overlay, overlay_source, overlay_source_ref = _resolve_lane_overlay(
        overlay_path=overlay_path, env=env, store=overlay_store, lane=lane
    )
    should_verify = (
        env.get("BIFROST_VERIFY_ENDPOINTS", "").strip().lower()
        in {"1", "true", "yes", "on"}
        if verify_endpoints is None
        else verify_endpoints
    )
    data = _merge_lane_overlay(
        base=_load_mapping(source, label="Bifrost base contract"),
        overlay=overlay,
        verify=should_verify,
        endpoint_probe=endpoint_probe or _probe_openai_model_endpoint,
    )
    # OMN-19215: check placements against the same pinned ladder the runtime loads.
    _validate_lane_placements(overlay, env=env)
    _validate_rendered_contract(data, overlay=overlay)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged_target = target.with_suffix(f"{target.suffix}.tmp")
    staged_target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    staged_target.replace(target)
    return ModelBifrostRenderOutcome(
        path=target,
        overlay_source=overlay_source,
        overlay_source_ref=overlay_source_ref,
    )


def render_bifrost_delegation_contract(
    *,
    source_path: Path | None = None,
    overlay_path: Path | None = None,
    target_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    verify_endpoints: bool | None = None,
    endpoint_probe: EndpointProbe | None = None,
) -> Path | None:
    """Render from the mounted lane overlay file alone; returns the target path.

    The file-only form: it never consults the config store. Use
    :func:`render_bifrost_delegation_contract_with_source` to resolve the overlay
    from the store and to learn which source was used.
    """
    return render_bifrost_delegation_contract_with_source(
        source_path=source_path,
        overlay_path=overlay_path,
        target_path=target_path,
        environ=environ,
        verify_endpoints=verify_endpoints,
        endpoint_probe=endpoint_probe,
    ).path


def _emit_config_provenance(*, rendered: Path, source_path: Path) -> None:
    provenance = build_config_provenance(
        config_name="bifrost_delegation",
        deployed_path=rendered,
        source_path=source_path,
    )
    sys.stdout.write(f"[entrypoint] {provenance.provenance_line()}\n")
    write_provenance_sidecar(provenance, deployed_path=rendered)


def main() -> int:
    env = os.environ
    if _resolve_target_path(target_path=None, env=env) is None:
        return 0
    source_path = _resolve_canonical_source_path(env)
    outcome = render_bifrost_delegation_contract_with_source(source_path=source_path)
    rendered = outcome.path
    if rendered is None:
        return 0
    sys.stdout.write(f"[entrypoint] Bifrost delegation contract ready: {rendered}\n")
    if outcome.overlay_source is not None:
        sys.stdout.write(
            "[entrypoint] Bifrost lane overlay source: "
            f"{outcome.overlay_source.value} ({outcome.overlay_source_ref})\n"
        )
    _emit_config_provenance(rendered=rendered, source_path=source_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
