# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Regression tests for the x-runtime-env anchor in docker-compose.infra.yml (OMN-4800).

Missing vars from x-runtime-env are a silent failure mode — the container starts
but the var is absent. Per CLAUDE.md: "vars reach containers ONLY if listed in
x-runtime-env anchor".

These tests prevent:
1. Required keys missing from the anchor
2. Docker Compose syntax errors in the anchor
3. Services bypassing the anchor with conflicting environment blocks
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

COMPOSE_PATH = (
    Path(__file__).parent.parent.parent / "docker" / "docker-compose.infra.yml"
)

# Keys that MUST be present in x-runtime-env.
# Add new required runtime vars here — this is the canonical required-key list.
REQUIRED_RUNTIME_KEYS: frozenset[str] = frozenset(
    {
        "POSTGRES_PASSWORD",
        "OMNIBASE_INFRA_DB_URL",
        "KAFKA_BOOTSTRAP_SERVERS",
        "KAFKA_BROKER_ALLOWLIST",
        "INFISICAL_ADDR",
        "INFISICAL_CLIENT_ID",
        "INFISICAL_CLIENT_SECRET",
        "INFISICAL_PROJECT_ID",
        "ONEX_CONTRACTS_DIR",
        "ONEX_STATE_DIR",
        "ONEX_SECRET_RESOLVER_CONFIG_JSON",
        "ONEX_SECRET_RESOLVER_CONFIG_PATH",
        "ONEX_ACTIVE_RUNTIME_PACKAGES",
        "ONEX_MARKETPLACE_SKILLS_ROOT",
        "ONEX_LOG_LEVEL",
        "ONEX_ENVIRONMENT",
        "USE_EVENT_ROUTING",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        # OMN-15529: OnexBot-OCC-Writer App identity for the OCC companion
        # producer. Absent from the anchor, the credential on the host is
        # invisible to the container and the OMN-15362 cutover is a no-op.
        "ONEXBOT_OCC_APP_ID",
        "ONEXBOT_OCC_PRIVATE_KEY",
        "OMNI_OCC_GITHUB_AUTH_MODE",
        "DEPLOY_AGENT_HMAC_SECRET",
        "LLM_GLM_URL",
        "LLM_GLM_MODEL_NAME",
        "LLM_GLM_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "LLM_CLOUD_ENDPOINT_HOST_ALLOWLIST",
        "VALKEY_HOST",
        "VALKEY_PORT",
        # OMN-15645: omnimarket#2000 (OMN-15628) removed the packaged-default
        # fallback for this key in the delegation routing reducer
        # (resolve_required_path_config("DELEGATION_ROUTING_TIERS_PATH"),
        # omnimarket src/omnimarket/nodes/node_delegation_routing_reducer/
        # handlers/handler_delegation_routing.py:392-393). An unbound key now
        # raises ProtocolConfigurationError at first config read instead of
        # silently defaulting — absent from the anchor, this key is a boot
        # landmine, not a missing-optional-feature. This entry is the
        # code-declared-required-key -> compose-anchor-coverage check AC4 of
        # OMN-15645 asks for, scoped to this one key (registry-based, not a
        # generic code scanner — see the OMN-15645 PR body for the deferral of
        # the fully generic mechanism to OMN-14951).
        "DELEGATION_ROUTING_TIERS_PATH",
    }
)


def _load_compose() -> dict:
    """Load and parse the docker-compose.infra.yml file."""
    assert COMPOSE_PATH.exists(), f"Compose file not found: {COMPOSE_PATH}"
    with COMPOSE_PATH.open() as fh:
        data = yaml.safe_load(fh)
    assert isinstance(data, dict), (
        f"Compose file did not parse as a YAML mapping: {COMPOSE_PATH}"
    )
    return data


def _get_runtime_env_keys(data: dict) -> set[str]:
    """Extract keys from the x-runtime-env anchor."""
    runtime_env = data.get("x-runtime-env")
    assert runtime_env is not None, (
        "x-runtime-env anchor not found in docker-compose.infra.yml. "
        "This anchor is required for env var passthrough to containers."
    )
    assert isinstance(runtime_env, dict), (
        f"x-runtime-env is not a YAML mapping (got {type(runtime_env).__name__}). "
        "The anchor must be a key-value mapping."
    )
    return set(runtime_env.keys())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRuntimeEnvAnchorContainsRequiredKeys:
    """Test 1: x-runtime-env anchor contains all required keys."""

    @pytest.mark.unit
    def test_anchor_contains_required_keys(self) -> None:
        """Assert all required runtime keys are present in x-runtime-env."""
        data = _load_compose()
        actual_keys = _get_runtime_env_keys(data)

        missing = REQUIRED_RUNTIME_KEYS - actual_keys
        assert not missing, (
            f"x-runtime-env is missing {len(missing)} required key(s):\n"
            + "\n".join(f"  - {k}" for k in sorted(missing))
            + "\n\nAdd missing keys to x-runtime-env in docker/docker-compose.infra.yml. "
            "Format: KEY: ${KEY:-} (or ${KEY:?error} for required keys)."
        )


class TestOccAppIdentityReachesRuntimeServices:
    """OMN-15529: the OCC App credential must reach the container, not just the anchor.

    Asserting anchor membership alone is not the seam — a service only sees a
    var if the anchor is merged into *its* environment. These tests drive the
    resolved ``services.<svc>.environment`` mapping (PyYAML resolves the
    ``!!merge <<: *runtime-env`` keys), which is the same merge Docker Compose
    performs before interpolation.

    Failure mode this closes (OMN-15362 defect D2): the OnexBot-OCC-Writer key
    was provisioned into ``~/.omnibase/.env`` on the runtime host and was still
    invisible to ``node_occ_companion_effect`` / ``OccCompanionEmitter``,
    because ``x-runtime-env`` is an allowlist rather than a pass-through.
    ``OMNI_OCC_GITHUB_AUTH_MODE=app`` would then fail with
    ``GitHubAppCredentialMissingError`` against a dead runtime path.
    """

    OCC_APP_IDENTITY_KEYS: frozenset[str] = frozenset(
        {
            "ONEXBOT_OCC_APP_ID",
            "ONEXBOT_OCC_PRIVATE_KEY",
            "OMNI_OCC_GITHUB_AUTH_MODE",
        }
    )

    # runtime-effects hosts the OCC companion EFFECT — the producer whose
    # GitHub identity this credential changes. The other two runtime services
    # inherit the same anchor and are asserted for consistency.
    OCC_PRODUCER_SERVICE = "runtime-effects"
    RUNTIME_SERVICES = ("omninode-runtime", "runtime-effects", "runtime-worker")

    @pytest.mark.unit
    def test_occ_app_identity_reaches_occ_producer_service(self) -> None:
        """The OCC producer container's env exposes all three App identity vars."""
        data = _load_compose()
        service = data["services"][self.OCC_PRODUCER_SERVICE]
        environment = service["environment"]
        assert isinstance(environment, dict)

        missing = self.OCC_APP_IDENTITY_KEYS - set(environment)
        assert not missing, (
            f"Service '{self.OCC_PRODUCER_SERVICE}' does not expose "
            f"{sorted(missing)}. The host credential is invisible to the "
            "containerized OCC companion producer — add the name(s) to "
            "x-runtime-env in docker/docker-compose.infra.yml (OMN-15529)."
        )

    @pytest.mark.unit
    def test_occ_app_identity_reaches_every_runtime_service(self) -> None:
        """Every anchor-inheriting runtime service sees the same App identity vars."""
        data = _load_compose()
        for service_name in self.RUNTIME_SERVICES:
            environment = data["services"][service_name]["environment"]
            assert isinstance(environment, dict)
            missing = self.OCC_APP_IDENTITY_KEYS - set(environment)
            assert not missing, (
                f"Service '{service_name}' is missing {sorted(missing)} from its "
                "resolved environment (x-runtime-env merge)."
            )

    @pytest.mark.unit
    def test_occ_app_identity_is_optional_not_fail_closed(self) -> None:
        """The three vars use the optional form, so lanes without the key still render.

        ``${VAR:?...}`` here would abort ``docker compose config`` on every lane
        that has not been provisioned with the App key. Empty is safe on both
        consumers: the auth-mode readers coalesce ``""`` to ``pat``, and
        ``resolve_api_key(..., required=False)`` treats an empty credential as
        absent (raising ``GitHubAppCredentialMissingError`` in app mode rather
        than silently falling back to the shared PAT).
        """
        raw = COMPOSE_PATH.read_text()
        for key in sorted(self.OCC_APP_IDENTITY_KEYS):
            declaration = f"{key}: ${{{key}:-}}"
            assert declaration in raw, (
                f"{key} must be declared as '{declaration}' in x-runtime-env. "
                "A required (:?) or defaulted (:-value) form would either wedge "
                "unprovisioned lanes or pin a default that belongs to the "
                "consuming code, not to compose."
            )


class TestRuntimeEnvAnchorSyntaxValid:
    """Test 2: docker-compose.infra.yml parses without YAML errors."""

    @pytest.mark.unit
    def test_anchor_syntax_valid(self) -> None:
        """Verify docker-compose.infra.yml loads cleanly as valid YAML."""
        # This primarily catches YAML syntax errors in the anchor definition
        data = _load_compose()
        runtime_env = data.get("x-runtime-env")
        assert runtime_env is not None, "x-runtime-env anchor not found"
        assert isinstance(runtime_env, dict), "x-runtime-env must be a YAML mapping"
        assert len(runtime_env) > 0, (
            "x-runtime-env is empty — no vars will be passed through"
        )

    @pytest.mark.unit
    def test_anchor_has_no_null_values(self) -> None:
        """Assert no key in x-runtime-env resolves to a bare null value.

        Null values in the anchor indicate the key was listed without a default,
        which may cause silent failures in containers.
        """
        data = _load_compose()
        runtime_env = data.get("x-runtime-env", {})
        # yaml.safe_load resolves ${VAR:-} to the literal string (not None)
        # but bare `KEY:` (no value) resolves to None
        null_keys = [k for k, v in runtime_env.items() if v is None]
        assert not null_keys, (
            f"x-runtime-env has {len(null_keys)} key(s) with null values: {null_keys}. "
            "Use KEY: ${{KEY:-}} for optional vars or KEY: ${{KEY:?error}} for required vars."
        )

    @pytest.mark.unit
    def test_anchor_uses_onex_marketplace_skill_roots(self) -> None:
        """Assert legacy OmniClaude runtime roots are not exposed to runtime containers."""
        data = _load_compose()
        runtime_env_keys = _get_runtime_env_keys(data)

        assert "ONEX_ACTIVE_RUNTIME_PACKAGES" in runtime_env_keys
        assert "ONEX_MARKETPLACE_SKILLS_ROOT" in runtime_env_keys
        assert "OMNICLAUDE_CONTRACTS_ROOT" not in runtime_env_keys
        assert "OMNICLAUDE_SKILLS_ROOT" not in runtime_env_keys


class TestRuntimeEnvPassthroughNotBypassed:
    """Test 3: No service bypasses x-runtime-env with conflicting environment blocks."""

    @pytest.mark.unit
    def test_env_passthrough_not_bypassed(self) -> None:
        """Assert runtime services use *runtime-env anchor, not standalone environment blocks.

        Services that inherit <<: *runtime-env should not also define a standalone
        environment: block that duplicates anchor keys — the standalone block would
        shadow or conflict with the anchor values.

        This test checks that runtime-profile services (those with <<: *runtime-env)
        do not have environment: blocks with keys that overlap with x-runtime-env.
        """
        data = _load_compose()
        runtime_env_keys = _get_runtime_env_keys(data)
        services = data.get("services", {})

        violations: list[str] = []

        for svc_name, svc_config in services.items():
            if not isinstance(svc_config, dict):
                continue

            env_block = svc_config.get("environment")
            if not env_block:
                continue

            # Only flag services that also inherit *runtime-env
            # (services with bare environment: blocks that don't inherit are fine)
            # Check if this service inherits the runtime-env anchor via <<: *runtime-env
            # After yaml.safe_load, anchor merges are resolved — check deploy labels or
            # known runtime service names instead
            # Heuristic: if env_block shares many keys with runtime_env_keys, likely merged
            if isinstance(env_block, dict):
                svc_env_keys = set(env_block.keys())
                overlap = svc_env_keys & runtime_env_keys
                if (
                    len(overlap) >= 3
                ):  # 3+ overlapping keys = likely duplicate definition
                    violations.append(
                        f"Service '{svc_name}' has {len(overlap)} env keys "
                        f"that overlap with x-runtime-env: {sorted(overlap)[:5]}..."
                    )

        # This is an advisory check — warn rather than fail
        # Full enforcement requires compose-config resolution which needs Docker running
        if violations:
            import warnings

            for v in violations:
                warnings.warn(
                    f"x-runtime-env bypass advisory: {v}",
                    stacklevel=1,
                )


class TestRuntimeServiceKafkaInstanceIds:
    """Production runtime services must not compete in the same Kafka groups."""

    @pytest.mark.unit
    def test_runtime_services_have_unique_kafka_instance_ids(self) -> None:
        data = _load_compose()
        services = data.get("services", {})

        expected = {
            "omninode-runtime": "runtime-main",
            "runtime-effects": "runtime-effects",
            "runtime-worker": "runtime-worker",
        }

        observed: dict[str, str] = {}
        for service_name, expected_instance_id in expected.items():
            service = services[service_name]
            assert isinstance(service, dict)
            environment = service["environment"]
            assert isinstance(environment, dict)
            observed[service_name] = environment["KAFKA_INSTANCE_ID"]
            assert observed[service_name] == expected_instance_id

        assert len(set(observed.values())) == len(observed)


class TestResolverEnvRefsReachTheAnchor:
    """Every env-sourced secret ref the dev-lane resolver maps is in the anchor (OMN-17398).

    ``docker/runtime-policy.env`` (rendered from the runtime policy contract)
    maps each logical secret name to a ``source_type: env`` variable. The
    resolver reads that variable INSIDE the container, and a variable reaches a
    runtime container only through ``x-runtime-env``. A mapping whose variable
    is not in the anchor can never resolve, whatever the host ``.env`` or the
    secret store holds: on 2026-09-24 ``llm.openrouter.api_key`` mapped to
    ``OPENROUTER_API_KEY``, the key was present in the store
    (``/lab-provider-keys``) and in the lane host's ``.env``, and all three
    dev-lane runtime containers read it as length 0, so the free OpenRouter
    rung of the delegation ladder was dead on the lab.
    """

    POLICY_ENV_PATH = COMPOSE_PATH.parent / "runtime-policy.env"
    RESOLVER_JSON_KEY = re.compile(
        r"^(DEV_RUNTIME_[A-Z_]+_SECRET_RESOLVER_CONFIG_JSON)='(.*)'$"
    )

    def _env_refs_by_policy_key(self) -> dict[str, set[tuple[str, str]]]:
        refs: dict[str, set[tuple[str, str]]] = {}
        for line in self.POLICY_ENV_PATH.read_text().splitlines():
            match = self.RESOLVER_JSON_KEY.match(line.strip())
            if match is None:
                continue
            config = json.loads(match.group(2))
            refs[match.group(1)] = {
                (mapping["logical_name"], mapping["source"]["source_path"])
                for mapping in config["mappings"]
                if mapping["source"].get("source_type", "env") == "env"
            }
        return refs

    @pytest.mark.unit
    def test_policy_env_declares_dev_runtime_resolver_configs(self) -> None:
        """Positive control: the parser finds the four dev-lane resolver configs."""
        refs = self._env_refs_by_policy_key()
        assert len(refs) >= 4, sorted(refs)
        assert all(refs.values()), refs

    @pytest.mark.unit
    def test_every_env_secret_ref_is_in_the_anchor(self) -> None:
        anchor = _get_runtime_env_keys(_load_compose())
        unreachable = {
            policy_key: sorted(
                (logical, variable)
                for logical, variable in refs
                if variable not in anchor
            )
            for policy_key, refs in self._env_refs_by_policy_key().items()
        }
        unreachable = {k: v for k, v in unreachable.items() if v}
        assert not unreachable, (
            "Resolver mappings name env variables that x-runtime-env never "
            f"passes to the container, so they cannot resolve: {unreachable}. "
            "Add each as `NAME: ${NAME:-}` to x-runtime-env in "
            "docker/docker-compose.infra.yml."
        )

    @pytest.mark.unit
    def test_openrouter_key_is_optional_not_fail_closed(self) -> None:
        """The OpenRouter key must not become a required env var.

        The lane host's ``.env`` carries it on .201; every other lane must
        still render. Empty is not a silent disable: the routing report shows
        the rung's ``secret_ref`` as unresolved, and the effect boundary raises.
        """
        declaration = "OPENROUTER_API_KEY: ${OPENROUTER_API_KEY:-}"
        assert declaration in COMPOSE_PATH.read_text(), declaration

    @pytest.mark.unit
    def test_typesafe_key_is_mapped_for_every_dev_resolver_and_optional(self) -> None:
        """The TypeSafe Jev rung's ref resolves on every dev runtime (OMN-22650).

        ``cloud-typesafe-jev`` declares ``llm.typesafe.api_key``. Every dev
        resolver config must map it to ``LLM_TYPESAFE_API_KEY``, and the anchor
        must pass that variable in the optional form so other lanes still render.
        """
        refs = self._env_refs_by_policy_key()
        missing = {
            policy_key
            for policy_key, pairs in refs.items()
            if ("llm.typesafe.api_key", "LLM_TYPESAFE_API_KEY") not in pairs
        }
        assert refs and not missing, sorted(missing)
        declaration = "LLM_TYPESAFE_API_KEY: ${LLM_TYPESAFE_API_KEY:-}"
        assert declaration in COMPOSE_PATH.read_text(), declaration


class TestRuntimeLaneActSwitchPassthrough:
    """OMN-20867: the six per-lane act switches are value-less pass-throughs.

    omnimarket's landing orchestrator and CI-red triage read them through
    contract ``${env.VAR:default}`` references whose inline default is today's
    behaviour, and refuse a set-but-empty value at contract load. Compose must
    therefore keep an unset host value unset inside the container. They live in
    their own anchor because ``x-runtime-env`` holds no null value (see
    ``test_anchor_has_no_null_values``) and ``${VAR:-}`` would render the empty
    string the contract refuses.
    """

    LANE_ACT_SWITCH_KEYS: frozenset[str] = frozenset(
        {
            "ONEX_PR_LANDING_GITHUB_MODE",
            "ONEX_PR_LANDING_ARM_ACTION_MODE",
            "ONEX_CI_RED_TRIAGE_ACT_RUNNER",
            "ONEX_CI_RED_TRIAGE_ACT_PR_OWN",
            "ONEX_CI_RED_TRIAGE_ACT_SHARED_CAUSE",
            "ONEX_CI_RED_TRIAGE_ACT_DEV_HEAD",
        }
    )
    # The lane class an instance's runtime borrows contracts from, read by the
    # auto-wiring ownership filter; the same overlay-only, value-less rule.
    LANE_CLASS_KEYS: frozenset[str] = frozenset(
        {"ONEX_RUNTIME_LANE_CLASS", "ONEX_RUNTIME_LANE_CLASS_CONTRACTS"}
    )
    # The nodes a lane turns off (OMN-26232), read by the same filter: set by the
    # lane's overlay, never by a default.
    NODE_EXCLUSION_KEYS: frozenset[str] = frozenset({"ONEX_RUNTIME_NODE_EXCLUSION"})
    # The deployment's provenance overlay (OMN-23981, OMN-25116): the names the
    # envelope publish seam reads. It stamps when LANE, HOST, INSTALL_SOURCE and
    # REVISION are all set; LANE_KIND is empty for lane dev or stability and one
    # of mac_unit, lane_worktree, hand_run for lane other; anything else stamps
    # nothing, so all five pass. Literals, so this file collects where
    # omnibase_infra is not installed;
    # test_provenance_overlay_names_are_the_five_the_stamp_reads pins
    # them to the model that reads them.
    PROVENANCE_KEYS: frozenset[str] = frozenset(
        {
            "ONEX_PROVENANCE_LANE",
            "ONEX_PROVENANCE_LANE_KIND",
            "ONEX_PROVENANCE_HOST",
            "ONEX_PROVENANCE_INSTALL_SOURCE",
            "ONEX_PROVENANCE_REVISION",
        }
    )
    # The keyless lane chain tenants the gateway routes as lane tenants (OMN-26725).
    CHAIN_TENANT_KEYS: frozenset[str] = frozenset({"ONEX_LANE_CHAIN_TENANT_IDS"})
    PASSTHROUGH_KEYS: frozenset[str] = (
        LANE_ACT_SWITCH_KEYS
        | LANE_CLASS_KEYS
        | NODE_EXCLUSION_KEYS
        | PROVENANCE_KEYS
        | CHAIN_TENANT_KEYS
    )

    @pytest.mark.unit
    def test_provenance_overlay_names_are_the_five_the_stamp_reads(self) -> None:
        from omnibase_infra.models.event_bus.model_event_provenance_overlay import (
            ModelEventProvenanceOverlay,
        )

        assert (
            frozenset(name for _, name in ModelEventProvenanceOverlay.VARIABLES)
            == self.PROVENANCE_KEYS
        )

    @pytest.mark.unit
    def test_the_stated_overlay_rule_is_the_rule_the_stamp_applies(self) -> None:
        # The rule the anchor's comment states, run through the stamp itself:
        # the four required values stamp with LANE_KIND empty (lane dev), a
        # LANE_KIND outside the enum is refused, lane other needs a valid kind,
        # and a missing one of the four stamps nothing.
        from omnibase_infra.handlers.handler_event_provenance_stamp.handler import (
            REASON_STAMPED,
            provenance_from_overlay,
        )
        from omnibase_infra.models.event_bus.model_event_provenance_overlay import (
            ModelEventProvenanceOverlay,
        )

        four = {
            "ONEX_PROVENANCE_LANE": "dev",
            "ONEX_PROVENANCE_HOST": "lab-host",
            "ONEX_PROVENANCE_INSTALL_SOURCE": "tag",
            "ONEX_PROVENANCE_REVISION": "0123456789ab",
        }

        def reason(env: dict[str, str]) -> str:
            overlay = ModelEventProvenanceOverlay.from_environ(env)
            return provenance_from_overlay(overlay)[1]

        assert reason(four) == REASON_STAMPED
        assert reason({**four, "ONEX_PROVENANCE_LANE_KIND": ""}) == REASON_STAMPED
        assert reason({**four, "ONEX_PROVENANCE_LANE_KIND": "runtime"}).startswith(
            "overlay refused"
        )
        other = {**four, "ONEX_PROVENANCE_LANE": "other"}
        for kind in ("mac_unit", "lane_worktree", "hand_run"):
            assert reason({**other, "ONEX_PROVENANCE_LANE_KIND": kind}) == (
                REASON_STAMPED
            )
        assert reason(other).startswith("overlay refused")
        for name in four:
            partial = {k: v for k, v in four.items() if k != name}
            assert reason(partial).startswith("overlay missing")

    @pytest.mark.unit
    def test_passthrough_anchor_declares_each_switch_value_less(self) -> None:
        data = _load_compose()
        passthrough = data.get("x-runtime-passthrough-env")
        assert isinstance(passthrough, dict), (
            "x-runtime-passthrough-env anchor not found in docker-compose.infra.yml"
        )
        assert set(passthrough) >= self.PASSTHROUGH_KEYS
        valued = {k: v for k, v in passthrough.items() if v is not None}
        assert not valued, (
            f"x-runtime-passthrough-env must hold value-less names only: {valued}"
        )
        assert not self.PASSTHROUGH_KEYS & _get_runtime_env_keys(data)

    @pytest.mark.unit
    def test_no_switch_is_interpolated_anywhere(self) -> None:
        raw = COMPOSE_PATH.read_text()
        for key in sorted(self.PASSTHROUGH_KEYS):
            assert "${" + key not in raw, (
                f"{key} is interpolated in the compose file; it must only be "
                "passed through value-less"
            )

    @pytest.mark.unit
    def test_every_runtime_env_service_merges_the_passthrough_anchor(self) -> None:
        data = _load_compose()
        anchor_keys = _get_runtime_env_keys(data)
        merging = {
            name: config["environment"]
            for name, config in data.get("services", {}).items()
            if isinstance(config, dict)
            and isinstance(config.get("environment"), dict)
            and anchor_keys <= set(config["environment"])
        }
        assert merging, "no service merges x-runtime-env (positive control)"
        missing = {
            name: sorted(self.PASSTHROUGH_KEYS - set(environment))
            for name, environment in merging.items()
            if not set(environment) >= self.PASSTHROUGH_KEYS
        }
        assert not missing, (
            f"services merging x-runtime-env without the act switches: {missing}"
        )
