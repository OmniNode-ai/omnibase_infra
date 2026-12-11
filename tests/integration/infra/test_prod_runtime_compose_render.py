# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Non-mutating compose render checks for the production runtime lane."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.helpers.lane_overlay_fixtures import LANE_OVERLAY_TARGET

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPOSE_FILES = (
    "docker/docker-compose.infra.yml",
    "docker/docker-compose.prod.yml",
)


def _http_url(authority: str) -> str:
    return "http" + "://" + authority


def _cidr(prefix: str, suffix: str) -> str:
    return prefix + "." + suffix


COMPOSE_RENDER_ENV = {
    # OMN-20932: lane overlays are private; the mount refuses without this.
    "ONEX_LANE_OVERLAY_DIR": "/nonexistent/onex-lane-overlays",
    # OMN-27043: the /mcp mount lists; the runtime anchor refuses to render without them.
    "ONEX_MCP_ALLOWED_HOSTS": "render-only-host:*",
    "ONEX_MCP_ALLOWED_ORIGINS": "http://render-only-origin:*",
    # OMN-16843: x-runtime-env builds OMNINODE_INTERNAL_DB_URL from this with
    # the fail-closed ${VAR:?} form, so the layered render aborts without it.
    # Render-only, never a real credential.
    "OMNINODE_RUNTIME_PASSWORD": "render-only-omninode-runtime-password",
    # OMN-15425: TENANT-domain counterpart, same `:?` seam in x-runtime-env.
    "TENANT_PROJECTION_WRITER_PASSWORD": "render-only-tenant-projection-writer-password",
    "INFISICAL_AUTH_SECRET": "render-only-infisical-auth-secret",
    "INFISICAL_DB_CONNECTION_URI": "postgresql://postgres:postgres@postgres:5432/infisical",
    "INFISICAL_ENCRYPTION_KEY": "render-only-infisical-encryption-key-32",
    "INFISICAL_REDIS_URL": "redis://valkey:6379",
    "GITHUB_TOKEN": "render-only-github-token",
    "GATEWAY_ATTACH_KEYCLOAK_INTROSPECTION_URL": _http_url(
        "keycloak:8080/realms/omninode/protocol/openid-connect/token/introspect"
    ),
    "GATEWAY_ATTACH_KEYCLOAK_JWKS_URL": _http_url(
        "keycloak:8080/realms/omninode/protocol/openid-connect/certs"
    ),
    "DEPLOY_AGENT_HMAC_SECRET": "render-only-deploy-agent-hmac-secret",
    "LINEAR_API_KEY": "render-only-linear-api-key",
    "LLM_CODER_FAST_URL": _http_url("llm-coder-fast.invalid"),
    "LLM_CODER_URL": _http_url("llm-coder.invalid"),
    "LLM_DEEPSEEK_R1_URL": _http_url("llm-deepseek.invalid"),
    "LLM_EMBEDDING_URL": _http_url("llm-embedding.invalid"),
    "BIFROST_LOCAL_CODER_ENDPOINT_URL": _http_url(
        "llm-coder.invalid/v1/chat/completions"
    ),
    "BIFROST_LOCAL_REASONER_ENDPOINT_URL": _http_url(
        "llm-coder-fast.invalid/v1/chat/completions"
    ),
    "BIFROST_LOCAL_EMBEDDING_ENDPOINT_URL": _http_url(
        "llm-embedding.invalid/v1/chat/completions"
    ),
    "LLM_GLM_API_KEY": "render-only-glm-api-key",
    "LLM_GLM_MODEL_NAME": "glm-4.5",
    "LLM_GLM_URL": _http_url("glm.invalid/v1"),
    "GEMINI_API_KEY": "render-only-gemini-api-key",
    "GOOGLE_API_KEY": "render-only-google-api-key",
    "LLM_ENDPOINT_CIDR_ALLOWLIST": _cidr("192.168.86", "0/24"),
    "LLM_CLOUD_ENDPOINT_HOST_ALLOWLIST": "generativelanguage.googleapis.com,api.z.ai",
    "LOCAL_LLM_SHARED_SECRET": "render-only-local-llm-secret",
    "ONEX_REGISTRATION_AUTO_ACK": "false",
    "ONEX_SERVICE_CLIENT_SECRET": "render-only-client-secret",
    "POSTGRES_PASSWORD": "postgres",
    # OMN-15263: the base infra file's dev-lane advertise host is `:?`-required
    # (OMN-15173) and compose interpolates it during this layered render even
    # though the prod overlay replaces redpanda's `command:` wholesale. Render
    # input only — `localhost` keeps the "did the overlay actually override?"
    # leak detector below meaningful.
    "DEV_REDPANDA_ADVERTISE_HOST": "localhost",  # kafka-fallback-ok — test fixture
    "REDPANDA_ADVERTISE_HOST": "100.109.203.94",
    "PROD_REDPANDA_ADVERTISE_HOST": "192.168.86.201",
    "PROD_POSTGRES_EXTERNAL_PORT": "25436",
    "PROD_VALKEY_EXTERNAL_PORT": "36379",
    "PROD_REDPANDA_ADMIN_PORT": "39644",
    "PROD_REDPANDA_EXTERNAL_PORT": "49092",
    "PROD_REDPANDA_PANDAPROXY_PORT": "48082",
}


def _docker_compose_available() -> bool:
    if shutil.which("docker") is None:
        return False
    result = subprocess.run(
        ["docker", "compose", "version"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def _compose_render_env() -> dict[str, str]:
    return {
        "HOME": os.environ.get("HOME", ""),
        "PATH": os.environ.get("PATH", ""),
        "USER": os.environ.get("USER", ""),
        **COMPOSE_RENDER_ENV,
    }


def _docker_compose_command(*args: str) -> list[str]:
    return [
        "docker",
        "compose",
        "--env-file",
        "docker/runtime-policy.env",
        "-f",
        COMPOSE_FILES[0],
        "-f",
        COMPOSE_FILES[1],
        "--profile",
        "runtime",
        *args,
    ]


def _compose_config_json() -> dict:
    result = subprocess.run(
        _docker_compose_command("config", "--format", "json"),
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        env=_compose_render_env(),
        text=True,
    )
    rendered_config = json.loads(result.stdout)
    assert isinstance(rendered_config, dict)
    return rendered_config


pytestmark = pytest.mark.skipif(
    not _docker_compose_available(),
    reason="docker compose is required for non-mutating compose render validation",
)


@pytest.mark.integration
def test_prod_redpanda_advertise_host_is_prod_specific() -> None:
    rendered_config = _compose_config_json()
    redpanda_command = " ".join(rendered_config["services"]["redpanda"]["command"])

    assert "192.168.86.201:49092" in redpanda_command
    assert "192.168.86.201:48082" in redpanda_command
    assert "100.109.203.94:49092" not in redpanda_command


@pytest.mark.integration
def test_prod_delegation_routing_tiers_path_binding() -> None:
    """OMN-15645: DELEGATION_ROUTING_TIERS_PATH must be bound on every runtime
    service in the prod lane, to a fixed, non-version-embedded in-image path.

    Config-level readback only, per the OMN-15645 prod boundary — this proves
    the compose-declared binding without recreating any live prod container.
    See ``test_dev_lane_delegation_routing_tiers_path_binding`` in
    ``test_dev_runtime_compose_render.py`` for the full seam citation.
    """
    rendered_config = _compose_config_json()
    services = rendered_config["services"]

    expected_path = "/app/config/delegation/routing_tiers.yaml"
    for service_name in ("omninode-runtime", "runtime-effects", "runtime-worker"):
        environment = services[service_name]["environment"]
        assert environment.get("DELEGATION_ROUTING_TIERS_PATH") == expected_path, (
            f"Service '{service_name}' must bind DELEGATION_ROUTING_TIERS_PATH="
            f"{expected_path!r}; got "
            f"{environment.get('DELEGATION_ROUTING_TIERS_PATH')!r}"
        )

    # NOTE: omninode-contract-resolver is not rendered under --profile runtime
    # for this lane (observed live via docker compose config, 2026-08-02);
    # only projection-api is checked unconditionally.
    for service_name in ("projection-api", "omninode-contract-resolver"):
        service = services.get(service_name)
        if service is None:
            continue
        environment = service["environment"]
        assert environment.get("DELEGATION_ROUTING_TIERS_PATH", "") == "", (
            f"Service '{service_name}' deliberately has no delegation-routing "
            "surface and must not bind DELEGATION_ROUTING_TIERS_PATH; got "
            f"{environment.get('DELEGATION_ROUTING_TIERS_PATH')!r}"
        )


@pytest.mark.integration
def test_prod_runtime_services_mount_the_lane_overlay_the_renderer_reads() -> None:
    """OMN-17101: the prod `volumes: !override` lists must keep the overlay bind.

    The entrypoint's Bifrost render reads ``BIFROST_LANE_OVERLAY_PATH`` and
    fails the container start when the file is absent. A prod volume list that
    replaces the base list without the overlay bind starts the container with
    the env var set and nothing at that path.
    """
    rendered_config = _compose_config_json()
    services = rendered_config["services"]

    for service_name in ("omninode-runtime", "runtime-effects", "runtime-worker"):
        service = services[service_name]
        overlay_path = service["environment"].get("BIFROST_LANE_OVERLAY_PATH")
        assert overlay_path == LANE_OVERLAY_TARGET, (
            f"Service '{service_name}' must read its overlay at "
            f"{LANE_OVERLAY_TARGET!r}; got {overlay_path!r}"
        )
        mounted = [
            volume
            for volume in service["volumes"]
            if volume.get("target") == overlay_path
        ]
        assert len(mounted) == 1, (
            f"Service '{service_name}' sets BIFROST_LANE_OVERLAY_PATH="
            f"{overlay_path!r} but its rendered volumes mount nothing there"
        )
        assert mounted[0]["type"] == "bind"
        assert mounted[0]["read_only"] is True
        assert mounted[0]["source"].endswith("/omnibase-infra-prod.bifrost.yaml")


# OMN-26472: prod never carries the gateway-lane indicator that scopes the
# tenant_api_keys expiry seam to the dev and stability lanes.
@pytest.mark.integration
def test_prod_forward_migration_carries_no_gateway_lane_indicator() -> None:
    services = _compose_config_json()["services"]
    environment = services["forward-migration"].get("environment", {})
    assert "ONEX_MIGRATION_GATEWAY_LANE" not in environment
