# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Non-mutating compose render checks for the OMN-17150 collaborator lane.

This is the test that proves the deliverable. The lane's owner was blocked by a
concrete, mechanical failure: the documented bring-up step is

    docker compose -p omnibase-infra-lakshman --profile lakshman up -d

and with no ``lakshman`` profile declared anywhere in ``docker/``, that command
matches ZERO services — it appears to succeed and starts nothing. So the thing
worth asserting is not "the YAML parses" but "``--profile lakshman`` selects the
lane's ten services, on the reserved ports, on its own network, under its own
container names". Nothing here starts a container; ``docker compose config`` is
a pure render.

Bring-up itself is deliberately NOT done by the PR that lands this file — it is
the lane owner's own task. This test is exactly the line where repo-side
enablement ends.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent.parent.parent
COMPOSE_FILE = "docker/docker-compose.lakshman.yml"
ENV_EXAMPLE = "docker/lakshman.env.example"
LAKSHMAN_NETWORK = "omnibase-infra-lakshman-network"
COMPOSE_PROJECT = "omnibase-infra-lakshman"

#: Render-only stand-ins for the credentials above.
#:
#: These live HERE, in the test, and deliberately NOT in the shipped template.
#: The template is what a lane owner copies, so a non-empty value there is a
#: working credential published in git history — the OMN-17150 review finding.
#: Supplying them from the fixture keeps the template fail-closed while still
#: letting this module prove the lane renders. They are obvious non-secrets and
#: are never written to disk.
RENDER_ONLY_SECRETS = {
    # OMN-20932: lane overlays are private; the mount refuses without this.
    "ONEX_LANE_OVERLAY_DIR": "/nonexistent/onex-lane-overlays",
    # OMN-27043: the /mcp mount lists; the runtime anchor refuses to render without them.
    "ONEX_MCP_ALLOWED_HOSTS": "render-only-host:*",
    "ONEX_MCP_ALLOWED_ORIGINS": "http://render-only-origin:*",
    "POSTGRES_PASSWORD": "render-only-not-a-secret",
    "VALKEY_PASSWORD": "render-only-not-a-secret",
    "OMNINODE_RUNTIME_PASSWORD": "render-only-not-a-secret",
    "TENANT_PROJECTION_WRITER_PASSWORD": "render-only-not-a-secret",
    "ROLE_OMNINODE_PASSWORD": "render-only-not-a-secret",
    "ROLE_OMNIDASH_PASSWORD": "render-only-not-a-secret",
    "TENANT_BOOTSTRAP_ADMIN_SECRET": "render-only-not-a-secret",
    "ONEX_API_IMAGE": "render-only/onex-api:omn15359",
    "ONEX_CLOUD_MIGRATE_IMAGE": "render-only/cloud-migrate:omn15359",
    "STRIPE_API_KEY": "render-only-stripe-sentinel",
    "STRIPE_WEBHOOK_SECRET": "render-only-stripe-sentinel",
}

#: Compose resolves a relative bind-mount source against the directory holding
#: the first `-f` file (`docker/`), not the repo root — so the sibling omnimarket
#: checkout is TWO levels up. `../omnimarket/...` silently resolved inside the
#: repo, to a path that does not exist.
EXPECTED_SKILLS_SOURCE = (REPO_ROOT.parent / "omnimarket/plugins/onex/skills").resolve()
SKILLS_MOUNT_TARGET = "/app/skills"

EXPECTED_RENDERED_SERVICES = {
    "postgres",
    "redpanda",
    "redpanda-partition-cap",
    "valkey",
    "forward-migration",
    "migration-gate",
    "intelligence-migration",
    "omninode-runtime",
    "runtime-effects",
    "projection-api",
    "projection-delegation-writer",
    "cloud-migration-files",
    "cloud-migration",
    "onex-api",
    "projection-tenant-registry-writer",
    # OMN-21587: build-only (scale 0), the infra half of the composed image.
    "lakshman-infra-runtime-image",
}
#: Services that must never appear on this lane. ``keycloak`` and ``infisical``
#: are the OMN-13581 cross-lane displacement risk (they carry no profile in the
#: base infra compose, so a layered render would start them under THIS project
#: with DEV names on the DEV network); the rest belong to other lanes.
OUT_OF_SCOPE_SERVICES = {
    "keycloak",
    "infisical",
    "runtime-worker",
    "agent-actions-consumer",
    "skill-lifecycle-consumer",
    "context-audit-consumer",
    "intelligence-api",
    "omninode-contract-resolver",
    "phoenix",
    "autoheal",
}
#: The OMN-17143 reserved block, and only it.
EXPECTED_PUBLISHED_PORTS = {
    "postgres": {"45436"},
    "redpanda": {"55092", "55644"},
    "redpanda-partition-cap": set(),
    "valkey": {"46379"},
    "forward-migration": set(),
    "migration-gate": set(),
    "intelligence-migration": set(),
    "omninode-runtime": {"58085"},
    "runtime-effects": {"58086"},
    "projection-api": {"53002"},
    "projection-delegation-writer": set(),
    "cloud-migration-files": set(),
    "cloud-migration": set(),
    "onex-api": set(),
    "projection-tenant-registry-writer": set(),
    "lakshman-infra-runtime-image": set(),
}
#: Ports belonging to the four lanes that predate this one. Publishing any of
#: them here would displace a live lane on the shared .201 host (OMN-13581).
OTHER_LANE_PUBLISHED_PORTS = {
    "5436",
    "15436",
    "35436",
    "19092",
    "39092",
    "49092",
    "9644",
    "29644",
    "49644",
    "16379",
    "26379",
    "56379",
    "8085",
    "18085",
    "28085",
    "48085",
    "8086",
    "18086",
    "28086",
    "48086",
    "3002",
    "13002",
    "23002",
    "43002",
    "28080",
    "38080",
    "8881",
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
    """A deliberately minimal environment.

    The ambient shell must not be able to satisfy an interpolation the compose
    file is supposed to demand, or the render would prove nothing about a fresh
    clone — which is the state the lane owner is actually in.
    """
    python_path = os.pathsep.join(
        path
        for path in (
            str(REPO_ROOT / "src"),
            str(REPO_ROOT),
            os.environ.get("PYTHONPATH", ""),
        )
        if path
    )
    return {
        "HOME": os.environ.get("HOME", ""),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": python_path,
        "USER": os.environ.get("USER", ""),
        # Explicit render-only stand-ins, NOT inherited from the ambient shell:
        # the shipped template leaves these empty on purpose, so the fixture has
        # to supply them or every render below fails closed. That emptiness is
        # pinned by test_shipped_template_credentials_are_empty in
        # tests/ci/test_lakshman_lane_governance_boundary.py (kept there because
        # it must run on hosts without Docker, which this module skips).
        **RENDER_ONLY_SECRETS,
    }


def _docker_compose_command(*args: str) -> list[str]:
    return [
        "docker",
        "compose",
        "-p",
        COMPOSE_PROJECT,
        "--env-file",
        "docker/runtime-policy.env",
        "--env-file",
        ENV_EXAMPLE,
        "-f",
        COMPOSE_FILE,
        "--profile",
        "lakshman",
        *args,
    ]


def _run_compose_config(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _docker_compose_command("config", *args),
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        env=_compose_render_env(),
        text=True,
    )


def _compose_config_json() -> dict[str, Any]:
    rendered_config = json.loads(_run_compose_config("--format", "json").stdout)
    assert isinstance(rendered_config, dict)
    return cast("dict[str, Any]", rendered_config)


def _published_ports(service_config: dict[str, Any]) -> set[str]:
    ports = cast("list[dict[str, Any]]", service_config.get("ports", []))
    return {str(port["published"]) for port in ports}


pytestmark = pytest.mark.skipif(
    not _docker_compose_available(),
    reason="docker compose is required for non-mutating compose render validation",
)


@pytest.mark.integration
def test_lakshman_profile_selects_the_lane_services() -> None:
    """THE regression this lane was blocked on: the profile must select services.

    ``--profile lakshman`` previously matched nothing, because no file declared
    the profile. A zero-service match is silent — ``up -d`` exits 0 and starts
    nothing — so this asserts the exact set rather than merely "non-empty".
    """
    rendered_services = set(_run_compose_config("--services").stdout.splitlines())

    assert rendered_services == EXPECTED_RENDERED_SERVICES
    assert rendered_services.isdisjoint(OUT_OF_SCOPE_SERVICES)


@pytest.mark.integration
def test_lakshman_lane_publishes_only_the_reserved_port_block() -> None:
    """Every published host port is from the OMN-17143 reservation, and no other
    lane's port is published — the OMN-13581 displacement class, checked."""
    services = _compose_config_json()["services"]

    observed = {name: _published_ports(cfg) for name, cfg in services.items()}
    assert observed == EXPECTED_PUBLISHED_PORTS

    all_published = {port for ports in observed.values() for port in ports}
    collisions = all_published & OTHER_LANE_PUBLISHED_PORTS
    assert not collisions, (
        f"the collaborator lane publishes port(s) {sorted(collisions)} that "
        "belong to another .201 lane; on a shared host that displaces the live "
        "lane (OMN-13581)"
    )


@pytest.mark.integration
def test_lakshman_lane_render_is_isolated_from_every_other_lane() -> None:
    """Project, network, container names and volumes are all lane-scoped.

    Volume namespacing is what makes a teardown-with-volumes a safe reset for
    this lane's owner: it must wipe this lane's state and nothing else on the
    host.
    """
    rendered_config = _compose_config_json()

    assert rendered_config["name"] == COMPOSE_PROJECT
    assert set(rendered_config["networks"]) == {LAKSHMAN_NETWORK}

    for name, service in rendered_config["services"].items():
        assert set(service.get("networks", {})) == {LAKSHMAN_NETWORK}, (
            f"service {name!r} is attached to a network other than the lane's own"
        )
        if service.get("scale") == 0:
            continue  # build-only, no container (OMN-21587)
        assert "lakshman" in service["container_name"], (
            f"service {name!r} renders container_name "
            f"{service['container_name']!r}, which does not name this lane and "
            "could collide with another lane's container"
        )

    volume_names = {v["name"] for v in rendered_config["volumes"].values()}
    assert volume_names
    for volume_name in volume_names:
        assert "lakshman" in volume_name, (
            f"volume {volume_name!r} is not lane-scoped, so a profile-scoped "
            "teardown with volume removal would wipe another lane's data"
        )


@pytest.mark.integration
def test_lakshman_lane_render_carries_its_own_runtime_identity() -> None:
    rendered_config = _compose_config_json()
    services = rendered_config["services"]

    assert services["omninode-runtime"]["container_name"] == "omninode-lakshman-runtime"
    assert services["runtime-effects"]["container_name"] == (
        "omninode-lakshman-runtime-effects"
    )
    assert services["projection-api"]["container_name"] == (
        "omnimarket-lakshman-projection-api"
    )
    assert services["projection-delegation-writer"]["container_name"] == (
        "omnimarket-lakshman-projection-delegation-writer"
    )

    for service_name in ("omninode-runtime", "runtime-effects"):
        environment = services[service_name]["environment"]
        assert environment["ONEX_ENVIRONMENT"] == "lakshman"
        assert environment["KAFKA_ENVIRONMENT"] == "lakshman"
        assert environment["ONEX_DATABASE_TOPOLOGY_PROFILE"] == "lakshman"
        assert environment["BUS_ID"] == "lakshman"
        assert environment["ONEX_STATE_ROOT"] == "/app/data/.onex_state_lakshman"
        assert environment["ONEX_STATE_DIR"] == "/app/data/.onex_state_lakshman"
        assert environment["KAFKA_INSTANCE_ID"].startswith("lakshman-")
        assert environment["ONEX_RUNTIME_ADDRESS"].startswith(
            "runtime://omninode-pc/lakshman/"
        )
        assert environment["ONEX_RUNTIME_ID"].startswith("lakshman-")
        assert environment["ONEX_SECRET_RESOLVER_CONFIG_PATH"] == (
            "/app/data/delegation/secret_resolver.yaml"
        )
        resolver_config = json.loads(environment["ONEX_SECRET_RESOLVER_CONFIG_JSON"])
        assert resolver_config["enable_convention_fallback"] is False

    assert services["omninode-runtime"]["environment"]["ONEX_GROUP_ID"] == (
        "onex-lakshman-runtime-main"
    )
    assert services["runtime-effects"]["environment"]["ONEX_GROUP_ID"] == (
        "onex-lakshman-runtime-effects"
    )


#: OMN-21587: the services built on omnimarket's composed image. Since OMN-21279
#: the infra image installs no omnimarket and sets no BIFROST_BASE_CONTRACT_PATH,
#: so each of these failed to boot on it.
COMPOSED_RUNTIME_SERVICES = frozenset(
    {
        "omninode-runtime",
        "runtime-effects",
        "projection-api",
        "projection-delegation-writer",
        "projection-tenant-registry-writer",
    }
)


@pytest.mark.integration
def test_lakshman_runtime_services_build_on_the_composed_market_image() -> None:
    """The rendered build of every market workload is omnimarket's recipe on infra."""
    services = _compose_config_json()["services"]
    market_context = (REPO_ROOT / "workspace/sibling-repos/omnimarket").resolve()
    for name in sorted(COMPOSED_RUNTIME_SERVICES):
        build = services[name]["build"]
        assert Path(build["context"]).resolve() == market_context, name
        assert build["dockerfile"] == "Dockerfile.runtime", name
        assert build["args"]["INFRA_RUNTIME_IMAGE"] == "infra-runtime", name
        assert build["additional_contexts"]["infra-runtime"] == (
            "service:lakshman-infra-runtime-image"
        ), name
    infra_build = services["lakshman-infra-runtime-image"]["build"]
    assert Path(infra_build["context"]).resolve() == REPO_ROOT.resolve()
    assert infra_build["dockerfile"] == "docker/Dockerfile.runtime"


@pytest.mark.integration
def test_lakshman_delegation_writer_is_lane_isolated() -> None:
    """The AC3 writer must consume and project only inside the operator lane."""
    writer = _compose_config_json()["services"]["projection-delegation-writer"]

    assert writer["command"] == [
        "python",
        "-m",
        "omnimarket.nodes.node_projection_delegation.handlers.handler_delegation",
    ]
    assert writer["environment"]["ONEX_ENVIRONMENT"] == "lakshman"
    assert writer["environment"]["KAFKA_ENVIRONMENT"] == "lakshman"
    assert writer["environment"]["KAFKA_BROKERS"] == "redpanda:9092"
    assert writer["environment"]["KAFKA_BOOTSTRAP_SERVERS"] == "redpanda:9092"
    assert writer["environment"]["KAFKA_CONSUMER_GROUP"] == (
        "lakshman.omnimarket-projections.delegation-writer.consume.v1"
    )
    assert writer["environment"]["PROJECTION_RUNNER_HEALTH_PORT"] == "8199"
    assert writer["environment"]["ONEX_TENANT_DB_URL"].startswith(
        "postgresql://tenant_projection_writer:"
    )
    assert writer["environment"]["ONEX_TENANT_DB_URL"].endswith(
        "@postgres:5432/omnidash_analytics"
    )
    assert set(writer["depends_on"]) == {"migration-gate", "postgres", "redpanda"}
    assert writer["healthcheck"]["test"] == [
        "CMD",
        "curl",
        "-sf",
        "http://localhost:8199/ready",
    ]
    assert writer.get("ports", []) == []


@pytest.mark.integration
def test_lakshman_lane_renders_no_dangling_credential_broker() -> None:
    """OMN-12966 / OMN-13037: this lane runs neither Keycloak nor Infisical, so
    no service may carry an address for either. A blank address fails visibly;
    another lane's address fails silently by succeeding against the wrong lane.
    """
    services = _compose_config_json()["services"]

    assert set(services).isdisjoint(OUT_OF_SCOPE_SERVICES)
    for name, service in services.items():
        depends_on = service.get("depends_on", {})
        assert "keycloak" not in depends_on, name
        assert "infisical" not in depends_on, name
        environment = service.get("environment", {})
        assert environment.get("INFISICAL_ADDR", "") == "", name
        assert environment.get("KEYCLOAK_ISSUER", "") == "", name


@pytest.mark.integration
def test_lakshman_lane_boots_without_any_cloud_model_credential() -> None:
    """Correction (b): a mutable sandbox must render with zero cloud secrets.

    The judge lane hard-requires GEMINI_API_KEY/GOOGLE_API_KEY (``:?``) because
    it exists to reproduce a cloud-routed judgement. This lane must reach a
    healthy ``/health`` with none of them set — wiring a model backend is a
    separate, later step. If any of these became fail-closed, the render below
    would abort and the lane owner would be blocked on a credential they do not
    need yet.
    """
    environment = _compose_config_json()["services"]["omninode-runtime"]["environment"]

    for optional_ref in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "LLM_GLM_API_KEY",
    ):
        assert environment.get(optional_ref, "") == "", (
            f"{optional_ref} rendered non-empty from the example env file; the "
            "example must never carry a real credential"
        )


@pytest.mark.integration
def test_lakshman_lane_infrastructure_credentials_stay_fail_closed() -> None:
    """Correction (d): mutable is not the same as sloppy.

    Model credentials are optional; the database and cache passwords are not. A
    lane that boots with a blank Postgres password is a worse outcome than one
    that refuses to boot, so the ``:?`` guards must survive.
    """
    raw = (REPO_ROOT / COMPOSE_FILE).read_text(encoding="utf-8")

    for required_ref in (
        "POSTGRES_PASSWORD:?",
        "VALKEY_PASSWORD:?",
        "OMNINODE_RUNTIME_PASSWORD:?",
        "TENANT_PROJECTION_WRITER_PASSWORD:?",
        "OMNICLAUDE_SKILLS_DIR:?",
        "ROLE_OMNINODE_PASSWORD:?",
        "ROLE_OMNIDASH_PASSWORD:?",
        "TENANT_BOOTSTRAP_ADMIN_SECRET:?",
        "ONEX_API_IMAGE:?",
        "ONEX_CLOUD_MIGRATE_IMAGE:?",
    ):
        assert required_ref in raw, (
            f"{required_ref!r} lost its fail-closed guard; the lane would boot "
            "with a blank credential or an empty skills mount"
        )


@pytest.mark.integration
def test_skills_mount_resolves_to_the_sibling_omnimarket_checkout() -> None:
    """The /app/skills bind mount must point OUTSIDE the repo, at the sibling.

    OMN-17150 review finding. The template shipped `../omnimarket/...`, which
    Compose resolves against `docker/` (the first `-f` file's directory), NOT the
    repo root — landing on `<repo>/omnimarket/...`, a path that does not exist.

    This is not a cosmetic path nit for THIS lane: the mount feeds `/app/skills`,
    and a runtime with no skills tree reports healthy and then cannot serve a
    single skill. The lane owner's Task 0 is `GET /health` 200 followed by an
    `onex delegate` round-trip — the exact sequence that would pass the health
    check and then fail the delegate call.
    """
    services = _compose_config_json()["services"]
    mounted_by = {
        name: volume["source"]
        for name, config in services.items()
        for volume in config.get("volumes", [])
        if volume.get("target") == SKILLS_MOUNT_TARGET
    }
    assert mounted_by, (
        f"No service mounts {SKILLS_MOUNT_TARGET}. The runtime services need the "
        "skills tree; a lane that mounts nothing there is silently skill-less."
    )
    wrong = {
        name: source
        for name, source in mounted_by.items()
        if Path(source).resolve() != EXPECTED_SKILLS_SOURCE
    }
    assert not wrong, (
        f"These services resolve {SKILLS_MOUNT_TARGET} to the wrong host path: "
        f"{wrong}. Expected the sibling checkout {EXPECTED_SKILLS_SOURCE}. "
        "Compose resolves a relative source against docker/, so a sibling "
        "checkout needs TWO levels up (../../omnimarket/...), not one."
    )


@pytest.mark.integration
def test_operator_tenant_path_blocks_false_ac3_provenance() -> None:
    """OMN-15359 failure modes: missing cloud corpus, wrong DB principal,
    cross-lane broker/consumer group, disabled outbox producer, or a bootstrap
    API that starts before migration can all leave an apparently healthy lane
    with no real tenant provenance. These assertions pin the rendered path;
    the live AC3 receipt must still prove delivery and mapping end to end.
    """
    services = _compose_config_json()["services"]
    migration = services["cloud-migration"]
    api = services["onex-api"]
    writer = services["projection-tenant-registry-writer"]

    assert migration["environment"]["DB_USER"] == "role_omninode"
    assert migration["environment"]["DB_NAME"] == "omninode_cloud"
    assert migration["depends_on"]["forward-migration"]["condition"] == (
        "service_completed_successfully"
    )
    assert migration["depends_on"]["cloud-migration-files"]["condition"] == (
        "service_completed_successfully"
    )
    assert api["depends_on"]["cloud-migration"]["condition"] == (
        "service_completed_successfully"
    )
    api_env = api["environment"]
    assert api_env["OMNINODE_CLOUD_DB_URL"].startswith("postgresql://role_omninode:")
    assert api_env["KAFKA_BOOTSTRAP_SERVERS"] == "redpanda:9092"
    assert api_env["REDPANDA_ADMIN_URL"] == "http://redpanda:9644"
    assert api_env["VALKEY_URL"].startswith("redis://:")
    assert api_env["VALKEY_URL"].endswith("@valkey:6379")
    assert api_env["BROKER_ACL_PROVIDER"] == "redpanda"
    assert api_env["BROKER_QUOTA_PROVIDER"] == "deferred"
    assert api_env["GATEWAY_P0B_PER_TENANT_CREDENTIALS"] == "disabled"
    assert api_env["GATEWAY_BRIDGED_TENANT_SLUGS"] == ""
    assert api_env["KEYCLOAK_ADMIN_CLIENT_SECRET"] == ""
    assert (
        api_env["TENANT_BOOTSTRAP_ADMIN_SECRET"]
        == (RENDER_ONLY_SECRETS["TENANT_BOOTSTRAP_ADMIN_SECRET"])
    )
    assert api.get("ports", []) == []

    writer_env = writer["environment"]
    assert writer_env["KAFKA_BROKERS"] == "redpanda:9092"
    assert writer_env["KAFKA_CONSUMER_GROUP"].startswith("lakshman.")
    assert writer_env["OMNIMARKET_PROJECTION_RUNTIME_BINDING_OVERLAY"] == (
        "/etc/onex/projection-runtime-binding.yaml"
    )
    assert writer_env["OMNINODE_INTERNAL_DB_URL"].startswith(
        "postgresql://omninode_runtime:"
    )
    assert writer["depends_on"]["cloud-migration"]["condition"] == (
        "service_completed_successfully"
    )
    assert writer.get("ports", []) == []


@pytest.mark.integration
def test_operator_registry_binding_cannot_join_the_dev_consumer_group() -> None:
    """A duplicate group would split tenant events across two consumers."""
    services = _compose_config_json()["services"]
    writer = services["projection-tenant-registry-writer"]
    mounts = writer.get("volumes", [])
    overlay = next(
        Path(mount["source"])
        for mount in mounts
        if mount["target"] == "/etc/onex/projection-runtime-binding.yaml"
    )
    text = overlay.read_text(encoding="utf-8")
    assert "lakshman.omnimarket-projections.tenant-registry-writer.consume.v1" in text
    assert "env:OMNINODE_INTERNAL_DB_URL" in text
    assert "local.omnimarket-projections.tenant-registry-writer.consume.v1" not in text


# OMN-20159: the /skill edge reaches node_projection_read_effect in
# runtime-effects. That node reads through its OWN binding variable, apart from
# the runtime binding variable, because the runtime binding also selects the
# delegate-skill claim store and evidence store: a reader's login must never
# become their write principal (omnimarket#3364). The failure modes below are
# the ones the wiring can get wrong.
_READ_BINDING_ENV = "OMNIMARKET_PROJECTION_READ_BINDING_OVERLAY"
_READ_BINDING_TARGET = "/etc/onex/projection-read-binding.yaml"
_RUNTIME_BINDING_ENV = "OMNIMARKET_PROJECTION_RUNTIME_BINDING_OVERLAY"
_RUNTIME_BINDING_TARGET = "/etc/onex/projection-runtime-binding.yaml"


def _mounts_at(service: dict[str, Any], target: str) -> list[dict[str, Any]]:
    return [m for m in service.get("volumes", []) if m.get("target") == target]


def _effects_read_binding_file() -> tuple[dict[str, Any], Path]:
    effects = _compose_config_json()["services"]["runtime-effects"]
    mounts = _mounts_at(effects, _READ_BINDING_TARGET)
    assert len(mounts) == 1, f"expected one read-binding mount, got {mounts}"
    return effects, Path(mounts[0]["source"])


@pytest.mark.integration
def test_runtime_effects_carries_the_projection_read_binding() -> None:
    """The variable, the mount target and the file must agree, or every read is
    refused ``projection_binding_unconfigured``. The file must name the database
    the lane's projection API reads ``delegation_events`` from, or the two read
    paths answer different rows for the same request.
    """
    effects, binding = _effects_read_binding_file()
    assert effects["environment"][_READ_BINDING_ENV] == _READ_BINDING_TARGET
    assert binding.name == "lakshman-runtime-read.yaml"
    text = binding.read_text(encoding="utf-8")
    assert "env:OMNIDASH_ANALYTICS_DB_URL" in text
    assert "lakshman.omnimarket-projections.runtime-read.consume.v1" in text


@pytest.mark.integration
def test_read_binding_is_mounted_read_only() -> None:
    effects, _ = _effects_read_binding_file()
    (mount,) = _mounts_at(effects, _READ_BINDING_TARGET)
    assert mount.get("type") == "bind"
    assert mount.get("read_only") is True, (
        "the read binding must be a read-only mount; a writable one lets a "
        "compromised container rewrite its own database identity"
    )


@pytest.mark.integration
def test_runtime_effects_has_no_runtime_binding_so_the_claim_store_stays_local() -> (
    None
):
    """The runtime binding variable selects node_delegate_skill_orchestrator's
    claim store and evidence store. Set on runtime-effects with the reader's
    login, it moved the claim store onto a database the reader cannot write
    (the dev lane's UndefinedTable on delegate_skill_command_claims, 2026-10-02,
    Jonah's comment 9ae3af90 on OMN-20159). With only the read variable, both
    stores resolve their container-local SQLite files.
    """
    effects = _compose_config_json()["services"]["runtime-effects"]
    assert _RUNTIME_BINDING_ENV not in effects["environment"]
    assert _mounts_at(effects, _RUNTIME_BINDING_TARGET) == []


@pytest.mark.integration
def test_only_runtime_effects_carries_the_read_binding() -> None:
    """The main runtime and every writer keep their own shape: the read variable
    is on runtime-effects alone, and the tenant-registry writer still carries
    its runtime binding (its write principal)."""
    services = _compose_config_json()["services"]
    carriers = {
        name
        for name, service in services.items()
        if _READ_BINDING_ENV in service.get("environment", {})
        or _mounts_at(service, _READ_BINDING_TARGET)
    }
    assert carriers == {"runtime-effects"}
    runtime = services["omninode-runtime"]
    assert _RUNTIME_BINDING_ENV not in runtime.get("environment", {})
    assert _mounts_at(runtime, _RUNTIME_BINDING_TARGET) == []
    writer = services["projection-tenant-registry-writer"]
    assert writer["environment"][_RUNTIME_BINDING_ENV] == _RUNTIME_BINDING_TARGET


@pytest.mark.integration
def test_read_binding_holds_a_secret_reference_never_a_value() -> None:
    effects, binding = _effects_read_binding_file()
    document = yaml.safe_load(binding.read_text(encoding="utf-8"))
    assert document["database_url_secret_ref"] == "env:OMNIDASH_ANALYTICS_DB_URL"
    assert "://" not in str(document["database_url_secret_ref"])
    assert "://" not in effects["environment"][_READ_BINDING_ENV]


@pytest.mark.integration
def test_read_binding_consumer_group_is_unique_among_the_lane_bindings() -> None:
    """A shared group would split one consumer's events across two services."""
    services = _compose_config_json()["services"]
    groups: dict[str, str] = {}
    for name, service in services.items():
        for target in (_READ_BINDING_TARGET, _RUNTIME_BINDING_TARGET):
            for mount in _mounts_at(service, target):
                group = yaml.safe_load(Path(mount["source"]).read_text("utf-8"))[
                    "kafka_consumer_group"
                ]
                assert group not in groups, (
                    f"{name} and {groups[group]} share consumer group {group}"
                )
                groups[group] = name
    assert groups["lakshman.omnimarket-projections.runtime-read.consume.v1"] == (
        "runtime-effects"
    )


@pytest.mark.integration
def test_every_service_naming_the_lane_overlay_mounts_it() -> None:
    """A service whose environment names BIFROST_LANE_OVERLAY_PATH must mount a file there.

    The runtime entrypoint renders the Bifrost contract from that path before the
    service starts, so a service that names it without mounting it exits
    ONEX_CORE_041 "Bifrost lane overlay not found" on every boot. The delegation
    writer did exactly that on a fresh bring-up of this lane (OMN-17427): it merges
    the lane's runtime env and had no mount, while the two runtimes beside it did.
    The mount must be a read-only bind of this lane's overlay file with
    create_host_path false, so a missing file is refused instead of made a directory.
    The rendered config omits a false create_host_path (``bind: {}``) and writes a
    true one out, so an absent key reads as false.
    """
    services = _compose_config_json()["services"]
    expected_source = (
        f"{RENDER_ONLY_SECRETS['ONEX_LANE_OVERLAY_DIR']}/{COMPOSE_PROJECT}.bifrost.yaml"
    )
    carriers = {
        name: config
        for name, config in services.items()
        if (config.get("environment") or {}).get("BIFROST_LANE_OVERLAY_PATH")
    }
    assert "projection-delegation-writer" in carriers
    invalid_mounts: dict[str, list[dict[str, Any]]] = {}
    for name, config in carriers.items():
        target = config["environment"]["BIFROST_LANE_OVERLAY_PATH"]
        mounts = _mounts_at(config, target)
        if not (
            len(mounts) == 1
            and mounts[0].get("type") == "bind"
            and mounts[0].get("source") == expected_source
            and mounts[0].get("read_only") is True
            and mounts[0].get("bind", {}).get("create_host_path", False) is False
        ):
            invalid_mounts[name] = mounts
    assert not invalid_mounts, (
        f"{invalid_mounts} name BIFROST_LANE_OVERLAY_PATH but lack exactly one "
        "read-only bind of this lane's overlay file with create_host_path false; "
        "add `- *lane-overlay-mount` to their volumes"
    )


# OMN-26472: the collaborator lane's cloud one-shot runs after the forward
# migration runner finishes, so the runner must never run the tenant_api_keys
# expiry seam there: its rendered forward-migration carries no gateway-lane
# indicator.
@pytest.mark.integration
def test_lakshman_forward_migration_carries_no_gateway_lane_indicator() -> None:
    services = _compose_config_json()["services"]
    environment = services["forward-migration"].get("environment", {})
    assert "ONEX_MIGRATION_GATEWAY_LANE" not in environment
