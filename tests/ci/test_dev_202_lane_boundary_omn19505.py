# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-19505 — the dev-202 lane is ungoverned, isolated, and on .202 only.

dev-202 is task B2 of the second-deploy-slot plan (epic OMN-19500): a second
dev-shaped deployed lane on the .202 host, with its own Postgres, Redpanda and
Valkey, so a second deploy-agent instance can run a second runtime deploy slot.
Four properties keep it inside that role, and each is asserted in both
directions where a direction exists:

* **No governance acquired, none eroded.** The lane is absent from
  ``GOVERNED_LANES`` and ``GRANT_INTERLOCK_LANES`` (ticket AC2), and those two
  sets still hold exactly the lanes they held before this lane existed.
* **Declared for .202 and nowhere else.** The manifest names ``lab-202`` as its
  only host, so the host-aware census evaluates it on .202 and reports every
  .201 lane not-applicable (ticket AC3).
* **Nothing reachable from another host, nothing reaching .201.** Every port the
  overlay publishes binds the loopback address or the docker bridge gateway,
  never all interfaces or a LAN address, and is one of the declared block; the
  overlay names no .201 address and mounts no .201-bound Bifrost overlay.
* **Reachable by a fleet verify runner (OMN-19507 AC3).** A verify job runs in a
  runner CONTAINER and reads the lane at ``host.docker.internal``, the runner's
  host-gateway alias, which resolves to the docker bridge gateway. The three
  ports that job reads (runtime main, effects, projection API) are published on
  that gateway as well as on loopback, which the deploy agent's own
  ``localhost`` health probe reads. No other port is.
* **Every service the .201 dev lane declares, under a dev-202 name** (ticket
  AC1), and no Keycloak or Infisical (the roles plan's non-roles on .202).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.lane_census_plan import build_plan, resolve_host, validate_hosts
from scripts.preflight_lane_deploy_attribution import (
    GOVERNED_LANES,
    GRANT_INTERLOCK_LANES,
    EnumGrantVerdict,
    build_record,
    lane_from_compose_project,
    resolve_grant_block,
)
from tests.helpers.lane_census_fixtures import (
    LAB_MANIFEST,
    lab_registry,
    lanes_declared_on_host,
)
from tests.helpers.lane_overlay_fixtures import (
    LANE_OVERLAY_MOUNT,
    LANE_OVERLAY_TARGET,
    lane_overlay_mounts,
    load_compose,
)

pytestmark = pytest.mark.ci

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = LAB_MANIFEST  # OMN-20934: private config
OVERLAY_PATH = ROOT / "docker" / "docker-compose.dev-202.yml"

LANE = "dev-202"
HOST_ID = "lab-202"
HOSTNAME_ON_HOST = "omnipc2"
COMPOSE_PROJECT = "omnibase-infra-dev-202"
NETWORK = "omnibase-infra-dev-202-network"

#: The declared block.
EXPECTED_PUBLISHED_PORTS = {
    "61085",  # runtime main
    "61086",  # runtime effects
    "61002",  # projection API
    "61087",  # agent actions consumer
    "61091",  # contract resolver
    "61092",  # skill lifecycle consumer
    "61093",  # context audit consumer
    "61006",  # phoenix
    "61436",  # Postgres
    "61379",  # Valkey
    "61192",  # Redpanda Kafka (external listener)
    "61182",  # Redpanda proxy
    "61181",  # schema registry
    "61644",  # Redpanda admin
}

#: Mirrors omni_home's no-raw-prod-bypass scanner, as the sim-202 boundary test
#: does. Restated, not imported: it lives in another repository.
GOVERNED_COMPOSE_PROJECTS = (
    "omnibase-infra-prod",
    "omnibase-infra-stability-test",
    "omnibase-infra-judge",
)
GOVERNED_LANE_PORT_LITERALS = ("28085", "28086", "18085", "18086")

#: The docker bridge gateway on .202: the default ``bridge`` network's gateway,
#: which is where a runner container's ``host.docker.internal:host-gateway``
#: alias resolves when the daemon sets no ``host-gateway-ip`` (read on .202
#: 2026-09-25 by ``docker network inspect bridge`` and ``/etc/docker/daemon.json``).
DOCKER_BRIDGE_GATEWAY = "172.17.0.1"
LOOPBACK = "127.0.0.1"

#: The ports a fleet verify job reads through ``host.docker.internal`` (the
#: dev-202 instance's main, effects and projection URLs in
#: ``config/deploy_lane_routing.yaml``).
GATEWAY_REACHED_PORTS = {"61085", "61086", "61002"}

#: The roles plan's non-roles on .202.
FORBIDDEN_SERVICE_FRAGMENTS = ("keycloak", "infisical")

#: The .201 dev lane's declared service -> its dev-202 name. AC1.
#: The projection API, the runtime effects role and the delegation writer are
#: folded into the dev main runtime and no longer declared by the dev lane's
#: manifest, so the dev lane has nothing of theirs to map here.
DEV_TO_DEV_202 = {
    "omnibase-infra-postgres": "omnibase-infra-dev-202-postgres",
    "omnibase-infra-redpanda": "omnibase-infra-dev-202-redpanda",
    "omnibase-infra-valkey": "omnibase-infra-dev-202-valkey",
    "omninode-runtime": "omninode-dev-202-runtime",
    "omnimarket-projection-tenant-registry-writer": "omnimarket-dev-202-projection-tenant-registry-writer",
    "omnimarket-projection-registration-writer": "omnimarket-dev-202-projection-registration-writer",
    "omnimarket-projection-savings-writer": "omnimarket-dev-202-projection-savings-writer",
    "omnimarket-projection-tenant-credentials-writer": "omnimarket-dev-202-projection-tenant-credentials-writer",
    "omnimarket-projection-live-events-writer": "omnimarket-dev-202-projection-live-events-writer",
    "omnimarket-tenant-projection-writer": "omnimarket-dev-202-tenant-projection-writer",
    "omnibase-infra-forward-migration": "omnibase-infra-dev-202-forward-migration",
}

#: No service is declared but disabled on this lane: the cloud API and its
#: one-shots were removed from the dev lane (OMN-24476).
PROFILE_GATED: set[str] = set()


#: OMN-21481: dev services this lane does not mirror. The cost estimator page
#: sits in its own compose profile, which this lane never enables, so its
#: overlay declares no container for it.
DEV_ONLY_UNMIRRORED = frozenset({"omninode-cost-estimator-web"})
#: The same page by compose service name, for the relabel check below.
DEV_ONLY_UNMIRRORED_SERVICES = frozenset({"cost-estimator-web"})


def _manifest() -> dict[str, Any]:
    return yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))


def _published_port_lines() -> list[str]:
    raw = OVERLAY_PATH.read_text(encoding="utf-8")
    return re.findall(r'^\s+-\s+"([^"]*:\d+:\d+)"\s*$', raw, re.MULTILINE)


def test_dev_202_lane_boundary_is_not_deploy_attribution_governed() -> None:
    """AC2, gate 1. OUT for dev-202; the governed set is unchanged."""
    assert LANE not in GOVERNED_LANES
    assert frozenset({"stability-test", "prod", "judge"}) == GOVERNED_LANES


def test_dev_202_lane_boundary_is_not_in_the_prod_grant_interlock() -> None:
    """AC2, gate 2. No grant resolves anything from this lane."""
    assert LANE not in GRANT_INTERLOCK_LANES
    assert frozenset({"stability-test"}) == GRANT_INTERLOCK_LANES


def _attribution_record(compose_project: str) -> dict[str, Any]:
    """The preflight's verdict for a deploy of ``compose_project`` with no reason set."""
    lane = lane_from_compose_project(compose_project)
    now = datetime(2026, 12, 23, 20, 0, tzinfo=UTC)
    grant_block = resolve_grant_block(
        lane=lane, now=now, grants_file=None, grants_repo=None
    )
    return build_record(
        lane=lane,
        compose_project=compose_project,
        source="test",
        invoking_command="test",
        mode="deploy",
        env={},
        now=now,
        grant_block=grant_block,
    )


def test_dev_202_lane_boundary_deploy_attribution_preflight_runs_no_grant_interlock() -> (
    None
):
    """AC2 as the preflight applies it: this lane owes no reason and reads no grant."""
    record = _attribution_record(COMPOSE_PROJECT)
    assert record["lane"] == LANE
    assert record["attribution_required"] is False
    assert record["grant_guard"]["applies"] is False
    assert record["grant_guard"]["verdict"] == EnumGrantVerdict.NOT_APPLICABLE.value
    assert record["result"] == "ALLOW", record["refusal_reasons"]


def test_dev_202_lane_boundary_grant_interlock_positive_control_refuses_without_reason() -> (
    None
):
    """Positive control: the same path refuses a governed lane's unattributed deploy."""
    (interlocked,) = GRANT_INTERLOCK_LANES
    record = _attribution_record(f"omnibase-infra-{interlocked}")
    assert record["lane"] == interlocked
    assert record["attribution_required"] is True
    assert record["grant_guard"]["applies"] is True
    assert record["result"] == "REFUSE"


@pytest.mark.lab_overlay
def test_dev_202_lane_boundary_manifest_declares_lab_202_only() -> None:
    lane = _manifest()["lanes"][LANE]
    assert lab_registry().hosts_of(LANE) == [HOST_ID]
    assert lane["compose_project"] == COMPOSE_PROJECT
    assert lane["network"] == NETWORK
    assert lane["compose_file"] == "docker/docker-compose.dev-202.yml"
    assert lane["optional"] is True, (
        "declared before it is built; a non-optional entry would file a census "
        "finding for a lane that is correctly absent"
    )


@pytest.mark.lab_overlay
def test_dev_202_lane_boundary_declares_every_dev_service_under_its_name() -> None:
    """AC1. The .201 dev lane's declared set maps one to one onto dev-202."""
    manifest = _manifest()
    dev_declared = {
        s["name"] for s in manifest["lanes"]["dev"]["services"]
    } - DEV_ONLY_UNMIRRORED
    assert dev_declared == set(DEV_TO_DEV_202), (
        "the .201 dev lane's declared services changed; map the new one to its "
        f"dev-202 name here and in the overlay. dev declares {sorted(dev_declared)}"
    )
    by_name = {s["name"]: s for s in manifest["lanes"][LANE]["services"]}
    missing = sorted(v for v in DEV_TO_DEV_202.values() if v not in by_name)
    assert not missing, f"dev-202 does not declare {missing}"
    gated = {n for n, s in by_name.items() if s.get("kind") == "profile_gated"}
    assert gated == PROFILE_GATED


@pytest.mark.lab_overlay
def test_dev_202_lane_boundary_declares_no_forbidden_service() -> None:
    names = [s["name"] for s in _manifest()["lanes"][LANE]["services"]]
    offending = [n for n in names for f in FORBIDDEN_SERVICE_FRAGMENTS if f in n]
    assert not offending, f"dev-202 must not declare {offending}"
    raw = OVERLAY_PATH.read_text(encoding="utf-8")
    for service in ("keycloak", "infisical"):
        block = re.search(rf"^  {service}:\n((?:    .*\n)+)", raw, re.MULTILINE)
        assert block is not None, f"the overlay must disable {service}"
        assert 'profiles: !override ["dev-202-disabled"]' in block.group(1)
        assert "container_name" not in block.group(1)


def _bindings() -> dict[str, set[str]]:
    """Host port -> the set of host addresses it is published on."""
    bindings: dict[str, set[str]] = {}
    for line in _published_port_lines():
        host_ip, host_port, _container_port = line.split(":")
        bindings.setdefault(host_port, set()).add(host_ip)
    return bindings


def test_dev_202_lane_boundary_every_port_entry_names_a_host_address() -> None:
    """A port entry without a host address publishes on every interface."""
    raw = OVERLAY_PATH.read_text(encoding="utf-8")
    entries = re.findall(r'^\s+-\s+"([^"]*:\d+)"\s*$', raw, re.MULTILINE)
    assert entries, "positive control: the overlay publishes ports"
    assert sorted(entries) == sorted(_published_port_lines()), (
        "every published entry has the host-address:host-port:container-port form"
    )


def test_dev_202_lane_boundary_every_published_port_binds_loopback_or_the_gateway() -> (
    None
):
    bindings = _bindings()
    assert bindings, "positive control: the overlay publishes ports"
    for port, addresses in bindings.items():
        assert addresses <= {LOOPBACK, DOCKER_BRIDGE_GATEWAY}, (
            f"port {port} binds {sorted(addresses)}; a dev-202 port binds only the "
            "loopback address or the docker bridge gateway, never all interfaces "
            "or a LAN address, so no other host can reach its broker or databases"
        )
        assert LOOPBACK in addresses, (
            f"port {port} is not on loopback, where the deploy agent's localhost "
            "health probe and host-side readers reach it"
        )
    assert set(bindings) == EXPECTED_PUBLISHED_PORTS


def test_dev_202_lane_boundary_verify_ports_are_reachable_from_a_runner_container() -> (
    None
):
    """OMN-19507 AC3: a runner container reaches the lane at host.docker.internal,
    the bridge gateway; a loopback-only bind refuses it (measured on .202
    2026-09-25: loopback-only answered connection refused, the gateway bind
    answered)."""
    bindings = _bindings()
    on_gateway = {
        port
        for port, addresses in bindings.items()
        if DOCKER_BRIDGE_GATEWAY in addresses
    }
    assert on_gateway == GATEWAY_REACHED_PORTS, (
        f"gateway-published ports {sorted(on_gateway)}; exactly the verify job's "
        f"{sorted(GATEWAY_REACHED_PORTS)} are, and the broker, databases and "
        "consumers stay loopback-only"
    )


def test_dev_202_lane_boundary_block_is_clear_of_every_other_lane() -> None:
    """No port of the block is published by any other committed compose file."""
    others: set[str] = set()
    for path in sorted((ROOT / "docker").glob("docker-compose*.yml")):
        if path == OVERLAY_PATH:
            continue
        others.update(re.findall(r"\b(61\d{3})\b", path.read_text(encoding="utf-8")))
    assert not (others & EXPECTED_PUBLISHED_PORTS), sorted(
        others & EXPECTED_PUBLISHED_PORTS
    )


def test_dev_202_lane_boundary_identifiers_cannot_trip_the_no_raw_prod_bypass_matcher() -> (
    None
):
    for governed in GOVERNED_COMPOSE_PROJECTS:
        assert governed not in COMPOSE_PROJECT
    for port in EXPECTED_PUBLISHED_PORTS:
        for literal in GOVERNED_LANE_PORT_LITERALS:
            assert literal not in port


def test_dev_202_lane_boundary_reaches_nothing_on_201() -> None:
    """The only tie to .201 is the deploy agent's control-topic read, not the
    stack's. The overlay names no .201 address, mounts no dev-lane Bifrost
    overlay, and leaves the external omnimemory network .202 does not have."""
    raw = OVERLAY_PATH.read_text(encoding="utf-8")
    body = "\n".join(
        line for line in raw.splitlines() if not line.lstrip().startswith("#")
    )
    assert "192.168." not in body
    assert "omnimemory-network" not in body
    runtime_services = {
        "omninode-runtime",
        "runtime-effects",
        "runtime-worker",
        "tenant-projection-writer",
    }
    assert lane_overlay_mounts(OVERLAY_PATH) == {
        service: [LANE_OVERLAY_MOUNT] for service in runtime_services
    }
    services = load_compose(OVERLAY_PATH)["services"]
    for service in runtime_services:
        assert services[service]["environment"]["BIFROST_LANE_OVERLAY_PATH"] == (
            LANE_OVERLAY_TARGET
        )


def test_dev_202_lane_boundary_relabels_every_dev_lane_label() -> None:
    """A container on .202 still labelled com.omninode.lane=dev is the .201 dev
    lane on an undeclared host. Every service the dev overlay labels `dev` is
    relabelled here."""
    dev_lane = (ROOT / "docker" / "docker-compose.dev-lane.yml").read_text(
        encoding="utf-8"
    )
    labelled_in_dev: set[str] = set()
    current: str | None = None
    for line in dev_lane.splitlines():
        m = re.match(r"^  ([A-Za-z0-9_.-]+):\s*$", line)
        if m:
            current = m.group(1)
        elif current and re.search(r'"com\.omninode\.lane=dev"', line):
            labelled_in_dev.add(current)
    assert labelled_in_dev, "positive control: the dev overlay labels services dev"
    raw = OVERLAY_PATH.read_text(encoding="utf-8")
    relabelled: set[str] = set()
    current = None
    for line in raw.splitlines():
        m = re.match(r"^  ([A-Za-z0-9_.-]+):\s*$", line)
        if m:
            current = m.group(1)
        elif current and re.match(r"^\s+com\.omninode\.lane: dev-202\s*$", line):
            relabelled.add(current)
    mirrored = labelled_in_dev - DEV_ONLY_UNMIRRORED_SERVICES
    assert mirrored <= relabelled, sorted(mirrored - relabelled)


# --- AC3: the census on .202 --------------------------------------------------


def _row(name: str, project: str, *, running: bool = True) -> dict[str, Any]:
    return {
        "Names": name,
        "State": "running" if running else "exited",
        "Status": "Up 2 hours" if running else "Exited (0) 1 hour ago",
        "Image": "onex-lab/omninode-runtime:pinned",
        "Labels": {"com.docker.compose.project": project, "com.omninode.lane": LANE},
    }


def _healthy_dev_202_rows() -> list[dict[str, Any]]:
    lane = _manifest()["lanes"][LANE]
    return [
        _row(s["name"], lane["compose_project"], running=s.get("kind") != "oneshot")
        for s in lane["services"]
        if s.get("kind") != "profile_gated"
    ]


def _plan_on_202(rows: list[dict[str, Any]], networks: list[str]) -> dict[str, Any]:
    envelope = {
        "host": HOSTNAME_ON_HOST,
        "lane": None,
        "containers": rows,
        "networks": networks,
        "runtime_tag": None,
    }
    return build_plan(envelope, _manifest(), lab_registry())


@pytest.mark.lab_overlay
def test_dev_202_lane_boundary_host_resolves_and_carries_dev_202() -> None:
    manifest = _manifest()
    validate_hosts(manifest, lab_registry())
    assert resolve_host(HOSTNAME_ON_HOST, manifest, lab_registry()) == HOST_ID
    lanes_on_host = lanes_declared_on_host(lab_registry(), HOST_ID)
    assert LANE in lanes_on_host


@pytest.mark.lab_overlay
def test_dev_202_lane_boundary_census_on_202_reads_clean() -> None:
    plan = _plan_on_202(_healthy_dev_202_rows(), [NETWORK])
    manifest = _manifest()
    assert plan["host"] == HOST_ID
    on_host = set(lanes_declared_on_host(lab_registry(), HOST_ID))
    assert LANE in on_host
    assert set(plan["lanes_checked"]) == on_host
    assert set(plan["lanes_not_applicable"]) == set(manifest["lanes"]) - on_host
    assert plan["findings"] == []
    assert plan["has_drift"] is False


@pytest.mark.lab_overlay
def test_dev_202_lane_boundary_census_still_reports_a_stopped_runtime() -> None:
    """Negative control: a real outage on dev-202 is still named."""
    rows = [
        r for r in _healthy_dev_202_rows() if r["Names"] != "omninode-dev-202-runtime"
    ]
    plan = _plan_on_202(rows, [NETWORK])
    assert plan["has_drift"] is True
    assert any(
        f["lane"] == LANE and f.get("container") == "omninode-dev-202-runtime"
        for f in plan["findings"]
    ), plan["findings"]


@pytest.mark.lab_overlay
def test_dev_202_lane_boundary_a_201_dev_container_on_202_is_a_finding() -> None:
    rows = [
        *_healthy_dev_202_rows(),
        {
            **_row("omninode-runtime", "omnibase-infra"),
            "Labels": {"com.docker.compose.project": "omnibase-infra"},
        },
    ]
    plan = _plan_on_202(rows, [NETWORK])
    assert any(
        f["lane"] == "dev" and f["kind"] == "lane_on_undeclared_host"
        for f in plan["findings"]
    ), plan["findings"]
