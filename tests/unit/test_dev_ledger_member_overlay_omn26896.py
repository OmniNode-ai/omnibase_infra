# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26896: the dev-ledger member runs the ledger query answerer and its projection.

``docker/docker-compose.dev-ledger-member.yml`` declares a standalone runtime on the
dev host that loads exactly ``work_ledger_query_effect`` and ``projection_work_ledger``,
joins the dev runtime's consumer groups through the same ``KAFKA_INSTANCE_ID``, runs
an image pinned by ``docker/dev-ledger-member.pin.env`` (with a rollback image named
there), mounts no source tree, contracts directory or overlay, and carries no
credential value and no host address.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from omnibase_core.constants.constants_runtime_profiles import (
    REGISTERED_RUNTIME_PROFILES,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = ROOT / "docker" / "docker-compose.dev-ledger-member.yml"
PIN = ROOT / "docker" / "dev-ledger-member.pin.env"
INFRA = ROOT / "docker" / "docker-compose.infra.yml"

LEDGER_NODES = ("work_ledger_query_effect", "projection_work_ledger")
SERVICE = "omninode-runtime"
BOOT_GOOD_TAG = re.compile(
    r"onex-boot-good-omnibase-infra-omninode-runtime:[0-9a-f]{64}"
)


def _load(path: Path) -> dict[str, object]:
    text = re.sub(r"!override[ \t]*|!!merge[ \t]*", "", path.read_text("utf-8"))
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def _service() -> dict[str, object]:
    services = _load(OVERLAY)["services"]
    assert isinstance(services, dict)
    service = services[SERVICE]
    assert isinstance(service, dict)
    return service


def _environment() -> dict[str, str]:
    environment = _service()["environment"]
    assert isinstance(environment, dict)
    return {key: str(value) for key, value in environment.items()}


def _pin() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in PIN.read_text("utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


def test_overlay_declares_exactly_one_runtime_service() -> None:
    services = _load(OVERLAY)["services"]
    assert isinstance(services, dict)
    assert list(services) == [SERVICE]
    assert "depends_on" not in services[SERVICE]
    # OMN-26662: the one network it joins is the one Phoenix runs on.
    assert services[SERVICE]["networks"] == ["omnibase-infra-network"]
    assert _load(OVERLAY)["name"] == "dev-ledger-member"


def test_runtime_loads_only_the_two_ledger_nodes_under_main() -> None:
    environment = _environment()
    assert environment["RUNTIME_PROFILE"] == "main"
    assert "main" in REGISTERED_RUNTIME_PROFILES
    selection = [
        name.strip() for name in environment["ONEX_RUNTIME_NODE_SELECTION"].split(",")
    ]
    assert selection == list(LEDGER_NODES)
    assert "ONEX_RUNTIME_FOLDED_PROFILES" not in environment
    assert environment["ONEX_RUNTIME_SCHEDULER_ENABLED"] == "false"


def test_runtime_shares_the_dev_runtime_consumer_groups() -> None:
    infra_services = _load(INFRA)["services"]
    assert isinstance(infra_services, dict)
    dev_instance = infra_services["omninode-runtime"]["environment"][
        "KAFKA_INSTANCE_ID"
    ]
    assert _environment()["KAFKA_INSTANCE_ID"] == dev_instance == "runtime-main"
    # The kernel's own groups are this member's, never the dev runtime's.
    assert _environment()["ONEX_GROUP_ID"] != "onex-runtime-main"


def test_hostname_sorts_before_every_container_id_hostname() -> None:
    """The roundrobin assignor gives the one partition to the lowest member id.

    A member id starts with ``<group>.<hostname>``; the dev runtime's hostname is
    its twelve-hex container id, so this member holds each partition while both run.
    """
    hostname = str(_service()["hostname"])
    for first in "0123456789abcdef":
        container_id = first + "0" * 11
        assert hostname < container_id, container_id


def test_image_is_a_required_pin_never_a_build_or_a_pull() -> None:
    service = _service()
    assert "build" not in service
    assert service["pull_policy"] == "never"
    assert re.fullmatch(
        r"\$\{LEDGER_MEMBER_RUNTIME_IMAGE:\?[^}]+\}", str(service["image"])
    )


def test_pin_file_names_a_boot_good_image_and_a_different_rollback() -> None:
    pin = _pin()
    assert BOOT_GOOD_TAG.fullmatch(pin["LEDGER_MEMBER_RUNTIME_IMAGE"])
    assert BOOT_GOOD_TAG.fullmatch(pin["LEDGER_MEMBER_ROLLBACK_IMAGE"])
    assert pin["LEDGER_MEMBER_RUNTIME_IMAGE"] != pin["LEDGER_MEMBER_ROLLBACK_IMAGE"]


def test_nothing_the_deploy_agent_rolls_is_mounted() -> None:
    """Source trees and contracts come from the pinned image alone, with no overlay root."""
    volumes = _service()["volumes"]
    assert isinstance(volumes, list)
    targets = [str(volume).split(":")[1] for volume in volumes if ":" in str(volume)]
    assert sorted(targets) == ["/app/data", "/app/logs"]
    environment = _environment()
    assert "ONEX_SKILL_OVERLAY_ROOTS" not in environment
    assert environment["ONEX_CONTRACTS_DIR"] == "/app/contracts"


def test_credentials_are_required_interpolations_never_values() -> None:
    environment = _environment()
    for name, source in (
        ("KAFKA_SASL_USERNAME", "DEV_KAFKA_SASL_USERNAME"),
        ("KAFKA_SASL_PASSWORD", "DEV_KAFKA_SASL_PASSWORD"),
    ):
        assert re.fullmatch(r"\$\{" + source + r":\?[^}]+\}", environment[name]), name
    dsn = environment["OMNINODE_INTERNAL_DB_URL"]
    assert dsn.startswith("postgresql://omninode_runtime:${OMNINODE_RUNTIME_PASSWORD:?")
    for name in ("POSTGRES_HOST", "POSTGRES_PORT"):
        assert "${" + name + ":?" in dsn, name
    assert environment["KAFKA_SECURITY_PROTOCOL"] == "SASL_PLAINTEXT"


def test_overlay_and_pin_name_no_host_address() -> None:
    for path in (OVERLAY, PIN):
        code = re.sub(r"#.*", "", path.read_text("utf-8")).replace("127.0.0.1", "")
        assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", code), path
    for name in ("KAFKA_BOOTSTRAP_SERVERS", "KAFKA_BROKER_ALLOWLIST"):
        assert ":?" in _environment()[name], name


def test_health_port_binds_loopback_only() -> None:
    ports = _service()["ports"]
    assert isinstance(ports, list)
    assert ports
    assert all(str(port).startswith("127.0.0.1:") for port in ports)
