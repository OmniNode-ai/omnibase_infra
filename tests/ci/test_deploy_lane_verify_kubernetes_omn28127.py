# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28127: a deploy lane can be verified against its Kubernetes Service.

A ``verify:`` block used to be Docker-only: the deploy agent's HTTP surface, a
compose project and four container names were all required, so a lane that runs
on Kubernetes, where none of them exist, could not be declared. A block may now
carry ``kubernetes:`` in place of those fields, and each readiness URL it names
must then be the cluster address of a Service the block declares (same namespace,
same port), so a URL cannot drift from the Service it claims to read.

The table in these tests is built here, so the tests state the rule and carry no
deployment value: which lane runs where is configuration, not code.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from scripts.ci import check_dev_lane_staleness
from scripts.ci.deploy_lane_verify_route import (
    VerifyRouteError,
    job_env,
    resolve,
    verify_targets,
)

pytestmark = pytest.mark.unit

DOCKER_ONLY_ENV = (
    "DEPLOY_AGENT_URL",
    "DEV_LANE_COMPOSE_PROJECT",
    "DEV_LANE_RUNTIME_CONTAINER",
    "DEV_LANE_EFFECTS_CONTAINER",
    "DEV_LANE_POSTGRES_CONTAINER",
    "DEV_LANE_BROKER_CONTAINER",
)
MAIN_URL = "http://runtime-main.some-ns.svc.cluster.local:8085"
PROJECTION_URL = "http://projection-api.some-ns.svc.cluster.local:3002"


def _docker_block() -> dict[str, Any]:
    return {
        "receipt_lane": "lane-docker",
        "runner_labels": ["self-hosted", "verify"],
        "deploy_agent_url": "http://agent.invalid:1",
        "main_url": "http://docker-host.invalid:2",
        "effects_url": "http://docker-host.invalid:3",
        "projection_url": "http://docker-host.invalid:4",
        "compose_project": "project-a",
        "runtime_container": "runtime-a",
        "effects_container": "effects-a",
        "postgres_container": "postgres-a",
        "broker_container": "broker-a",
    }


def _kubernetes_block() -> dict[str, Any]:
    return {
        "receipt_lane": "lane-kubernetes",
        "runner_labels": ["self-hosted", "verify"],
        "main_url": MAIN_URL,
        "effects_url": MAIN_URL,
        "projection_url": PROJECTION_URL,
        "kubernetes": {
            "namespace": "some-ns",
            "main": {"service": "runtime-main", "port": 8085},
            "projection": {"service": "projection-api", "port": 3002},
        },
    }


def _table() -> dict[str, Any]:
    return {
        "default_instance": "lane-k",
        "instances": {
            "lane-k": {"verify": _kubernetes_block()},
            "lane-d": {"verify": _docker_block()},
        },
        "routes": [],
    }


def _with(**changes: Any) -> dict[str, Any]:
    table = _table()
    table["instances"]["lane-k"]["verify"].update(changes)
    return table


class TestAKubernetesBlockIsAValidVerifyTarget:
    def test_it_validates_and_exposes_its_services(self) -> None:
        targets = verify_targets(_table(), "lane-k")
        assert targets.kubernetes is not None
        assert targets.kubernetes.namespace == "some-ns"
        assert targets.kubernetes.main.service == "runtime-main"
        assert targets.deploy_agent_url is None
        assert targets.runtime_container is None

    def test_a_merge_routed_to_it_resolves_to_its_receipt_lane(self) -> None:
        resolved = resolve(
            _table(), runtime_lane="dev", requested_by="gha/some_repo/pr-1"
        )
        assert resolved.instance == "lane-k"
        assert resolved.targets.receipt_lane == "lane-kubernetes"

    def test_the_job_environment_names_the_namespace_and_no_docker_value(
        self,
    ) -> None:
        env = job_env(verify_targets(_table(), "lane-k"))
        assert env["DEV_LANE_KUBERNETES_NAMESPACE"] == "some-ns"
        assert env["DEV_LANE_MAIN_URL"] == MAIN_URL
        assert env["DEV_LANE_PROJECTION_URL"] == PROJECTION_URL
        assert not [key for key in DOCKER_ONLY_ENV if key in env]

    def test_a_docker_lane_environment_is_unchanged(self) -> None:
        env = job_env(verify_targets(_table(), "lane-d"))
        assert set(DOCKER_ONLY_ENV) <= env.keys()
        assert env["DEPLOY_AGENT_URL"] == "http://agent.invalid:1"
        assert env["DEV_LANE_RUNTIME_CONTAINER"] == "runtime-a"
        assert "DEV_LANE_KUBERNETES_NAMESPACE" not in env


class TestTheModelRefusesWhatItCannotRead:
    def test_error_a_docker_field_beside_a_kubernetes_block(self) -> None:
        with pytest.raises(VerifyRouteError, match="runtime_container"):
            verify_targets(_with(runtime_container="runtime-a"), "lane-k")

    def test_error_a_docker_lane_missing_one_container(self) -> None:
        table = _table()
        del table["instances"]["lane-d"]["verify"]["broker_container"]
        with pytest.raises(VerifyRouteError, match="broker_container"):
            verify_targets(table, "lane-d")

    def test_error_a_block_that_declares_neither_shape(self) -> None:
        table = _table()
        del table["instances"]["lane-k"]["verify"]["kubernetes"]
        with pytest.raises(VerifyRouteError, match="deploy_agent_url"):
            verify_targets(table, "lane-k")

    def test_error_a_url_whose_host_is_no_declared_service(self) -> None:
        url = "http://other-service.some-ns.svc.cluster.local:8085"
        with pytest.raises(VerifyRouteError, match="main_url"):
            verify_targets(_with(main_url=url), "lane-k")

    def test_error_a_url_with_the_wrong_port_for_its_service(self) -> None:
        url = "http://projection-api.some-ns.svc.cluster.local:3003"
        with pytest.raises(VerifyRouteError, match="projection_url"):
            verify_targets(_with(projection_url=url), "lane-k")

    def test_error_a_url_in_another_namespace(self) -> None:
        url = "http://runtime-main.other-ns.svc.cluster.local:8085"
        with pytest.raises(VerifyRouteError, match="main_url"):
            verify_targets(_with(main_url=url), "lane-k")

    def test_error_a_url_that_is_not_a_cluster_address(self) -> None:
        with pytest.raises(VerifyRouteError, match="effects_url"):
            verify_targets(
                _with(effects_url="http://docker-host.invalid:8086"), "lane-k"
            )

    def test_error_an_unknown_kubernetes_key(self) -> None:
        block = _kubernetes_block()
        block["kubernetes"]["context"] = "anything"
        with pytest.raises(VerifyRouteError, match="context"):
            verify_targets(_with(**block), "lane-k")


class TestAGuardThatReadsAContainerLabelRefusesAKubernetesLane:
    def test_the_revision_guard_names_the_missing_container(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(check_dev_lane_staleness, "load_table", _table)
        with pytest.raises(ValueError, match="Kubernetes"):
            check_dev_lane_staleness.resolve_lane_target("lane-kubernetes", None, None)

    def test_a_docker_lane_resolves_as_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(check_dev_lane_staleness, "load_table", _table)
        assert check_dev_lane_staleness.resolve_lane_target(
            "lane-docker", None, None
        ) == ("runtime-a", "project-a")

    def test_an_explicit_value_that_contradicts_the_docker_lane_refuses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(check_dev_lane_staleness, "load_table", _table)
        with pytest.raises(ValueError, match="contradicts"):
            check_dev_lane_staleness.resolve_lane_target(
                "lane-docker", "runtime-b", None
            )

    def test_the_table_is_not_mutated_by_a_read(self) -> None:
        table = _table()
        before = copy.deepcopy(table)
        verify_targets(table, "lane-k")
        assert table == before
