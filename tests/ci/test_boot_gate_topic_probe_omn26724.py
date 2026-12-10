# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26724 -- the boot wait asks the broker about the projection topic on every poll.

Delivery run 46866405954 ended ``[FAIL] runtime_family_ready`` with six
Deployments not ready and the table line ``onex.snapshot.projection.consumer-flow.v1:
ABSENT``, and the failure text called the topic "never provisioned". The
provisioner Job of the same run had listed that topic as created and exited
``success``. The wait only probed the broker once every Deployment was ready, so
a plane that never became ready never asked, and the unread topic was reported as
an absence. These tests hold the probe to every poll, against a fake kubectl; no
cluster is needed.
"""

from __future__ import annotations

import pytest

from scripts.ci import boot_gate

pytestmark = pytest.mark.unit

NOT_READY_PLANE = [
    ("omninode-runtime", 0, 1, "MinimumReplicasUnavailable: x"),
    ("omninode-runtime-worker", 1, 1, ""),
    ("lane-broker", 1, 1, ""),
]
READY_PLANE = [
    ("omninode-runtime", 1, 1, ""),
    ("omninode-runtime-worker", 1, 1, ""),
    ("lane-broker", 1, 1, ""),
]


def _wait(timeout_seconds: int = 0) -> int:
    return boot_gate.wait_for_boot(
        namespace="lane-a",
        timeout_seconds=timeout_seconds,
        poll_seconds=1,
        lane_prefix="lane-",
        broker_deployment="lane-broker",
        require_topic=True,
    )


def test_a_present_topic_is_reported_present_while_deployments_are_not_ready(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probes: list[str] = []

    def topic_exists(namespace: str, broker: str, topic: str) -> bool:
        probes.append(topic)
        return True

    monkeypatch.setattr(
        boot_gate, "_deployment_rows", lambda namespace: NOT_READY_PLANE
    )
    monkeypatch.setattr(boot_gate, "_topic_exists", topic_exists)

    assert _wait() == 1

    combined = "".join(capsys.readouterr())
    assert probes == [boot_gate.REQUIRED_TOPIC]
    assert f"{boot_gate.REQUIRED_TOPIC}: present" in combined
    assert "ABSENT" not in combined
    assert "was absent from the broker" not in combined
    assert "never provisioned" not in combined


def test_an_absent_topic_is_reported_absent_from_a_probe_while_deployments_are_not_ready(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probes: list[str] = []

    def topic_exists(namespace: str, broker: str, topic: str) -> bool:
        probes.append(topic)
        return False

    monkeypatch.setattr(
        boot_gate, "_deployment_rows", lambda namespace: NOT_READY_PLANE
    )
    monkeypatch.setattr(boot_gate, "_topic_exists", topic_exists)

    assert _wait() == 1

    combined = "".join(capsys.readouterr())
    assert probes == [boot_gate.REQUIRED_TOPIC]
    assert f"{boot_gate.REQUIRED_TOPIC}: ABSENT" in combined
    assert "was absent from the broker at every probe" in combined


def test_a_ready_plane_with_the_topic_still_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(boot_gate, "_deployment_rows", lambda namespace: READY_PLANE)
    monkeypatch.setattr(boot_gate, "_topic_exists", lambda *a, **k: True)

    assert _wait(timeout_seconds=60) == 0


def test_a_ready_plane_without_the_topic_still_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(boot_gate, "_deployment_rows", lambda namespace: READY_PLANE)
    monkeypatch.setattr(boot_gate, "_topic_exists", lambda *a, **k: False)

    assert _wait() == 1
