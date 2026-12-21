# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28127: the committed routing table is read end to end by the real resolver.

Every instance of ``config/deploy_lane_routing.yaml`` must still validate as a
verify target after the Kubernetes block support, and a Docker instance must keep
its Docker-only environment.
"""

from __future__ import annotations

import pytest

from scripts.ci.deploy_lane_verify_route import job_env, load_table, verify_targets

pytestmark = pytest.mark.integration


def test_every_committed_instance_resolves_to_verify_targets() -> None:
    table = load_table()
    assert table["instances"]
    for name in table["instances"]:
        targets = verify_targets(table, name)
        env = job_env(targets)
        assert env["DEV_LANE_MAIN_URL"]
        if targets.kubernetes is None:
            assert env["DEV_LANE_COMPOSE_PROJECT"]
            assert "DEV_LANE_KUBERNETES_NAMESPACE" not in env
        else:
            assert env["DEV_LANE_KUBERNETES_NAMESPACE"]
