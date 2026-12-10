# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20266: the h051 merge-queue runners carry a 32g memory limit with no swap.

The four runners were OOM-killed 379 times at 10g and the resulting host memory pressure refused every lane on h051
(report of 2026-12-05). Raising the limit live to 32g took host PSI from 6.39 to 0.00 with no new kills; this pins the
declared compose to that value. The test renders the compose through ``docker compose config``-equivalent YAML
anchor resolution, so it reads the limit each service actually receives from the ``x-runner-base`` anchor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

pytestmark = pytest.mark.unit

COMPOSE = (
    Path(__file__).resolve().parents[2]
    / "docker"
    / "docker-compose.runners-hp051-ci-mq-runner.yml"
)
PREFIX = "hp051-ci-mq-runner"
LIMIT = "32g"


def _services() -> dict[str, dict[str, Any]]:
    document = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    return cast("dict[str, dict[str, Any]]", document["services"])


def test_every_mq_runner_is_limited_to_32g_of_memory() -> None:
    services = _services()
    assert sorted(services) == [f"{PREFIX}-{n}" for n in range(1, 5)]
    for name, service in services.items():
        assert service["mem_limit"] == LIMIT, name


def test_every_mq_runner_has_no_swap_headroom() -> None:
    for name, service in _services().items():
        assert service["memswap_limit"] == service["mem_limit"], name


CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-20266.yaml"
PROBE_ID = "dod-omn20266-mq-runner-deploy-probe"


def test_contract_declares_a_falsifiable_deploy_probe_for_the_compose() -> None:
    """The deploy-gate refuses a docker/ change whose ticket has only vacuous evidence.

    The probe renders the compose file in the checked-out tree with ``docker compose config --no-interpolate`` and
    reads the 32g declaration, so it goes red at the merge base (10g) and green at the PR head. The gate accepts only
    a live-surface command in command position (``docker`` here); a bare ``grep`` is rejected as vacuous. A read of
    ``ref=dev`` through ``gh api`` is wrong: dev still declares 10g until this change merges, so the verifier at the
    PR head could never pass it. ``--no-interpolate`` keeps the render from needing the host's required env.
    """
    document = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    items = {item["id"]: item for item in document["dod_evidence"]}
    assert PROBE_ID in items
    checks = items[PROBE_ID]["checks"]
    assert [check["check_type"] for check in checks] == ["command"]
    value = checks[0]["check_value"]
    assert value.startswith(
        f"docker compose -f docker/{COMPOSE.name} config --no-interpolate | grep -q "
    )
    assert "gh api" not in value
    assert "ref=dev" not in value
    assert "mem_limit: 32g" in value


RUNNER_MEMORY_LABEL = "AC5"


def test_runner_memory_evidence_binds_a_declared_criterion() -> None:
    """dod-verify refuses a pull request that binds no check of its own ("zero bound checks").

    The runner-memory test and the deploy probe must each bind the repository-local criterion that the contract declares
    for the compose declaration; an item with no ``binds_ac`` leaves the base control with nothing to fail. The
    criterion claims only the 32g declaration, not the ticket's pool probe, placement or queue-status criteria.
    """
    document = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    declared = {
        acceptance["id"]
        for requirement in document["requirements"]
        for acceptance in requirement["acceptance"]
    }
    assert RUNNER_MEMORY_LABEL in declared
    items = {item["id"]: item for item in document["dod_evidence"]}
    for item_id in ("dod-omn20266-mq-runner-memory", PROBE_ID):
        assert items[item_id].get("binds_ac") == [RUNNER_MEMORY_LABEL], item_id
