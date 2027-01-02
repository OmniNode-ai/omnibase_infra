# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The fleet canary against a recorded runner list (OMN-28167).

The recording holds runners that are registered without the general label on
purpose. The real script, reading the real fleet declaration, must report none
of them as lost, and must still report a labelled runner that loses the label.
"""

from __future__ import annotations

import pytest
import yaml

from tests.ci.test_runner_listener_liveness import FLEET_CONFIG, _run_canary

pytestmark = pytest.mark.unit

GENERAL_LABEL = "omnibase-ci"


def _declared_pool_prefixes() -> dict[tuple[int, int | None], str]:
    """(expected count, general-label count) -> prefix of each action pool."""
    config = yaml.safe_load(FLEET_CONFIG.read_text(encoding="utf-8"))
    return {
        (row["expected_count"], row.get("general_label_count")): row[
            "runner_name_prefix"
        ]
        for host in config["hosts"]
        for row in [host, *host.get("pools", [])]
        if "action" in row["classes"] and row["expected_count"]
    }


@pytest.mark.live_contact(
    "tests/ci/fixtures/ci_live_contact/runner_list_general_label_omn28167.json"
)
def test_recorded_fleet_reads_no_runner_lost(
    recorded_response: dict[str, object],
) -> None:
    response = recorded_response["response"]
    assert isinstance(response, dict)
    # The recording names each pool by its declared counts, not by its name, and
    # holds label names; the REST list the script reads holds names and objects.
    prefixes = _declared_pool_prefixes()
    runners = [
        {
            "name": f"{prefixes[key]}-{runner['number']}",
            "status": runner["status"],
            "busy": runner["busy"],
            "labels": [{"name": label} for label in runner["labels"]],
        }
        for pool in response["pools"]
        for key in [
            (pool["declared_expected_count"], pool["declared_general_label_count"])
        ]
        for runner in pool["runners"]
    ]
    labelled = [
        runner for runner in runners if {"name": GENERAL_LABEL} in runner["labels"]
    ]
    assert len(labelled) < len(runners), "the recording holds no unlabelled runner"

    result = _run_canary({"total_count": len(runners), "runners": runners})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "expected=32 registered=32" in result.stdout, result.stdout
    assert "missing=0 " in result.stdout, result.stdout

    labelled[0]["labels"] = [{"name": "self-hosted"}]
    result = _run_canary({"total_count": len(runners), "runners": runners})
    assert result.returncode != 0, result.stdout
    assert "missing=1 " in result.stdout, result.stdout
