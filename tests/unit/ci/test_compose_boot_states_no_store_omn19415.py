# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The merge queue's compose boot runs no settings store and says so (OMN-19415 AC8).

The recording holds two boots of the job's own steps, one with the statement in the
launch steps and one without it, and what each kernel's log said.
"""

import json
from pathlib import Path

import pytest
import yaml

from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.models import ModelDbConnectionLimit

pytestmark = pytest.mark.unit
_REPO = Path(__file__).resolve().parents[3]
_ABSENT = "ONEX_SETTINGS_STORE_ABSENT"


@pytest.fixture
def recorded_response(request: pytest.FixtureRequest) -> dict[str, object]:
    """The two recorded boots."""
    marker = request.node.get_closest_marker("live_contact")
    assert marker is not None
    document = json.loads((_REPO / marker.args[0]).read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


@pytest.fixture(autouse=True)
def _connection_limit_store() -> None:
    """Read through the real opener: the suite's stored limits stay out of here."""


@pytest.mark.live_contact("tests/fixtures/ci/compose_boot_settings_store_omn19415.json")
@pytest.mark.asyncio
async def test_each_launch_step_gives_what_the_healthy_boot_was_given(
    recorded_response: dict[str, dict[str, dict[str, str]]],
) -> None:
    workflow = yaml.safe_load(
        (_REPO / ".github/workflows/reusable-runtime-boot.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = {s.get("name"): s for s in workflow["jobs"]["boot"]["steps"]}
    stated, silent = recorded_response["stated"], recorded_response["not_stated"]
    launches = {name for name in steps if name and name.startswith("Launch runtime")}
    launches = {name for name in launches if name.endswith("(compose mode)")}
    assert len(launches) == 2
    assert set(stated) == set(silent) == launches
    for name, boot in stated.items():
        assert boot["health"] == "healthy"
        given = {_ABSENT: steps[name]["env"].get(_ABSENT)}
        assert given == {_ABSENT: boot[_ABSENT]}, name
        limit = await ModelDbConnectionLimit.read(boot["service"], given)
        assert limit.max_connections >= 1
        assert "reason=profile_declares_no_settings_store" in boot["log"]
    for boot in silent.values():
        assert boot["health"] != "healthy"
        with pytest.raises(ProtocolConfigurationError) as refused:
            await ModelDbConnectionLimit.read(boot["service"], {})
        assert boot["log"].partition("] ")[2] in str(refused.value)
