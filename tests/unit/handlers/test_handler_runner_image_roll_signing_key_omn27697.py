# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-27697: the roll's Compose render reads the pool signing key from the settings store on the host.

Every pool Compose file requires ``LOCAL_LLM_SHARED_SECRET``; a render environment without the store read
refused the preflight ("could not confirm target names and token wiring"). The read names the setting only; the
value is exported by the host's reader and never appears in a command the handler sends.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

from .test_handler_runner_image_roll_tokenless_omn26105 import FLEET, ROOT

pytestmark = pytest.mark.unit

POOL = "hp051-omnibase-ci-runner"


def _request(tmp_path: Path) -> ModelRunnerImageRollRequest:
    """A roll of a pool whose Compose file requires the signing key."""
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": "h051",
            "prefix": POOL,
            "repo_root": ROOT,
            "fleet_config": FLEET,
            "only": f"{POOL}-1",
        }
    )


@pytest.mark.asyncio
async def test_the_preflight_render_reads_the_signing_key_by_name_and_carries_no_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts: list[str] = []
    handler = HandlerRunnerImageRoll()

    async def remote(
        _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        scripts.append(script)
        return 0, f"{POOL}-1"

    monkeypatch.setattr(handler, "_remote", remote)
    await handler._verify_compose(_request(tmp_path), (f"{POOL}-1",), ("RUNNER_TOKEN",))

    policy = ModelRunnerLabHostTablePolicy()
    (script,) = scripts
    assert policy.store_read_fragment((policy.signing_key_setting,)) in script
    assert f"{policy.signing_key_setting}=" not in script


def test_the_compose_env_includes_the_signing_key_read() -> None:
    request = _request(Path())
    prefix = HandlerRunnerImageRoll()._compose_env(request)
    policy = ModelRunnerLabHostTablePolicy()
    assert policy.signing_key_setting in prefix
