# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The shipped board probe contract's timeouts reach the Docker and HTTP calls (OMN-28043).

Each call goes through the real lane and forwarder reader with a recording runner, so the
number the subprocess is given is the number ``contract.yaml`` declares.
"""

from __future__ import annotations

import subprocess
from contextlib import AbstractContextManager
from pathlib import Path
from typing import IO, Any

import pytest
import yaml

from omnibase_infra.nodes.node_board_probe_effect import contract_topics
from omnibase_infra.nodes.node_board_probe_effect.handlers._consumer_flow_lane import (
    ConsumerFlowLane,
)
from omnibase_infra.nodes.node_board_probe_effect.handlers._error_consumer_flow_input import (
    ConsumerFlowInputError,
)
from omnibase_infra.nodes.node_board_probe_effect.handlers.handler_docker_forwarder_state_reader import (
    HandlerDockerForwarderStateReader,
)
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_lane import (
    ModelConsumerFlowLane,
)

pytestmark = pytest.mark.integration

_CONTRACT = yaml.safe_load(
    (Path(contract_topics.__file__).resolve().parent / "contract.yaml").read_text(
        encoding="utf-8"
    )
)


def _lane(calls: list[dict[str, Any]], urls: list[float]) -> ConsumerFlowLane:
    def runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def urlopen(url: str, timeout: float) -> AbstractContextManager[IO[bytes]]:
        urls.append(timeout)
        raise OSError("recorded")

    return ConsumerFlowLane(
        containers=ModelConsumerFlowLane.from_compose_project("omnibase-infra"),
        docker="fake-docker",
        base_url="http://projection.test",
        runner=runner,
        urlopen=urlopen,
    )


def test_docker_logs_and_rpk_calls_carry_the_contract_timeouts() -> None:
    calls: list[dict[str, Any]] = []
    lane = _lane(calls, [])
    lane.logs("omnibase-infra-runtime")
    lane.rpk("topic", "list")
    declared = _CONTRACT["consumer_flow_timeouts"]
    assert calls[0]["timeout"] == declared["docker_logs_seconds"]
    assert calls[1]["timeout"] == declared["rpk_seconds"]


def test_projection_page_read_carries_the_contract_http_timeout() -> None:
    urls: list[float] = []
    lane = _lane([], urls)
    with pytest.raises(ConsumerFlowInputError):
        lane.page({})
    assert urls == [_CONTRACT["consumer_flow_timeouts"]["http_seconds"]]


def test_forwarder_state_read_carries_the_contract_timeout() -> None:
    calls: list[dict[str, Any]] = []

    def runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, "", "")

    HandlerDockerForwarderStateReader(runner=runner)._run(["fake-docker", "version"])
    assert (
        calls[0]["timeout"] == _CONTRACT["forwarder_state_timeouts"]["docker_seconds"]
    )
