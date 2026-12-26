# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-18296 AC5: a runtime that dies mid-delegation, on a real broker and store.

A throwaway Redpanda container and a throwaway Postgres cluster, never a running
lane. The owning runtime is a child process
(``omn18296_restart_runtime.py``). The request is published, the inference
command it emits is read back off the broker, the process is SIGKILLed and then
started again. No worker ever answers inside the bound.

What must then be true: exactly ONE typed terminal, inside the contract's
declared ``completion_bound``, naming the restart; and a response that arrives
after it must not produce a second terminal.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from tests.integration.customer_path.redpanda_sasl_harness import REDPANDA_IMAGE
from tests.integration.migrations.conftest import EphemeralPostgres, _docker_cluster

pytestmark = [pytest.mark.integration, pytest.mark.kafka]

REPO_ROOT = Path(__file__).resolve().parents[3]
FORWARD_DIR = REPO_ROOT / "docker" / "migrations" / "forward"
RUNTIME = "tests.integration.event_bus.omn18296_restart_runtime"
BOUND_SECONDS = 20
# Publish, poll and clock slack on top of the declared bound. It is well under
# the sweep cadence floor, so a sweep that merely runs late still fails.
SLACK_SECONDS = 6
FAILURE_CODE = "ONEX_MARKET_DELEGATION_RUNTIME_RESTART"


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, check=False, timeout=120
    )


@pytest.fixture
def store() -> Iterator[EphemeralPostgres]:
    """A private Postgres on TCP, removed afterwards.

    Not the socket-only native cluster: the runtime's pool config is built from
    host and port and drops DSN query parameters, so it cannot reach a socket.
    """
    yield from _docker_cluster()


@pytest.fixture
def broker() -> Iterator[str]:
    """A private Redpanda, removed afterwards."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    name = f"omn18296-redpanda-{uuid.uuid4().hex[:10]}"
    started = _docker(
        "run",
        "--detach",
        "--name",
        name,
        "--publish",
        f"127.0.0.1:{port}:19092",
        REDPANDA_IMAGE,
        "redpanda",
        "start",
        "--kafka-addr",
        "internal://0.0.0.0:9092,external://0.0.0.0:19092",
        "--advertise-kafka-addr",
        f"internal://127.0.0.1:9092,external://127.0.0.1:{port}",
        "--mode",
        "dev-container",
        "--smp",
        "1",
        "--memory",
        "1G",
        "--reserve-memory",
        "0M",
    )
    if started.returncode != 0:
        if os.environ.get("CI"):
            pytest.fail(f"no throwaway broker: {started.stderr.strip()}")
        pytest.skip(f"no throwaway broker: {started.stderr.strip()}")
    try:
        deadline = time.monotonic() + 90
        while (
            "Healthy:"
            not in (health := _docker("exec", name, "rpk", "cluster", "health")).stdout
            or "true" not in health.stdout
        ):
            assert time.monotonic() < deadline, health.stdout + health.stderr
            time.sleep(1)
        yield f"127.0.0.1:{port}"
    finally:
        _docker("rm", "--force", name)


class _Runtime:
    """One life of the owning runtime process."""

    def __init__(self, argv: list[str], env: dict[str, str], log: Path) -> None:
        self.lines: list[str] = []
        self.log = log
        self._process = subprocess.Popen(
            [sys.executable, "-m", RUNTIME, *argv],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=log.open("w"),
            text=True,
            start_new_session=True,
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            self.lines.append(line.strip())

    async def wait_for(self, expected: str, seconds: float = 90) -> None:
        deadline = time.monotonic() + seconds
        while expected not in self.lines:
            assert self._process.poll() is None and time.monotonic() < deadline, (
                f"runtime never printed {expected!r}: {self.log.read_text()[-4000:]}"
            )
            await asyncio.sleep(0.1)

    def kill(self) -> None:
        if self._process.returncode is None:
            os.killpg(self._process.pid, signal.SIGKILL)
        self._process.wait(timeout=30)


async def _publish(
    bootstrap: str, topic: str, correlation_id: uuid.UUID, payload: dict[str, str]
) -> None:
    envelope = ModelEventEnvelope[dict[str, str]](
        payload=payload, correlation_id=correlation_id, event_type=topic
    )
    producer = AIOKafkaProducer(bootstrap_servers=bootstrap)
    await producer.start()
    try:
        await producer.send_and_wait(topic, envelope.model_dump_json().encode())
    finally:
        await producer.stop()


async def _collect(
    consumer: AIOKafkaConsumer, seen: list[tuple[str, dict[str, object], float]]
) -> None:
    async for record in consumer:
        seen.append((record.topic, json.loads(record.value), time.monotonic()))


@pytest.mark.parametrize(
    "down_seconds",
    [0, BOUND_SECONDS + 5],
    ids=["back-inside-bound", "down-past-bound"],
)
def test_restart_between_publish_and_completion_yields_one_typed_terminal(
    broker: str, store: EphemeralPostgres, tmp_path: Path, down_seconds: int
) -> None:
    for filename in (
        "090_create_delegation_workflow_state.sql",
        "093_add_delegation_workflow_state_outbox_columns.sql",
        "106_add_delegation_workflow_state_traffic_class.sql",
        "109_delegation_workflow_state_updated_at_only_on_transition.sql",
    ):
        applied = store.psql("-v", "ON_ERROR_STOP=1", "-f", str(FORWARD_DIR / filename))
        assert applied.returncode == 0, applied.stderr
    asyncio.run(_drive(broker, store, tmp_path, down_seconds))


async def _drive(
    broker: str, pg: EphemeralPostgres, tmp_path: Path, down_seconds: int
) -> None:
    run = uuid.uuid4().hex[:8]
    prefix = "onex.evt.omnibase-infra.omn18296"  # onex-topic-allow: test fixture
    request_topic = f"{prefix}-request-{run}.v1"
    response_topic = f"{prefix}-inference-response-{run}.v1"
    command_topic = f"{prefix}-inference-command-{run}.v1"
    completed_topic = f"{prefix}-completed-{run}.v1"
    failed_topic = f"{prefix}-failed-{run}.v1"
    topics = (
        request_topic,
        response_topic,
        command_topic,
        completed_topic,
        failed_topic,
    )

    contract = tmp_path / "contract.yaml"
    contract.write_text(
        "name: node_restart_workflow_orchestrator\n"
        "node_type: ORCHESTRATOR_GENERIC\n"
        "contract_version: 1.0.0\n"
        "description: OMN-18296 restart fixture\n"
        "event_bus:\n"
        f"  subscribe_topics:\n    - {request_topic}\n    - {response_topic}\n"
        "published_events:\n"
        f"  - event_type: InferenceRequested\n    topic: {command_topic}\n"
        f"  - event_type: DelegationCompleted\n    topic: {completed_topic}\n"
        f"  - event_type: DelegationFailed\n    topic: {failed_topic}\n"
        "state_io:\n"
        "  database: omnibase_infra\n"
        "  table: delegation_workflow_state\n"
        "  codec:\n"
        f"    module: {RUNTIME}\n"
        "    name: CodecRestartWorkflow\n"
        "completion_bound:\n"
        f"  max_wall_seconds: {BOUND_SECONDS}\n"
        "  on_runtime_restart: terminalise_failed\n"
        "  failure_class: runtime_restart_during_delegation\n"
        f"  failure_code: {FAILURE_CODE}\n",
        encoding="utf-8",
    )

    admin = AIOKafkaAdminClient(bootstrap_servers=broker)
    await admin.start()
    try:
        await admin.create_topics([NewTopic(t, 1, 1) for t in topics])
    finally:
        await admin.close()

    env = {
        **os.environ,
        "OMNIBASE_INFRA_DB_URL": f"postgresql://postgres@127.0.0.1:{pg.port}/postgres",
        "KAFKA_BOOTSTRAP_SERVERS": broker,
        "KAFKA_BROKER_ALLOWLIST": broker,
    }
    argv = [broker, str(contract), f"omn18296-{run}", request_topic, response_topic]

    consumer = AIOKafkaConsumer(
        command_topic,
        completed_topic,
        failed_topic,
        bootstrap_servers=broker,
        auto_offset_reset="earliest",
    )
    await consumer.start()
    seen: list[tuple[str, dict[str, object], float]] = []
    collector = asyncio.create_task(_collect(consumer, seen))
    first = _Runtime(argv, env, tmp_path / "first.log")
    second: _Runtime | None = None
    cid = uuid.uuid4()
    try:
        await first.wait_for("ready")
        published_at = time.monotonic()
        await _publish(
            broker,
            request_topic,
            cid,
            {"correlation_id": str(cid), "tenant_id": "t-1", "prompt": "p"},
        )
        async with asyncio.timeout(60):
            while not [s for s in seen if s[0] == command_topic]:
                await asyncio.sleep(0.05)

        # Between publish and completion: the owner dies and comes back.
        await asyncio.sleep(1)
        first.kill()
        await asyncio.sleep(down_seconds)
        second = _Runtime(argv, env, tmp_path / "second.log")
        await second.wait_for("ready")
        back_at = time.monotonic()

        def terminals() -> list[tuple[str, dict[str, object], float]]:
            return [s for s in seen if s[0] in (completed_topic, failed_topic)]

        # A runtime that is back only after the bound cannot answer before it
        # is back; it then owes the terminal at once.
        deadline = max(published_at + BOUND_SECONDS, back_at) + SLACK_SECONDS
        while not terminals() and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        assert terminals(), (
            f"no terminal within the declared {BOUND_SECONDS}s bound "
            f"(runtime back {back_at - published_at:.1f}s after publish): "
            f"{(tmp_path / 'second.log').read_text()[-3000:]}"
        )

        # A response that arrives after the give-up must not answer twice.
        await _publish(
            broker,
            response_topic,
            cid,
            {"correlation_id": str(cid), "content": "late"},
        )
        await second.wait_for(f"response={cid}")
        await asyncio.sleep(8)

        ((topic, envelope, _at),) = terminals()
        assert topic == failed_topic
        payload = envelope["payload"]
        assert isinstance(payload, dict)
        assert payload["correlation_id"] == str(cid)
        assert payload["terminal_failure_reason"] == (
            f"RuntimeRestartDuringDelegationError: {FAILURE_CODE}"
        )
    finally:
        first.kill()
        if second is not None:
            second.kill()
        collector.cancel()
        await consumer.stop()
