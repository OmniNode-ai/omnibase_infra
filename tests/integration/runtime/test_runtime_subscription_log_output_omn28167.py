# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration coverage: the runtime process writes no subscribed topic list.

OMN-28167 AC90. Runs the real kernel entry point in a fresh interpreter, so the
logging setup is the one a deployed process gets, and builds a real aiokafka
consumer over several topics at the point where the runtime bootstraps. No broker
is needed: aiokafka writes the list when the subscription is set, before any
connection.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.integration

_BOOT_THEN_SUBSCRIBE = """
import logging

from aiokafka import AIOKafkaConsumer

from omnibase_infra.runtime import service_kernel


async def subscribe_in_place_of_bootstrap() -> int:
    library = logging.getLogger("aiokafka.consumer.subscription_state")
    consumers = [AIOKafkaConsumer("omn28167-list-a", "omn28167-list-b")]
    library.warning("omn28167-library-warning")
    # Positive control: without the kernel's level the same call writes the list.
    library.setLevel(logging.NOTSET)
    consumers.append(AIOKafkaConsumer("omn28167-control-a", "omn28167-control-b"))
    for consumer in consumers:
        await consumer.stop()
    return 0


service_kernel.bootstrap = subscribe_in_place_of_bootstrap
service_kernel.main()
"""


def test_kernel_process_output_holds_no_subscribed_topic_list() -> None:
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "ONEX_LOG_LEVEL" and not key.startswith("OTEL_")
    }

    proc = subprocess.run(
        [sys.executable, "-c", _BOOT_THEN_SUBSCRIBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = proc.stdout + proc.stderr

    assert proc.returncode == 0, output
    assert "omn28167-control-a" in output, output
    assert "omn28167-library-warning" in output
    assert "omn28167-list-" not in output
