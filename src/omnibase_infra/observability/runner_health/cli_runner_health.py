# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
# ruff: noqa: T201, BLE001
"""CLI for runner health collection and alerting.

Usage:
    uv run python -m omnibase_infra.observability.runner_health.cli_runner_health [--emit] [--alert] [--json]

Flags:
    --emit    Emit snapshot to Kafka topic
    --alert   Send Slack alert if any runners are degraded
    --json    Print snapshot as JSON to stdout

Ticket: OMN-6013
"""

from __future__ import annotations

import asyncio
import sys
from uuid import uuid4

from omnibase_infra.observability.runner_health.enum_runner_health_state import (
    EnumRunnerHealthState,
)
from omnibase_infra.observability.runner_health.model_runner_health_alert import (
    ModelRunnerHealthAlert,
)
from omnibase_infra.observability.runner_health.model_runner_health_snapshot import (
    ModelRunnerHealthSnapshot,
)
from omnibase_infra.observability.runner_health.runner_health_collector import (
    RunnerHealthCollector,
)

GITHUB_ORG = "OmniNode-ai"
RUNNER_HOST = "192.168.86.201"
RUNNER_COUNT = 10


async def main(args: list[str]) -> int:
    """Run runner health collection with optional Kafka/Slack integration.

    Args:
        args: CLI arguments (--json, --emit, --alert).

    Returns:
        Exit code (0 on success).
    """
    collector = RunnerHealthCollector(
        github_org=GITHUB_ORG,
        runner_host=RUNNER_HOST,
        runner_count=RUNNER_COUNT,
    )

    correlation_id = uuid4()
    snapshot = await collector.collect(correlation_id=correlation_id)

    if "--json" in args:
        print(snapshot.model_dump_json(indent=2))

    if "--emit" in args:
        await _emit_to_kafka(snapshot)

    if "--alert" in args and snapshot.degraded_count > 0:
        degraded = tuple(
            r for r in snapshot.runners if r.state != EnumRunnerHealthState.HEALTHY
        )
        alert = ModelRunnerHealthAlert(
            correlation_id=correlation_id,
            degraded_runners=degraded,
            total_runners=snapshot.total_runners,
            healthy_count=snapshot.healthy_count,
            host=snapshot.host,
        )
        await _send_slack_alert(alert)
    elif "--alert" in args:
        print(
            f"[runner-health] All {snapshot.total_runners} runners healthy. No alert."
        )

    if not any(f in args for f in ("--json", "--emit", "--alert")):
        _print_summary(snapshot)

    return 0


def _print_summary(snapshot: ModelRunnerHealthSnapshot) -> None:
    """Print human-readable runner health summary to stdout."""
    print(f"Runner Health: {snapshot.healthy_count}/{snapshot.total_runners} healthy")
    for r in snapshot.runners:
        marker = "OK" if r.state == EnumRunnerHealthState.HEALTHY else "DEGRADED"
        print(
            f"  [{marker}] {r.name}: {r.state.value} "
            f"(GH:{r.github_status} Docker:{r.docker_status})"
        )
    if snapshot.host_disk_percent >= 70:
        print(f"  WARNING: Host disk at {snapshot.host_disk_percent:.0f}%")


async def _emit_to_kafka(snapshot: ModelRunnerHealthSnapshot) -> None:
    """Emit snapshot to Kafka. Best-effort -- does not fail the CLI."""
    import os

    try:
        from omnibase_infra.event_bus.adapters.adapter_protocol_event_publisher_kafka import (
            AdapterProtocolEventPublisherKafka,
        )
        from omnibase_infra.topics.platform_topic_suffixes import (
            SUFFIX_RUNNER_HEALTH_SNAPSHOT,
        )

        bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "")
        if not bootstrap:
            print("[runner-health] KAFKA_BOOTSTRAP_SERVERS not set. Skipping emit.")
            return

        publisher = AdapterProtocolEventPublisherKafka(
            bootstrap_servers=bootstrap,
        )
        await publisher.publish(
            event_type="runner-health-snapshot",
            payload=snapshot.model_dump(mode="json"),
            correlation_id=str(snapshot.correlation_id),
            topic=SUFFIX_RUNNER_HEALTH_SNAPSHOT,
        )
        print("[runner-health] Snapshot emitted to Kafka.")
    except Exception as exc:
        print(f"[runner-health] Kafka emit failed (non-fatal): {exc}")


async def _send_slack_alert(alert: ModelRunnerHealthAlert) -> None:
    """Send alert to Slack via existing webhook infrastructure. Best-effort."""
    import os

    try:
        import httpx

        from omnibase_infra.handlers.handler_slack_webhook import (
            HandlerSlackWebhook,
        )
        from omnibase_infra.handlers.models.enum_alert_severity import (
            EnumAlertSeverity,
        )
        from omnibase_infra.handlers.models.model_slack_alert_payload import (
            ModelSlackAlert,
        )

        bot_token = os.environ.get("SLACK_BOT_TOKEN", "")
        channel_id = os.environ.get("SLACK_CHANNEL_ID", "")
        if not bot_token or not channel_id:
            print(
                "[runner-health] SLACK_BOT_TOKEN or SLACK_CHANNEL_ID not set. "
                "Skipping alert."
            )
            return

        async with httpx.AsyncClient() as client:
            slack = HandlerSlackWebhook(
                http_session=client,
                bot_token=bot_token,
                channel_id=channel_id,
            )
            slack_alert = ModelSlackAlert(
                severity=EnumAlertSeverity.WARNING,
                message=alert.to_slack_message(),
                title="Runner Health Alert",
                correlation_id=alert.correlation_id,
            )
            result = await slack.handle(slack_alert)
            if result.success:
                print("[runner-health] Slack alert sent.")
            else:
                print(f"[runner-health] Slack alert failed: {result.error}")
    except Exception as exc:
        print(f"[runner-health] Slack alert failed (non-fatal): {exc}")


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
