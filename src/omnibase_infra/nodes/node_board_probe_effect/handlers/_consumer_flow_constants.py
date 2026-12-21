# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""C28 wire topics and collection expectations, ported from the producer."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Final

import yaml

_CONTRACT: Final[Path] = Path(__file__).resolve().parents[1] / "contract.yaml"


@lru_cache(maxsize=1)
def _contract_mapping() -> dict[str, object]:
    """This node's contract, read once."""
    raw = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"contract {_CONTRACT} must contain a mapping")
    return raw


def contract_timeout(section: str, key: str) -> float:
    """Return the positive number the contract declares at ``section.key`` (OMN-28043).

    Code holds no default of its own: a missing section or key, or a value that is not a
    positive number, raises, so a probe never runs on a value this module made up.

    Raises:
        ValueError: the section or key is absent, or the value is not a positive number.
    """
    values = _contract_mapping().get(section)
    if not isinstance(values, dict):
        raise ValueError(f"contract {_CONTRACT} must declare {section}")
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ValueError(
            f"contract {_CONTRACT} must declare {section}.{key} as a positive number"
        )
    return float(value)


def _contract_topic(name: str, kind: str = "evt") -> str:
    """Read an observed topic of one ``onex.<kind>.`` family from this node's contract."""
    contract = _CONTRACT
    raw = _contract_mapping()
    topics = raw.get("consumer_flow_topics")
    if not isinstance(topics, dict):
        raise ValueError(f"contract {contract} must declare consumer_flow_topics")
    topic = topics.get(name)
    if not isinstance(topic, str) or not topic.startswith(f"onex.{kind}."):
        raise ValueError(f"contract {contract} has no {kind} topic for {name}")
    return topic


# ---- the subject, as the readback named it ---------------------------------
EXPOSURE_TOPIC: Final[str] = _contract_topic("exposure", "snapshot")
CURSOR_FIELD: Final[str] = "projection_cursor"
LIVE_WINDOW_MINUTES: Final[int] = 10
# consumer_flow_windows keeps every window (48M rows, 32 GB on dev-201) and no
# index leads with window_start, so a plain distinct over it is a whole-table
# scan that outran the 120 s psql timeout under host load (C28 run 38968109234).
# Walk the distinct groups on (consumer_group, window_end DESC) instead, and
# check each group's recent windows on the same index; window_end >= window_start,
# so the extra window_end bound keeps every row the window_start predicate keeps.
LIVE_WINDOW_SQL: Final[str] = (
    "with recursive g(consumer_group) as ("
    "(select consumer_group from omninode_internal.consumer_flow_windows "
    "order by consumer_group limit 1) "
    "union all "
    "select (select c.consumer_group from omninode_internal.consumer_flow_windows c "
    "where c.consumer_group > g.consumer_group "
    "order by c.consumer_group limit 1) "
    "from g where g.consumer_group is not null) "
    "select g.consumer_group from g where g.consumer_group is not null and exists ("
    "select 1 from omninode_internal.consumer_flow_windows w "
    "where w.consumer_group = g.consumer_group "
    "and w.window_end > now() - interval '10 minutes' "
    "and w.window_start > now() - interval '10 minutes')"
)

#: (kind, consumer-group prefix after the environment segment, subscribed
#: topic, the counter that must move). A group is ``{env}.{service}.{node}.
#: {purpose}.{version}`` and the environment is the graded lane's own, so the
#: prefix is matched after it (OMN-21485).
#: The audit kind is the event-ledger projection on the node heartbeat, a topic
#: every lab runtime produces. It was the gateway link-health projection on the
#: gateway heartbeat, which has no producer on a lane that runs no gateway: the
#: lab dev lane turned its gateway phase off when the cloud broker went away
#: (#5485), and C28 read messages_in [0, 0] from then on (OMN-21916).
KINDS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        "audit_projection_consumer",
        "omnibase_infra.node_ledger_projection_compute.consume.",
        _contract_topic("audit_projection"),
        "messages_in",
    ),
    (
        "publishing_reducer",
        "omnimarket.projection_consumer_flow.consume.",
        _contract_topic("publishing_reducer"),
        "messages_out",
    ),
)

APPLIED_TOPIC: Final[str] = _contract_topic("applied")
SEAM_DLQ: Final[str] = _contract_topic("seam_dlq", "dlq")

# OMN-21485: the containers C28 reads are the graded lane's own, derived from
# that lane's compose project (models/model_consumer_flow_lane.py), so no lane's
# container name is written here. The runtime roles are what every lane shares.
RUNTIME_ROLES: Final[tuple[str, ...]] = ("-runtime", "-runtime-effects")


def runtime_role(container: str) -> str | None:
    """The runtime role a container name carries, or None."""
    for role in sorted(RUNTIME_ROLES, key=len, reverse=True):
        if container.endswith(role):
            return role
    return None


# The broker's internal listener. Every rpk call pins it: an offset-range consume
# otherwise dials the external advertised listener, whose tailnet name does not
# resolve inside the container while the tailnet is down (C28 run 37140168388).
BROKER_INTERNAL_ADDRESS: Final[str] = "redpanda:9092"
ANALYTICS_DB: Final[str] = "omnidash_analytics"

#: Both names the stall-alert seam's input model has carried.
VALIDATION_ERROR_RE: Final[re.Pattern[str]] = re.compile(
    r"validation errors? for ModelConsumerFlowStallAlert(?:Request|Trigger)\b"
)
BOUNDARY_RE: Final[re.Pattern[str]] = re.compile(
    r"metric_name=boundary_swallow_prevented dlq_routed=true .*?"
    r"topic=" + re.escape(APPLIED_TOPIC) + r"\b.*?correlation_id=(?P<cid>[0-9a-f-]{36})"
)
#: How far after a validation error its boundary line may sit in the same log.
#: Counted in lines, so it has to cover the runtime's log volume, not just the
#: handful of lines the seam itself writes. On the lab dev lane on 2026-10-22
#: the runtime logged about 6,000 lines a minute and the probe's own boundary
#: line sat 63 and 171 lines after its validation error; at 60 both read as
#: natural and C28 went red on the probe's own injection (OMN-17427). The
#: search still stops at the first applied-topic boundary line, so a natural
#: error pairs with its own boundary first and is never excused by a later one.
PAIRING_LOOKAHEAD: Final[int] = 5000
PROBE_CID_PREFIX: Final[str] = "c28c28c2-c28c-"

# ---- timeouts and poll interval (OMN-28043): this node's contract declares them ----
NEGATIVE_PYTEST_TIMEOUT_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "negative_pytest_seconds"
)
DOCKER_INSPECT_TIMEOUT_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "docker_inspect_seconds"
)
DOCKER_LOGS_TIMEOUT_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "docker_logs_seconds"
)
DOCKER_RUN_TIMEOUT_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "docker_run_seconds"
)
LIVE_GROUPS_TIMEOUT_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "live_groups_seconds"
)
RPK_TIMEOUT_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "rpk_seconds"
)
SEAM_DLQ_CONSUME_TIMEOUT_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "seam_dlq_consume_seconds"
)
SEAM_DLQ_POLL_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "seam_dlq_poll_seconds"
)
HTTP_TIMEOUT_SECONDS: Final[float] = contract_timeout(
    "consumer_flow_timeouts", "http_seconds"
)

# ---- clause 2 ---------------------------------------------------------------
NEGATIVE_TESTS: Final[tuple[str, ...]] = (
    "tests/ci/test_omn17214_subscription_flow_counter_gate.py",
    "tests/unit/runtime/auto_wiring/test_omn17214_raw_projection_flow_seam.py",
)
WIRING_MODULE: Final[str] = "src/omnibase_infra/runtime/auto_wiring/handler_wiring.py"
#: parametrize id -> the factory whose registration the mutation removes
BRANCHES: Final[dict[str, str]] = {
    "event_bus": "_make_event_bus_callback",
    "raw_event_projection": "_make_raw_event_projection_callback",
}
AST_GATE_TEST: Final[str] = (
    "test_every_selected_subscription_factory_registers_a_flow_counter"
)
