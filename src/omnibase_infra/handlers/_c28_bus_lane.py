# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One lane read through the runtime's bus, HTTP client and database reader, with no container runtime (OMN-28024).

The docker access reads the exposure over HTTP, ``rpk`` through the broker's container, ``psql``
through the postgres container and the runtime containers' logs. This one makes the same reads
without a socket, through three readers the runtime's container hands it: the HTTP client for
the exposure, the bus reader for the applied topic and the seam's dead-letter topic, the
database reader for the live consumer groups. What the logs showed (a natural refusal of the
seam, the injected refusal) is read from the seam's dead-letter topic.
"""

from __future__ import annotations

import datetime
import json
import re
import time
import urllib.parse
import uuid
from collections.abc import Callable
from typing import cast

from omnibase_infra.handlers._c28_bus_grading import kind_rows
from omnibase_infra.handlers._c28_lane_walk import probe_correlation_id, walk
from omnibase_infra.handlers._error_c28_lane_input import C28LaneInputError
from omnibase_infra.models.model_c28_bus_access import ModelC28BusAccess
from omnibase_infra.models.model_c28_lane_settings import ModelC28LaneSettings
from omnibase_infra.models.typed_dict_c28_lane import (
    TypedDictC28LaneBoot,
    TypedDictC28LaneCollected,
    TypedDictC28LaneCursor,
    TypedDictC28LaneInjection,
    TypedDictC28LaneResponse,
    TypedDictC28LaneRow,
)
from omnibase_infra.protocols.protocol_c28_bus_reader import ProtocolC28BusReader
from omnibase_infra.protocols.protocol_c28_exposure_reader import (
    ProtocolC28ExposureReader,
)
from omnibase_infra.protocols.protocol_c28_live_groups_reader import (
    ProtocolC28LiveGroupsReader,
)

#: A lane's name after the base compose project; its consumer groups start with it.
_LANE_PROJECT = re.compile(r"^omnibase-infra-(?P<lane>[a-z0-9]+(?:-[a-z0-9]+)*)$")


def lane_environment(compose_project: str) -> str:
    """The consumer-group environment segment of the lane ``compose_project`` names."""
    match = _LANE_PROJECT.match(compose_project)
    if match is None:
        raise C28LaneInputError(
            "bus lane access needs a lane compose project (omnibase-infra-<lane>), "
            f"got {compose_project!r}"
        )
    return match.group("lane")


class ConsumerFlowBusLane:
    """The exposure, the bus and the live consumer groups of one lane."""

    def __init__(
        self,
        *,
        base_url: str,
        environment: str,
        kafka: ProtocolC28BusReader,
        exposure: ProtocolC28ExposureReader,
        live_groups_reader: ProtocolC28LiveGroupsReader,
        access: ModelC28BusAccess,
        settings: ModelC28LaneSettings,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url
        self.environment = environment
        self.kafka = kafka
        self.exposure = exposure
        self.access = access
        self.settings = settings
        self._live_groups_reader = live_groups_reader
        self.sleep = sleep
        self.monotonic = monotonic

    def page(self, query: dict[str, str]) -> TypedDictC28LaneResponse:
        url = f"{self.base_url.rstrip('/')}/projection/{self.settings.exposure_topic}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        body = self.exposure.get_json(url, self.access.http_timeout_seconds)
        if not isinstance(body, dict) or not isinstance(body.get("rows"), list):
            raise C28LaneInputError(f"GET {url}: no rows list in the response")
        return cast("TypedDictC28LaneResponse", body)

    def live_groups(self) -> list[str]:
        """The graded lane's consumer groups with a window in the last ten minutes."""
        prefix = f"{self.environment}."
        return sorted(
            g for g in self._live_groups_reader.live_groups() if g.startswith(prefix)
        )


def inject(lane: ConsumerFlowBusLane) -> TypedDictC28LaneInjection:
    applied = lane.settings.applied_topic
    """Publish one malformed trigger, envelope copied from the newest real one."""
    offset, raw, headers = lane.kafka.newest_message(applied)
    try:
        envelope = json.loads(raw)
    except ValueError as exc:
        raise C28LaneInputError(f"newest {applied} message is not an envelope") from exc
    if not isinstance(envelope, dict):
        raise C28LaneInputError(f"newest {applied} message is not an envelope")
    marker = f"c28-probe-{uuid.uuid4().hex}"
    cid = probe_correlation_id()
    eid = str(uuid.uuid4())
    now = datetime.datetime.now(datetime.UTC)
    envelope.update(
        payload={"c28_probe_marker": marker},
        envelope_id=eid,
        correlation_id=cid,
        envelope_timestamp=now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
    )
    sent_headers = {
        **headers,
        "message_id": eid,
        "correlation_id": cid,
        "timestamp": now.isoformat(),
    }
    injected: TypedDictC28LaneInjection = {
        "marker": marker,
        "correlation_id": cid,
        "published_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "envelope_copied_from_offset": offset,
    }
    try:
        injected["offset"] = lane.kafka.publish(
            applied,
            json.dumps(envelope, separators=(",", ":")).encode("utf-8"),
            sent_headers,
        )
    except C28LaneInputError as exc:
        # A publish the bus refuses is a finding about the seam, not a lane that could not be read.
        injected["publish_error"] = str(exc)
    return injected


def observe_injection(
    lane: ConsumerFlowBusLane,
    injected: TypedDictC28LaneInjection,
    dlq_before: dict[int, int],
    wait_seconds: float,
) -> TypedDictC28LaneInjection:
    """Wait for the seam to dead-letter the marked payload, up to ``wait_seconds``."""
    deadline = lane.monotonic() + wait_seconds
    marker = str(injected.get("marker", "")).encode("utf-8")
    copies = 0
    dlq_after = dlq_before
    while injected.get("offset") is not None:
        dlq_after = lane.kafka.high_watermarks(lane.settings.seam_dlq_topic)
        if dlq_after != dlq_before:
            values = lane.kafka.values_between(
                lane.settings.seam_dlq_topic, dlq_before, dlq_after
            )
            copies = sum(1 for value in values if marker in value)
        if copies or lane.monotonic() >= deadline:
            break
        lane.sleep(lane.access.dlq_poll_seconds)
    return {
        **injected,
        "dlq_copies": copies,
        "seam_dlq_before": sum(dlq_before.values()),
        "seam_dlq_after": sum(dlq_after.values()),
    }


def observe_bus_lane(
    lane: ConsumerFlowBusLane,
    *,
    samples: int,
    interval: float,
    injection_wait: float,
) -> TypedDictC28LaneCollected:
    """The kinds, cursor and boot clauses of one lane, taken with no container runtime."""
    dlq_start = lane.kafka.high_watermarks(lane.settings.seam_dlq_topic)
    hwm_before = sum(lane.kafka.high_watermarks(lane.settings.applied_topic).values())
    t0 = lane.monotonic()
    kind_samples: list[list[TypedDictC28LaneRow]] = []
    kind_view: list[dict[str, list[TypedDictC28LaneRow]]] = []
    for i in range(samples):
        if i:
            lane.sleep(interval)
        rows = walk(lane.page)["rows"]
        kind_samples.append(rows)
        kind_view.append(
            {
                k: kind_rows(rows, p, t)
                for k, p, t, _c in (
                    (r.kind, r.group_prefix, r.topic, r.counter)
                    for r in lane.settings.kinds
                )
            }
        )
    # At least a minute on the applied topic, as the docker access takes it.
    remaining = 60.0 - (lane.monotonic() - t0)
    if remaining > 0:
        lane.sleep(remaining)
    hwm_after = sum(lane.kafka.high_watermarks(lane.settings.applied_topic).values())
    applied_window = round(lane.monotonic() - t0)

    live = lane.live_groups()
    walked = walk(lane.page)
    control_page1 = lane.page({})
    control_cursor = (
        lane.page({"cursor": str(control_page1["next_cursor"])})
        if control_page1.get("next_cursor")
        else None
    )

    # Whatever reached the seam's dead-letter topic before this probe published anything
    # was a refusal the seam made on its own: the bus form of the logs' natural errors.
    dlq_before_injection = lane.kafka.high_watermarks(lane.settings.seam_dlq_topic)
    natural = [
        value[:160].decode("utf-8", "replace")
        for value in lane.kafka.values_between(
            lane.settings.seam_dlq_topic, dlq_start, dlq_before_injection
        )
    ]
    injection = observe_injection(
        lane, inject(lane), dlq_before_injection, injection_wait
    )

    walked_rows = walked["rows"]
    cursor: TypedDictC28LaneCursor = {
        "pages": walked["pages"],
        "terminated": walked["terminated"],
        "second_page_differs": walked["second_page_differs"],
        "rows": len(walked_rows),
        "walked_groups": sorted({str(r.get("consumer_group")) for r in walked_rows}),
        "walked_pairs": len(
            {(r.get("consumer_group"), r.get("topic")) for r in walked_rows}
        ),
        "live_groups": live,
        "undeclared_cursor_control": None
        if control_cursor is None
        else {
            "returns_page_1_again": control_cursor["rows"][:3]
            == control_page1["rows"][:3]
        },
    }
    boot: TypedDictC28LaneBoot = {
        "applied_hwm_before": hwm_before,
        "applied_hwm_after": hwm_after,
        "applied_window_seconds": applied_window,
        "natural_dead_letters": len(natural),
        "natural_dead_letters_first": natural[:3],
        "injection": injection,
        "seam_dlq_hwm": [
            sum(dlq_start.values()),
            int(injection.get("seam_dlq_after", 0)),
        ],
    }
    return {
        "kinds": {"samples": kind_samples, "view": kind_view},
        "cursor": cursor,
        "boot": boot,
    }
