# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The client half of the work-ledger read node's wire contract."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from omnibase_infra.models.model_work_ledger_query_sender import (
    ModelWorkLedgerQuerySender,
)


def _this_process_sender(wait_s: float) -> str | None:
    sender = ModelWorkLedgerQuerySender.of_this_process(wait_s)
    return sender.token if sender is not None else None


class ModelWorkLedgerQueryClientConfig(BaseModel):
    """A dev-only caller, with its topics and exact granted reply-group prefix."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lane: Literal["dev"]
    command_topic: str = Field(min_length=1)
    completed_topic: str = Field(min_length=1)
    consumer_group_prefix: str = Field(min_length=16, pattern=r"\.$")
    queries: tuple[str, ...] = Field(min_length=1)
    #: Queries the node answers from work_ledger_state (omnimarket OMN-21948):
    #: a status, a page size and a watermark, and no freshness or parity.
    point_queries: tuple[str, ...] = ()
    #: The topic the node's point lane consumes (omnimarket OMN-26609). A point query
    #: published to ``command_topic`` queues behind window reads of up to 20000 rows.
    point_command_topic: str = Field(min_length=1)

    @model_validator(mode="after")
    def _point_queries_are_queries(self) -> "ModelWorkLedgerQueryClientConfig":
        unknown = set(self.point_queries) - set(self.queries)
        if unknown:
            raise ValueError(
                f"point_queries {sorted(unknown)} are not in the client's queries"
            )
        return self

    @model_validator(mode="after")
    def _point_lane_is_its_own_topic(self) -> "ModelWorkLedgerQueryClientConfig":
        if self.point_command_topic == self.command_topic:
            raise ValueError("point_command_topic must differ from the window topic")
        return self

    def command_topic_for(self, kind: str) -> str:
        """The topic a query of this kind is published to."""
        return (
            self.point_command_topic
            if kind in self.point_queries
            else self.command_topic
        )

    def payload_for(
        self,
        request: dict[str, JsonValue],
        correlation_id: str,
        timeout_s: float,
        sender: str | None = None,
    ) -> dict[str, JsonValue]:
        """The request as published: its correlation id, the two expiry stamps and its sender.

        The node drops a request older than ``max_age_seconds`` from its
        ``requested_at`` and sends no answer (omnimarket OMN-26433). Without the
        stamps a request whose caller had stopped waiting was still worked, and on
        the one partition every live read waited behind the dead ones (OMN-27896:
        about 100 queued at 27 a minute, one rows read answered after 233 s). The
        bound is the caller's own timeout; a caller's own stamps are kept.

        ``sender`` is the caller's lane or unit name (omnimarket OMN-27953): the node's counting
        line prints it, so the owner of a burst of reads is read from the node's own log. It is
        the argument, else the running process's own name; a process nothing names sends none.
        """
        stamps: dict[str, JsonValue] = {
            "requested_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "max_age_seconds": timeout_s,
        }
        if (named := sender or _this_process_sender(timeout_s)) is not None:
            stamps["sender"] = named
        return {**stamps, **request, "correlation_id": correlation_id}

    def answer_problem(
        self, kind: JsonValue, answer: dict[str, JsonValue]
    ) -> str | None:
        """Why the node's answer cannot be returned, or None when it can.

        A node refusal (status ``refused``) is the node's own sentence naming its
        bound and the bounded form of the request; it holds no database detail.
        A point answer must carry its own facts (status ok, watermark, page size);
        every other answer must carry freshness and parity.
        """
        if answer.get("status") == "refused":
            refusal = answer.get("refusal")
            if isinstance(refusal, dict) and isinstance(refusal.get("suggestion"), str):
                return f"Ledger node refused the request: {refusal['suggestion']}"
            return "Ledger node refused the request and named no bound"
        if kind in self.point_queries:
            if (
                answer.get("status") == "ok"
                and isinstance(answer.get("watermark"), str)
                and isinstance(answer.get("page_size"), int)
            ):
                return None
            return "Ledger point reply lacks status ok, watermark or page size"
        if isinstance(answer.get("freshness"), dict) and isinstance(
            answer.get("parity"), dict
        ):
            return None
        return "Ledger reply lacks freshness or parity"
