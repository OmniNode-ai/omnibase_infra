# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Moves a concurrent subscription's fetch positions back (OMN-18852, OMN-19260)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import UUID

from aiokafka.structs import TopicPartition
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from aiokafka import AIOKafkaConsumer

__all__ = ["ModelDeferredRewinds"]

logger = logging.getLogger(__name__)


class ModelDeferredRewinds(BaseModel):
    """The lowest offset of each partition that asked to be delivered again."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    topic: str
    consumer_group: str
    correlation_id: UUID
    requests: dict[int, int]

    def seek(self, consumer: AIOKafkaConsumer) -> None:
        """Seek each partition back to the lowest offset that asked.

        Called by the concurrent driver only, with nothing in flight. The seek
        is applied to the CURRENT consumer handle, which may be a replacement
        the supervisor rejoined while records were running: a replacement
        resumes from the same committed offsets, so the rewind means the same.
        """
        for partition, offset in sorted(self.requests.items()):
            context = {
                "topic": self.topic,
                "group_id": self.consumer_group,
                "partition": partition,
                "offset": offset,
                "correlation_id": str(self.correlation_id),
            }
            try:
                consumer.seek(TopicPartition(self.topic, partition), offset)
            except Exception as seek_error:
                logger.exception(
                    "dlq_unpersisted_rewind_failed topic=%s partition=%s "
                    "offset=%s stage=deferred_concurrent correlation_id=%s "
                    "error=%s -- could NOT move the fetch position back to a "
                    "record that is neither handled nor dead-lettered; its "
                    "offset is not committed, so the next consumer is given it "
                    "(OMN-15232/OMN-18852)",
                    self.topic,
                    partition,
                    offset,
                    self.correlation_id,
                    str(seek_error),
                    extra=context,
                )
                continue
            logger.error(
                "dlq_unpersisted_offset_rewound topic=%s partition=%s "
                "offset=%s stage=deferred_concurrent correlation_id=%s -- at "
                "least one concurrently dispatched record is neither handled "
                "nor confirmed in the DLQ; fetch position rewound to the LOWEST "
                "such offset, so siblings after it are redelivered rather than "
                "the record being lost (OMN-15232/OMN-18852)",
                self.topic,
                partition,
                offset,
                self.correlation_id,
                extra=context,
            )
