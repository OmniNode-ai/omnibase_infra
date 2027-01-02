-- =============================================================================
-- ROLLBACK: 120_drop_ledger_position_key
-- =============================================================================
-- Ticket: OMN-28449
--
-- Puts the position keys back. It fails, and deletes nothing, when a position
-- holds two records: which of them to keep is a decision, not a script's. The
-- failed build leaves an INVALID index, which the next run drops first.
-- =============================================================================

DROP INDEX CONCURRENTLY IF EXISTS public.uk_event_ledger_kafka_position;
CREATE UNIQUE INDEX CONCURRENTLY uk_event_ledger_kafka_position
    ON public.event_ledger (topic, partition, kafka_offset);
ALTER TABLE public.event_ledger
    ADD CONSTRAINT uk_event_ledger_kafka_position
    UNIQUE USING INDEX uk_event_ledger_kafka_position;
COMMENT ON CONSTRAINT uk_event_ledger_kafka_position ON public.event_ledger IS
    'Idempotency constraint: ensures each Kafka message is recorded exactly once';

DROP INDEX CONCURRENTLY IF EXISTS public.uk_validation_ledger_kafka_position;
CREATE UNIQUE INDEX CONCURRENTLY uk_validation_ledger_kafka_position
    ON public.validation_event_ledger (kafka_topic, kafka_partition, kafka_offset);
ALTER TABLE public.validation_event_ledger
    ADD CONSTRAINT uk_validation_ledger_kafka_position
    UNIQUE USING INDEX uk_validation_ledger_kafka_position;
COMMENT ON CONSTRAINT uk_validation_ledger_kafka_position ON public.validation_event_ledger IS
    'Idempotency constraint: ensures each Kafka message is recorded exactly once';

DROP INDEX CONCURRENTLY IF EXISTS public.idx_event_ledger_kafka_position;
