-- =============================================================================
-- MIGRATION: A ledger row is identified by its broker position AND its bytes
-- =============================================================================
-- Ticket: OMN-19998 (the end-to-end delegation check reads no chain)
--
-- (topic, partition, offset) is unique only within one life of a broker's log.
-- A broker that loses its log (temporary storage, a recreated topic, a rebuilt
-- cluster) issues offsets from zero again. The ledger keeps its rows, so every
-- new record at an offset it already holds was discarded by ON CONFLICT DO
-- NOTHING, with no error: event_ledger stayed empty for new delegations and
-- ledger_chain could not be written.
--
-- A redelivered record has the same position and the same bytes and is still a
-- no-op. A different record at a reused position is now kept.
--
-- ORDER: the writers that ship with this migration name no conflict target, so
-- they work before and after it. Writers built before it name the position as
-- their target and FAIL every insert once the constraint is gone: do not roll
-- the runtime back past this change without the rollback script.
--
-- Rollback: docker/migrations/rollback/rollback_119_key_ledger_idempotency_on_record.sql
-- =============================================================================

CREATE UNIQUE INDEX IF NOT EXISTS uk_event_ledger_kafka_record
    ON public.event_ledger (topic, partition, kafka_offset, sha256(event_value));

ALTER TABLE public.event_ledger
    DROP CONSTRAINT IF EXISTS uk_event_ledger_kafka_position;

CREATE UNIQUE INDEX IF NOT EXISTS uk_validation_ledger_kafka_record
    ON public.validation_event_ledger (kafka_topic, kafka_partition, kafka_offset, envelope_hash);

ALTER TABLE public.validation_event_ledger
    DROP CONSTRAINT IF EXISTS uk_validation_ledger_kafka_position;
