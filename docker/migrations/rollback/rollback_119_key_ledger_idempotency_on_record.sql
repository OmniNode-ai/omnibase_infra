-- =============================================================================
-- ROLLBACK: 119_key_ledger_idempotency_on_record
-- =============================================================================
-- Ticket: OMN-19998
--
-- Restores the position-only constraints. It FAILS, on purpose, if a reused
-- position already holds two different records: removing one of them is a
-- data decision for a person, never for this script.
-- =============================================================================

ALTER TABLE public.event_ledger
    ADD CONSTRAINT uk_event_ledger_kafka_position UNIQUE (topic, partition, kafka_offset);

DROP INDEX IF EXISTS public.uk_event_ledger_kafka_record;

ALTER TABLE public.validation_event_ledger
    ADD CONSTRAINT uk_validation_ledger_kafka_position UNIQUE (kafka_topic, kafka_partition, kafka_offset);

DROP INDEX IF EXISTS public.uk_validation_ledger_kafka_record;
