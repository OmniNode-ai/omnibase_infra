-- =============================================================================
-- MIGRATION 120: Drop the position-only keys of both ledgers
-- =============================================================================
-- Ticket: OMN-28449
--
-- SECOND HALF of the pair that migration 119 opened. From here on a record is
-- the same record only when its position AND its bytes are, so an event that a
-- broker issued again from offset zero is stored beside the older one.
--
-- ORDER: every runtime that writes to this database must already run the code
-- of migration 119. An older writer names the position as its conflict target,
-- and PostgreSQL refuses that insert once the key is gone.
--
-- Rows of event_ledger written before 2026-12-26 are outside the key of
-- migration 119: a replay of one of those records would be stored twice.
--
-- Rollback: docker/migrations/rollback/rollback_120_drop_ledger_position_key.sql
-- =============================================================================

DO $$
BEGIN
    IF (
        SELECT count(*) FROM pg_catalog.pg_index
        WHERE indisvalid AND indexrelid IN (
            to_regclass('public.uk_event_ledger_kafka_record'),
            to_regclass('public.uk_validation_ledger_kafka_record')
        )
    ) <> 2 THEN
        RAISE EXCEPTION 'migration 120 refused: a key of migration 119 is missing or invalid; '
            'drop the invalid index, build it again, then rerun';
    END IF;
END $$;

-- The position stays a lookup key: the append handler and the dead-letter
-- pruner read by it. The validation ledger's new key already serves that read.
DROP INDEX CONCURRENTLY IF EXISTS public.idx_event_ledger_kafka_position;
CREATE INDEX CONCURRENTLY idx_event_ledger_kafka_position
    ON public.event_ledger (topic, partition, kafka_offset);

ALTER TABLE public.event_ledger
    DROP CONSTRAINT IF EXISTS uk_event_ledger_kafka_position;
ALTER TABLE public.validation_event_ledger
    DROP CONSTRAINT IF EXISTS uk_validation_ledger_kafka_position;
