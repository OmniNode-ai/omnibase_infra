-- =============================================================================
-- ROLLBACK: 119_key_ledger_idempotency_on_record
-- =============================================================================
-- Ticket: OMN-19998
--
-- Drops the second key. No row is touched: while this half is in force the
-- position keys of migrations 044 and 045 are too, so every stored row already
-- satisfies them. A runtime rollback does not need this script.
-- =============================================================================

DROP INDEX CONCURRENTLY IF EXISTS public.uk_event_ledger_kafka_record;
DROP INDEX CONCURRENTLY IF EXISTS public.uk_validation_ledger_kafka_record;
