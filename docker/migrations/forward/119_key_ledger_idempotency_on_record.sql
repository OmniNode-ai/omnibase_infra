-- =============================================================================
-- MIGRATION 119: A second unique key on both ledgers, position AND record bytes
-- =============================================================================
-- Ticket: OMN-19998 (the end-to-end delegation check reads no chain)
--
-- (topic, partition, offset) is unique only within one life of a broker's log.
-- A broker that loses its log issues offsets from zero again. The ledger keeps
-- its rows, so a new record at an offset it already holds is not stored.
--
-- FIRST HALF of an expand/contract pair. Nothing is removed here: the position
-- keys of migrations 044 and 045 stay, so a runtime built before this change
-- (it names the position as its conflict target) and one built after it both
-- write, during a roll and after a rollback. A later migration drops the
-- position keys, once every environment runs writers that name no target.
--
-- COST: built CONCURRENTLY, so writes go on. The event_ledger key covers rows
-- written from the date below on: hashing the stored history would read every
-- old payload back from disk (tens of GB on a long-lived database), and an
-- older record has left the broker by the time the second half runs.
--
-- An interrupted CONCURRENTLY build leaves an INVALID index that IF NOT EXISTS
-- keeps. It is harmless here; the second half must refuse on it.
--
-- Rollback: docker/migrations/rollback/rollback_119_key_ledger_idempotency_on_record.sql
-- =============================================================================

CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uk_event_ledger_kafka_record
    ON public.event_ledger (topic, partition, kafka_offset, sha256(event_value))
    WHERE ledger_written_at >= TIMESTAMPTZ '2026-12-26 00:00:00+00';

CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uk_validation_ledger_kafka_record
    ON public.validation_event_ledger (kafka_topic, kafka_partition, kafka_offset, envelope_hash);
