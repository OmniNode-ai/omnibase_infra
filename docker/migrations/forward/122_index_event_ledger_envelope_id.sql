-- =============================================================================
-- MIGRATION 122: Index the event ledger by envelope id
-- =============================================================================
-- Ticket: OMN-28763
--
-- A holder of one event asks for its row by the envelope id. This index answers
-- that read without scanning the table. The read by place (topic, partition,
-- offset) is served by the index of migration 120.
--
-- COST: built CONCURRENTLY, so writes go on. A build reads the whole table, and
-- it waits for transactions that are open when it starts.
--
-- An interrupted CONCURRENTLY build leaves an INVALID index that IF NOT EXISTS
-- would keep, so the index is dropped first and built again.
--
-- Rollback: docker/migrations/rollback/rollback_122_index_event_ledger_envelope_id.sql
-- =============================================================================

DROP INDEX CONCURRENTLY IF EXISTS public.idx_event_ledger_envelope_id;
CREATE INDEX CONCURRENTLY idx_event_ledger_envelope_id
    ON public.event_ledger (envelope_id);
