-- =============================================================================
-- ROLLBACK: 122_index_event_ledger_envelope_id
-- =============================================================================
-- Ticket: OMN-28763
--
-- Drops the index. No row is touched: a read by envelope id still answers, by
-- scanning the table. A runtime rollback does not need this script.
-- =============================================================================

DROP INDEX CONCURRENTLY IF EXISTS public.idx_event_ledger_envelope_id;
