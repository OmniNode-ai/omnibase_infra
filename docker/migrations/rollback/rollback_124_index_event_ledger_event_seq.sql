-- =============================================================================
-- ROLLBACK: 124_index_event_ledger_event_seq
-- =============================================================================
-- Ticket: OMN-28763
--
-- Drops the unique index on public.event_ledger.event_seq. No row and no
-- number is lost: every row of public.event_ledger stays, with its number.
-- No transaction: DROP INDEX CONCURRENTLY cannot run inside one.
-- =============================================================================

DROP INDEX CONCURRENTLY IF EXISTS public.uq_event_ledger_event_seq;
