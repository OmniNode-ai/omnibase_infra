-- =============================================================================
-- MIGRATION 124: A unique index over the numbered rows of public.event_ledger
-- =============================================================================
-- Ticket: OMN-28763
--
-- Migration 123 added public.event_ledger.event_seq. This builds a unique
-- index over the numbered rows only (event_seq IS NOT NULL), so rows written
-- before 123, which keep NULL, are not constrained. Built CONCURRENTLY so
-- inserts are not stopped while it is built.
--
-- NO transaction in this file: CREATE INDEX CONCURRENTLY cannot run inside
-- a transaction block, so the runner must apply this file outside one.
--
-- An interrupted build leaves an index marked invalid, and IF NOT EXISTS
-- takes an invalid index for a finished one. The last statement of this file
-- therefore fails while the index is invalid, so a second run is never
-- recorded as applied. The rollback file removes the invalid index first,
-- and nothing relies on the index before pg_index.indisvalid is true.
--
-- Rollback: docker/migrations/rollback/rollback_124_index_event_ledger_event_seq.sql
-- =============================================================================

CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_event_ledger_event_seq ON public.event_ledger (event_seq) WHERE event_seq IS NOT NULL;

-- Fails when the build above did not leave exactly one valid index: an
-- interrupted build leaves an invalid index, and IF NOT EXISTS would take
-- that index for a finished one on a second run. The cast error names the
-- remedy. The text is joined with count(*)::text so the cast is not folded
-- while planning and only fails when the index is not valid.
SELECT CASE WHEN count(*) = 1 THEN 1
            ELSE ('the index uq_event_ledger_event_seq is not valid: run the rollback file of 124, then this file again: ' || count(*)::text)::integer
       END AS event_ledger_event_seq_index_is_valid
FROM pg_catalog.pg_index
WHERE indexrelid = to_regclass('public.uq_event_ledger_event_seq')
  AND indisvalid;
