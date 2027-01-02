-- =============================================================================
-- MIGRATION 123: A number for every new row of public.event_ledger
-- =============================================================================
-- Ticket: OMN-28763
--
-- Every NEW row of public.event_ledger gets a number from one counter,
-- public.event_ledger_event_seq, so events of different kinds can be read in
-- one order. Stored rows are not touched and keep no number (NULL): the
-- column is added without a default, and the default is set only afterwards.
--
-- No index is built here; a later migration builds it.
--
-- COST: a short exclusive lock on public.event_ledger and no table rewrite.
--
-- Rollback: docker/migrations/rollback/rollback_123_add_event_ledger_event_seq.sql
-- =============================================================================

BEGIN;
SET LOCAL lock_timeout = '5s';

CREATE SEQUENCE IF NOT EXISTS public.event_ledger_event_seq AS BIGINT START WITH 1 INCREMENT BY 1 CACHE 1 NO CYCLE;

ALTER TABLE public.event_ledger ADD COLUMN IF NOT EXISTS event_seq BIGINT;

ALTER SEQUENCE public.event_ledger_event_seq OWNED BY public.event_ledger.event_seq;

-- Fails, and with it the whole transaction, when a role may insert an event but
-- may not take a number: with the default set, every insert of that role would
-- be refused. The cast error names the roles. No right is granted here: such a
-- role gets USAGE on the sequence by its own migration first.
SELECT CASE WHEN count(*) = 0 THEN 1
            ELSE ('may insert an event but not take a number: ' || string_agg(r.rolname, ', ' ORDER BY r.rolname))::integer
       END AS event_ledger_writers_may_take_a_number
FROM pg_catalog.pg_roles AS r
WHERE has_any_column_privilege(r.oid, 'public.event_ledger', 'INSERT')
  AND NOT has_sequence_privilege(r.oid, 'public.event_ledger_event_seq', 'USAGE, UPDATE');

ALTER TABLE public.event_ledger ALTER COLUMN event_seq SET DEFAULT nextval('public.event_ledger_event_seq'::regclass);

COMMENT ON COLUMN public.event_ledger.event_seq IS 'Order in which rows got their number; NULL for rows written before this migration; gaps are normal; a row with a lower number may become visible after one with a higher number.';

COMMIT;
