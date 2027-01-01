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

DO $$
DECLARE
    grantee_name TEXT;
BEGIN
    FOR grantee_name IN
        SELECT DISTINCT grantee
        FROM information_schema.role_table_grants
        WHERE table_schema = 'public'
          AND table_name = 'event_ledger'
          AND privilege_type = 'INSERT'
          AND grantee <> 'PUBLIC'
          AND grantee <> pg_get_userbyid((SELECT relowner FROM pg_class WHERE oid = 'public.event_ledger'::regclass))
    LOOP
        EXECUTE format('GRANT USAGE ON SEQUENCE public.event_ledger_event_seq TO %I', grantee_name);
    END LOOP;
END$$;

ALTER TABLE public.event_ledger ALTER COLUMN event_seq SET DEFAULT nextval('public.event_ledger_event_seq'::regclass);

ALTER SEQUENCE public.event_ledger_event_seq OWNED BY public.event_ledger.event_seq;

COMMENT ON COLUMN public.event_ledger.event_seq IS 'Order in which rows got their number; NULL for rows written before this migration; gaps are normal; a row with a lower number may become visible after one with a higher number.';

COMMIT;
