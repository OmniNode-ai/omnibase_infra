-- =============================================================================
-- ROLLBACK: 123_add_event_ledger_event_seq
-- =============================================================================
-- Ticket: OMN-28763
--
-- Drops the event_seq column and its sequence. The numbers are lost; no
-- event is: every row of public.event_ledger stays, only its number goes.
-- =============================================================================

BEGIN;
SET LOCAL lock_timeout = '5s';

ALTER TABLE public.event_ledger DROP COLUMN IF EXISTS event_seq;
DROP SEQUENCE IF EXISTS public.event_ledger_event_seq;

COMMIT;
