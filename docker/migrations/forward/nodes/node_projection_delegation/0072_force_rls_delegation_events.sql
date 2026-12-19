-- OMN-27718: FORCE ROW LEVEL SECURITY on delegation_events.
--
-- On cloud dev delegation_events carried ENABLE but not FORCE row security
-- (relforcerowsecurity false). Its owner is the dashboard login, which is also
-- the tenant-attribution reading identity, so that login read across tenants:
-- a table owner is exempt from row security unless the table is FORCEd.
--
-- Why no earlier migration fixes it. The only migration that forces the table
-- unconditionally is 0023, which is fenced and superseded in place. The
-- operative conversion 0037 puts FORCE back only when it was already on
-- (v_forced), so a lane that never ran 0023 is never forced.
--
-- This file is split out on purpose, as the other FORCE-only node migrations
-- are: the forward migration runner refuses a new node migration that enables
-- FORCE ROW LEVEL SECURITY unless its id is in fenced-node-migrations.yaml, and
-- it is classified there on arrival with no lane release. Releasing it is a
-- separate operator-sequenced step.
--
-- Requires the uuid column and the uuid policy that 0037 leaves behind. On a
-- lane that has not applied it, this file refuses by name rather than creating
-- a policy that compares uuid to text.
--
-- BLAST RADIUS: FORCE constrains the table owner too. After this file the owner
-- sees rows only for the tenant its session names in app.tenant_id, and an
-- unset app.tenant_id reads and writes nothing. The writers connect as
-- tenant_projection_writer and set app.tenant_id per connection.
--
-- The policy is restated in the same transaction so the relation is never
-- FORCE-RLS with no admitting rule. Idempotent: ENABLE and FORCE are
-- idempotent, the policy is DROP then CREATE, GRANT is idempotent.

DO $$
DECLARE
    v_type          TEXT;
    v_owner         NAME;
    v_is_super      BOOLEAN;
    v_assumed_owner BOOLEAN := FALSE;
BEGIN
    IF to_regclass('public.delegation_events') IS NULL THEN
        RAISE NOTICE
            'OMN-27718: delegation_events does not exist on this lane; '
            'nothing to force';
        RETURN;
    END IF;

    v_type := (
        SELECT atttypid::regtype::text
        FROM pg_catalog.pg_attribute
        WHERE attrelid = 'public.delegation_events'::regclass
          AND attname = 'tenant_id'
          AND NOT attisdropped);

    IF v_type IS DISTINCT FROM 'uuid' THEN
        RAISE EXCEPTION
            'OMN-27718: delegation_events.tenant_id is % and the tenant '
            'isolation policy compares it to a uuid; apply the 0037 '
            'conversion first. Nothing was changed.',
            COALESCE(v_type, 'missing');
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = 'app_dashboard') THEN
        RAISE EXCEPTION
            'OMN-27718: the app_dashboard role is missing; the policy '
            'restated here is paired with its SELECT grant. Nothing was '
            'changed.';
    END IF;

    v_owner := (
        SELECT pg_get_userbyid(relowner)
        FROM pg_catalog.pg_class
        WHERE oid = 'public.delegation_events'::regclass);
    v_is_super := (
        SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname = current_user);

    -- ALTER TABLE needs ownership. A superuser has it; any other migrate
    -- identity must be allowed to SET ROLE to the owner, as 0037 requires.
    IF NOT v_is_super AND current_user <> v_owner THEN
        IF NOT pg_has_role(current_user, v_owner, 'SET') THEN
            RAISE EXCEPTION
                'OMN-27718: the migrate identity % cannot SET ROLE to the '
                'owner % of delegation_events, so it cannot enable FORCE ROW '
                'LEVEL SECURITY. Fix: GRANT % TO % WITH SET TRUE. Nothing '
                'was changed.',
                current_user, v_owner, v_owner, current_user;
        END IF;
        PERFORM set_config('role', v_owner::text, true);
        v_assumed_owner := TRUE;
    END IF;

    ALTER TABLE public.delegation_events ENABLE ROW LEVEL SECURITY;
    ALTER TABLE public.delegation_events FORCE ROW LEVEL SECURITY;

    DROP POLICY IF EXISTS tenant_isolation ON public.delegation_events;
    CREATE POLICY tenant_isolation ON public.delegation_events
      FOR ALL
      USING (tenant_id = current_setting('app.tenant_id', true)::uuid)
      WITH CHECK (tenant_id = current_setting('app.tenant_id', true)::uuid);

    GRANT SELECT ON public.delegation_events TO app_dashboard;

    IF v_assumed_owner THEN
        RESET ROLE;
    END IF;
END$$;
