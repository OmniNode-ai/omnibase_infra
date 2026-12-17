-- OMN-26044: lexical predecessor to immutable 0010, reading the ledger the
-- deploy-time migration Job actually writes.
--
-- WHAT FAILED
-- The staging migration Job (2026-12-17) applied node_projection_delegation
-- 0007..0009 and then stopped at 0010 with "cannot drop columns from view".
-- The database already held the four dashboard read views in a later, wider
-- shape (cloud dev hit the same drift on 2026-12-11 and was repaired by hand).
-- 0010 uses CREATE OR REPLACE VIEW, which can only append columns, so it cannot
-- turn a wider view back into its own shape.
--
-- WHY 0009b DID NOT CATCH IT
-- 0009b drops the stale views only after reading platform_catalog.schema_migrations.
-- The Job records node migrations in public.node_schema_migrations and neither
-- dev nor staging has platform_catalog.schema_migrations, so 0009b always takes
-- its "no readable migration ledger" exit and changes nothing. 0009b and 0010 are
-- declared in the application migration manifest and 0010 is applied on dev, so
-- neither file is edited (OMN-16705 append-only); this file carries the reset.
--
-- WHAT THIS DOES
-- When 0010 is recorded as applied in EITHER ledger, nothing changes: the views
-- belong to the later migrations that are already recorded. When neither ledger
-- is readable, nothing changes either, because this file cannot tell whether
-- 0010 ran. Otherwise 0010 is about to run, and the four views are dropped in
-- one transaction so 0010 creates them in its own shape and every later
-- migration in this directory replays forward from there, exactly as on a fresh
-- database. The views hold no data. A view outside these four that depends on
-- one of them is never dropped with CASCADE: the migration refuses and names it.
BEGIN;

DO $omn26044_reset_drifted_views$
DECLARE
    v_ledger_found BOOLEAN := FALSE;
    v_dependents TEXT;
BEGIN
    -- The ledger the deploy-time Job writes: public.node_schema_migrations(version).
    IF to_regclass('public.node_schema_migrations') IS NOT NULL
       AND has_table_privilege(to_regclass('public.node_schema_migrations'), 'SELECT') THEN
        v_ledger_found := TRUE;
        IF EXISTS (
            SELECT 1 FROM public.node_schema_migrations
            WHERE version = 'node:node_projection_delegation:0010_create_delegation_dashboard_projection_views.sql'
        ) THEN
            RAISE NOTICE 'OMN-26044: 0010 is recorded in node_schema_migrations; leaving the dashboard views as they are';
            RETURN;
        END IF;
    END IF;

    -- The forward runner's canonical ledger. to_regclass() raises (it does not
    -- return NULL) for a schema the role cannot use, so the schema is read first.
    IF EXISTS (SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname = 'platform_catalog')
       AND has_schema_privilege('platform_catalog', 'USAGE')
       AND to_regclass('platform_catalog.schema_migrations') IS NOT NULL
       AND has_table_privilege(to_regclass('platform_catalog.schema_migrations'), 'SELECT') THEN
        v_ledger_found := TRUE;
        IF EXISTS (
            SELECT 1 FROM platform_catalog.schema_migrations
            WHERE migration_stream = 'node:node_projection_delegation'
              AND version = 'node:node_projection_delegation:0010_create_delegation_dashboard_projection_views.sql'
        ) THEN
            RAISE NOTICE 'OMN-26044: 0010 is recorded in platform_catalog.schema_migrations; leaving the dashboard views as they are';
            RETURN;
        END IF;
    END IF;

    IF NOT v_ledger_found THEN
        RAISE NOTICE 'OMN-26044: no readable migration ledger; leaving the dashboard views as they are';
        RETURN;
    END IF;

    -- Refuse before dropping anything, so a refusal leaves all four in place.
    SELECT string_agg(DISTINCT dependent.oid::regclass::text, ', ')
      INTO v_dependents
      FROM pg_catalog.pg_depend dep
      JOIN pg_catalog.pg_rewrite rewrite ON rewrite.oid = dep.objid
      JOIN pg_catalog.pg_class dependent ON dependent.oid = rewrite.ev_class
     WHERE dep.classid = 'pg_catalog.pg_rewrite'::regclass
       AND dep.refobjid IN (
           SELECT relation.oid FROM pg_catalog.pg_class relation
           JOIN pg_catalog.pg_namespace ns ON ns.oid = relation.relnamespace
           WHERE ns.nspname = 'public'
             AND relation.relname IN (
                 'projection_delegation_summary',
                 'projection_delegation_model_routing',
                 'projection_delegation_quality_gate',
                 'projection_delegation_token_usage'
             )
       )
       AND dependent.oid <> dep.refobjid
       AND dependent.relname NOT IN (
           'projection_delegation_summary',
           'projection_delegation_model_routing',
           'projection_delegation_quality_gate',
           'projection_delegation_token_usage'
       );
    IF v_dependents IS NOT NULL THEN
        RAISE EXCEPTION 'OMN-26044: the delegation dashboard views have dependent relations (%); drop or rebuild them first, this migration never uses CASCADE',
            v_dependents;
    END IF;

    RAISE NOTICE 'OMN-26044: 0010 is not recorded as applied; dropping the dashboard views so 0010 creates them in its own shape';
    DROP VIEW IF EXISTS public.projection_delegation_summary;
    DROP VIEW IF EXISTS public.projection_delegation_model_routing;
    DROP VIEW IF EXISTS public.projection_delegation_quality_gate;
    DROP VIEW IF EXISTS public.projection_delegation_token_usage;
END
$omn26044_reset_drifted_views$;

COMMIT;
