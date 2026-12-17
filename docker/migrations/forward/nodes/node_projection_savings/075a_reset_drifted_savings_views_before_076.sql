-- OMN-26044: lexical predecessor to immutable 076..078, the savings twin of
-- node_projection_delegation 0009c.
--
-- WHAT FAILED
-- Replaying the staging migration Job (2026-12-17) against staging's own schema
-- stopped at node_projection_savings 078 with "cannot drop columns from view".
-- Staging held projection_delegation_savings_series (and the two other savings
-- views) in a later, wider shape while node_schema_migrations recorded no
-- node_projection_savings migration. 076..078 use CREATE OR REPLACE VIEW, which
-- can only append columns, so they cannot turn a wider view back into their own
-- shape.
--
-- WHAT THIS DOES
-- Each of the three views is dropped only when it exists and the migration that
-- creates it is NOT recorded in either ledger: that migration runs next in this
-- directory and creates the view in its own shape, and every later migration
-- here replays forward from there, exactly as on a fresh database. A view whose
-- creating migration is recorded is left alone. When no ledger is readable,
-- nothing changes. The views hold no data. A view outside these three that
-- reads one of the views to be dropped is refused by name before anything is
-- dropped; this file never uses CASCADE.
--
--   projection_delegation_savings          created by 076
--   projection_cost_savings_overview       created by 077
--   projection_delegation_savings_series   created by 078
BEGIN;

DO $omn26044_reset_drifted_savings_views$
DECLARE
    v_ledger_found  BOOLEAN := FALSE;
    v_recorded      TEXT[] := '{}';
    v_reset         TEXT[] := '{}';
    v_refused       TEXT;
BEGIN
    -- The ledger the deploy-time Job writes: public.node_schema_migrations(version).
    IF to_regclass('public.node_schema_migrations') IS NOT NULL
       AND has_table_privilege(to_regclass('public.node_schema_migrations'), 'SELECT') THEN
        v_ledger_found := TRUE;
        v_recorded := v_recorded || ARRAY(
            SELECT version FROM public.node_schema_migrations
            WHERE version IN (
                'node:node_projection_savings:076_create_delegation_savings_projection_view.sql',
                'node:node_projection_savings:077_create_cost_savings_overview_projection_view.sql',
                'node:node_projection_savings:078_create_delegation_savings_series_projection_view.sql'
            )
        );
    END IF;

    -- The forward runner's canonical ledger. to_regclass() raises (it does not
    -- return NULL) for a schema the role cannot use, so the schema is read first.
    IF EXISTS (SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname = 'platform_catalog')
       AND has_schema_privilege('platform_catalog', 'USAGE')
       AND to_regclass('platform_catalog.schema_migrations') IS NOT NULL
       AND has_table_privilege(to_regclass('platform_catalog.schema_migrations'), 'SELECT') THEN
        v_ledger_found := TRUE;
        v_recorded := v_recorded || ARRAY(
            SELECT version FROM platform_catalog.schema_migrations
            WHERE migration_stream = 'node:node_projection_savings'
              AND version IN (
                'node:node_projection_savings:076_create_delegation_savings_projection_view.sql',
                'node:node_projection_savings:077_create_cost_savings_overview_projection_view.sql',
                'node:node_projection_savings:078_create_delegation_savings_series_projection_view.sql'
              )
        );
    END IF;

    IF NOT v_ledger_found THEN
        RAISE NOTICE 'OMN-26044: no readable migration ledger; leaving the savings views as they are';
        RETURN;
    END IF;

    IF to_regclass('public.projection_delegation_savings') IS NOT NULL
       AND NOT ('node:node_projection_savings:076_create_delegation_savings_projection_view.sql' = ANY (v_recorded)) THEN
        v_reset := v_reset || 'projection_delegation_savings'::text;
    END IF;
    IF to_regclass('public.projection_cost_savings_overview') IS NOT NULL
       AND NOT ('node:node_projection_savings:077_create_cost_savings_overview_projection_view.sql' = ANY (v_recorded)) THEN
        v_reset := v_reset || 'projection_cost_savings_overview'::text;
    END IF;
    IF to_regclass('public.projection_delegation_savings_series') IS NOT NULL
       AND NOT ('node:node_projection_savings:078_create_delegation_savings_series_projection_view.sql' = ANY (v_recorded)) THEN
        v_reset := v_reset || 'projection_delegation_savings_series'::text;
    END IF;

    IF cardinality(v_reset) = 0 THEN
        RAISE NOTICE 'OMN-26044: every existing savings view has its creating migration recorded; leaving them as they are';
        RETURN;
    END IF;

    -- Refuse before dropping anything, so a refusal leaves every view in place.
    SELECT string_agg(DISTINCT reader.oid::regclass::text, ', ')
      INTO v_refused
      FROM pg_catalog.pg_depend dep
      JOIN pg_catalog.pg_rewrite rewrite ON rewrite.oid = dep.objid
      JOIN pg_catalog.pg_class reader ON reader.oid = rewrite.ev_class
      JOIN pg_catalog.pg_class source ON source.oid = dep.refobjid
      JOIN pg_catalog.pg_namespace ns ON ns.oid = source.relnamespace
     WHERE dep.classid = 'pg_catalog.pg_rewrite'::regclass
       AND dep.refclassid = 'pg_catalog.pg_class'::regclass
       AND ns.nspname = 'public'
       AND source.relname = ANY (v_reset)
       AND reader.oid <> source.oid
       AND NOT (reader.relname = ANY (v_reset));
    IF v_refused IS NOT NULL THEN
        RAISE EXCEPTION 'OMN-26044: the savings views have dependent relations (%); drop or rebuild them first, this migration never uses CASCADE',
            v_refused;
    END IF;

    RAISE NOTICE 'OMN-26044: creating migrations not recorded; dropping % so 076..078 create them in their own shape',
        array_to_string(v_reset, ', ');
    IF 'projection_cost_savings_overview' = ANY (v_reset) THEN
        DROP VIEW IF EXISTS public.projection_cost_savings_overview;
    END IF;
    IF 'projection_delegation_savings_series' = ANY (v_reset) THEN
        DROP VIEW IF EXISTS public.projection_delegation_savings_series;
    END IF;
    IF 'projection_delegation_savings' = ANY (v_reset) THEN
        DROP VIEW IF EXISTS public.projection_delegation_savings;
    END IF;
END
$omn26044_reset_drifted_savings_views$;

COMMIT;
