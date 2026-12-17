-- OMN-26044: lexical predecessor to immutable 0037, clearing the views that
-- would stop its tenant_id retype, when their own migrations will recreate them.
--
-- WHAT FAILED
-- The staging migration Job (2026-12-17) applied node_projection_delegation
-- through 0035 and then stopped at 0037 with "cannot alter type of a column used
-- by a view or rule": projection_cost_savings_overview read
-- delegation_events.tenant_id while 0037 retypes that column from text to uuid.
-- Staging held projection_cost_savings_overview and projection_delegation_savings
-- in a shape no node migration recorded: node_schema_migrations held no
-- node_projection_savings row at all, so the savings chain (074..102) runs after
-- this directory in the same Job and creates both views itself.
--
-- WHAT THIS DOES
-- Nothing changes when delegation_events.tenant_id is not text (0037 retypes
-- nothing), when 0037 is recorded in either ledger, or when no ledger is
-- readable. Otherwise 0037 is about to retype the column, and every view that
-- reads it is checked before anything is dropped:
--   * a view this file knows, whose creating migration is NOT recorded, is
--     dropped: the Job creates it again from that migration onward, exactly as
--     on a fresh database, after 0037 has retyped the column. Views hold no data.
--   * any other dependent view, a known view whose creating migration IS
--     recorded (nothing would recreate it), or a view that reads one of the
--     views to be dropped, is refused by name and nothing is dropped. This file
--     never uses CASCADE.
--
-- Known dependents of delegation_events.tenant_id and their creating migrations:
--   projection_cost_savings_overview       node_projection_savings 077
--   projection_delegation_savings          node_projection_savings 076
--   projection_delegation_savings_series   node_projection_savings 078
BEGIN;

DO $omn26044_tenant_id_dependents$
DECLARE
    v_column_type   TEXT;
    v_ledger_found  BOOLEAN := FALSE;
    v_dependents    TEXT[];
    v_recorded      TEXT[] := '{}';
    v_refused       TEXT;
BEGIN
    SELECT format_type(attribute.atttypid, attribute.atttypmod)
      INTO v_column_type
      FROM pg_catalog.pg_attribute attribute
     WHERE attribute.attrelid = to_regclass('public.delegation_events')
       AND attribute.attname = 'tenant_id'
       AND NOT attribute.attisdropped;
    IF v_column_type IS DISTINCT FROM 'text' THEN
        RAISE NOTICE 'OMN-26044: delegation_events.tenant_id is %; 0037 retypes nothing, leaving its dependent views as they are',
            coalesce(v_column_type, 'absent');
        RETURN;
    END IF;

    -- The ledger the deploy-time Job writes: public.node_schema_migrations(version).
    -- Only the four versions this file decides on are read.
    IF to_regclass('public.node_schema_migrations') IS NOT NULL
       AND has_table_privilege(to_regclass('public.node_schema_migrations'), 'SELECT') THEN
        v_ledger_found := TRUE;
        v_recorded := v_recorded || ARRAY(
            SELECT version FROM public.node_schema_migrations
            WHERE version IN (
                'node:node_projection_delegation:0037_delegation_events_uuid_mixed_representation_guard_before_set_role.sql',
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
            WHERE migration_stream IN ('node:node_projection_delegation', 'node:node_projection_savings')
              AND version IN (
                'node:node_projection_delegation:0037_delegation_events_uuid_mixed_representation_guard_before_set_role.sql',
                'node:node_projection_savings:076_create_delegation_savings_projection_view.sql',
                'node:node_projection_savings:077_create_cost_savings_overview_projection_view.sql',
                'node:node_projection_savings:078_create_delegation_savings_series_projection_view.sql'
              )
        );
    END IF;

    IF NOT v_ledger_found THEN
        RAISE NOTICE 'OMN-26044: no readable migration ledger; leaving the views that read delegation_events.tenant_id as they are';
        RETURN;
    END IF;

    IF 'node:node_projection_delegation:0037_delegation_events_uuid_mixed_representation_guard_before_set_role.sql' = ANY (v_recorded) THEN
        RAISE NOTICE 'OMN-26044: 0037 is recorded as applied; leaving its dependent views as they are';
        RETURN;
    END IF;

    -- Every view whose rewrite rule reads delegation_events.tenant_id.
    SELECT coalesce(array_agg(DISTINCT dependent.oid::regclass::text ORDER BY dependent.oid::regclass::text), '{}')
      INTO v_dependents
      FROM pg_catalog.pg_depend dep
      JOIN pg_catalog.pg_rewrite rewrite ON rewrite.oid = dep.objid
      JOIN pg_catalog.pg_class dependent ON dependent.oid = rewrite.ev_class
      JOIN pg_catalog.pg_attribute attribute
        ON attribute.attrelid = dep.refobjid AND attribute.attnum = dep.refobjsubid
     WHERE dep.classid = 'pg_catalog.pg_rewrite'::regclass
       AND dep.refclassid = 'pg_catalog.pg_class'::regclass
       AND dep.refobjid = to_regclass('public.delegation_events')
       AND attribute.attname = 'tenant_id'
       AND dependent.oid <> dep.refobjid;

    IF cardinality(v_dependents) = 0 THEN
        RAISE NOTICE 'OMN-26044: no view reads delegation_events.tenant_id; nothing to drop before 0037';
        RETURN;
    END IF;

    -- Refuse before dropping anything: an unknown dependent, or a known one
    -- whose creating migration is recorded and so would never be recreated.
    SELECT string_agg(name, ', ' ORDER BY name)
      INTO v_refused
      FROM unnest(v_dependents) AS name
     WHERE name NOT IN (
               'projection_cost_savings_overview',
               'projection_delegation_savings',
               'projection_delegation_savings_series'
           )
        OR (name = 'projection_cost_savings_overview'
            AND 'node:node_projection_savings:077_create_cost_savings_overview_projection_view.sql' = ANY (v_recorded))
        OR (name = 'projection_delegation_savings'
            AND 'node:node_projection_savings:076_create_delegation_savings_projection_view.sql' = ANY (v_recorded))
        OR (name = 'projection_delegation_savings_series'
            AND 'node:node_projection_savings:078_create_delegation_savings_series_projection_view.sql' = ANY (v_recorded));
    IF v_refused IS NOT NULL THEN
        RAISE EXCEPTION 'OMN-26044: views read delegation_events.tenant_id that no pending migration recreates (%); rebuild them first, this migration never uses CASCADE',
            v_refused;
    END IF;

    -- A view that reads one of the views about to be dropped is refused too.
    SELECT string_agg(DISTINCT reader.oid::regclass::text, ', ')
      INTO v_refused
      FROM pg_catalog.pg_depend dep
      JOIN pg_catalog.pg_rewrite rewrite ON rewrite.oid = dep.objid
      JOIN pg_catalog.pg_class reader ON reader.oid = rewrite.ev_class
      JOIN pg_catalog.pg_class source ON source.oid = dep.refobjid
     WHERE dep.classid = 'pg_catalog.pg_rewrite'::regclass
       AND dep.refclassid = 'pg_catalog.pg_class'::regclass
       AND source.oid::regclass::text = ANY (v_dependents)
       AND reader.oid <> source.oid
       AND NOT (reader.oid::regclass::text = ANY (v_dependents));
    IF v_refused IS NOT NULL THEN
        RAISE EXCEPTION 'OMN-26044: views read the views that block 0037 (%); rebuild them first, this migration never uses CASCADE',
            v_refused;
    END IF;

    RAISE NOTICE 'OMN-26044: 0037 is about to retype delegation_events.tenant_id; dropping % so node_projection_savings creates them after it',
        array_to_string(v_dependents, ', ');
    IF 'projection_cost_savings_overview' = ANY (v_dependents) THEN
        DROP VIEW IF EXISTS public.projection_cost_savings_overview;
    END IF;
    IF 'projection_delegation_savings_series' = ANY (v_dependents) THEN
        DROP VIEW IF EXISTS public.projection_delegation_savings_series;
    END IF;
    IF 'projection_delegation_savings' = ANY (v_dependents) THEN
        DROP VIEW IF EXISTS public.projection_delegation_savings;
    END IF;
END
$omn26044_tenant_id_dependents$;

COMMIT;
