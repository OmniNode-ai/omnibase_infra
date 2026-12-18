-- OMN-26044: lexical predecessor to immutable 0001, reading the ledger the
-- deploy-time migration Job actually writes. The 0000z twin, as 0009c is to 0009b.
-- Named 0000y, not after 0000z: the Job accepts one letter after the number
-- (validate_node_migration_id). It runs just before 0000z, and either order
-- leaves the same state, since both repairs are idempotent.
--
-- WHAT FAILED
-- The staging migration Job (2026-12-17), once past node_projection_delegation
-- 0037, stopped at this directory's 0001 with "check constraint
-- projection_delegation_inference_response_te_singleton_key_check ... is violated
-- by some row": staging's table was already re-keyed per tenant by 0002 (one
-- empty placeholder row keyed 'omninode', tenant_id present) while
-- public.node_schema_migrations recorded neither 0001 nor 0002.
--
-- WHY 0000z DID NOT CATCH IT
-- 0000z reads only platform_catalog.schema_migrations. The Job records node
-- migrations in public.node_schema_migrations and staging has no
-- platform_catalog.schema_migrations, so 0000z took its "no migration ledger"
-- exit. 0000z is recorded on staging and 0001 is applied history elsewhere, so
-- neither is edited (OMN-16705 append-only); this file carries the same repair.
--
-- WHAT THIS DOES
-- Nothing changes when 0001 is recorded in either ledger, when no ledger is
-- readable, when the table is absent, or when it is not re-keyed per tenant.
-- Otherwise, exactly as 0000z:
--   1. removes the empty placeholder row keyed 'omninode' (0001 seeds 'global'
--      again and 0002 re-keys it to the same value, so nothing is lost); a row
--      keyed 'omninode' that holds data is refused by name, never guessed at;
--   2. adds a vacuous CHECK under the constraint name 0001 looks for, so 0001
--      adds nothing; 0002 drops that name again.
BEGIN;

DO $omn26044_inference_response_rekeyed$
DECLARE
    v_ledger_found BOOLEAN := FALSE;
    v_holds_data   BOOLEAN;
BEGIN
    IF to_regclass('public.projection_delegation_inference_response_text') IS NULL THEN
        RAISE NOTICE 'OMN-26044: no projection_delegation_inference_response_text; 0001 applies as written';
        RETURN;
    END IF;

    -- The ledger the deploy-time Job writes: public.node_schema_migrations(version).
    IF to_regclass('public.node_schema_migrations') IS NOT NULL
       AND has_table_privilege(to_regclass('public.node_schema_migrations'), 'SELECT') THEN
        v_ledger_found := TRUE;
        IF EXISTS (
            SELECT 1 FROM public.node_schema_migrations
            WHERE version = 'node:node_projection_delegation_inference_response:0001_create_projection_delegation_inference_response_text.sql'
        ) THEN
            RAISE NOTICE 'OMN-26044: 0001 is recorded in node_schema_migrations; nothing to do';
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
            WHERE migration_stream = 'node:node_projection_delegation_inference_response'
              AND version = 'node:node_projection_delegation_inference_response:0001_create_projection_delegation_inference_response_text.sql'
        ) THEN
            RAISE NOTICE 'OMN-26044: 0001 is recorded in platform_catalog.schema_migrations; nothing to do';
            RETURN;
        END IF;
    END IF;

    IF NOT v_ledger_found THEN
        RAISE NOTICE 'OMN-26044: no readable migration ledger; nothing to do';
        RETURN;
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_catalog.pg_attribute
        WHERE attrelid = 'public.projection_delegation_inference_response_text'::regclass
          AND attname = 'tenant_id' AND NOT attisdropped
    ) THEN
        RAISE NOTICE 'OMN-26044: table is not re-keyed per tenant; 0001 applies as written';
        RETURN;
    END IF;

    SELECT EXISTS (
        SELECT 1 FROM public.projection_delegation_inference_response_text
        WHERE singleton_key = 'omninode'
          AND (provisioned OR recent_responses <> '[]'::jsonb OR latest_generated_text <> '')
    ) INTO v_holds_data;
    IF v_holds_data THEN
        RAISE EXCEPTION 'OMN-26044: the row keyed omninode in % holds data; replaying 0001 and 0002 would collide with it. This needs a data ruling and the migration refuses to guess.', 'public.projection_delegation_inference_response_text';
    END IF;

    DELETE FROM public.projection_delegation_inference_response_text
    WHERE singleton_key = 'omninode';

    IF NOT EXISTS (
        SELECT 1 FROM pg_catalog.pg_constraint
        WHERE conrelid = 'public.projection_delegation_inference_response_text'::regclass
          AND conname = 'projection_delegation_inference_response_te_singleton_key_check'
    ) THEN
        ALTER TABLE public.projection_delegation_inference_response_text
            ADD CONSTRAINT projection_delegation_inference_response_te_singleton_key_check
            CHECK (singleton_key IS NOT NULL);
    END IF;
END
$omn26044_inference_response_rekeyed$;

COMMIT;
