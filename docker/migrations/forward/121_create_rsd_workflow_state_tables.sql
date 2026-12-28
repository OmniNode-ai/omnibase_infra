-- OMN-28444: durable state for the lab fill and the function-writing workflow.
--
-- One state_io table per workflow, in the column shape of migrations 102, 108
-- and 118, because the SAME StateStoreAdapter
-- (omnibase_infra/runtime/state_io/state_store_adapter.py) reads and writes it:
-- `payload` is opaque JSONB, `version` is the compare-and-set counter, and
-- `pending_emissions` / `publish_attempts` are the in-row outbox columns.
--
--   lab_fill_workflow_state             keyed on plan_unit_key
--   function_generation_workflow_state  keyed on job_key
--
-- The runtime role's TABLE grant is derived from the two entries in
-- src/omnibase_infra/topology/state_io_tables.yaml. No workflow is wired to
-- these tables by this change.
--
-- Idempotent: applying the file twice changes nothing.

CREATE TABLE IF NOT EXISTS public.lab_fill_workflow_state (
    plan_unit_key     TEXT PRIMARY KEY,
    tenant_id         TEXT NOT NULL,
    state             TEXT NOT NULL,
    in_flight         BOOLEAN NOT NULL DEFAULT FALSE,
    payload           JSONB NOT NULL,
    version           INTEGER NOT NULL DEFAULT 0,
    pending_emissions JSONB,
    publish_attempts  INTEGER NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Give-up staleness sweep predicate (StateStoreAdapter.recover_stale_rows),
-- the same predicate the adapter's shared sweep issues against every state_io
-- table.
CREATE INDEX IF NOT EXISTS ix_lab_fill_workflow_state_stale_sweep
    ON public.lab_fill_workflow_state (updated_at)
    WHERE state NOT IN ('COMPLETED', 'FAILED') AND in_flight;

-- Recovery-select predicate (StateStoreAdapter.select_recoverable_batches).
CREATE INDEX IF NOT EXISTS ix_lab_fill_workflow_state_recoverable_batches
    ON public.lab_fill_workflow_state (updated_at)
    WHERE in_flight AND pending_emissions IS NOT NULL;

-- updated_at refresh trigger, the same shape as migrations 090, 102 and 108:
-- StateStoreAdapter's seed/cas_update SQL never writes updated_at itself.
CREATE OR REPLACE FUNCTION public.refresh_lab_fill_workflow_state_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_lab_fill_workflow_state_updated_at
    ON public.lab_fill_workflow_state;
CREATE TRIGGER trg_lab_fill_workflow_state_updated_at
    BEFORE UPDATE ON public.lab_fill_workflow_state
    FOR EACH ROW
    EXECUTE FUNCTION public.refresh_lab_fill_workflow_state_updated_at();

DO $grant$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = 'role_omnibase_infra') THEN
        GRANT SELECT, INSERT, UPDATE ON TABLE public.lab_fill_workflow_state TO role_omnibase_infra;

        IF NOT has_table_privilege('role_omnibase_infra', 'public.lab_fill_workflow_state', 'SELECT')
            OR NOT has_table_privilege('role_omnibase_infra', 'public.lab_fill_workflow_state', 'INSERT')
            OR NOT has_table_privilege('role_omnibase_infra', 'public.lab_fill_workflow_state', 'UPDATE') THEN
            RAISE EXCEPTION 'role_omnibase_infra lacks SELECT, INSERT, UPDATE on public.lab_fill_workflow_state';
        END IF;
    ELSE
        RAISE NOTICE 'role_omnibase_infra is absent on this lane so nothing is granted';
    END IF;
END
$grant$;

CREATE TABLE IF NOT EXISTS public.function_generation_workflow_state (
    job_key           TEXT PRIMARY KEY,
    tenant_id         TEXT NOT NULL,
    state             TEXT NOT NULL,
    in_flight         BOOLEAN NOT NULL DEFAULT FALSE,
    payload           JSONB NOT NULL,
    version           INTEGER NOT NULL DEFAULT 0,
    pending_emissions JSONB,
    publish_attempts  INTEGER NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Give-up staleness sweep predicate (StateStoreAdapter.recover_stale_rows),
-- the same predicate the adapter's shared sweep issues against every state_io
-- table.
CREATE INDEX IF NOT EXISTS ix_function_generation_workflow_state_stale_sweep
    ON public.function_generation_workflow_state (updated_at)
    WHERE state NOT IN ('COMPLETED', 'FAILED') AND in_flight;

-- Recovery-select predicate (StateStoreAdapter.select_recoverable_batches).
CREATE INDEX IF NOT EXISTS ix_function_generation_workflow_state_recoverable_batches
    ON public.function_generation_workflow_state (updated_at)
    WHERE in_flight AND pending_emissions IS NOT NULL;

-- updated_at refresh trigger, the same shape as migrations 090, 102 and 108:
-- StateStoreAdapter's seed/cas_update SQL never writes updated_at itself.
CREATE OR REPLACE FUNCTION public.refresh_function_generation_workflow_state_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_function_generation_workflow_state_updated_at
    ON public.function_generation_workflow_state;
CREATE TRIGGER trg_function_generation_workflow_state_updated_at
    BEFORE UPDATE ON public.function_generation_workflow_state
    FOR EACH ROW
    EXECUTE FUNCTION public.refresh_function_generation_workflow_state_updated_at();

DO $grant$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = 'role_omnibase_infra') THEN
        GRANT SELECT, INSERT, UPDATE ON TABLE public.function_generation_workflow_state TO role_omnibase_infra;

        IF NOT has_table_privilege('role_omnibase_infra', 'public.function_generation_workflow_state', 'SELECT')
            OR NOT has_table_privilege('role_omnibase_infra', 'public.function_generation_workflow_state', 'INSERT')
            OR NOT has_table_privilege('role_omnibase_infra', 'public.function_generation_workflow_state', 'UPDATE') THEN
            RAISE EXCEPTION 'role_omnibase_infra lacks SELECT, INSERT, UPDATE on public.function_generation_workflow_state';
        END IF;
    ELSE
        RAISE NOTICE 'role_omnibase_infra is absent on this lane so nothing is granted';
    END IF;
END
$grant$;
