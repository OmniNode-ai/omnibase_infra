-- SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
-- SPDX-License-Identifier: MIT
--
-- gateway_workflows terminal token split on the runtime plane (OMN-27952).
--
-- The workflow gateway's admit() and status reads select terminal_prompt_tokens and
-- terminal_completion_tokens (omnimarket node_workflow_gateway_effect, store_postgres.py
-- _SQL_FETCH_ROW_COLUMNS); the cloud database migration
-- 20261215_gateway_workflows_terminal_token_split.sql (OMN-27632) adds them, with terminal_cost_usd,
-- to the cloud table. Nothing carries that migration
-- to a lab lane that mounts the gateway on omninode_cloud: tenant_identity_schema.sql creates
-- gateway_workflows only where absent and never alters a table that is there, and the deploy agent's
-- cloud corpus one-shots run on the dev lane only. On the stability lane the missing columns made
-- every POST /v1/workflows answer 500 (asyncpg UndefinedColumnError: column
-- "terminal_prompt_tokens" does not exist) and turned the C16 receipt identity probe red.
--
-- Applied by tenant_identity_gateway_lane.sql (lab) and cloud/apply_cloud_database.sql, after
-- tenant_api_keys_expiry.sql and before tenant_identity_schema_readback.sql, which declares the
-- three columns. Like the expiry seam this is the only place that adds them: the create step builds
-- gateway_workflows without them, so a fresh volume and a warm one end identical.
--
-- The columns are nullable and not defaulted, as in the cloud migration: NULL means the row was
-- written before the columns existed or the terminal carried no figure. No row is rewritten.
--
-- GATES (a named skip, never a failure, so a run started with ON_ERROR_STOP=1 survives):
-- database omninode_cloud absent, or table public.gateway_workflows absent in it.

-- OMN-26712: the database this seam targets is the psql variable cloud_database. The lab
-- runner never sets it, so it defaults to the lab name; the cloud apply entry
-- (cloud/apply_cloud_database.sql) sets it from its settings before including this file.
\if :{?cloud_database}
\else
  \set cloud_database omninode_cloud
\endif

SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_database WHERE datname = :'cloud_database') AS db_present
\gset

\if :db_present
  \connect :"cloud_database"

  SELECT to_regclass('public.gateway_workflows') IS NOT NULL AS table_present
  \gset

  \if :table_present
    ALTER TABLE public.gateway_workflows
      ADD COLUMN IF NOT EXISTS terminal_prompt_tokens integer NULL,
      ADD COLUMN IF NOT EXISTS terminal_completion_tokens integer NULL,
      ADD COLUMN IF NOT EXISTS terminal_cost_usd numeric(14, 6) NULL;

    -- Read them back: each column must exist, be nullable and carry the declared type, or the run fails.
    DO $token_split_readback$
    DECLARE
      col record;
      found_type text;
      found_nullable text;
    BEGIN
      FOR col IN
        SELECT * FROM (VALUES
          ('terminal_prompt_tokens', 'integer'),
          ('terminal_completion_tokens', 'integer'),
          ('terminal_cost_usd', 'numeric')
        ) AS declared(name, data_type)
      LOOP
        found_type := (
          SELECT c.data_type FROM information_schema.columns AS c
           WHERE c.table_schema = 'public' AND c.table_name = 'gateway_workflows'
             AND c.column_name = col.name);
        found_nullable := (
          SELECT c.is_nullable FROM information_schema.columns AS c
           WHERE c.table_schema = 'public' AND c.table_name = 'gateway_workflows'
             AND c.column_name = col.name);
        IF found_type IS NULL THEN
          RAISE EXCEPTION 'gateway_workflows.% is missing after the token split seam ran', col.name;
        END IF;
        IF found_nullable <> 'YES' OR found_type <> col.data_type THEN
          RAISE EXCEPTION 'gateway_workflows.% must be nullable % (found % nullable=%)',
            col.name, col.data_type, found_type, found_nullable;
        END IF;
      END LOOP;
    END
    $token_split_readback$;
    \echo [forward-migration]   ok    gateway_workflows terminal token split columns present
  \else
    \echo [forward-migration]   skip  gateway_workflows terminal token split (table public.gateway_workflows absent in omninode_cloud on this lane)
  \endif
\else
  \echo [forward-migration]   skip  gateway_workflows terminal token split (database omninode_cloud absent on this lane)
\endif
