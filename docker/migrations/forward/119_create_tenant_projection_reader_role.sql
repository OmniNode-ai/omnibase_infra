-- SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
-- SPDX-License-Identifier: MIT
-- =============================================================================
-- MIGRATION 119: create the tenant_projection_reader role (OMN-28185)
-- =============================================================================
-- The staging and production topologies bind tenant-table reads to this login,
-- which may SELECT and not write. Its SELECT grants ride the node loop
-- (node_wiring_report_ratchet_compute/0001). No credential material here: LOGIN
-- and password are attached at the provisioning seam.
--
-- Same disposition as migration 103 (OMN-17301): where the executing role cannot
-- create roles (the managed lane), the role is provisioned first at that seam
-- and this file is then a no-op. It fails, and is not recorded, when the role
-- is absent and cannot be created, or carries a privilege that bypasses RLS.
-- Rollback: rollback/rollback_119_create_tenant_projection_reader_role.sql
-- =============================================================================

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = 'tenant_projection_reader') THEN
    BEGIN
      CREATE ROLE tenant_projection_reader WITH NOLOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE NOREPLICATION;
    EXCEPTION
      WHEN duplicate_object OR unique_violation THEN
        NULL;
      WHEN insufficient_privilege THEN
        RAISE EXCEPTION USING
          ERRCODE = 'insufficient_privilege',
          MESSAGE = format(
            'tenant_projection_reader does not exist on this cluster and the '
            'executing role %I cannot create it.', current_user),
          HINT =
            'Provision the role once at the seam that holds CREATEROLE '
            '(omninode_infra scripts/provision-cluster-roles.sh), then re-run. '
            'Ticket: OMN-28185.';
    END;
  END IF;

  IF EXISTS (
    SELECT 1 FROM pg_catalog.pg_roles
     WHERE rolname = 'tenant_projection_reader'
       AND (rolsuper OR rolbypassrls OR rolreplication OR rolcreatedb OR rolcreaterole)
  ) THEN
    RAISE EXCEPTION
      'tenant_projection_reader carries an elevated role attribute; correct it at the provisioning seam (OMN-28185)';
  END IF;
END
$$;

SELECT 'tenant_projection_reader'::regrole;

GRANT CONNECT ON DATABASE omnidash_analytics TO tenant_projection_reader;
