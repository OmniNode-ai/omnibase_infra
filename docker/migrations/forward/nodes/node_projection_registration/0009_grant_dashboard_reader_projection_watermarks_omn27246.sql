-- OMN-27246: the dashboard reader grant on projection_watermarks, resolved per lane.
-- Target DB: omnidash_analytics (NODE_POSTGRES_DB)
-- Node: node_projection_registration
--
-- Supersedes node_projection_registration/0008_grant_role_omnidash_projection_watermarks.sql, which is fenced in
-- fenced-node-migrations.yaml from the same commit. That file grants to
-- role_omnidash by name. role_omnidash is created only by
-- docker/legacy-rds-fixture/cluster-seed.sql and derived per verify slot by
-- scripts/provision_db_slot.sh, so no cloud lane has it: on cloud dev
-- (cloud dev, 2026-12-10T18:27:47Z) the migrate Job died
-- BackoffLimitExceeded with `ERROR: role "role_omnidash" does not exist`, and
-- the Job connects as a principal with rolcreaterole false, so it cannot
-- create the role either. The grant the dashboard reader needs is the same on
-- both lanes; only the principal's NAME differs.
--
-- HOW THE PRINCIPAL IS RESOLVED. role_omnidash where it exists, otherwise the
-- role this migration itself connects as. The two sides of that fall-back are
-- the same principal by construction: on a compose lane the runtime's
-- omnidash_analytics DSN names role_omnidash (see the LANE-SCOPED FENCE
-- RELEASE block in run-forward-migrations.sh), and in cloud both the runtime's
-- DSN and this Job's NODE_DB_DSN are read from the one
-- OMNIDASH_ANALYTICS_DB_URL key of the onex-runtime-credentials secret, which
-- on cloud dev resolves to omnidash_dev (read live, 2026-12-10). So the file
-- needs no environment variable and no role map, and a lane that renames its
-- omnidash principal needs no edit here.
--
-- Only projection_watermarks is granted, and only the three verbs the watermark upsert uses. The assertion is
-- inside the block so it reads back the principal that was actually granted.
-- Idempotency: GRANT is idempotent.

DO $$
DECLARE
  target_role text;
  missing text;
BEGIN
  SELECT rolname INTO target_role FROM pg_catalog.pg_roles WHERE rolname = 'role_omnidash';
  IF target_role IS NULL THEN
    target_role := current_user;
    RAISE NOTICE 'role_omnidash is not a role on this cluster; granting to %', target_role;
  END IF;

  -- Static GRANTs on both branches: the gate cannot prove a dynamic target.
  IF target_role = 'role_omnidash' THEN
    GRANT USAGE ON SCHEMA omninode_internal TO role_omnidash;
    GRANT SELECT, INSERT, UPDATE ON omninode_internal.projection_watermarks TO role_omnidash;
  ELSE
    GRANT USAGE ON SCHEMA omninode_internal TO CURRENT_USER;
    GRANT SELECT, INSERT, UPDATE ON omninode_internal.projection_watermarks TO CURRENT_USER;
  END IF;

  SELECT string_agg(p.privilege, ', ' ORDER BY p.privilege) INTO missing
  FROM (VALUES ('SELECT'), ('INSERT'), ('UPDATE')) AS p(privilege)
  WHERE NOT EXISTS (
    SELECT 1 FROM information_schema.role_table_grants
    WHERE table_schema = 'omninode_internal'
      AND table_name = 'projection_watermarks'
      AND grantee = target_role
      AND privilege_type = p.privilege
  );
  IF missing IS NOT NULL THEN
    RAISE EXCEPTION
      'omninode_internal.projection_watermarks: % did not take for %', missing, target_role;
  END IF;
END
$$;
