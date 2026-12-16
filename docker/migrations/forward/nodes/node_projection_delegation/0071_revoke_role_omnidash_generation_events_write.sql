-- =============================================================================
-- MIGRATION: revoke every write role_omnidash holds on public.generation_events
-- =============================================================================
-- Ticket: OMN-27016.
-- Ruling: Jonah, 2026-12-12, #omninode-engineering (the OMN-27016 dev thread):
--   role_omnidash should not keep write access to generation_events; the
--   dashboard only writes consumer_flow_windows and projection_watermarks, and
--   the runtime writers own the event tables.
--
-- WHAT IS WRONG
--   0027 in this directory grants role_omnidash SELECT, INSERT, UPDATE on
--   generation_events. It dates from when role_omnidash was the projection
--   writer. The writer is now the runtime (0035 grants omninode_runtime its own
--   SELECT, INSERT, UPDATE), so the dashboard login keeps a write it never uses.
--   On local and self-hosted lanes flat migration 096 also gives role_omnidash
--   DELETE on every table in schema public, generation_events included
--   (measured on a from-empty compose build, 2026-12-12). The ruling is no write
--   access, so INSERT, UPDATE, DELETE and TRUNCATE all go; only SELECT stays.
--
-- WHY THIS STREAM
--   0008 in this directory creates the table and 0027 grants the write, so the
--   node that owns the table carries the change to its ACL. 0027 is applied
--   history and is not edited.
--
-- CLASS
--   forward-only in config/migration_classes.yaml: REVOKE is on the class
--   checker's list of destructive statements
--   (scripts/validation/check_migration_class.py).
--
-- EXECUTING ROLE
--   A REVOKE run by a role that is neither the grantor nor the owner (nor a
--   member of the owner) removes nothing: Postgres only warns when the runner
--   holds some privilege on the table, and refuses with "permission denied"
--   when it holds none. So the file does not trust the REVOKE: the
--   post-condition below reads the table's own ACL
--   (aclexplode on pg_class.relacl; information_schema hides grants the session
--   is not part of). On a lane where the runner cannot remove the grant, the
--   file fails, the node loop stops and nothing is ledgered: the fail-closed
--   choice over ledgering a revoke that did not happen.
--
-- LANES
--   The cloud dev lane, read only at 2026-12-12T14:59Z: generation_events is
--   owned by omnidash_dev, the login the dev migrate job runs node migrations as,
--   and omnidash_dev granted role_omnidash its INSERT, SELECT and UPDATE;
--   role_omnidash is a member of no role, and it held no DELETE or TRUNCATE
--   there. So the dev runner can revoke it, and the extra two are no-ops.
--   No other lane was read. Where role_omnidash does not exist (compose lanes
--   without ROLE_OMNIDASH_PASSWORD, OMN-15351), the file warns and passes.
--   The paths are proved by
--   tests/integration/migrations/test_revoke_role_omnidash_generation_events_omn27016.py.
--
-- SELECT stays: the dashboard reads the table. No other role is touched.
--
-- Idempotent: revoking privileges that are absent is a no-op.
-- Rollback (manual, not recommended):
--   GRANT INSERT, UPDATE ON public.generation_events TO role_omnidash;
--   (and DELETE as well on a lane where 096 had granted it).

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = 'role_omnidash') THEN
    REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON public.generation_events FROM role_omnidash;
  ELSE
    RAISE WARNING 'role_omnidash role missing -- nothing to revoke on generation_events (OMN-27016)';
  END IF;
END;
$$;

-- Post-condition: division by zero while the table's ACL still gives
-- role_omnidash any write (INSERT, UPDATE, DELETE or TRUNCATE). With no
-- role_omnidash the subquery is NULL, no row matches and it passes.
SELECT 1 / (count(*) = 0)::int AS generation_events_role_omnidash_write_revoked_assertion
FROM pg_catalog.pg_class c
JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace,
     aclexplode(c.relacl) a
WHERE n.nspname = 'public'
  AND c.relname = 'generation_events'
  AND a.privilege_type IN ('INSERT', 'UPDATE', 'DELETE', 'TRUNCATE')
  AND a.grantee = (SELECT oid FROM pg_catalog.pg_roles WHERE rolname = 'role_omnidash');
