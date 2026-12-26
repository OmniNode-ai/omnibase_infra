-- OMN-28369: omninode_runtime grants for omninode_internal.required_contexts.
-- Target DB: omnidash_analytics (NODE_POSTGRES_DB)
-- Node: node_projection_required_contexts
--
-- SELECT/INSERT/UPDATE is the write set of a projection writer that upserts one
-- row per (repo, branch). No DELETE. projection_cursor is BIGSERIAL, so every
-- INSERT also needs USAGE on its sequence, which the schema's default table
-- privileges do not reach. GRANT is idempotent; re-running is a no-op.

GRANT USAGE ON SCHEMA omninode_internal TO omninode_runtime;

GRANT SELECT, INSERT, UPDATE
    ON omninode_internal.required_contexts
    TO omninode_runtime;

GRANT USAGE ON SEQUENCE omninode_internal.required_contexts_projection_cursor_seq TO omninode_runtime;

SELECT 1 / (count(DISTINCT privilege_type) = 3)::int AS required_contexts_table_grant_assertion
FROM information_schema.role_table_grants
WHERE table_schema = 'omninode_internal'
  AND table_name = 'required_contexts'
  AND grantee = 'omninode_runtime'
  AND privilege_type IN ('SELECT', 'INSERT', 'UPDATE');

SELECT 1 / count(*) AS required_contexts_sequence_usage_assertion
WHERE has_sequence_privilege(
          'omninode_runtime',
          'omninode_internal.required_contexts_projection_cursor_seq',
          'USAGE'
      );
