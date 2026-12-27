-- OMN-28279: role_omnidash reads delegation_capability_code_jobs, which is FORCE row
-- level security (node_projection_delegation_capability_map/0004).
-- Target DB: omnidash_analytics (NODE_POSTGRES_DB)
-- Node: node_savings_estimation_compute (infra-owned; sorts after every
-- node_projection_* stream). A follow-up to 0003 (OMN-27960), which is applied
-- and therefore immutable. Same principal resolution, same SELECT-only rule.
-- Idempotency: GRANT is idempotent.

DO $$
DECLARE
  target_role text;
BEGIN
  SELECT rolname INTO target_role FROM pg_catalog.pg_roles WHERE rolname = 'role_omnidash';
  IF target_role IS NULL THEN
    target_role := current_user;
    RAISE NOTICE 'role_omnidash is not a role on this cluster; granting to %', target_role;
  END IF;

  IF target_role = 'role_omnidash' THEN
    GRANT USAGE ON SCHEMA public TO role_omnidash;
    IF to_regclass('public.delegation_capability_code_jobs') IS NOT NULL THEN GRANT SELECT ON public.delegation_capability_code_jobs TO role_omnidash; END IF;
  ELSE
    GRANT USAGE ON SCHEMA public TO CURRENT_USER;
    IF to_regclass('public.delegation_capability_code_jobs') IS NOT NULL THEN GRANT SELECT ON public.delegation_capability_code_jobs TO CURRENT_USER; END IF;
  END IF;

  IF to_regclass('public.delegation_capability_code_jobs') IS NOT NULL
     AND NOT EXISTS (
       SELECT 1 FROM information_schema.role_table_grants
       WHERE table_schema = 'public'
         AND table_name = 'delegation_capability_code_jobs'
         AND grantee = target_role
         AND privilege_type = 'SELECT'
     ) THEN
    RAISE EXCEPTION 'SELECT did not take for % on delegation_capability_code_jobs', target_role;
  END IF;
END
$$;
