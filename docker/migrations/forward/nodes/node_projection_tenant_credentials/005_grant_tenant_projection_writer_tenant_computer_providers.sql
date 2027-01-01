-- OMN-28737: the credentials writer's SELECT, INSERT and UPDATE on
-- public.tenant_computer_providers, which node migration 0012 creates.

SELECT 'tenant_projection_writer'::regrole;

DO $$
BEGIN
  IF to_regclass('public.tenant_computer_providers') IS NULL THEN
    RAISE EXCEPTION 'required writer relation public.tenant_computer_providers is absent';
  END IF;

  GRANT SELECT, INSERT, UPDATE ON public.tenant_computer_providers TO tenant_projection_writer;

  IF NOT has_table_privilege('tenant_projection_writer', 'public.tenant_computer_providers', 'SELECT') THEN
    RAISE EXCEPTION 'missing required tenant_projection_writer privilege SELECT on public.tenant_computer_providers';
  END IF;
  IF NOT has_table_privilege('tenant_projection_writer', 'public.tenant_computer_providers', 'INSERT') THEN
    RAISE EXCEPTION 'missing required tenant_projection_writer privilege INSERT on public.tenant_computer_providers';
  END IF;
  IF NOT has_table_privilege('tenant_projection_writer', 'public.tenant_computer_providers', 'UPDATE') THEN
    RAISE EXCEPTION 'missing required tenant_projection_writer privilege UPDATE on public.tenant_computer_providers';
  END IF;
END
$$;
