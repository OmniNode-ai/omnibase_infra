-- OMN-27145: the forward migration that carries the type-aware tenant_isolation
-- policy. 0002 is applied on the dev lane and its bytes are frozen at the
-- recorded checksum; re-applying 0002 after 0003 (tenant_id already UUID) fails
-- at its CREATE POLICY with `operator does not exist: uuid = text`, so the
-- rerun is this file, not 0002. 0005 restated the same policy and has not been
-- applied on dev; this is the ordinal that follows it.
--
-- A UUID column gets the ::uuid GUC cast (the shape 0003 and 0004 end in); a
-- TEXT column gets the uncast comparison 0002 declares. Any other type is
-- refused loudly. Idempotent: DROP then CREATE in one DO block so no commit
-- leaves public.capability_scores FORCE-RLS with no policy (OMN-17298); GRANT is
-- idempotent.
--
-- Policy and grant targets are written bare (capability_scores resolves to
-- public): the OMN-15361 SQL gate's tenant-relation allowance covers the bare
-- name, while a public.-qualified target needs an ownership declaration that
-- no manifest carries for this table. The string literals below stay qualified.

DO $$
DECLARE
    v_type TEXT;
BEGIN
    IF to_regclass('public.capability_scores') IS NULL THEN
        RAISE NOTICE
            'OMN-27064: public.capability_scores does not exist on this lane; '
            'nothing to restate';
        RETURN;
    END IF;

    SELECT atttypid::regtype::text INTO v_type
    FROM pg_catalog.pg_attribute
    WHERE attrelid = 'public.capability_scores'::regclass
      AND attname = 'tenant_id'
      AND NOT attisdropped;

    DROP POLICY IF EXISTS tenant_isolation ON capability_scores;
    IF v_type = 'uuid' THEN
        CREATE POLICY tenant_isolation ON capability_scores
          FOR ALL
          USING (tenant_id = current_setting('app.tenant_id', true)::uuid)
          WITH CHECK (tenant_id = current_setting('app.tenant_id', true)::uuid);
    ELSIF v_type = 'text' THEN
        CREATE POLICY tenant_isolation ON capability_scores
          FOR ALL
          USING (tenant_id = current_setting('app.tenant_id', true))
          WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
    ELSE
        RAISE EXCEPTION
            'OMN-27064: public.capability_scores.tenant_id has unexpected type %, '
            'expected text or uuid -- operator schema ruling required', v_type;
    END IF;

    -- OMN-14894 ratchet: a file that (re)creates this policy grants
    -- app_dashboard SELECT in the same file.
    GRANT SELECT ON capability_scores TO app_dashboard;
END$$;
