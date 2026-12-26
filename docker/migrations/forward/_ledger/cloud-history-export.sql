-- SPDX-FileCopyrightText: 2026 OmniNode.ai Inc.
-- SPDX-License-Identifier: MIT
--
-- Read-only export of the historical cloud applied set, run by
-- import_cloud_history() in scripts/run-forward-migrations.sh. The runner opens
-- the transaction and loads onex_cloud_migration_alias before this file.
DO $cloud_history_export$
DECLARE
  schema_columns TEXT;
  log_columns TEXT;
  -- OMN-18553: the two alias refusals below used to name nothing, so finding
  -- out WHICH rows they refused meant probing the live database by hand. These
  -- carry the offending names into the message instead.
  unresolved_aliases TEXT;
  unimportable_aliases TEXT;
BEGIN
  SELECT coalesce(string_agg(column_name, ',' ORDER BY column_name), '')
  INTO schema_columns
  FROM information_schema.columns
  WHERE table_schema = 'public' AND table_name = 'schema_migrations';
  SELECT coalesce(string_agg(column_name, ',' ORDER BY column_name), '')
  INTO log_columns
  FROM information_schema.columns
  WHERE table_schema = 'public' AND table_name = 'migrations_log';

  IF schema_columns = '' THEN
    IF log_columns <> '' THEN
      RAISE EXCEPTION
        'cloud migrations_log is audit-only: applied-set ledger is absent';
    END IF;
    RETURN;
  END IF;
  IF schema_columns <> 'applied_at,checksum,version' OR EXISTS (
    SELECT 1
    FROM information_schema.columns
    WHERE table_schema = 'public' AND table_name = 'schema_migrations'
      AND (
        (column_name = 'version'
          AND (udt_name <> 'text' OR is_nullable <> 'NO'))
        OR (column_name = 'checksum' AND udt_name <> 'text')
        OR (column_name = 'applied_at'
          AND (udt_name <> 'timestamptz' OR is_nullable <> 'NO'))
      )
  ) THEN
    RAISE EXCEPTION
      'unknown cloud applied-set ledger shape: public.schema_migrations (%)',
      schema_columns;
  END IF;

  IF log_columns <> '' AND (
    NOT ('migration_name' = ANY (string_to_array(log_columns, ',')))
    OR NOT ('direction' = ANY (string_to_array(log_columns, ',')))
    OR NOT ('executed_at' = ANY (string_to_array(log_columns, ',')))
    OR EXISTS (
      SELECT 1
      FROM information_schema.columns
      WHERE table_schema = 'public' AND table_name = 'migrations_log'
        AND (
          (column_name IN ('migration_name', 'direction')
            AND (udt_name <> 'text' OR is_nullable <> 'NO'))
          OR (column_name = 'executed_at'
            AND (udt_name <> 'timestamptz' OR is_nullable <> 'NO'))
        )
    )
  ) THEN
    RAISE EXCEPTION
      'unknown cloud audit ledger shape: public.migrations_log (%)', log_columns;
  END IF;

  IF log_columns = '' THEN
    INSERT INTO onex_cloud_migration_export
    SELECT
      'omninode-cloud',
      'service:onex_api',
      'legacy_unclassified',
      applied.version,
      CASE
        WHEN applied.checksum ~ '^[0-9a-f]{64}$' THEN applied.checksum
        ELSE encode(sha256(convert_to(
          'omninode-cloud|legacy_unclassified|' || applied.version || '|' ||
          coalesce(applied.checksum, '<NULL>'), 'UTF8'
        )), 'hex')
      END,
      CASE
        WHEN applied.checksum ~ '^[0-9a-f]{64}$' THEN 'content_sha256'
        ELSE 'legacy_attestation'
      END,
      applied.applied_at,
      format(
        'legacy:%s:public.schema_migrations:version:%s:raw-checksum=%s',
        current_database(), applied.version, coalesce(applied.checksum, '<NULL>')
      )
    FROM public.schema_migrations applied
    ORDER BY applied.version;
    RETURN;
  END IF;

  IF EXISTS (
    SELECT 1 FROM public.migrations_log
    WHERE direction IS NULL OR direction NOT IN ('forward', 'rollback')
  ) THEN
    RAISE EXCEPTION 'unknown cloud migrations_log direction';
  END IF;
  SELECT string_agg(DISTINCT log.migration_name, ', ' ORDER BY log.migration_name)
    INTO unresolved_aliases
    FROM public.migrations_log log
    LEFT JOIN onex_cloud_migration_alias alias
      ON alias.migration_name = log.migration_name
   WHERE alias.migration_name IS NULL;
  IF unresolved_aliases IS NOT NULL THEN
    RAISE EXCEPTION
      'unknown cloud migrations_log alias: %. Declare each in docker/migrations/forward/_ledger/cloud-migration-aliases.tsv as "<name>	ab<runner_version>.sql" (OMN-18553)',
      unresolved_aliases;
  END IF;
  SELECT string_agg(DISTINCT log.migration_name, ', ' ORDER BY log.migration_name)
    INTO unimportable_aliases
    FROM public.migrations_log log
    JOIN onex_cloud_migration_alias alias
      ON alias.migration_name = log.migration_name
    LEFT JOIN public.schema_migrations applied
      ON applied.version = alias.runner_version
   WHERE applied.version IS NULL;
  IF unimportable_aliases IS NOT NULL THEN
    RAISE EXCEPTION
      'cloud migrations_log is audit-only: log-only alias cannot be imported as applied: % (OMN-18553)',
      unimportable_aliases;
  END IF;

  INSERT INTO onex_cloud_migration_export
  SELECT
    'omninode-cloud',
    'service:onex_api',
    'legacy_unclassified',
    applied.version,
    CASE
      WHEN applied.checksum ~ '^[0-9a-f]{64}$' THEN applied.checksum
      ELSE encode(sha256(convert_to(
        'omninode-cloud|legacy_unclassified|' || applied.version || '|' ||
        coalesce(applied.checksum, '<NULL>'), 'UTF8'
      )), 'hex')
    END,
    CASE
      WHEN applied.checksum ~ '^[0-9a-f]{64}$' THEN 'content_sha256'
      ELSE 'legacy_attestation'
    END,
    applied.applied_at,
    format(
      'legacy:%s:public.schema_migrations:version:%s:raw-checksum=%s%s',
      current_database(), applied.version, coalesce(applied.checksum, '<NULL>'),
      CASE WHEN bool_or(log.migration_name IS NOT NULL)
        THEN ';migrations_log:' || max(log.migration_name)
        ELSE ''
      END
    )
  FROM public.schema_migrations applied
  LEFT JOIN onex_cloud_migration_alias alias
    ON alias.runner_version = applied.version
  LEFT JOIN public.migrations_log log
    ON log.migration_name = alias.migration_name
  GROUP BY applied.version, applied.checksum, applied.applied_at
  ORDER BY applied.version;
END
$cloud_history_export$;

COPY onex_cloud_migration_export TO STDOUT WITH (FORMAT csv);
COMMIT;
