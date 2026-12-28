#!/bin/sh
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# run-forward-migrations.sh — Apply omnibase_infra forward migrations on warm Postgres volumes
#
# Tracks service-owned flat migrations in public.schema_migrations and
# application/node migrations in platform_catalog.schema_migrations. Applies
# pending files from /migrations/forward in sorted order. Safe to run on
# both fresh volumes (no-op for files already applied via docker-entrypoint-initdb.d)
# and warm volumes (applies any new files not yet recorded).
#
# This script is run by the forward-migration compose service before migration-gate
# checks the sentinel flag. It replaces the docker-entrypoint-initdb.d-only
# mechanism for keeping warm Postgres volumes up-to-date with new migrations.
#
# Ticket: OMN-4175 (Forward migration runner for warm Postgres volumes)
# Ticket: OMN-13062 (migration-gate vacuity fix — retro A-10)
#
# ---------------------------------------------------------------------------
# Sentinel discipline (OMN-13062)
# ---------------------------------------------------------------------------
# migrations_complete is cleared to FALSE at the start of every runner
# invocation and set to TRUE only as the FINAL act after all infra and
# node migrations apply without error. Any nonzero exit from any migration
# leaves the flag FALSE, making the migration-gate healthcheck UNHEALTHY.
#
# The committed per-migration skip-manifest is the SOLE escape for migrations
# that must be intentionally skipped:
#   docker/migrations/skip-manifest.yaml
# Format:
#   skipped_migrations:
#     - id: "docker/NNN_name.sql"
#       reason: "..."
#       ticket: "OMN-XXXX"
# The runner reads this at startup; a listed migration_id is treated as
# already-applied without executing the SQL. New entries must be committed
# in the same PR that deems the migration unrunnable.
#
# ---------------------------------------------------------------------------
# Node-owned migration auto-discovery (OMN-12559)
# ---------------------------------------------------------------------------
# omnimarket projection nodes ship SQL under
# src/omnimarket/nodes/<node>/migrations/*.sql. Those files are vendored into
# this repo under ${MIGRATIONS_DIR}/nodes/<node>/ (kept in sync by
# scripts/sync-node-migrations.sh) so a clean clone reproduces the views with
# NO manual copy and NO manual renumber.
#
# Each node migration is tracked under a NAMESPACED migration_id of the form
#   node:<node>:<filename>
# This is a separate identity space from the flat infra sequence
# (tracked as docker/<filename>). Because the namespace is distinct, a node
# migration numbered e.g. 076 NEVER collides with infra's flat 076 file —
# the renumber-as-operational-pattern is eliminated.
#
# ---------------------------------------------------------------------------
# Operator fence for node migrations (OMN-15336 — parity with the k8s runner)
# ---------------------------------------------------------------------------
# The node-migration id space above is SHARED with omninode_infra's k8s Job
# runner (k8s/migrations/omnibase-infra-migrate.yaml): both walk the same
# vendored nodes/<node>/*.sql tree and both mint the id
# node:<node>:<filename>. Until OMN-15336 only the k8s runner carried the
# operator fence, so the two sanctioned paths disagreed about what is gated and
# every compose lane applied the gated migrations unattended. See
# FENCED_NODE_MIGRATION_IDS below for the semantics and the seam.
#
# Environment:
#   POSTGRES_USER     (default: postgres)
#   POSTGRES_PASSWORD (required)
#   POSTGRES_HOST     (default: postgres)
#   POSTGRES_PORT     (default: 5432)
#   POSTGRES_DB       (default: omnibase_infra)
#   MIGRATIONS_DIR    (default: /migrations/forward)
#   NODE_MIGRATIONS_DIR (default: ${MIGRATIONS_DIR}/nodes)
#   NODE_POSTGRES_DB  (default: POSTGRES_DB; compose sets omnidash_analytics)
#   PG_WAIT_RETRIES   (default: 30 — number of 2s waits for postgres ready)
#   FORWARD_MIGRATION_LOCK_ID      (default: 100010 — advisory lock id, OMN-15291)
#   MIGRATION_LOCK_WAIT_SECONDS    (default: 300 — bounded wait for that lock)
#   OMNINODE_RUNTIME_PASSWORD (default: unset = skip, OMN-16993). Credential for
#     the topology-governed omninode_runtime principal, re-asserted on warm
#     volumes by section 0 below. Same empty-means-skip contract as the postgres
#     service's ROLE_* vars: an unprovisioned lane must get no role rather than a
#     half-configured one. Must be hex (openssl rand -hex 32) when set.
#   TENANT_PROJECTION_WRITER_PASSWORD (default: unset = skip, OMN-15425).
#     Credential for the topology-governed tenant_projection_writer principal,
#     re-asserted on warm volumes by section 0 below under the same contract.
#   ONEX_MIGRATION_LANE (default: unset = FULL operator fence, OMN-15379).
#     Lane indicator for the lane-scoped fence release. The ONLY recognised
#     value is `dev` (the lab compose lane); unset or unknown means every fenced
#     node migration is skipped. Set by docker/docker-compose.dev-lane.yml,
#     which only the dev/lab project loads — deliberately NOT set in
#     docker-compose.infra.yml, which every lane overlay merges. See the
#     LANE-SCOPED FENCE RELEASE block below.
#   ONEX_MIGRATION_GATEWAY_LANE (default: unset = the gateway identity schema is skipped, OMN-26121).
#     Lane indicator for the tenant identity schema seams under docker/migrations/seams/.
#     Recognised values are `dev` and `stability_test`, the two lanes that mount the gateway
#     on omninode_cloud; unset or unknown skips them by name. It is read by
#     tenant_identity_gateway_lane.sql (psql \getenv), which gateway_runtime_grants.sql
#     includes first, so the create step, the expiry seam and the readback run before the
#     grants, inside the slot-guarded grant seam and never under a slot. Set in
#     docker-compose.dev-lane.yml and the stability lane overlay only, never in
#     docker-compose.infra.yml, the catalog or the collaborator lane (its cloud one-shot
#     runs after this runner).

set -e

PGUSER="${POSTGRES_USER:-postgres}"
PGHOST="${POSTGRES_HOST:-postgres}"
PGPORT="${POSTGRES_PORT:-5432}"
PGDB="${POSTGRES_DB:-omnibase_infra}"
MIGRATIONS_DIR="${MIGRATIONS_DIR:-/migrations/forward}"
NODE_MIGRATIONS_DIR="${NODE_MIGRATIONS_DIR:-${MIGRATIONS_DIR}/nodes}"
NODE_PGDB="${NODE_POSTGRES_DB:-${PGDB}}"

# ---- BEGIN pre-PR verify slot fence (OMN-18892) ----
# A pre-PR verify slot reuses the dev lane's Postgres SERVER (epic OMN-18888).
# THIS script is the seam a slot actually reaches, and the plan named the other
# one: Postgres runs 000_create_multiple_databases.sh from
# /docker-entrypoint-initdb.d only when the data directory is EMPTY, and a slot
# shares a warm volume. This runner executes on every compose up.
#
# WHAT WOULD GO WRONG WITHOUT THIS BLOCK
# ---------------------------------------
# Three seams below (sections 0, 3b and the corpus-applier seam) end in an
# UNCONDITIONAL `ALTER ROLE <literal> WITH LOGIN PASSWORD` on their existing-role
# branch. Roles are CLUSTER-WIDE objects bound to fixed names by those maps, so a
# slot running this script with its own credentials in the environment would
# rewrite the DEV LANE's role passwords for the whole cluster. The dev lane's
# containers hold the old values in their environment and would begin failing
# authentication at their next reconnect. Suffixing the DATABASE names alone does
# not help, because none of those statements names a database.
#
# WHAT THIS BLOCK DOES, AND WHAT IT DELIBERATELY DOES NOT
# --------------------------------------------------------
# With ONEX_DB_SLOT set, the runner targets the slot's own suffixed databases and
# SKIPS every role-provisioning seam outright. It does not fence them, suffix
# them or re-point them: role provisioning belongs to scripts/provision_db_slot.sh,
# which runs as the superuser, mints only suffixed principals, and refuses to
# alter a role that is not a member of the slot's own group role. Removing the
# whole class of role mutation from this runner's slot path is strictly safer
# than making each of its four seams individually slot-aware, and it leaves a
# single owner for cluster-wide objects.
#
# Each skip is LOGGED BY NAME. A silently skipped provisioning seam and a seam
# that ran are indistinguishable from the exit status, and telling those apart is
# the reason the log line exists.
#
# UNSET IS BYTE-IDENTICAL. Every lane running today sets nothing and takes the
# path it takes now; the whole block is inert. Pinned by
# tests/unit/infra/test_db_slot_provisioner_omn18892.py.
ONEX_DB_SLOT="${ONEX_DB_SLOT:-}"
SLOT_ACTIVE=0
if [ -n "$ONEX_DB_SLOT" ]; then
  # Same grammar as the provisioner, and fail-closed for the same reason: a typo
  # would otherwise point the runner at a differently-fenced database set, which
  # reads exactly like isolation working.
  if ! printf '%s' "$ONEX_DB_SLOT" | grep -Eq '^[a-z][a-z0-9]{0,11}$'; then
    echo "[forward-migration] slot_fence_refusal: ONEX_DB_SLOT '${ONEX_DB_SLOT}' is malformed (expected ^[a-z][a-z0-9]{0,11}\$)" >&2
    exit 3
  fi
  if [ "$PGUSER" != "role_omnibase_${ONEX_DB_SLOT}" ]; then
    echo "[forward-migration] slot_fence_refusal: a slot migration must authenticate as role_omnibase_${ONEX_DB_SLOT}, never a shared principal" >&2
    exit 4
  fi
  SLOT_ACTIVE=1
  PGDB="${PGDB}_${ONEX_DB_SLOT}"
  NODE_PGDB="${NODE_PGDB}_${ONEX_DB_SLOT}"
  echo "[forward-migration] pre-PR verify slot '${ONEX_DB_SLOT}' active: targeting ${PGDB} / ${NODE_PGDB}"
fi

# Asserts a name is inside the slot's fence before any statement naming it is
# issued. Inert when no slot is active.
slot_fence_assert() {
  _sfa_name="$1"
  _sfa_what="$2"
  [ "$SLOT_ACTIVE" -eq 1 ] || return 0
  case "$_sfa_name" in
    *"_${ONEX_DB_SLOT}") ;;
    *)
      echo "[forward-migration] slot_fence_refusal: ${_sfa_what} '${_sfa_name}' does not carry the slot suffix '_${ONEX_DB_SLOT}' — refusing to issue any statement naming it" >&2
      exit 4
      ;;
  esac
}

# Names a role-provisioning seam this runner is NOT running under a slot, so the
# skip is an observation rather than an absence.
slot_skip_role_seam() {
  echo "[forward-migration]   slot '${ONEX_DB_SLOT}': SKIPPING role seam '$1' — cluster-wide role provisioning belongs to scripts/provision_db_slot.sh"
}

# ---- BEGIN slot \connect rewrite (OMN-18893) ----
# Prints the path psql must apply for one migration file. Outside a slot that
# is the file itself. Under a slot, a file that names a database literally is
# copied with each such name rewritten to `<db>_<slot>`, and the COPY is
# printed. Two literal forms occur in the corpus and both are rewritten:
#
#   a psql `\connect <db>` / `\c <db>` line, which switches the session;
#   `ON DATABASE <db>` in a statement, as in `GRANT CONNECT ON DATABASE <db>`,
#   including inside an EXECUTE string.
#
# Suffixing PGDB and NODE_PGDB is not enough on its own, and this was measured
# rather than reasoned. The first slot boot (2026-09-24, omnibase_infra#3944)
# printed `targeting omnibase_infra_prepr1 / omnidash_analytics_prepr1` and
# then applied the post-`\connect` bodies of forward 083, 096, 097, 098 and 099
# to the DEV lane's own omnidash_analytics as the superuser, because a
# `\connect` inside a file overrides the -d the runner passed. With only the
# `\connect` form confined, the second boot showed the other one: 097 granted
# CONNECT on the dev database by name, then asserted that CONNECT on the slot's
# database and failed. Every name in the copy goes through slot_fence_assert,
# and a form this cannot rewrite (a `\connect` with a user, host or variable, a
# quoted or lower-case `on database`) is refused, since a form that cannot be
# confined is a form that reaches a database outside the fence.
#
# THE PRINCIPALS, TOO (OMN-19404). Confining the database names alone left the
# GRANTEES pointing at the dev lane: forward 099 then ran `GRANT CONNECT ON
# DATABASE omnidash_analytics_prepr1 TO omninode_runtime`, which hands the DEV
# principal the slot's database and the slot's own omninode_runtime_prepr1
# nothing. The fourth slot boot died on exactly that: `permission denied for
# database omnidash_analytics_prepr1`. And 096 and 103 ran `ALTER ROLE` on the
# dev lane's role_omnidash and tenant_projection_writer from a slot's run. So
# every identifier token that is a principal provision_db_slot.sh mints a slot
# twin for is rewritten to that twin, wherever it appears in a statement: a
# grantee, a CREATE/ALTER ROLE target, a policy's role list, a SET ROLE, and
# the role argument of an assertion, which then asserts on the slot principal
# instead of passing on the dev lane's state. A whole token only, so a longer
# identifier that merely starts with a role name is never touched. Roles the
# provisioner does not mint (app_dashboard, role_omniweb) are left as written;
# a slot has no principal of that name to point them at.
#
# An assertion that names the database as a STRING, `datname = '<db>'` or the
# database argument of has_database_privilege, is rewritten with it. Leaving it
# would assert the slot principal's CONNECT on the dev database, which is now
# false by design and would fail the file. A quoted database name anywhere else
# is data (`owner_service = 'omnibase_infra'`) and is never touched.
#
# SLOT_MANAGED_ROLES mirrors the roles scripts/provision_db_slot.sh derives,
# SERVICE_DB_MAP's roles and LOGIN_ONLY_ROLES, and is pinned equal to them by
# tests/unit/infra/test_forward_migration_slot_role_confinement.py.
SLOT_MANAGED_ROLES="role_omnibase role_omniintelligence role_omniclaude role_omnimemory role_omninode role_omnidash omninode_runtime tenant_projection_writer chain_canary_reader gateway_runtime"

# The caller runs this in a command substitution, so a refusal is signalled by
# exit status and the caller must stop on it; the copy is the caller's to
# remove.
slot_migration_file() {
  _smf_src="$1"
  _smf_roles_ere="$(printf '%s' "$SLOT_MANAGED_ROLES" | tr ' ' '|')"
  if [ "$SLOT_ACTIVE" -ne 1 ] \
     || ! grep -Eiq "^[[:space:]]*\\\\(connect|c)([[:space:]]|\$)|on[[:space:]]+database[[:space:]]|datname|has_database_privilege|(^|[^A-Za-z0-9_])(${_smf_roles_ere})([^A-Za-z0-9_]|\$)" "$_smf_src"; then
    printf '%s\n' "$_smf_src"
    return 0
  fi
  _smf_out="$(mktemp "${TMPDIR:-/tmp}/slot-migration.XXXXXX")" || return 1
  if ! awk -v slot="$ONEX_DB_SLOT" -v roles="$SLOT_MANAGED_ROLES" -v q="'" '
      # Every token of s that is a managed role gains the slot suffix. The token
      # class includes digits and upper case so matching is maximal-munch: a
      # longer identifier is one token and never compares equal to a role.
      function suffix_roles(s,    out, tok) {
        out = ""
        while (match(s, /[A-Za-z0-9_]+/)) {
          tok = substr(s, RSTART, RLENGTH)
          out = out substr(s, 1, RSTART - 1)
          if (tok in role) tok = tok "_" slot
          out = out tok
          s = substr(s, RSTART + RLENGTH)
        }
        return out s
      }
      # The quoted database name ending each match of re gains the suffix,
      # inside its quotes.
      function suffix_quoted_db(s, re,    out) {
        out = ""
        while (match(s, re)) {
          out = out substr(s, 1, RSTART + RLENGTH - 2) "_" slot q
          s = substr(s, RSTART + RLENGTH)
        }
        return out s
      }
      BEGIN { n = split(roles, r, " "); for (i = 1; i <= n; i++) role[r[i]] = 1 }
      /^[[:space:]]*\\(connect|c)([[:space:]]|$)/ {
        if (NF != 2 || $2 !~ /^[a-z_][a-z0-9_]*$/) {
          printf "[forward-migration] slot_fence_refusal: %s line %d: `%s` is not a bare database-name \\connect and cannot be confined to the slot\n", FILENAME, FNR, $0 > "/dev/stderr"
          bad = 1
          next
        }
        print $1 " " $2 "_" slot
        next
      }
      /^[[:space:]]*--/ { print; next }
      {
        line = $0
        out = ""
        while (match(line, /ON DATABASE [a-z_][a-z0-9_]*/)) {
          out = out substr(line, 1, RSTART + RLENGTH - 1) "_" slot
          line = substr(line, RSTART + RLENGTH)
        }
        line = out line
        line = suffix_quoted_db(line, "datname[ \t]*=[ \t]*" q "[a-z_][a-z0-9_]*" q)
        line = suffix_quoted_db(line, "has_database_privilege[(][^,()]*,[ \t]*" q "[a-z_][a-z0-9_]*" q)
        print suffix_roles(line)
      }
      END { exit bad }
    ' "$_smf_src" > "$_smf_out"; then
    rm -f "$_smf_out"
    return 4
  fi
  if ! awk -v q="'" '
      BEGIN { lit = "(datname[ \t]*=[ \t]*|has_database_privilege[(][^,()]*,[ \t]*)" q "[^" q "]*" q }
      /^[[:space:]]*\\(connect|c)[[:space:]]/ { print $2; next }
      /^[[:space:]]*--/ { next }
      {
        line = tolower($0)
        while (match(line, /on[ \t]+database[ \t]+[^ \t;]+/)) {
          n = split(substr(line, RSTART, RLENGTH), parts, /[ \t]+/)
          print parts[n]
          line = substr(line, RSTART + RLENGTH)
        }
        line = tolower($0)
        while (match(line, lit)) {
          n = split(substr(line, RSTART, RLENGTH), parts, q)
          print parts[n - 1]
          line = substr(line, RSTART + RLENGTH)
        }
      }
    ' "$_smf_out" \
       | while IFS= read -r _smf_db; do
           ( slot_fence_assert "$_smf_db" "database named in $(basename "$_smf_src")" ) || exit 4
         done; then
    rm -f "$_smf_out"
    return 4
  fi
  # printf, not echo: a POSIX sh echo reads the backslash-c in the text as
  # "stop output here" and truncates the line.
  printf '%s\n' "[forward-migration]   slot '${ONEX_DB_SLOT}': confined the database and principal name(s) in $(basename "$_smf_src") to the slot" >&2
  printf '%s\n' "$_smf_out"
}
# ---- END slot \connect rewrite (OMN-18893) ----

# ---- BEGIN slot migration connections (OMN-18892) ----
# Every psql call uses the database's existing slot principal. The overlay
# supplies only slot credentials; branch SQL never receives the shared admin
# password and cannot regain it with RESET ROLE or a psql reconnect.
slot_migration_connection() {
  _smc_db="$1"
  case "$_smc_db" in
    "omnibase_infra_${ONEX_DB_SLOT}")
      _smc_user="role_omnibase_${ONEX_DB_SLOT}"
      _smc_password="${POSTGRES_PASSWORD:-}"
      ;;
    "omnidash_analytics_${ONEX_DB_SLOT}")
      _smc_user="role_omnidash_${ONEX_DB_SLOT}"
      _smc_password="${ROLE_OMNIDASH_PASSWORD:-}"
      ;;
    "omninode_cloud_${ONEX_DB_SLOT}")
      _smc_user="role_omninode_${ONEX_DB_SLOT}"
      _smc_password="${ROLE_OMNINODE_PASSWORD:-}"
      ;;
    *)
      echo "[forward-migration] slot_fence_refusal: migration connection outside the slot's database set: ${_smc_db}" >&2
      return 4
      ;;
  esac
  if [ -z "$_smc_password" ]; then
    echo "[forward-migration] slot_fence_refusal: missing credential for ${_smc_user}" >&2
    return 4
  fi
}

slot_psql() {
  _sp_db=""
  _sp_previous=""
  for _sp_arg in "$@"; do
    [ "$_sp_previous" != "-d" ] || _sp_db="$_sp_arg"
    _sp_previous="$_sp_arg"
  done
  slot_migration_connection "$_sp_db" || return 4
  PGPASSWORD="$_smc_password" command psql "$@" -U "$_smc_user"
}

slot_verify_migration_identity() {
  _svmi_db="$1"
  slot_migration_connection "$_svmi_db" || return 4
  _svmi_safe="$(slot_psql -X -qAt -h "$PGHOST" -p "$PGPORT" -d "$_svmi_db" \
    -v ON_ERROR_STOP=1 -c "SELECT current_user = '${_smc_user}'
      AND NOT rolsuper AND NOT rolbypassrls AND NOT rolcreaterole
      AND NOT rolcreatedb AND NOT rolreplication
      FROM pg_roles WHERE rolname = current_user")" || _svmi_safe=""
  if [ "$_svmi_safe" != "t" ]; then
    echo "[forward-migration] slot_fence_refusal: unsafe or unreadable migration identity in ${_svmi_db}" >&2
    return 4
  fi
}

if [ "$SLOT_ACTIVE" -eq 1 ]; then
  psql() { slot_psql "$@"; }
fi
# ---- END slot migration connections (OMN-18892) ----

# ---- BEGIN slot undeliverable flat migrations (OMN-19064) ----
# A flat migration whose first `\connect` names another database is declared in
# cross-database-flat-migrations.yaml. Those declared `undeliverable` (083, 096,
# 097, 098, 099) are never delivered to a managed lane either, and a slot's
# migration principal cannot apply them: it is NOSUPERUSER, has no CONNECT on
# the other slot database and cannot CREATE ROLE or GRANT CONNECT, so the first
# live slot bring-up of the confined principals died on 083 with "permission
# denied for database omnidash_analytics_prepr1". The slot skips them and prints
# it, and records no ledger row: a false "applied" row is the OMN-15819 defect.
slot_flat_migration_undeliverable() {
  _sfmu_yaml="${MIGRATIONS_DIR}/cross-database-flat-migrations.yaml"
  [ -f "$_sfmu_yaml" ] || return 1
  awk -v want="$1" '
    /^[[:space:]]*-[[:space:]]+file:[[:space:]]*/ {
      cur = $0
      sub(/^[[:space:]]*-[[:space:]]+file:[[:space:]]*/, "", cur)
      sub(/[[:space:]]+$/, "", cur)
      next
    }
    /^[[:space:]]+disposition:[[:space:]]*undeliverable[[:space:]]*$/ { if (cur == want) found = 1 }
    END { exit found ? 0 : 1 }
  ' "$_sfmu_yaml"
}
# ---- END slot undeliverable flat migrations (OMN-19064) ----

# ---- END pre-PR verify slot fence (OMN-18892) ----
PG_WAIT_RETRIES="${PG_WAIT_RETRIES:-30}"
LEDGER_BOOTSTRAP="${MIGRATIONS_DIR}/_ledger/bootstrap.sql"
APPLICATION_MIGRATION_MANIFEST="${MIGRATIONS_DIR}/_ledger/application-migrations.tsv"
APPLICATION_MIGRATION_BLOCKS="${MIGRATIONS_DIR}/_ledger/application-migration-blocks.tsv"
LEGACY_NODE_MIGRATION_DECLARATIONS="${MIGRATIONS_DIR}/_ledger/legacy-node-migrations.tsv"
# OMN-15857: per-version adoptions of a hand-written sentinel checksum, each one
# backed by a mechanical schema-equivalence proof recorded in a receipt whose
# sha256 the row carries.  Written only by
# scripts/migrations/verify_migration_checksum_adoption.py --emit-adoptions.
VERIFIED_CHECKSUM_ADOPTIONS="${MIGRATIONS_DIR}/_ledger/verified-checksum-adoptions.tsv"
# OMN-16915: per-version adoptions of a DIVERGENT but well-formed content hash in
# public.omnimarket_schema_migrations -- a lane that applied a genuine earlier
# revision of the checked-in file.  Kept in a relation of its own so it can never
# be read for the sentinel declarations above; same proof, same tool, distinct
# `divergent_verified` verdict.
VERIFIED_DIVERGENT_ADOPTIONS="${MIGRATIONS_DIR}/_ledger/verified-divergent-adoptions.tsv"
# OMN-16919: per-version reconciliations for a version declared by BOTH source
# ledgers at once -- public.schema_migrations and
# public.omnimarket_schema_migrations each recording the same application, with
# different applied_at and different provenance.  A third relation of its own for
# the same reason the second one exists: the three admission paths answer
# different questions, and separate files make it structurally impossible to read
# one declaration for another.  Admissible only when both sides already resolve to
# the SAME manifest checksum; a content disagreement is never reconciled here.
VERIFIED_CROSS_SOURCE_ADOPTIONS="${MIGRATIONS_DIR}/_ledger/verified-cross-source-adoptions.tsv"
# OMN-17139: per-version adoptions for a row THIS RUNNER recorded itself.  The
# three relations above all answer questions about an IMPORT source
# (public.schema_migrations, public.omnimarket_schema_migrations) and are read
# only by bootstrap.sql.  None of them can be consulted by migration_is_applied
# below, which compares the file on disk against the canonical ledger the runner
# writes -- platform_catalog.schema_migrations.  When an already-applied
# migration is edited in place, that comparison is the gate that fires, and
# before this relation existed there was no admission path at all: the lane was
# permanently un-deployable until the file was reverted to the applied bytes.
# A fourth relation of its own, for the same reason the second and third exist:
# it answers a question about a different table and must never be readable for
# one of the others.  Written only by
# scripts/migrations/verify_migration_checksum_adoption.py --emit-adoptions.
VERIFIED_CANONICAL_ADOPTIONS="${MIGRATIONS_DIR}/_ledger/verified-canonical-adoptions.tsv"
CLOUD_MIGRATION_ALIASES="${MIGRATIONS_DIR}/_ledger/cloud-migration-aliases.tsv"

export PGPASSWORD="${POSTGRES_PASSWORD}"

# ---------------------------------------------------------------------------
# Skip-manifest: load intentionally-skipped migration ids (OMN-13062)
# ---------------------------------------------------------------------------
# Format: YAML file with a top-level list "skipped_migrations" each entry has
# "id" (e.g. "docker/038_placeholder.sql") and optionally "reason" / "ticket".
# Only a committed manifest is honoured — operator env cannot inject skips.
SKIP_MANIFEST="${MIGRATIONS_DIR%/forward}/skip-manifest.yaml"
SKIPPED_IDS=""
if [ -f "${SKIP_MANIFEST}" ]; then
  echo "[forward-migration] Loading skip-manifest: ${SKIP_MANIFEST}"
  # Extract quoted id: values from YAML using portable sed (no yq/python/gawk).
  # Handles lines of the form:  - id: "docker/NNN_name.sql"
  SKIPPED_IDS="$(sed -n 's/^[[:space:]]*-[[:space:]]*id:[[:space:]]*"\([^"]*\)".*/\1/p' \
    "${SKIP_MANIFEST}" 2>/dev/null || true)"
fi

is_skipped_by_manifest() {
  migration_id="$1"
  if [ -z "${SKIPPED_IDS}" ]; then
    return 1
  fi
  echo "${SKIPPED_IDS}" | grep -Fxq "${migration_id}"
}

# ---- BEGIN operator fence — node migration ids (OMN-15336) ----
# SINGLE-SOURCED from docker/migrations/forward/fenced-node-migrations.yaml
# (OMN-15349). That file is the baseline operator fence over the id space
# this runner and omninode_infra/k8s/migrations/omnibase-infra-migrate.yaml
# share (node:<node>:<filename>, minted over the same vendored SQL tree) — a
# fence in only one of them is not a fence: OMN-15336 found the .201 dev lane
# and the stability-test lane had applied all of the gated ids and were
# running FORCE ROW LEVEL SECURITY on six tables, while the cloud RDS copy
# the k8s runner drives was clean.
#
# Before OMN-15349 this list was a hand-maintained literal here AND in the
# k8s manifest — two copies that had already drifted once (k8s durably
# released the registration trio under operator ruling 21 while this runner
# stayed at the full baseline; see the LANE-SCOPED FENCE RELEASE block below
# for why that is a *different* release mechanism, not a parity break).
# Loading the same manifest file both runners read removes that drift class
# for the baseline; each runner's release policy on top of the baseline is
# still its own, because the release is an environment-specific operator
# decision, not fence data.
#
# Loaded from the manifest, NOT `${FENCED_NODE_MIGRATION_IDS:-...}`: only a
# COMMITTED manifest is honoured, exactly as with the skip-manifest above. An
# operator env var must not be able to supply or empty this list — see
# test_fence_is_not_overridable_by_environment.
FENCE_MANIFEST="${MIGRATIONS_DIR}/fenced-node-migrations.yaml"
[ -f "${FENCE_MANIFEST}" ] || { echo "FATAL: operator fence manifest not found: ${FENCE_MANIFEST}" >&2; exit 1; }
# One reader for both id manifests (fence, grandfather): the same sed, once.
manifest_node_ids() { sed -n 's/^[[:space:]]*-[[:space:]]*id:[[:space:]]*"\([^"]*\)".*/\1/p' "$1"; }
FENCED_NODE_MIGRATION_IDS="$(manifest_node_ids "${FENCE_MANIFEST}")"
if [ -z "${FENCED_NODE_MIGRATION_IDS}" ]; then
  # Not FATAL: an empty fence is a legitimate future state (every id
  # eventually released) as well as the symptom of a malformed manifest, and
  # this sed grammar cannot tell the two apart. Blocking the whole migration
  # run on an empty fence would make "no ids currently need gating" a worse
  # outage than the fence gap it replaces. The committed-content checks
  # (test_manifest_pins_the_known_baseline_fence,
  # test_manifest_shell_parse_matches_yaml_parse) are what catch an
  # accidentally-emptied manifest, at PR time, before it ships.
  echo "[forward-migration] WARNING: operator fence manifest ${FENCE_MANIFEST}" \
    "parsed to an empty list — no node migrations are currently fenced" >&2
fi

# OMN-26044: a migration that only clears the way for a fenced one is gated with it.
# 0036a drops, or refuses over, the views that stop 0037 from retyping
# delegation_events.tenant_id to uuid. 0037 is fenced and only the dev lane releases
# it, so on a lane that holds 0037 back the column stays text and nothing retypes it;
# 0036a then found nine views whose creating migrations are already recorded and
# refused them by name (exit 3 at 2026-12-19T01:13Z, before the seams phase). The
# refusal is right for a run that will retype the column and a false stop for one that
# will not. The fence manifest cannot name 0036a (the k8s Job reads
# the same manifest and must keep applying it), so both predicates below ask about its
# successor: fenced while 0037 is fenced, released where 0037 is released, never
# recorded while skipped, so a later release runs it first in file order.
node_gate_id() {
  case "$1" in node:node_projection_delegation:0036a_*) echo "node:node_projection_delegation:0037_delegation_events_uuid_mixed_representation_guard_before_set_role.sql" ;; *) echo "$1" ;; esac
}

is_fenced_node_migration() {
  candidate="$(node_gate_id "$1")"
  printf '%s\n' "${FENCED_NODE_MIGRATION_IDS}" | grep -Fxq "${candidate}"
}

# ---- BEGIN FORCE ROW LEVEL SECURITY grandfather snapshot (OMN-15336 item 4 repair) ----
# What this is, and why it is a SEPARATE file from ${FENCE_MANIFEST}: see
# grandfathered-force-rls-migrations.yaml's own header. Short version — it is
# a frozen snapshot of the FORCE-enabling node migrations that were already
# vendored and already applying ungated, on EVERY lane, before the guard
# below existed. It is a grandfather RECORD (a fact about the tree at guard-
# introduction time), never an operator GATE (the fence manifest above stays
# the only place an operator holds a migration back) -- conflating the two
# would let a future editor "release" a genuinely new hazard by mislabeling
# it grandfathered instead of routing it through fence review.
#
# Same committed-file-only discipline as the fence manifest: only a file
# checked into this repo is honoured, never an operator env var (parity with
# test_fence_is_not_overridable_by_environment's reasoning, mirrored here by
# test_grandfather_is_not_overridable_by_environment).
GRANDFATHER_MANIFEST="${MIGRATIONS_DIR}/grandfathered-force-rls-migrations.yaml"
if [ ! -f "${GRANDFATHER_MANIFEST}" ]; then
  echo "FATAL: FORCE-RLS grandfather manifest not found: ${GRANDFATHER_MANIFEST}" >&2
  exit 1
fi
GRANDFATHERED_FORCE_RLS_IDS="$(manifest_node_ids "${GRANDFATHER_MANIFEST}")"

is_grandfathered_force_rls_migration() {
  candidate="$1"
  printf '%s\n' "${GRANDFATHERED_FORCE_RLS_IDS}" | grep -Fxq "${candidate}"
}
# ---- END FORCE ROW LEVEL SECURITY grandfather snapshot (OMN-15336 item 4 repair) ----

# ---- BEGIN unclassified FORCE ROW LEVEL SECURITY guard (OMN-15336 item 4) ----
# What this closes: the fence above only gates ids someone already listed in
# ${FENCE_MANIFEST}. OMN-15336's own required-fix item 4 found three ids that
# carry the identical FORCE hazard (write-lockout for the table owner, the
# OMN-15301 condition) and were NEVER in that list on ANY runner:
# node_projection_registration/0002 (since added to the manifest),
# node_projection_delegation_inference_response/0003, and
# node_projection_savings/081. A manifest is only as good as remembering to
# add to it -- this is the mechanism that stops relying on memory: any node
# migration that is about to apply FOR THE FIRST TIME (never recorded in the
# ledger) and whose DDL enables FORCE ROW LEVEL SECURITY, but whose id is
# nowhere in ${FENCE_MANIFEST}, is refused. Classification (add a fence entry
# citing the owning ticket, with or without a lane release) is what lets it
# proceed -- silent, unattended FORCE is what this removes.
#
# Deliberately does NOT fire for:
#   - an id already in the fence manifest (classified, whether currently
#     released on this lane or not) -- that migration already went through
#     operator review; re-litigating it here would be noise, not a gate.
#   - an id in ${GRANDFATHER_MANIFEST} -- a FORCE-enabling migration that was
#     already vendored and already applying ungated on every lane BEFORE this
#     guard existed (see that file's own header for the entry criteria and
#     why this is a frozen snapshot, not a rolling allowlist). Repair for the
#     defect found empirically 2026-08-05: the guard as first shipped fired
#     for ALL 13 vendored FORCE-enabling node migrations except the 4 the
#     operator fence happened to already cover, FATALing on a virgin database
#     at the FIRST of the other 9 it reached and applying NOTHING -- a cold
#     lane bring-up (CI, a fresh compose volume) could never converge. The
#     fence and the grandfather list are checked as two independent
#     conditions (see the call site), never merged into one list: the fence
#     is operator-editable data that can gate a BRAND NEW migration; the
#     grandfather list is a closed historical fact that cannot.
#   - a migration already recorded in the ledger -- the guard is checked at
#     the call site ONLY after migration_is_applied returns false, so it can
#     never retroactively block a lane (e.g. .201 dev) where an unclassified
#     id already applied before this guard existed. Fencing forward, not
#     rewriting history: matches the baseline manifest's own
#     "BASELINE, NOT PER-LANE EFFECTIVE FENCE" contract.
#   - `ALTER TABLE ... NO FORCE ROW LEVEL SECURITY` (a disabling statement,
#     the opposite hazard) -- excluded explicitly below, not just by the
#     enabling-keyword match, so a future FORCE-strip migration is never
#     blocked by the guard it is written to route around.
#
# Comment-blind, not byte-blind: `--` line comments are stripped before the
# match so a FORCE ROW LEVEL SECURITY mention in prose (this very file
# demonstrates why that matters) does not false-positive. This is a narrower
# lexer than the k8s runner's OMN-15345 comment-blind matcher (no block
# comments / dollar-quoting) because committed node migrations here are plain
# DDL files with no PL/pgSQL bodies; a file that needed the full lexer would
# be a first, and the narrower one still fails closed (retaining more text on
# any parse ambiguity, never less).
migration_declares_unclassified_force_rls() {
  candidate_file="$1"
  sed 's/--.*$//' "${candidate_file}" \
    | grep -Ei 'FORCE[[:space:]]+ROW[[:space:]]+LEVEL[[:space:]]+SECURITY' \
    | grep -Eviq 'NO[[:space:]]+FORCE[[:space:]]+ROW[[:space:]]+LEVEL[[:space:]]+SECURITY'
}
# ---- END unclassified FORCE ROW LEVEL SECURITY guard (OMN-15336 item 4) ----

# --- LANE-SCOPED FENCE RELEASE (OMN-15379 — operator ruling 15, 2026-07-29) ---
# Operator ruling 15: node_service_registry FORCE ROW LEVEL SECURITY extends to
# the LAB LANE ONLY. The lab (compose dev lane, project `omnibase-infra`) applies
# the registration trio IN FULL — CREATE + heartbeat columns + ENABLE/FORCE RLS —
# as the proving ground that generates the evidence the staging un-fence is
# waiting on.
#
# SCOPE NARROWED (OMN-17150, 2026-08-31): only 0002 (the ENABLE/FORCE RLS half)
# is released HERE now, because 0000 (CREATE) and 0001 (heartbeat columns) are
# no longer in the baseline fence at all. The dev lane's effective outcome is
# byte-identical to before — all three still apply. What changed is which lanes
# get the CREATE: every lane does now, because fencing the sole CREATE of a
# table scripts/check_migrations_complete.sh REQUIRES deadlocked every cold boot
# outside this lane (proven live on omnibase-infra-lakshman, 2026-08-31). The
# full argument, including why 0002 could NOT come with them, is in
# docker/migrations/forward/fenced-node-migrations.yaml's own header.
#
# CORRECTION (OMN-15349, 2026-08-05): this comment previously claimed "the
# staging k8s fence is UNCHANGED and stays at all seven ids." That was true
# when ruling 15 landed (2026-07-29) and stale within two days: operator
# ruling 21 (OMN-15332 comment 1a067542, 2026-07-31T14:05Z GO) durably
# released the registration trio on the k8s/staging side too — permanently,
# not env-gated like this lab-lane release, because that Job serves exactly
# one environment. So THIS runner's release (below) and the k8s runner's
# release are two independently-ruled policies over the same shared baseline
# manifest (docker/migrations/forward/fenced-node-migrations.yaml), not one
# parity relationship — do not re-derive "the two runners must show the same
# effective fence" from this block; they intentionally do not right now.
#
# FAIL-CLOSED BY CONSTRUCTION. Three independent properties, each tested:
#
#   1. DEFAULT IS FULLY FENCED. ${ONEX_MIGRATION_LANE} unset -> empty release set
#      -> every id in the baseline manifest is skipped, exactly as before this
#      change.
#      An UNKNOWN value is treated the same as unset (and warns). There is no
#      value that widens the fence relative to today; a lane can only ever
#      release a SUBSET of it.
#   2. THE RELEASE SET IS COMMITTED, NOT SUPPLIED. The env var selects among
#      policies that are literal in this file; it never carries ids. No env
#      value can release an id that is not written below, and the release is
#      only ever consulted for an id that is already fenced (see the node loop),
#      so a lane cannot "release" something the fence does not cover.
#   3. NOT INHERITABLE. The indicator is NOT set in docker-compose.infra.yml.
#      Every non-dev lane overlay (stability-test / prod / judge) MERGES that
#      base file, so anything set there would be inherited by all of them —
#      fail-OPEN, and silently so for any lane added later. It is instead set by
#      docker/docker-compose.dev-lane.yml, an overlay that ONLY the dev/lab
#      project loads. A lane that does not load that file — stability-test,
#      prod, judge, CI, a raw `docker compose -f docker-compose.infra.yml up` on
#      a fresh volume, and any future lane — gets no indicator and the full
#      fence. Asserted over the RENDERED compose config in
#      tests/scripts/test_node_migration_fence_parity.py.
#
# HONEST LIMIT: a deliberate `-e ONEX_MIGRATION_LANE=dev` on another lane's
# forward-migration container would release the trio there. That is an explicit
# operator act on the same footing as editing the fence list itself, and it is
# not defended against — the container has no un-forgeable lane fact available
# to corroborate against (compose does not inject the project name, and the
# service's own container_name is not readable from inside it).
#
# Delegation 0023 is NOT releasable on ANY lane. Ruling 15 is scoped to
# node_service_registry, and 0023 is a SUPERSEDED id (its CREATE POLICY
# compares TEXT to TEXT and aborts against the converted uuid column), so no
# case arm below names it. 0031, 0032, 0033 and 0034 are likewise not
# releasable: they are retired conversions and neither runner has any
# supersession awareness, so releasing one would apply a superseded conversion
# on every lane that has not already recorded it.
#
# WIDENED 2026-09-08 (OMN-15683). The dev arm below ALSO releases the operative
# uuid conversion, under the operator ruling of that date recorded in the
# omni_home rolling work ledger.
#
# THE RELEASED ID IS NOW 0037, NOT 0036 (OMN-15683, later the same day again).
# 0036 reads tenant_registry_mirror AFTER set_config('role', ...), as
# delegation_events' owner, and on onex-dev that owner is absent from the
# mirror's ACL -- measured on staging deploy run 34281092205, which aborted with
# `permission denied for table tenant_registry_mirror` at inline_code_block line
# 262 and rolled its whole transaction back. 0037 copies the mirror into a
# session-local TEMP table as the MIGRATE IDENTITY, before the role switch, and
# joins that snapshot everywhere below; it also refuses by name if the migrate
# identity itself cannot read the mirror. 0036 is retired in place and keeps its
# baseline entry for the same FORCE-RLS reason 0034 does; it simply no longer
# appears here.
#
# THE RELEASED ID IS NOW 0036, NOT 0034 (OMN-15683, later the same day). 0034
# resolves identity on m.tenant_slug alone and has no branch for a tenant_id
# that is ALREADY the canonical UUID. Write-time UUID stamping (OMN-16804) is
# live, so the column is now MIXED: measured read-only on onex-dev, 26 of 229
# rows across 3 values already hold canonical UUIDs that ARE in
# tenant_registry_mirror under tenant_uuid, and 0034 aborts on all of them with
# a message blaming the projection for data that is present. 0036 resolves on
# BOTH forms and is fail-closed on neither. 0034 is retired in place and keeps
# its baseline entry; it simply no longer appears here. It stays in the
# baseline manifest rather than leaving it, because it enables FORCE ROW LEVEL
# SECURITY and is not grandfathered: a baseline removal hands it to the
# OMN-15336 item-4 guard below, which is FATAL for exactly that shape (measured
# on a virgin Postgres through this runner: "FATAL: ... enables FORCE ROW LEVEL
# SECURITY but is not in the operator fence manifest ... NOTHING was applied by
# this migration"). The guard's own message names this remedy: keep the fence
# entry, add a lane release authorized by an operator ruling. It is also the
# safer outcome — the .201 stability-test lane still holds
# delegation_events.tenant_id as TEXT with an EMPTY tenant_registry_mirror, so
# a baseline release would make 0034 abort there and, by lexical sort order,
# take every later node directory with it. Delegation 0024 and 0025 left the
# baseline entirely in the same change; they declare no FORCE, so nothing here
# names them.
#
# 0026 WAS NOT RELEASED on 2026-09-08, and that was a measurement, not a
# hold-over. It was released in the first revision of that change and applied
# on the .201 dev lane; the resulting ENABLE + FORCE RLS on
# delegation_judge_verdict_events was a WRITE LOCKOUT for the lane's own
# writer, so it was reverted on the lane and dropped from this arm.
# fenced-node-migrations.yaml's 2026-09-08 block records the two measured
# refusals and the writer-side release condition. That condition has since
# been met, and 0026 is released on the dev arm below (OMN-15092, 2026-09-26).
ONEX_MIGRATION_LANE="${ONEX_MIGRATION_LANE:-}"
case "${ONEX_MIGRATION_LANE}" in
  dev)
    # The lab/dev compose lane. Ruling 15 proving ground.
    #
    # OMN-17150 (2026-08-31) narrowed this from the trio to 0002 alone. Nothing
    # about ruling 15 changed: 0000 and 0001 left the BASELINE fence entirely,
    # so the dev lane still applies all three — two because they are no longer
    # fenced anywhere, and 0002 because this release un-gates it here. Keeping
    # the released set a strict subset of the fence is the property that makes
    # is_lane_released_node_migration meaningful; naming an id the fence no
    # longer covers would be inert but would misdescribe the policy.
    #
    # WIDENED 2026-09-15 (OMN-14894). The arm also releases 0041, which puts
    # ENABLE + FORCE ROW LEVEL SECURITY and a tenant_isolation policy on
    # delegation_budget_state and grants SELECT on it to app_dashboard. It is
    # 0023's orphaned second half: 0023 wrote that posture for BOTH
    # delegation_events and delegation_budget_state, delegation_events
    # recovered it from the operative 0037 after the uuid conversion, and
    # delegation_budget_state recovered nothing. Measured 2026-09-15 on THIS
    # lane before the release: relrowsecurity=f, relforcerowsecurity=f, zero
    # policies, ZERO rows -- a relation the OMN-15354 manifest classifies
    # TENANT with no tenant boundary at all.
    #
    # It keeps its BASELINE fence entry for the same mechanical reason 0037
    # does: it enables FORCE ROW LEVEL SECURITY and is not grandfathered, so a
    # baseline removal hands it to the OMN-15336 item-4 guard, which is FATAL.
    # The lane release is the remedy the guard's own message prescribes.
    #
    # WHY THE 0026 HAZARD DOES NOT TRANSFER, since that sibling was released,
    # applied, and then measured to refuse every write its async writer issued.
    # 0026's writer called the adapter with no `tenant=` and the GUC fell back
    # to the table-less house slug while the column held a uuid. Both of
    # delegation_budget_state's write paths instead derive the GUC from the row
    # being written -- the sync adapter's resolve_write_tenant(row["tenant_id"])
    # and the async _dynamic_upsert that mirrors it under the OMN-15919 seam --
    # so GUC and column agree by construction, and the column is TEXT on both
    # sides with no cast anywhere.
    #
    # HONEST LIMIT OF WHAT THIS LANE CAN PROVE, stated rather than implied: on
    # the compose lanes the projection writers connect as the postgres
    # SUPERUSER, and a superuser bypasses RLS whether or not FORCE is set. This
    # release therefore proves the migration APPLIES cleanly and sets the
    # posture on this lane; it does NOT exercise the enforcement path for the
    # writers here. The enforcement proof belongs to onex-dev, where the table
    # is owned by role_omninode_owner and the writer is a non-superuser.
    #
    # AUTHORISATION: the OPERATOR-CONSENT row of 2026-09-14T12:11:31Z in
    # omni_home docs/tracking/ROLLING_WORK_LEDGER.md, which authorizes resuming
    # tenant row-level security on relations the OMN-15354 classification
    # manifest classifies TENANT, lab first and onex-dev second.
    #
    # WIDENED 2026-09-26 (OMN-15092, tranche 5 of OMN-14894). The arm also
    # releases 0026: ENABLE + FORCE ROW LEVEL SECURITY, a tenant_isolation
    # policy and the app_dashboard SELECT grant on
    # delegation_judge_verdict_events, the last relation the OMN-15354
    # manifest classifies TENANT that had no tenant boundary on this lane.
    # It was measured on 2026-09-08 to refuse every write the async
    # judge-verdict writer issued, because that writer passed no `tenant=` and
    # the GUC fell back to the house slug while the row carried a uuid. The
    # release condition that block wrote down, "the async judge-verdict writer
    # must pass the row's own resolved tenant to the adapter", is now met in
    # the image this lane runs: omnimarket handler_delegation
    # _project_judge_verdict issues its INSERT with `tenant=tenant_id`
    # (OMN-17627), and its attribution probe runs under a bound tenant
    # (OMN-15919). The column stays TEXT and holds the uuid string, so GUC and
    # column agree by construction, the same way 0041's do.
    #
    # Measured 2026-09-26 on a copy of this lane's delegation_events and
    # delegation_judge_verdict_events (116 rows, one tenant) in a throwaway
    # database on the .201 dev-lane Postgres, applying 0026 exactly as the node
    # loop does and probing as the non-superuser tenant_projection_writer and
    # app_dashboard roles. The writer path, with the GUC set to the row's
    # tenant, inserts. An unset GUC and the 2026-09-08 slug GUC are both
    # refused with "new row violates row-level security policy". An unset or
    # foreign GUC sees 0 of 116 rows. Before 0026 every one of those probes
    # saw or wrote everything. The runtime worker's omnidash_analytics DSNs
    # on this lane name tenant_projection_writer and role_omnidash, neither a
    # superuser nor BYPASSRLS, and the table is owned by postgres, so the
    # policy binds the writer here rather than being bypassed.
    # OMN-24341: the arm also releases node_projection_skill_lifecycle 0002, which adds
    # skill_executions.tenant_id and puts FORCE ROW LEVEL SECURITY and a tenant policy on
    # the table. The skill lifecycle writer inserts tenant_id, so while the id is fenced
    # every write is refused with UndefinedColumnError. The baseline fence entry stays;
    # the release is consulted only on ONEX_MIGRATION_LANE=dev. Authority: the OPERATOR-CONSENT
    # row of 2026-09-14T12:11:31Z (tenant row-level security on TENANT-class migrations, lab first).
    LANE_RELEASED_NODE_MIGRATION_IDS="\
node:node_projection_registration:0002_node_service_registry_tenant_rls.sql
node:node_projection_delegation:0026_delegation_judge_verdict_events_rls_tenant_isolation.sql
node:node_projection_delegation:0037_delegation_events_uuid_mixed_representation_guard_before_set_role.sql
node:node_projection_delegation:0041_delegation_budget_state_rls_tenant_isolation.sql
node:node_projection_skill_lifecycle:0002_grant_tenant_projection_writer_skill_executions.sql"
    ;;
  "")
    LANE_RELEASED_NODE_MIGRATION_IDS=""
    ;;
  *)
    echo "[forward-migration] WARNING: unknown ONEX_MIGRATION_LANE='${ONEX_MIGRATION_LANE}' — applying the FULL operator fence (fail-closed)." >&2
    LANE_RELEASED_NODE_MIGRATION_IDS=""
    ;;
esac

is_lane_released_node_migration() {
  candidate="$(node_gate_id "$1")"
  # An empty release set holds one empty line, which equals no id, so no guard is needed (OMN-24341).
  printf '%s\n' "${LANE_RELEASED_NODE_MIGRATION_IDS}" | grep -Fxq "${candidate}"
}
# ---- END operator fence — node migration ids (OMN-15336) ----

# ---------------------------------------------------------------------------
# 0. Wait for Postgres to be ready (first-boot initdb race guard, OMN-13062)
# ---------------------------------------------------------------------------
echo "[forward-migration] Waiting for Postgres to accept connections..."
retries=0
until psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -c "SELECT 1" >/dev/null 2>&1; do
  retries=$((retries + 1))
  if [ "$retries" -ge "$PG_WAIT_RETRIES" ]; then
    echo "[forward-migration] ERROR: Postgres not ready after ${PG_WAIT_RETRIES} retries. Aborting." >&2
    exit 1
  fi
  echo "[forward-migration]   postgres not ready (attempt ${retries}/${PG_WAIT_RETRIES}), retrying in 2s..."
  sleep 2
done
echo "[forward-migration] Postgres is ready."

if [ "$SLOT_ACTIVE" -eq 1 ]; then
  slot_verify_migration_identity "$PGDB" || exit 4
  slot_verify_migration_identity "$NODE_PGDB" || exit 4
fi

# ---- BEGIN canonical forward-migration advisory lock (OMN-15291) ----
# Port of the OMN-15254 single-session lock to this runner, in POSIX sh (this
# script is #!/bin/sh and runs under busybox ash in the migration container --
# no `local`, no arrays, no bashisms).
#
# What was wrong: this runner had NO lock of any kind. Every migration was
# applied through an unsynchronized check-then-act (SELECT from
# schema_migrations -> psql -f -> INSERT ... ON CONFLICT DO NOTHING), so two
# concurrent runners both read "not applied" and both executed the same file.
# Non-idempotent DDL then errored in the loser, and the ON CONFLICT hid the
# double-apply so schema_migrations still looked clean afterwards.
#
# Why this shape: pg_advisory_lock() is SESSION-scoped. Acquiring it with a
# one-shot `psql -c` releases it the instant psql exits, and a later
# pg_advisory_unlock() from a different session returns false without ever
# having held anything. The lock is therefore held by ONE dedicated psql
# session that stays alive for the whole run; release is that session ending,
# never a cross-session unlock.
#
# Scope: advisory locks are per-DATABASE. This lock is taken in ${PGDB} and
# held across BOTH the infra phase (${PGDB}) and the node phase (${NODE_PGDB}),
# so two instances of THIS runner are fully serialized against each other. It
# does not serialize against unrelated writers of ${NODE_PGDB}.
#
# Lock id 100010 is deliberately outside omninode_infra's k8s Job registry
# (100001-100006, see omninode_infra/scripts/run-migrations.sh) so the two
# runners never contend on a shared id by accident.
FORWARD_MIGRATION_LOCK_ID="${FORWARD_MIGRATION_LOCK_ID:-100010}"
MIGRATION_LOCK_WAIT_SECONDS="${MIGRATION_LOCK_WAIT_SECONDS:-300}"
MIGRATION_LOCK_TAG="forward-migration-lock-${FORWARD_MIGRATION_LOCK_ID}-$$"
MIGRATION_LOCK_OWNER_PID=""

# True only when the lock is granted to OUR holder session. Matching on
# application_name is what makes this specific: "somebody holds it" is not
# proof that WE hold it. A psql error is reported as not-held. $$ is 1 in every
# runner container, so the tag is shared with runners of other databases on this
# server: the holder session must also be connected to THIS run's database
# (OMN-21928). The key is matched by its two words, never as classid * 2^32 +
# objid: that product overflows bigint for any other session's lock whose high
# word is 2^31 or more, and the probe then errors and reads as not-held.
migration_lock_held() {
  _mlh_granted="$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -tAc \
    "SELECT count(*) FROM pg_locks l JOIN pg_stat_activity a ON a.pid = l.pid
       WHERE l.locktype = 'advisory' AND l.granted AND l.objsubid = 1
         AND l.classid = (${FORWARD_MIGRATION_LOCK_ID}::bigint >> 32)::oid AND l.objid = (${FORWARD_MIGRATION_LOCK_ID}::bigint & 4294967295)::oid
         AND a.datname = '${PGDB}' AND a.application_name = '${MIGRATION_LOCK_TAG}';" 2>/dev/null)" || return 1
  [ "$_mlh_granted" = "1" ]
}

# Release by ending the holder session: Postgres drops session-level advisory
# locks on disconnect. No cross-session unlock call anywhere. Confirmation
# polls the lock itself instead of using `wait`: the holder is a background
# PIPELINE, and `wait` on it blocks until every member exits -- a deadlock
# when this runs from the EXIT trap.
release_migration_lock() {
  [ -n "$MIGRATION_LOCK_OWNER_PID" ] || return 0
  kill "$MIGRATION_LOCK_OWNER_PID" 2>/dev/null || true
  MIGRATION_LOCK_OWNER_PID=""
  _rml_waited=0
  while migration_lock_held && [ "$_rml_waited" -lt 10 ]; do
    sleep 1
    _rml_waited=$((_rml_waited + 1))
  done
}

acquire_migration_lock() {
  echo "[forward-migration] Acquiring advisory lock ${FORWARD_MIGRATION_LOCK_ID} (single session, bounded wait ${MIGRATION_LOCK_WAIT_SECONDS}s)..."
  {
    # statement_timeout bounds the blocking acquire IN THE SERVER, so a
    # contended lock fails loud instead of hanging until the deploy times out.
    echo "SET statement_timeout = '${MIGRATION_LOCK_WAIT_SECONDS}s';"
    echo "SELECT pg_advisory_lock(${FORWARD_MIGRATION_LOCK_ID});"
    echo "SET statement_timeout = 0;"
    # Hold this session's stdin -- and therefore the session, and therefore the
    # lock -- open for the rest of the run. The payload is a SQL comment: psql
    # reads and discards it with no server round trip, but the write fails with
    # EPIPE the moment the holder session is gone, which is how this loop
    # learns to stop. The tick cap is a backstop so an orphaned keepalive can
    # never outlive the day.
    _aml_ticks=0
    while [ "$_aml_ticks" -lt 86400 ]; do
      sleep 1
      echo "-- forward migration advisory lock keepalive" || break
      _aml_ticks=$((_aml_ticks + 1))
    done
  # 2>/dev/null is load-bearing: this group must not inherit the runner's
  # stderr. It can outlive the runner by up to a second, and any parent reading
  # the runner's output to EOF would otherwise block on the inherited pipe.
  } 2>/dev/null | PGAPPNAME="$MIGRATION_LOCK_TAG" psql -h "$PGHOST" -p "$PGPORT" \
        -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q -o /dev/null &
  MIGRATION_LOCK_OWNER_PID=$!

  _aml_deadline=$(( $(date +%s) + MIGRATION_LOCK_WAIT_SECONDS + 5 ))
  until migration_lock_held; do
    if ! kill -0 "$MIGRATION_LOCK_OWNER_PID" 2>/dev/null; then
      MIGRATION_LOCK_OWNER_PID=""
      echo "[forward-migration] FATAL: could not acquire advisory lock ${FORWARD_MIGRATION_LOCK_ID} -- holder session exited before the lock was granted (another forward-migration run likely holds it, or the ${MIGRATION_LOCK_WAIT_SECONDS}s statement_timeout fired)" >&2
      exit 1
    fi
    if [ "$(date +%s)" -ge "$_aml_deadline" ]; then
      echo "[forward-migration] FATAL: could not acquire advisory lock ${FORWARD_MIGRATION_LOCK_ID} within ${MIGRATION_LOCK_WAIT_SECONDS}s -- refusing to apply migrations unserialized" >&2
      release_migration_lock
      exit 1
    fi
    sleep 1
  done
  echo "[forward-migration] Advisory lock ${FORWARD_MIGRATION_LOCK_ID} acquired; held by session '${MIGRATION_LOCK_TAG}' for the whole run."
}

# Fails the run, naming the step, when the lock is no longer ours: a holder that
# died mid-run means the migrations above may have run unserialized, and
# reporting success (flipping the gate HEALTHY) would be a lie. Called before
# each file is applied and as the last act before the sentinel; failing beats
# re-acquiring, since a lock taken again after a gap says nothing about the
# files applied during it. The message carries the holder's state and every
# session on the lock id, so the cause is read from the failure itself.
assert_migration_lock_still_held() {
  if ! kill -0 "$MIGRATION_LOCK_OWNER_PID" 2>/dev/null || ! migration_lock_held; then
    echo "[forward-migration] FATAL: advisory lock ${FORWARD_MIGRATION_LOCK_ID} was lost before ${1} -- the holder session died mid-run and migrations above may have run unserialized (holder pid ${MIGRATION_LOCK_OWNER_PID}, tag ${MIGRATION_LOCK_TAG}, sessions on the lock: $(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -tAc "SELECT coalesce(string_agg(coalesce(a.application_name, '?') || ' db=' || l.database || ' granted=' || l.granted, '; '), 'none') FROM pg_locks l LEFT JOIN pg_stat_activity a ON a.pid = l.pid WHERE l.locktype = 'advisory' AND l.classid = (${FORWARD_MIGRATION_LOCK_ID}::bigint >> 32)::oid AND l.objid = (${FORWARD_MIGRATION_LOCK_ID}::bigint & 4294967295)::oid;" 2>&1))" >&2
    exit 1
  fi
}

# Traps set BEFORE acquisition so a partially-started holder is still reaped on
# set -e failures and signals.
#
# EXIT and the signals are deliberately SEPARATE traps. In POSIX sh only the
# EXIT trap is terminal: a HUP/INT/TERM handler that returns normally RESUMES
# the script, so a single combined trap would release the lock mid-run and then
# keep applying migrations unserialized until the final held-ness assertion
# noticed. The signal handler therefore exits non-zero itself; the EXIT trap
# then re-runs release_migration_lock, which is idempotent (it returns
# immediately once MIGRATION_LOCK_OWNER_PID is cleared).
trap 'release_migration_lock' EXIT
trap 'release_migration_lock; echo "[forward-migration] FATAL: terminated by signal before completion" >&2; exit 1' HUP INT TERM
acquire_migration_lock
# ---- END canonical forward-migration advisory lock (OMN-15291) ----

validate_database_identifier() {
  database="$1"
  if ! printf '%s' "$database" | grep -Eq '^[A-Za-z_][A-Za-z0-9_-]*$'; then
    echo "[forward-migration] invalid database identifier in migration directive: ${database}" >&2
    exit 1
  fi
}

ensure_directive_database() {
  migration_file="$1"
  directive_line="$(
    grep -i -m 1 -E '^--[[:space:]]*onex-create-database[[:space:]]*:' "$migration_file" || true
  )"
  if [ -z "$directive_line" ]; then
    return 0
  fi

  database="$(
    printf '%s\n' "$directive_line" \
      | sed -E 's/^--[[:space:]]*onex-create-database[[:space:]]*:[[:space:]]*//; s/[[:space:]]*$//'
  )"
  validate_database_identifier "$database"
  # OMN-18892: under a slot the directive's database is the SLOT's, never the
  # shared one. The directive names a logical database the migration needs to
  # exist; which physical database that is, is a deployment fact.
  if [ "$SLOT_ACTIVE" -eq 1 ]; then
    database="${database}_${ONEX_DB_SLOT}"
    slot_fence_assert "$database" "directive database"
  fi
  echo "[forward-migration]   ensure database ${database}..."
  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 <<-EOSQL
    SELECT 'CREATE DATABASE "$database"'
    WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '$database')\gexec
EOSQL
}

# ---------------------------------------------------------------------------
# Canonical application migration ledger (OMN-15413)
# ---------------------------------------------------------------------------
# The approved topology contract selects platform_catalog.schema_migrations
# with explicit stream/domain/version/checksum columns.  bootstrap.sql evolves
# the checksum-capable node relation in place before any already-applied probe;
# the filename-only relation remains immutable import evidence.

validate_migration_identity() {
  identity="$1"
  if ! printf '%s' "$identity" | grep -Eq '^[A-Za-z0-9_./:-]+$'; then
    echo "[forward-migration] FATAL: invalid migration identity '${identity}'" >&2
    exit 1
  fi
}

validate_client_file_path() {
  client_file_path="$1"
  case "$client_file_path" in
    ""|*[!A-Za-z0-9_./-]*)
      echo "[forward-migration] FATAL: unsafe psql client file path '${client_file_path}'" >&2
      exit 1
      ;;
  esac
  [ -f "$client_file_path" ] || { echo "[forward-migration] FATAL: psql client file is missing: ${client_file_path}" >&2; exit 1; }
}

file_sha256() {
  sha256sum "$1" | awk '{print $1}'
}

# No {n} repetition in these awk patterns: mawk 1.3.4 20200120, the awk of the postgres:16.4 image, does not know it, and
# every row was refused there (OMN-28271).
validate_application_migration_manifest() {
  for manifest_file in \
    "$APPLICATION_MIGRATION_MANIFEST" \
    "$APPLICATION_MIGRATION_BLOCKS" \
    "$LEGACY_NODE_MIGRATION_DECLARATIONS" \
    "$CLOUD_MIGRATION_ALIASES"
  do
    if [ ! -f "$manifest_file" ]; then
      echo "[forward-migration] FATAL: application migration declaration missing: ${manifest_file}" >&2
      exit 1
    fi
  done

  if ! awk -F '\t' '
    NF != 6 { exit 1 }
    {
      path_count = split($1, path_parts, "/")
      expected_owner = "node:" path_parts[2]
      expected_version = expected_owner ":" path_parts[3]
    }
    path_count != 3 || path_parts[1] != "nodes" { exit 1 }
    path_parts[2] !~ /^[A-Za-z0-9_][A-Za-z0-9_.-]*$/ { exit 1 }
    path_parts[3] !~ /^[A-Za-z0-9_][A-Za-z0-9_.-]*[.]sql$/ { exit 1 }
    $2 != expected_owner || $3 != expected_owner || $5 != expected_version { exit 1 }
    $4 != "tenant" && $4 != "omninode_internal" { exit 1 }
    length($6) != 64 || $6 !~ /^[0-9a-f]+$/ { exit 1 }
  ' "$APPLICATION_MIGRATION_MANIFEST"; then
    echo "[forward-migration] FATAL: malformed or unknown stream/owner/domain in application migration manifest" >&2
    exit 1
  fi
  if ! awk -F '\t' '
    NF != 5 { exit 1 }
    {
      path_count = split($1, path_parts, "/")
      expected_version = "node:" path_parts[2] ":" path_parts[3]
    }
    path_count != 3 || path_parts[1] != "nodes" { exit 1 }
    path_parts[2] !~ /^[A-Za-z0-9_][A-Za-z0-9_.-]*$/ { exit 1 }
    path_parts[3] !~ /^[A-Za-z0-9_][A-Za-z0-9_.-]*[.]sql$/ { exit 1 }
    $2 != expected_version || length($3) != 64 || $3 !~ /^[0-9a-f]+$/ { exit 1 }
    $4 !~ /^OMN-[0-9]+$/ || $5 == "" { exit 1 }
  ' "$APPLICATION_MIGRATION_BLOCKS"; then
    echo "[forward-migration] FATAL: malformed application migration block declaration" >&2
    exit 1
  fi
  if ! awk -F '\t' '
    NF != 6 { exit 1 }
    {
      version_count = split($4, version_parts, ":")
      expected_owner = "node:" version_parts[2]
    }
    version_count != 3 || version_parts[1] != "node" { exit 1 }
    version_parts[2] !~ /^[A-Za-z0-9_][A-Za-z0-9_.-]*$/ { exit 1 }
    version_parts[3] !~ /^[A-Za-z0-9_][A-Za-z0-9_.-]*[.]sql$/ { exit 1 }
    $1 != expected_owner || $2 != expected_owner { exit 1 }
    $3 != "tenant" && $3 != "omninode_internal" { exit 1 }
    $5 !~ /^[A-Za-z0-9_.:-]+$/ || $6 !~ /^OMN-[0-9]+$/ { exit 1 }
  ' "$LEGACY_NODE_MIGRATION_DECLARATIONS"; then
    echo "[forward-migration] FATAL: malformed historical node migration declaration" >&2
    exit 1
  fi
  if ! awk -F '\t' 'NF != 2 || $1 !~ /^[A-Za-z0-9_.-]+$/ || $2 !~ /^[A-Za-z0-9_.-]+[.]sql$/ { exit 1 }' \
    "$CLOUD_MIGRATION_ALIASES"; then
    echo "[forward-migration] FATAL: malformed cloud migration alias declaration" >&2
    exit 1
  fi
  if [ -n "$(cut -f 1 "$CLOUD_MIGRATION_ALIASES" | sort | uniq -d | head -n 1)" ] \
     || [ -n "$(cut -f 2 "$CLOUD_MIGRATION_ALIASES" | sort | uniq -d | head -n 1)" ]; then
    echo "[forward-migration] FATAL: duplicate cloud migration alias declaration" >&2
    exit 1
  fi

  duplicate_artifact="$(cut -f 1 "$APPLICATION_MIGRATION_MANIFEST" | sort | uniq -d | head -n 1)"
  duplicate_identity="$(cut -f 2,4,5 "$APPLICATION_MIGRATION_MANIFEST" | sort | uniq -d | head -n 1)"
  if [ -n "$duplicate_artifact" ]; then
    echo "[forward-migration] FATAL: double migration declaration for artifact ${duplicate_artifact}" >&2
    exit 1
  fi
  if [ -n "$duplicate_identity" ]; then
    echo "[forward-migration] FATAL: duplicate migration version ${duplicate_identity}" >&2
    exit 1
  fi
  duplicate_legacy_version="$(cut -f 4 "$LEGACY_NODE_MIGRATION_DECLARATIONS" | sort | uniq -d | head -n 1)"
  legacy_active_overlap="$( { cut -f 5 "$APPLICATION_MIGRATION_MANIFEST"; cut -f 2 "$APPLICATION_MIGRATION_BLOCKS"; cut -f 4 "$LEGACY_NODE_MIGRATION_DECLARATIONS"; } | sort | uniq -d | head -n 1)"
  if [ -n "$duplicate_legacy_version" ] || [ -n "$legacy_active_overlap" ]; then
    echo "[forward-migration] FATAL: ambiguous historical node migration declaration" >&2
    exit 1
  fi

  while IFS='	' read -r legacy_stream legacy_owner _ legacy_version _ _; do
    legacy_node="$(printf '%s' "$legacy_version" | cut -d ':' -f 2)"
    legacy_filename="$(printf '%s' "$legacy_version" | cut -d ':' -f 3)"
    if [ -f "${NODE_MIGRATIONS_DIR}/${legacy_node}/${legacy_filename}" ]; then
      echo "[forward-migration] FATAL: historical declaration has active artifact ${legacy_version}" >&2
      exit 1
    fi
  done <"$LEGACY_NODE_MIGRATION_DECLARATIONS"

  while IFS='	' read -r artifact_path _ _ _ declared_version declared_checksum; do
    migration_file="${MIGRATIONS_DIR}/${artifact_path}"
    if [ ! -f "$migration_file" ]; then
      echo "[forward-migration] FATAL: declared migration artifact missing: ${artifact_path}" >&2
      exit 1
    fi
    actual_checksum="$(file_sha256 "$migration_file")"
    if [ "$actual_checksum" != "$declared_checksum" ]; then
      echo "[forward-migration] FATAL: conflicting migration checksum for ${declared_version}" >&2
      exit 1
    fi
  done <"$APPLICATION_MIGRATION_MANIFEST"

  while IFS='	' read -r artifact_path blocked_version blocked_checksum blocked_ticket blocked_reason; do
    migration_file="${MIGRATIONS_DIR}/${artifact_path}"
    if [ ! -f "$migration_file" ] || [ "$(file_sha256 "$migration_file")" != "$blocked_checksum" ]; then
      echo "[forward-migration] FATAL: conflicting migration checksum for blocked ${blocked_version}" >&2
      exit 1
    fi
    if ! is_fenced_node_migration "$blocked_version" \
       || is_lane_released_node_migration "$blocked_version"; then
      echo "[forward-migration] FATAL: unresolved migration domain for ${blocked_version} (${blocked_ticket}: ${blocked_reason})" >&2
      exit 1
    fi
  done <"$APPLICATION_MIGRATION_BLOCKS"

  for migration_file in $(find "$NODE_MIGRATIONS_DIR" -mindepth 2 -maxdepth 2 -type f -name '*.sql' | sort); do
    artifact_path="nodes/${migration_file#"${NODE_MIGRATIONS_DIR}"/}"
    declared_count="$(awk -F '\t' -v path="$artifact_path" '$1 == path { count++ } END { print count + 0 }' \
      "$APPLICATION_MIGRATION_MANIFEST")"
    blocked_count="$(awk -F '\t' -v path="$artifact_path" '$1 == path { count++ } END { print count + 0 }' \
      "$APPLICATION_MIGRATION_BLOCKS")"
    if [ $((declared_count + blocked_count)) -ne 1 ]; then
      echo "[forward-migration] FATAL: migration ${artifact_path} must have exactly one declaration or explicit block" >&2
      exit 1
    fi
  done
}

resolve_application_migration() {
  artifact_path="$1"
  expected_version="$2"
  declaration="$(awk -F '\t' -v path="$artifact_path" '$1 == path { print }' \
    "$APPLICATION_MIGRATION_MANIFEST")"
  if [ -z "$declaration" ]; then
    block="$(awk -F '\t' -v path="$artifact_path" '$1 == path { print }' \
      "$APPLICATION_MIGRATION_BLOCKS")"
    if [ -n "$block" ]; then
      block_ticket="$(printf '%s\n' "$block" | cut -f 4)"
      block_reason="$(printf '%s\n' "$block" | cut -f 5)"
      echo "[forward-migration] FATAL: unresolved migration domain for ${expected_version} (${block_ticket}: ${block_reason})" >&2
    else
      echo "[forward-migration] FATAL: unknown application migration ${artifact_path}" >&2
    fi
    exit 1
  fi

  DECLARED_STREAM="$(printf '%s\n' "$declaration" | cut -f 2)"
  DECLARED_OWNER="$(printf '%s\n' "$declaration" | cut -f 3)"
  DECLARED_DOMAIN="$(printf '%s\n' "$declaration" | cut -f 4)"
  DECLARED_VERSION="$(printf '%s\n' "$declaration" | cut -f 5)"
  DECLARED_CHECKSUM="$(printf '%s\n' "$declaration" | cut -f 6)"
  if [ "$DECLARED_VERSION" != "$expected_version" ]; then
    echo "[forward-migration] FATAL: migration version mismatch for ${artifact_path}" >&2
    exit 1
  fi
}

prepare_canonical_ledger() {
  ledger_database="$1"
  validate_database_identifier "$ledger_database"
  if [ ! -f "$LEDGER_BOOTSTRAP" ]; then
    echo "[forward-migration] FATAL: canonical ledger bootstrap missing: ${LEDGER_BOOTSTRAP}" >&2
    exit 1
  fi
  validate_client_file_path "$APPLICATION_MIGRATION_MANIFEST"
  validate_client_file_path "$LEGACY_NODE_MIGRATION_DECLARATIONS"
  validate_client_file_path "$VERIFIED_CHECKSUM_ADOPTIONS"
  validate_client_file_path "$VERIFIED_DIVERGENT_ADOPTIONS"
  validate_client_file_path "$VERIFIED_CROSS_SOURCE_ADOPTIONS"
  validate_client_file_path "$VERIFIED_CANONICAL_ADOPTIONS"
  echo "[forward-migration] Converging canonical ledger in ${ledger_database}..."
  psql -X -q -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$ledger_database" \
    -v ON_ERROR_STOP=1 \
    -c "CREATE TEMP TABLE onex_application_migration_manifest (
          artifact_path TEXT NOT NULL,
          migration_stream TEXT NOT NULL,
          owner TEXT NOT NULL,
          domain TEXT NOT NULL,
          version TEXT NOT NULL,
          checksum TEXT NOT NULL,
          PRIMARY KEY (artifact_path),
          UNIQUE (migration_stream, domain, version)
        ); CREATE TEMP TABLE onex_legacy_node_migration_declarations (
          migration_stream TEXT NOT NULL,
          owner TEXT NOT NULL,
          domain TEXT NOT NULL,
          version TEXT NOT NULL PRIMARY KEY,
          source_checksum TEXT NOT NULL,
          ticket TEXT NOT NULL
        ); CREATE TEMP TABLE onex_verified_checksum_adoptions (
          version TEXT NOT NULL PRIMARY KEY,
          source_checksum TEXT NOT NULL,
          manifest_checksum TEXT NOT NULL,
          ticket TEXT NOT NULL,
          receipt_sha256 TEXT NOT NULL,
          verified_at TEXT NOT NULL
        ); CREATE TEMP TABLE onex_verified_divergent_adoptions (
          version TEXT NOT NULL PRIMARY KEY,
          source_checksum TEXT NOT NULL,
          manifest_checksum TEXT NOT NULL,
          ticket TEXT NOT NULL,
          receipt_sha256 TEXT NOT NULL,
          verified_at TEXT NOT NULL
        ); CREATE TEMP TABLE onex_verified_cross_source_adoptions (
          version TEXT NOT NULL PRIMARY KEY,
          node_source_checksum TEXT NOT NULL,
          omnimarket_source_checksum TEXT NOT NULL,
          manifest_checksum TEXT NOT NULL,
          node_applied_at TEXT NOT NULL,
          omnimarket_applied_at TEXT NOT NULL,
          reconciled_applied_at TEXT NOT NULL,
          ticket TEXT NOT NULL,
          receipt_sha256 TEXT NOT NULL,
          verified_at TEXT NOT NULL
        ); CREATE TEMP TABLE onex_verified_canonical_adoptions (
          version TEXT NOT NULL PRIMARY KEY,
          source_checksum TEXT NOT NULL,
          manifest_checksum TEXT NOT NULL,
          ticket TEXT NOT NULL,
          receipt_sha256 TEXT NOT NULL,
          verified_at TEXT NOT NULL
        )" \
    -c "\copy onex_application_migration_manifest FROM '${APPLICATION_MIGRATION_MANIFEST}' WITH (FORMAT text, DELIMITER E'\t')" \
    -c "\copy onex_legacy_node_migration_declarations FROM '${LEGACY_NODE_MIGRATION_DECLARATIONS}' WITH (FORMAT text, DELIMITER E'\t')" \
    -c "\copy onex_verified_checksum_adoptions FROM '${VERIFIED_CHECKSUM_ADOPTIONS}' WITH (FORMAT text, DELIMITER E'\t')" \
    -c "\copy onex_verified_divergent_adoptions FROM '${VERIFIED_DIVERGENT_ADOPTIONS}' WITH (FORMAT text, DELIMITER E'\t')" \
    -c "\copy onex_verified_cross_source_adoptions FROM '${VERIFIED_CROSS_SOURCE_ADOPTIONS}' WITH (FORMAT text, DELIMITER E'\t')" \
    -c "\copy onex_verified_canonical_adoptions FROM '${VERIFIED_CANONICAL_ADOPTIONS}' WITH (FORMAT text, DELIMITER E'\t')" \
    -f "$LEDGER_BOOTSTRAP"
}

# Return 0 only when the version is already present and its canonical metadata
# is safe to skip.  Content hashes must match byte-for-byte.  A
# legacy_attestation row is deliberately distinguishable and can never satisfy
# an active node migration probe: it proves a source record, not file bytes.
migration_is_applied() {
  ledger_database="$1"
  ledger_stream="$2"
  ledger_owner="$3"
  ledger_domain="$4"
  ledger_version="$5"
  expected_checksum="$6"
  validate_migration_identity "$ledger_version"

  ledger_row="$(
    psql -X -qAt -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$ledger_database" \
      -v ON_ERROR_STOP=1 \
      -v ledger_stream="$ledger_stream" \
      -v ledger_version="$ledger_version" \
      -v ledger_domain="$ledger_domain" \
      -f - <<'EOSQL'
SELECT checksum || '|' || checksum_kind || '|' || owner || '|' || provenance
          FROM platform_catalog.schema_migrations
          WHERE migration_stream = :'ledger_stream'
            AND domain = :'ledger_domain'
            AND version = :'ledger_version';
EOSQL
  )"
  if [ -z "$ledger_row" ]; then
    return 1
  fi

  recorded_checksum="$(printf '%s\n' "$ledger_row" | cut -d '|' -f 1)"
  recorded_kind="$(printf '%s\n' "$ledger_row" | cut -d '|' -f 2)"
  recorded_owner="$(printf '%s\n' "$ledger_row" | cut -d '|' -f 3)"

  if [ "$recorded_owner" != "$ledger_owner" ]; then
    echo "[forward-migration] FATAL: double migration declaration for ${ledger_stream}:${ledger_domain}:${ledger_version} (recorded owner ${recorded_owner}, declared ${ledger_owner})" >&2
    exit 1
  fi
  case "$recorded_kind" in
    content_sha256)
      if [ "$recorded_checksum" != "$expected_checksum" ]; then
        echo "[forward-migration] FATAL: conflicting migration checksum for ${ledger_stream}:${ledger_domain}:${ledger_version}" >&2
        echo "[forward-migration]   recorded ${recorded_checksum} (applied on THIS lane), file on disk ${expected_checksum}" >&2
        echo "[forward-migration]   An already-applied migration was edited in place." >&2
        echo "[forward-migration]   Ask the lane -- not the manifest -- whether a migration is applied:" >&2
        echo "[forward-migration]     uv run --frozen python scripts/migrations/check_migration_applied_on_lane.py --version ${ledger_version} ..." >&2
        echo "[forward-migration]   Admit a proven schema-equivalent revision with:" >&2
        echo "[forward-migration]     uv run --frozen python scripts/migrations/verify_migration_checksum_adoption.py --emit-adoptions ... (OMN-17139)" >&2
        exit 1
      fi
      ;;
    legacy_attestation)
      echo "[forward-migration] FATAL: active migration ${ledger_version} has only a legacy checksum attestation" >&2
      exit 1
      ;;
    *)
      echo "[forward-migration] FATAL: unknown checksum kind '${recorded_kind}' for ${ledger_version}" >&2
      exit 1
      ;;
  esac
  return 0
}

record_migration() {
  ledger_database="$1"
  ledger_stream="$2"
  ledger_owner="$3"
  ledger_domain="$4"
  ledger_version="$5"
  ledger_checksum="$6"
  ledger_provenance="$7"
  validate_migration_identity "$ledger_version"
  if ! printf '%s' "$ledger_checksum" | grep -Eq '^[0-9a-f]{64}$'; then
    echo "[forward-migration] FATAL: malformed SHA-256 for ${ledger_version}" >&2
    exit 1
  fi

  psql -X -q -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$ledger_database" \
    -v ON_ERROR_STOP=1 \
    -v ledger_stream="$ledger_stream" \
    -v ledger_owner="$ledger_owner" \
    -v ledger_domain="$ledger_domain" \
    -v ledger_version="$ledger_version" \
    -v ledger_checksum="$ledger_checksum" \
    -v ledger_provenance="$ledger_provenance" \
    -f - <<'EOSQL'
INSERT INTO platform_catalog.schema_migrations (
          migration_stream, owner, domain, version, checksum, checksum_kind, provenance
        ) VALUES (
          :'ledger_stream', :'ledger_owner', :'ledger_domain', :'ledger_version',
          :'ledger_checksum', 'content_sha256', :'ledger_provenance'
        );
EOSQL
}

database_exists() {
  candidate_database="$1"
  validate_database_identifier "$candidate_database"
  [ "$(
    psql -X -qAt -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
      -v ON_ERROR_STOP=1 -v candidate_database="$candidate_database" \
      -f - <<'EOSQL'
SELECT count(*) FROM pg_database WHERE datname = :'candidate_database';
EOSQL
  )" = "1" ]
}

import_ledger_stage() {
  target_database="$1"
  stage_file="$2"
  if [ ! -s "$stage_file" ]; then
    return 0
  fi
  validate_client_file_path "$stage_file"

  psql -X -q -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$target_database" \
    -v ON_ERROR_STOP=1 \
    -c "BEGIN; CREATE TEMP TABLE onex_migration_import_stage (
          migration_stream TEXT NOT NULL,
          owner TEXT NOT NULL,
          domain TEXT NOT NULL,
          version TEXT NOT NULL,
          checksum TEXT NOT NULL,
          checksum_kind TEXT NOT NULL,
          applied_at TIMESTAMPTZ NOT NULL,
          provenance TEXT NOT NULL
        ) ON COMMIT DROP" \
    -c "\copy onex_migration_import_stage FROM '${stage_file}' WITH (FORMAT csv)" \
    -f - <<'EOSQL'
DO $import_validation$
BEGIN
  IF EXISTS (
    SELECT 1 FROM onex_migration_import_stage
    WHERE NOT (
      migration_stream = 'omninode-cloud'
      AND owner = 'service:onex_api'
      AND domain = 'legacy_unclassified'
    )
  ) THEN
    RAISE EXCEPTION 'unknown migration stream/domain declaration in import';
  END IF;
  IF EXISTS (
    SELECT 1 FROM onex_migration_import_stage
    WHERE checksum !~ '^[0-9a-f]{64}$'
       OR checksum_kind NOT IN ('content_sha256', 'legacy_attestation')
  ) THEN
    RAISE EXCEPTION 'malformed migration checksum in import';
  END IF;
  IF EXISTS (
    SELECT 1
    FROM onex_migration_import_stage
    GROUP BY migration_stream, domain, version
    HAVING count(*) > 1
  ) THEN
    RAISE EXCEPTION 'duplicate migration version in import';
  END IF;
  IF EXISTS (
    SELECT 1
    FROM onex_migration_import_stage incoming
    JOIN platform_catalog.schema_migrations existing
      USING (migration_stream, domain, version)
    WHERE incoming.checksum <> existing.checksum
  ) THEN
    RAISE EXCEPTION 'conflicting migration checksum in import';
  END IF;
  IF EXISTS (
    SELECT 1
    FROM onex_migration_import_stage incoming
    JOIN platform_catalog.schema_migrations existing
      USING (migration_stream, domain, version)
    WHERE incoming.checksum = existing.checksum
      AND (
        incoming.owner <> existing.owner
        OR incoming.checksum_kind <> existing.checksum_kind
        OR incoming.applied_at <> existing.applied_at
        OR incoming.provenance <> existing.provenance
      )
  ) THEN
    RAISE EXCEPTION 'double migration declaration in import';
  END IF;
END
$import_validation$;

INSERT INTO platform_catalog.schema_migrations (
  migration_stream, owner, domain, version, checksum, checksum_kind,
  applied_at, provenance
)
SELECT incoming.migration_stream, incoming.owner, incoming.domain, incoming.version,
       incoming.checksum, incoming.checksum_kind, incoming.applied_at,
       incoming.provenance
FROM onex_migration_import_stage incoming
WHERE NOT EXISTS (
  SELECT 1
  FROM platform_catalog.schema_migrations existing
  WHERE existing.migration_stream = incoming.migration_stream
    AND existing.domain = incoming.domain
    AND existing.version = incoming.version
);
COMMIT;
EOSQL
}

import_cloud_history() {
  target_database="$1"
  cloud_database="${OMNINODE_CLOUD_HISTORY_DB:-omninode_cloud}"
  validate_database_identifier "$cloud_database"
  if [ "$SLOT_ACTIVE" -eq 1 ]; then
    cloud_database="${cloud_database}_${ONEX_DB_SLOT}"
    slot_fence_assert "$cloud_database" "cloud history database"
  fi
  if ! database_exists "$cloud_database"; then
    echo "[forward-migration] Historical cloud database ${cloud_database} absent; no cloud history to import."
    return 0
  fi

  if [ "$SLOT_ACTIVE" -eq 1 ]; then
    slot_verify_migration_identity "$cloud_database" || exit 4
  fi
  stage_file="$(mktemp)"
  validate_client_file_path "$CLOUD_MIGRATION_ALIASES"
  psql -X -q -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$cloud_database" \
    -v ON_ERROR_STOP=1 \
    -c "CREATE TEMP TABLE onex_cloud_migration_alias (
          migration_name TEXT PRIMARY KEY,
          runner_version TEXT NOT NULL UNIQUE
        )" \
    -c "CREATE TEMP TABLE onex_cloud_migration_export (
          migration_stream TEXT NOT NULL,
          owner TEXT NOT NULL,
          domain TEXT NOT NULL,
          version TEXT NOT NULL,
          checksum TEXT NOT NULL,
          checksum_kind TEXT NOT NULL,
          applied_at TIMESTAMPTZ NOT NULL,
          provenance TEXT NOT NULL
        )" \
    -c "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY" \
    -c "\copy onex_cloud_migration_alias FROM '${CLOUD_MIGRATION_ALIASES}' WITH (FORMAT text, DELIMITER E'\t')" \
    -f - <<'EOSQL' >"$stage_file"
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
EOSQL
  import_ledger_stage "$target_database" "$stage_file"
  rm -f "$stage_file"
}

# Validate the complete checked-in application declaration surface before
# either database is mutated. Service-only invocations with no node tree keep
# using only the separate flat ledger and do not bootstrap an application DB.
if [ -d "$NODE_MIGRATIONS_DIR" ]; then
  validate_application_migration_manifest
fi

# ---------------------------------------------------------------------------
# 0. Re-assert deployment-owned LOGIN credentials on warm volumes (OMN-16993)
# ---------------------------------------------------------------------------
# docker/migrations/forward/000_create_multiple_databases.sh mints the LOGIN +
# password for the topology-governed principals in its LOGIN_ONLY_ROLE_MAP
# (Phase 2b, OMN-16843). That script is a `.sh` under
# /docker-entrypoint-initdb.d, so Postgres runs it ONLY on a fresh volume —
# and the loop below at section 2 only ever applies `*.sql`. Consequence: on
# every warm volume the role exists (099 creates it NOLOGIN on purpose, since
# 094's invariant keeps credential material out of migrations) with
# rolcanlogin=false and rolpassword NULL, while OMNINODE_INTERNAL_DB_URL
# resolves fine and then fails at connect.
#
# That is exactly what shipped on the stability lane: its postgres container
# was recreated 2026-08-28T20:14Z on a pre-existing volume, so `omninode_runtime`
# stayed NOLOGIN and node_projection_session_replay DLQ'd 100% of its topic on
# `password authentication failed` — ~26 failures/second — while offsets kept
# committing and the runtime kept reporting healthy.
#
# This phase closes that seam: the warm-volume runner is the one sanctioned
# path that runs on EVERY compose up, so it re-asserts the same credential
# from the same authority (the compose environment that also renders
# OMNINODE_INTERNAL_DB_URL) that the fresh-volume seam uses. No credential
# material is committed; an unset variable is skipped exactly as the bootstrap
# skips it, so an unprovisioned lane gets no half-configured role.
#
# Deliberately NOT reused here: grant_role_to_database() / revoke_cross_db_access().
# These principals' AUTHORIZATION is owned by the topology instance and issued
# by the topology-derived migrations; widening it here would hand the role
# CREATE on schema public, which exempts it from FORCE row-level security.
# LOGIN + PASSWORD and nothing else.
#
# The entry format mirrors the bootstrap's LOGIN_ONLY_ROLE_MAP bash array, one
# "role:PASSWORD_ENV_VAR" per element. The two lists are pinned in agreement by
# tests/unit/infra/test_warm_volume_login_credential_omn16993.py, so this copy
# cannot silently drift from the fresh-volume one.
reassert_login_only_role_credential() {
  role_name="$1"
  password_var="$2"
  role_password=""

  # Committed constants, but validate before the eval indirection and before
  # either name reaches a SQL identifier / string literal regardless.
  case "$password_var" in
    ""|*[!A-Z0-9_]*)
      echo "[forward-migration]   FAIL: malformed password var '${password_var}'" >&2
      return 1
      ;;
  esac
  case "$role_name" in
    ""|*[!a-z0-9_]*)
      echo "[forward-migration]   FAIL: malformed role name '${role_name}'" >&2
      return 1
      ;;
  esac

  # POSIX sh has no ${!var}; eval is the portable indirection. The value is
  # never echoed, never passed in argv, and reaches psql only on stdin.
  eval "role_password=\${${password_var}:-}"

  if [ -z "$role_password" ]; then
    echo "[forward-migration]   skip  ${role_name} (${password_var} not set)"
    return 0
  fi

  # Same hex-only contract the bootstrap's validate_password() enforces
  # (openssl rand -hex 32). A placeholder or a quoted value is a provisioning
  # defect, not something to paper over.
  #
  # Deliberately STRICTER than the bootstrap, which counts an invalid password
  # as a SKIP and carries on. A skip is right for an ABSENT credential (the lane
  # has not been provisioned) and wrong for a MALFORMED one: skipping there is
  # how a lane ends up looking provisioned while its projections cannot connect,
  # which is the defect this section exists to close. Returning non-zero under
  # `set -e` leaves migrations_complete FALSE and migration-gate UNHEALTHY, so
  # the lane refuses to start the runtime rather than starting it blind.
  case "$role_password" in
    *[!0-9a-fA-F]*)
      echo "[forward-migration]   FAIL: ${password_var} is not hex — refusing to set ${role_name}'s credential" >&2
      return 1
      ;;
  esac

  # Defence in depth: hex-only means a quote cannot appear, but double any
  # single quote anyway before interpolating into the SQL literal.
  escaped_password=$(printf '%s' "$role_password" | sed "s/'/''/g")

  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q <<EOSQL
DO \$reassert_login\$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = '${role_name}') THEN
    CREATE ROLE "${role_name}" WITH
      LOGIN
      NOSUPERUSER
      NOBYPASSRLS
      NOCREATEDB
      NOCREATEROLE
      NOREPLICATION
      PASSWORD '${escaped_password}';
  ELSE
    -- Pre-existing role: touch LOGIN + PASSWORD only. Every other attribute is
    -- asserted by the topology-derived migrations; re-asserting them here would
    -- demand role-administration privileges this seam does not need (094).
    ALTER ROLE "${role_name}" WITH LOGIN PASSWORD '${escaped_password}';
  END IF;
END
\$reassert_login\$;
EOSQL

  echo "[forward-migration]   ok    ${role_name} LOGIN credential asserted"

  # POSIX sh has no function-scoped variables; drop the credential from the
  # shell rather than leave it live for the remaining ~200 lines of migrations.
  unset role_password escaped_password
}

if [ "$SLOT_ACTIVE" -eq 1 ]; then
  slot_skip_role_seam "login-only role credentials (section 0)"
else
  echo "[forward-migration] Re-asserting deployment-owned login credentials..."
  # LOGIN_ONLY_ROLE_MAP — entries are quoted individually rather than split out of
  # one string so the loop needs no word splitting to stay correct.
  for login_role_entry in \
    "omninode_runtime:OMNINODE_RUNTIME_PASSWORD" \
    "tenant_projection_writer:TENANT_PROJECTION_WRITER_PASSWORD" \
    "chain_canary_reader:CHAIN_CANARY_READER_PASSWORD" \
    "gateway_runtime:GATEWAY_RUNTIME_PASSWORD" \
  ; do
    entry_role_name=${login_role_entry%%:*}
    entry_password_var=${login_role_entry#*:}
    reassert_login_only_role_credential "$entry_role_name" "$entry_password_var"
  done
fi

# ---------------------------------------------------------------------------
# 1. Ensure service-owned schema_migrations tracking table exists (idempotent)
# ---------------------------------------------------------------------------
echo "[forward-migration] Ensuring service migration ledger exists in ${PGDB}..."

psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -c "
CREATE TABLE IF NOT EXISTS public.schema_migrations (
    migration_id TEXT PRIMARY KEY,
    applied_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    checksum     TEXT NOT NULL,
    source_set   TEXT NOT NULL
);
"

# ---------------------------------------------------------------------------
# 1a. Clear the sentinel at the start of every run (OMN-13062)
# ---------------------------------------------------------------------------
# This ensures that any mid-run failure leaves migrations_complete=FALSE so
# the migration-gate healthcheck stays UNHEALTHY. The sentinel is only set
# TRUE as the very last act of this script (after all migrations succeed).
# We use a conditional UPDATE so this is a no-op on volumes that have not
# yet applied migration 037 (migrations_complete column may not exist yet).
echo "[forward-migration] Clearing migration sentinel (will be re-set on successful completion)..."
psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -c "
DO \$\$
BEGIN
  IF EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_schema = 'public'
      AND table_name = 'db_metadata'
      AND column_name = 'migrations_complete'
  ) THEN
    UPDATE public.db_metadata
    SET migrations_complete = FALSE,
        updated_at = NOW()
    WHERE id = TRUE;
  END IF;
END;
\$\$;
" 2>/dev/null || true

# ---------------------------------------------------------------------------
# 2. Apply pending migrations in sorted order
# ---------------------------------------------------------------------------
echo "[forward-migration] Scanning ${MIGRATIONS_DIR} for pending migrations..."

APPLIED=0
SKIPPED=0

for migration_file in $(ls "${MIGRATIONS_DIR}"/*.sql | sort); do
  filename=$(basename "$migration_file")
  migration_id="docker/${filename}"

  # Honour skip-manifest: treat manifest-listed migrations as already applied
  if is_skipped_by_manifest "${migration_id}"; then
    echo "[forward-migration]   skip  ${filename} (skip-manifest)"
    SKIPPED=$((SKIPPED + 1))
    # Record in the service-owned ledger so the table stays consistent.
    psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
      -c "INSERT INTO public.schema_migrations (migration_id, checksum, source_set)
          VALUES ('${migration_id}', 'skip-manifest', 'docker')
          ON CONFLICT (migration_id) DO NOTHING;"
    continue
  fi

  # The flat set belongs to the separate omnibase_infra service database.  Its
  # runner/ledger remain out of the unified application-database scope.
  already_applied=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
    -tAc "SELECT 1 FROM public.schema_migrations WHERE migration_id = '${migration_id}'" 2>/dev/null || true)

  if [ "$already_applied" = "1" ]; then
    echo "[forward-migration]   skip  ${filename} (already applied)"
    SKIPPED=$((SKIPPED + 1))
    continue
  fi

  if [ "$SLOT_ACTIVE" -eq 1 ] && slot_flat_migration_undeliverable "$filename"; then
    echo "[forward-migration]   skip  ${filename} (UNDELIVERABLE in cross-database-flat-migrations.yaml; a slot's confined principals cannot apply it and no managed lane does)"
    SKIPPED=$((SKIPPED + 1))
    continue
  fi

  assert_migration_lock_still_held "applying ${filename}"
  echo "[forward-migration]   apply ${filename}..."

  # Apply migration then record in tracking table
  ensure_directive_database "$migration_file"
  apply_file="$(slot_migration_file "$migration_file")" || exit 4
  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
    -v ON_ERROR_STOP=1 -f "$apply_file"
  [ "$apply_file" = "$migration_file" ] || rm -f "$apply_file"

  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
    -c "INSERT INTO public.schema_migrations (migration_id, checksum, source_set)
        VALUES ('${migration_id}', 'applied-by-runner', 'docker')
        ON CONFLICT (migration_id) DO NOTHING;"

  echo "[forward-migration]   done  ${filename}"
  APPLIED=$((APPLIED + 1))
done

# ---- BEGIN application internal schema provisioning seam (OMN-18926) ----
# Without this seam the node corpus cannot build ${NODE_PGDB} from EMPTY.
#
# WHAT WAS BROKEN
# ---------------
# `omninode_internal` is the APPLICATION database's own schema and more than
# thirty node migrations write into it. Nothing DELIVERABLE created it:
#   - 098_create_omninode_internal_schema.sql is the only flat migration whose
#     CREATE SCHEMA targets that database, and it is declared `undeliverable`
#     in cross-database-flat-migrations.yaml (OMN-15819). The runner prints
#     UNDELIVERABLE and moves on, so its SQL never executes on any lane.
#   - 100_create_gateway_link_health.sql creates the schema but is a FLAT
#     migration, so it runs against ${PGDB}, never against ${NODE_PGDB}.
#   - The node files that mention CREATE SCHEMA only do so in PROSE.
#     nodes/node_projection_registration/0005_create_projection_watermarks.sql
#     records that it used to issue the statement and no longer does.
# A warm lane carries the schema only as applied history from that retired
# revision of 0005.
#
# Measured 2026-09-20 against a genuinely fresh database pair on the .201 dev
# lane's Postgres: 107 migrations apply cleanly, then the first node migration
# that needs the schema --
# nodes/node_gateway_link_health_write_effect/0001_create_gateway_link_health.sql
# -- raises `ERROR: division by zero` from its own precondition probe and the
# run exits 3. A fresh staging build, a disaster-recovery rebuild of the
# application database, and every pre-PR verify slot (epic OMN-18888, AC-1) hit
# it.
#
# WHY A RUNNER SEAM AND NOT A MIGRATION
# --------------------------------------
# Because that is already how this corpus provisions a schema, and the other
# option is barred. `platform_catalog` -- the only other non-system schema a
# fresh ${NODE_PGDB} carries -- is created by the SUPERUSER from here, in
# _ledger/bootstrap.sql, not by any migration. The rule the corpus already
# follows is: the RUNNER provisions SCHEMAS, the CORPUS provisions the OBJECTS
# inside them. `omninode_internal` was simply never added to the provisioned
# set.
#
# The alternative -- a node migration issuing CREATE SCHEMA -- is refused for
# every file in the corpus by
# tests/unit/db/test_migration_no_database_level_privilege_omn16759.py, and
# that gate was written by two production incidents: OMN-16249 (stalled deploy
# 32301533344) and OMN-16759, whose `permission denied for database
# omnibase_infra` aborted EVERY onex-dev staging deploy (run 33080116991).
# CREATE SCHEMA needs CREATE on the DATABASE, which role_omnidash does not hold
# on the managed lane, and IF NOT EXISTS does not help because Postgres checks
# the privilege BEFORE it checks existence.
#
# This seam runs as ${PGUSER}, the same identity that already creates
# platform_catalog here, so it needs no database-level grant and reintroduces
# no database-level privilege anywhere. The OMN-16759 objection is answered by
# REMOVING THE NEED for the privilege, not by granting it -- which is why this
# change adds no exemption to that gate and
# tests/unit/db/test_application_internal_schema_provisioning_omn18926.py
# asserts the gate still holds over the whole corpus.
#
# GRANTS ARE DELIBERATELY NOT ISSUED HERE. The corpus already issues
# `GRANT USAGE ON SCHEMA omninode_internal TO omninode_runtime` from each
# migration that needs it; re-issuing them here would fork one decision across
# two owners. This seam creates the schema and stops.
#
# NO-OP ON A WARM LANE. CREATE SCHEMA IF NOT EXISTS against a lane that already
# has the schema changes nothing -- not its owner, not its ACL. Readback on the
# .201 dev lane before and after: `omninode_internal | owner=postgres |
# acl=postgres=UC/postgres,omninode_runtime=U/postgres,jake_ro=U/postgres`,
# byte-identical.
#
# SCOPE. This runner is the compose lanes, the pre-PR verify slots and the
# legacy-RDS fixture proof. The managed k3s lane applies its corpus through a
# separate inline runner in omninode_infra/k8s/migrations/*.yaml, which this
# change does not reach; that lane's RDS database already carries the schema,
# and giving its runner the same seam is tracked separately.
APPLICATION_INTERNAL_SCHEMA="omninode_internal"

provision_application_internal_schema() {
  schema_database="$1"
  validate_database_identifier "$schema_database"
  slot_fence_assert "$schema_database" "application schema database"

  echo "[forward-migration] Provisioning ${APPLICATION_INTERNAL_SCHEMA} in ${schema_database}..."

  if ! psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$schema_database" \
    -v ON_ERROR_STOP=1 -q -c "CREATE SCHEMA IF NOT EXISTS ${APPLICATION_INTERNAL_SCHEMA};"; then
    echo "[forward-migration] FATAL: could not create schema ${APPLICATION_INTERNAL_SCHEMA} in ${schema_database} as ${PGUSER} -- every node migration that writes into it will fail, the first being nodes/node_gateway_link_health_write_effect/0001_create_gateway_link_health.sql (OMN-18926)" >&2
    exit 3
  fi

  # READ IT BACK, and fail with a NAMED reason rather than letting the node
  # corpus discover the absence. The corpus asserts this precondition with
  # `SELECT 1 / count(*)`, so an absent schema surfaces there as
  # `ERROR: division by zero` -- a true failure with a useless reason, three
  # minutes and 107 migrations after the actual cause. This check is the same
  # verdict named at the point it can still be explained.
  schema_present=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$schema_database" -tAc \
    "SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname = '${APPLICATION_INTERNAL_SCHEMA}'")
  if [ "$schema_present" != "1" ]; then
    echo "[forward-migration] FATAL: ${APPLICATION_INTERNAL_SCHEMA} is still absent from ${schema_database} after CREATE SCHEMA IF NOT EXISTS reported success -- refusing to start the node phase, which would fail on a precondition probe with an unnamed division-by-zero (OMN-18926)" >&2
    unset schema_present
    exit 3
  fi

  echo "[forward-migration]   ok    ${APPLICATION_INTERNAL_SCHEMA} present in ${schema_database}"
  unset schema_present
}
# ---- END application internal schema provisioning seam (OMN-18926) ----

# Converge only the unified application database when this invocation actually
# carries the node migration tree. omnibase_infra remains a separate
# service-owned database under plan section 0.1.
if [ -d "$NODE_MIGRATIONS_DIR" ]; then
  prepare_canonical_ledger "$NODE_PGDB"
  import_cloud_history "$NODE_PGDB"
  provision_application_internal_schema "$NODE_PGDB"
fi

# ---------------------------------------------------------------------------
# 3. Auto-discover and apply node-owned migrations (OMN-12559)
# ---------------------------------------------------------------------------
# Walk ${NODE_MIGRATIONS_DIR}/<node>/*.sql. Within each node directory files
# are applied in sorted (lexical) order. Each file is tracked under the
# namespaced id  node:<node>:<filename>  so the infra numeric sequence is
# never collided with and no renumber is ever required.
NODE_APPLIED=0
NODE_SKIPPED=0

if [ -d "${NODE_MIGRATIONS_DIR}" ]; then
  echo "[forward-migration] Scanning ${NODE_MIGRATIONS_DIR} for node-owned migrations in ${NODE_PGDB}..."

  # Iterate node directories in sorted order for deterministic application.
  for node_dir in $(ls -d "${NODE_MIGRATIONS_DIR}"/*/ 2>/dev/null | sort); do
    node_name=$(basename "$node_dir")

    # Skip directories with no .sql files.
    if ! ls "${node_dir}"*.sql >/dev/null 2>&1; then
      continue
    fi

    for migration_file in $(ls "${node_dir}"*.sql | sort); do
      filename=$(basename "$migration_file")
      migration_id="node:${node_name}:${filename}"
      migration_checksum="$(file_sha256 "$migration_file")"

      # ---- BEGIN fenced-id skip (OMN-15336) ----
      # FIRST, ahead of the ledger probe and the apply. Skip and count it;
      # never apply it, never record it in schema_migrations.
      #
      # OMN-15379: the lane-scoped release is checked INSIDE the fenced branch,
      # never beside it. An id that is not fenced never consults the release
      # set, and the release set can therefore only ever un-gate a strict subset
      # of the fence — it can never gate or un-gate anything else.
      if is_fenced_node_migration "${migration_id}"; then
        if is_lane_released_node_migration "${migration_id}"; then
          echo "[forward-migration]   RELEASED on lane '${ONEX_MIGRATION_LANE}' (operator ruling 15, OMN-15379): ${migration_id}"
          # Fall through to the normal already-applied probe + apply + record.
        else
          echo "[forward-migration]   SKIP (operator-gated, see OMN-14974/OMN-15313/OMN-15335/OMN-15343): ${migration_id}"
          NODE_SKIPPED=$((NODE_SKIPPED + 1))
          continue
        fi
      fi
      # ---- END fenced-id skip (OMN-15336) ----

      artifact_path="nodes/${node_name}/${filename}"
      resolve_application_migration "$artifact_path" "$migration_id"
      if [ "$DECLARED_CHECKSUM" != "$migration_checksum" ]; then
        echo "[forward-migration] FATAL: conflicting migration checksum for ${migration_id}" >&2
        exit 1
      fi

      if migration_is_applied \
        "$NODE_PGDB" "$DECLARED_STREAM" "$DECLARED_OWNER" "$DECLARED_DOMAIN" \
        "$migration_id" "$migration_checksum"; then
        echo "[forward-migration]   skip  ${migration_id} (already applied)"
        NODE_SKIPPED=$((NODE_SKIPPED + 1))
        continue
      fi

      # ---- BEGIN unclassified FORCE ROW LEVEL SECURITY guard call (OMN-15336 item 4) ----
      # Reached only for a migration that (a) is not in the fence manifest at
      # all -- an already-fenced id was already handled above, released or
      # not -- (b) is not in the grandfather snapshot -- already vendored and
      # already applying, before this guard existed, see
      # GRANDFATHER_MANIFEST's definition above -- and (c) has never applied
      # on this database -- the ledger probe just above returned false. See
      # the guard's own definition for why all three conditions are required.
      if ! is_fenced_node_migration "${migration_id}" \
         && ! is_grandfathered_force_rls_migration "${migration_id}" \
         && migration_declares_unclassified_force_rls "$migration_file"; then
        echo "[forward-migration] FATAL: ${migration_id} enables FORCE ROW LEVEL SECURITY" \
          "but is not in the operator fence manifest (${FENCE_MANIFEST})." \
          "This migration has never applied on this database. Classify it" \
          "before it may run: add a fence entry citing the owning ticket to" \
          "${FENCE_MANIFEST} (with a lane release only if an operator ruling" \
          "authorizes one). NOTHING was applied by this migration." >&2
        exit 1
      fi
      # ---- END unclassified FORCE ROW LEVEL SECURITY guard call (OMN-15336 item 4) ----

      assert_migration_lock_still_held "applying ${migration_id}"
      echo "[forward-migration]   apply ${migration_id}..."

      apply_file="$(slot_migration_file "$migration_file")" || exit 4
      psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$NODE_PGDB" \
        -v ON_ERROR_STOP=1 -f "$apply_file"
      [ "$apply_file" = "$migration_file" ] || rm -f "$apply_file"

      record_migration \
        "$NODE_PGDB" "$DECLARED_STREAM" "$DECLARED_OWNER" "$DECLARED_DOMAIN" \
        "$migration_id" "$migration_checksum" \
        "file:nodes/${node_name}/${filename}"

      echo "[forward-migration]   done  ${migration_id}"
      NODE_APPLIED=$((NODE_APPLIED + 1))
    done
  done
else
  echo "[forward-migration] No node migrations dir at ${NODE_MIGRATIONS_DIR} — skipping node discovery."
fi

echo "[forward-migration] Complete: ${APPLIED} infra applied, ${SKIPPED} infra skipped; ${NODE_APPLIED} node applied, ${NODE_SKIPPED} node skipped."

# ---------------------------------------------------------------------------
# 3b. Re-assert deployment-owned least-privilege GRANTS (OMN-18060)
# ---------------------------------------------------------------------------
# ---- BEGIN login-only role grant seam (OMN-18060) ----
# Section 0 above mints LOGIN + PASSWORD for the LOGIN_ONLY_ROLE_MAP principals
# and issues no authorization at all, deliberately: grant_role_to_database()
# would hand them CREATE on schema public, and a role that can own a table is
# exempt from that table's row-level security unconditionally. That invariant is
# pinned by tests/unit/infra/test_warm_volume_login_credential_omn16993.py
# ::test_runner_never_widens_the_principal_beyond_login, which asserts the
# credential phase contains no GRANT at all. This phase is therefore a SEPARATE
# seam with its own name, its own map and its own placement — it does not widen
# the credential phase, and that test's slice deliberately ends before this one
# begins.
#
# WHY IT LIVES IN THE RUNNER RATHER THAN A FLAT MIGRATION
#
#   The grant this map delivers is on `omnibase_infra.public.delegation_workflow_state`,
#   which only a FLAT forward migration can reach: node-stream migrations run
#   against NODE_POSTGRES_DB, which every compose lane sets to
#   `omnidash_analytics`. The flat stream is FROZEN —
#   tests/unit/db/test_migration_104_retired_omn17923.py
#   ::test_surviving_stream_is_byte_identical_to_the_pre_3190_stream fingerprints
#   it byte-identically against hardcoded pre-#3190 constants over exactly 88
#   files, so ANY new flat migration fails it, at any ordinal, and only editing
#   those constants would satisfy it — which would destroy the retirement proof
#   they exist to be. Lifting that freeze is OMN-17923's to do.
#
#   The runner is the other sanctioned authority that touches this database on
#   every compose up, and it is already the authority for these principals'
#   credentials (OMN-16993). Delivering their authorization from the same seam
#   keeps role and grant in one place and re-asserts both on every up, which is
#   what makes a warm volume converge rather than drift.
#
# WHY IT RUNS HERE AND NOT IN SECTION 0
#
#   The relation is created by the flat stream, which is section 2. Asserting a
#   grant on it in section 0 would skip on every fresh volume and only land on
#   the SECOND compose up. Running after the apply loop and before the sentinel
#   means one run provisions the role and its grants together, and a failure
#   here leaves migrations_complete FALSE and the migration gate UNHEALTHY —
#   the lane refuses to start the runtime rather than starting it blind.
#
# ENTRY FORMAT: "<role>:<schema>.<table>:<col>[,<col>...]"
#
#   Each entry declares exactly: CONNECT on the current database, USAGE on the
#   named schema, and COLUMN-SCOPED SELECT on the named relation. Nothing else
#   is expressible here on purpose — no relation-wide SELECT, no ALL TABLES, no
#   write privilege of any kind, and no REVOKE. A map that could express a write
#   would eventually carry one.
#
# GATE: the grants are issued only once the target relation exists. A lane whose
#   flat stream has not created it yet logs a named skip and re-asserts on the
#   next run; a lane where the ROLE is unprovisioned (its password variable is
#   unset, so section 0 skipped it) logs a named skip too. Both are legitimate
#   states. A MISDECLARED column, a grant that did not take, or a role that
#   turns out to hold relation-wide SELECT are not: those FAIL the run.
reassert_login_only_role_grants() {
  grant_role="$1"
  grant_relation="$2"
  grant_columns="$3"

  # Committed constants, but validated before either name reaches a SQL
  # identifier or a string literal, exactly as the credential seam does.
  case "$grant_role" in
    ""|*[!a-z0-9_]*)
      echo "[forward-migration]   FAIL: malformed grant role name '${grant_role}'" >&2
      return 1
      ;;
  esac
  case "$grant_relation" in
    *.*) ;;
    *)
      echo "[forward-migration]   FAIL: grant relation '${grant_relation}' is not schema-qualified" >&2
      return 1
      ;;
  esac
  grant_schema=${grant_relation%%.*}
  grant_table=${grant_relation#*.}
  case "$grant_schema" in
    ""|*[!a-z0-9_]*)
      echo "[forward-migration]   FAIL: malformed grant schema '${grant_schema}'" >&2
      return 1
      ;;
  esac
  case "$grant_table" in
    ""|*[!a-z0-9_]*)
      echo "[forward-migration]   FAIL: malformed grant table '${grant_table}'" >&2
      return 1
      ;;
  esac
  # Reject an empty element as well as a bad character: ",," and a leading or
  # trailing comma would otherwise render as `SELECT (a,,b)` at the server.
  case "$grant_columns" in
    ""|*[!a-z0-9_,]*|,*|*,|*,,*)
      echo "[forward-migration]   FAIL: malformed grant column list '${grant_columns}' for ${grant_role}" >&2
      return 1
      ;;
  esac

  # A role that section 0 skipped (its password variable is unset) is a lane
  # that has not provisioned this principal. Absent is legitimate; the skip is
  # named so the log says which of the two states the lane is in.
  grant_role_present=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
    -X -qAt -v ON_ERROR_STOP=1 \
    -c "SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = '${grant_role}'")
  if [ "$grant_role_present" != "1" ]; then
    echo "[forward-migration]   skip  ${grant_role} grants (role not provisioned on this lane)"
    return 0
  fi

  # A column-scoped grant to a role that is exempt from row-level security is a
  # grant whose narrowness is a lie: SUPERUSER and BYPASSRLS exempt a role from
  # RLS unconditionally, and either one makes "this projection is readable by an
  # identity nothing else has" unprovable. Section 0 creates these principals
  # NOSUPERUSER NOBYPASSRLS, so this can only fire after a deliberate escalation
  # — which is exactly when stopping is right. Detection and refusal, never a
  # correcting ALTER ROLE: that would demand role-administration privileges this
  # seam does not need and does not have (094's invariant), and it belongs to
  # whoever escalated the role rather than to a migration runner.
  #
  # node_chain_canary_effect makes the same check at connect time on the live
  # DSN and refuses the readback. Both ends of that contract are asserted.
  grant_role_escalated=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
    -X -qAt -v ON_ERROR_STOP=1 \
    -c "SELECT 1 FROM pg_catalog.pg_roles
         WHERE rolname = '${grant_role}' AND (rolsuper OR rolbypassrls)")
  if [ "$grant_role_escalated" = "1" ]; then
    echo "[forward-migration]   FAIL: ${grant_role} holds SUPERUSER or BYPASSRLS; it is exempt from row-level security unconditionally, so a column-scoped grant on ${grant_relation} would not constrain it. A role administrator must remove those attributes." >&2
    return 1
  fi

  # The relation gate. to_regclass() returns NULL rather than raising for an
  # absent relation or an absent schema, so this is a probe and not a failure.
  grant_relation_present=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
    -X -qAt -v ON_ERROR_STOP=1 \
    -c "SELECT 1 WHERE to_regclass('${grant_schema}.${grant_table}') IS NOT NULL")
  if [ "$grant_relation_present" != "1" ]; then
    echo "[forward-migration]   skip  ${grant_role} grants (relation ${grant_schema}.${grant_table} does not exist yet — the flat migration stream owns it; re-asserted on the next run)"
    return 0
  fi

  # A declared column that is not on the relation is a MISDECLARATION, not a
  # timing gap: skipping it would leave the grant permanently half-applied while
  # the log reads clean. Build the readback predicate in the same pass.
  grant_privilege_predicate="has_database_privilege('${grant_role}', current_database(), 'CONNECT') AND has_schema_privilege('${grant_role}', '${grant_schema}', 'USAGE')"
  grant_column_rest="$grant_columns"
  while [ -n "$grant_column_rest" ]; do
    grant_column=${grant_column_rest%%,*}
    case "$grant_column_rest" in
      *,*) grant_column_rest=${grant_column_rest#*,} ;;
      *) grant_column_rest="" ;;
    esac
    grant_column_present=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
      -X -qAt -v ON_ERROR_STOP=1 \
      -c "SELECT 1 FROM pg_catalog.pg_attribute
           WHERE attrelid = to_regclass('${grant_schema}.${grant_table}')
             AND attname = '${grant_column}'
             AND attnum > 0
             AND NOT attisdropped")
    if [ "$grant_column_present" != "1" ]; then
      echo "[forward-migration]   FAIL: ${grant_role} grant declares column '${grant_column}', which is not on ${grant_schema}.${grant_table}" >&2
      return 1
    fi
    grant_privilege_predicate="${grant_privilege_predicate} AND has_column_privilege('${grant_role}', '${grant_schema}.${grant_table}', '${grant_column}', 'SELECT')"
  done

  # The grants themselves. GRANT is idempotent, so this is a re-assert on every
  # up rather than a one-shot; the database name goes through format(%I) so the
  # lane's POSTGRES_DB never reaches SQL as raw text.
  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q <<EOSQL
DO \$reassert_grants\$
BEGIN
  EXECUTE format('GRANT CONNECT ON DATABASE %I TO %I', current_database(), '${grant_role}');
END
\$reassert_grants\$;
GRANT USAGE ON SCHEMA "${grant_schema}" TO "${grant_role}";
GRANT SELECT (${grant_columns}) ON "${grant_schema}"."${grant_table}" TO "${grant_role}";
EOSQL

  # Read the outcome back rather than assume it. PostgreSQL does NOT raise for a
  # GRANT issued by a role without grant option on the object: it emits
  # `WARNING: no privileges were granted` and returns success. This readback is
  # the only thing that distinguishes a real grant from that silent no-op.
  #
  # has_table_privilege() answers on RELATION-level privilege only, so it is the
  # exact probe for "the column scoping has been defeated by a table-wide
  # SELECT" — which would hand this role every column the header excludes.
  grant_readback=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
    -X -qAt -v ON_ERROR_STOP=1 \
    -c "SELECT CASE
                 WHEN has_table_privilege('${grant_role}', '${grant_schema}.${grant_table}', 'SELECT')
                   THEN 'relation_wide_select'
                 WHEN ${grant_privilege_predicate}
                   THEN 'ok'
                 ELSE 'not_granted'
               END")

  if [ "$grant_readback" = "relation_wide_select" ]; then
    echo "[forward-migration]   FAIL: ${grant_role} holds RELATION-WIDE SELECT on ${grant_schema}.${grant_table}; the column scoping to (${grant_columns}) is defeated and every other column is readable" >&2
    return 1
  fi
  if [ "$grant_readback" != "ok" ]; then
    echo "[forward-migration]   FAIL: ${grant_role} does not hold CONNECT + USAGE on ${grant_schema} + SELECT (${grant_columns}) on ${grant_schema}.${grant_table} after the grants ran (readback: ${grant_readback}). A GRANT issued without grant option on the object warns and returns success; re-run as a role that owns the relation." >&2
    return 1
  fi

  echo "[forward-migration]   ok    ${grant_role} CONNECT + USAGE on ${grant_schema} + SELECT (${grant_columns}) on ${grant_schema}.${grant_table} asserted"

  unset grant_schema grant_table grant_role_present grant_relation_present grant_role_escalated
  unset grant_privilege_predicate grant_column_rest grant_column grant_column_present grant_readback
}

echo "[forward-migration] Re-asserting deployment-owned least-privilege grants..."
# LOGIN_ONLY_ROLE_GRANT_MAP — entries quoted individually so the loop needs no
# word splitting to stay correct, matching the credential map above. Every role
# named here MUST also be in that map: a grant on a principal whose credential
# this deployment does not own is authorization without provenance, and
# tests/unit/infra/test_login_only_role_grants_omn18060.py pins the subset.
if [ "$SLOT_ACTIVE" -eq 1 ]; then
  slot_skip_role_seam "login-only role grants (OMN-18060)"
else
  for grant_role_entry in \
    "chain_canary_reader:public.delegation_workflow_state:correlation_id,state,traffic_class" \
    "chain_canary_reader:public.ledger_chain:correlation_id,hop,hop_index,replay_green,verifier_verdict,chain_state" \
  ; do
    entry_grant_role=${grant_role_entry%%:*}
    entry_grant_rest=${grant_role_entry#*:}
    entry_grant_relation=${entry_grant_rest%%:*}
    entry_grant_columns=${entry_grant_rest#*:}
    reassert_login_only_role_grants \
      "$entry_grant_role" "$entry_grant_relation" "$entry_grant_columns"
  done
  # OMN-26151: the gateway_runtime grants are a data file, not shell. They are
  # writes on a DIFFERENT database (omninode_cloud), which the column-scoped
  # function above cannot express and its tests forbid it to. The file gates on
  # the role, the database and the seven tables, resets then grants the nine
  # items, and reads them back (it fails the run on any difference). A runner
  # started without the file (a test harness, a lane that does not mount it) logs
  # a named skip: the role is not provisioned there either.
  # OMN-26471: the same psql run applies tenant_identity_writer_grants.sql second
  # (one more -f, no new line): that seam also mints the writer's credential from
  # TENANT_IDENTITY_WRITER_PASSWORD, so it is in none of the credential lists above.
  gateway_grants_file=/migrations/seams/gateway_runtime_grants.sql
  if [ -f "$gateway_grants_file" ]; then psql -f "$gateway_grants_file" -f /migrations/seams/tenant_identity_writer_grants.sql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -X -q -v ON_ERROR_STOP=1; else echo "[forward-migration]   skip  gateway_runtime grants (no grants file at ${gateway_grants_file})"; fi
fi
# ---- END login-only role grant seam (OMN-18060) ----

# ---- BEGIN service-role database access seam (OMN-18438) ----
# 3b. Provision SERVICE_DB_MAP principals on a warm volume.
#
# THE SAME DEFECT, A FOURTH TIME. docker/migrations/forward/
# 000_create_multiple_databases.sh mints every principal it knows about from
# /docker-entrypoint-initdb.d, which Postgres runs ONLY when the data directory
# is empty. OMN-16993 (omninode_runtime), OMN-17138 (tenant_projection_writer)
# and OMN-18060 (chain_canary_reader) each closed that gap for one principal by
# extending the warm seam above. role_omninode was never added to any of them.
#
# Measured on the .201 dev lane 2026-09-16, on a volume created 2026-07-31:
# pg_roles held no role_omninode row, omninode_cloud held 0 tables against 78 in
# omnibase_infra, and onex-api logged 112 `password authentication failed for
# user "role_omninode"` in one hour while reporting Up (healthy) -- its /health
# route never touches the pool. That is this class's signature exactly: a DSN
# that resolves perfectly and then fails at connect.
#
# WHY THIS IS A SEPARATE SEAM AND NOT AN ENTRY IN THE MAP ABOVE
# ------------------------------------------------------------
# role_omninode is a SERVICE_DB_MAP principal, not a LOGIN_ONLY_ROLE_MAP one,
# and the two are deliberately different shapes:
#
#   * The login-only seam issues a LOGIN credential and NOTHING else --
#     tests/unit/infra/test_warm_volume_login_credential_omn16993.py
#     ::test_runner_never_widens_the_principal_beyond_login slices that phase
#     and asserts it contains no GRANT at all. That assertion is correct and
#     this seam does not weaken it: it begins well after that slice ends.
#   * Its map is pinned EQUAL to the bootstrap's LOGIN_ONLY_ROLE_MAP by the same
#     test file, so an entry here would fail that parity assertion.
#   * role_omninode needs more than a password. The bootstrap revokes CONNECT
#     from PUBLIC on every managed database, and Postgres 15+ no longer grants
#     CREATE ON SCHEMA public to PUBLIC. A role with only a LOGIN would
#     authenticate and then fail at connect, or connect and fail to create --
#     the corpus apply failing one layer further in.
#
# WHY CREATE ON SCHEMA public IS CORRECT *HERE* AND WRONG ABOVE
# ------------------------------------------------------------
# The login-only map's comment states why CREATE is refused there: a role that
# can own a table is exempt from that table's RLS unconditionally, FORCE
# included. For those three principals that would undo the isolation they exist
# to be governed by. role_omninode is the opposite case -- it is the OWNING
# login of omninode_cloud and APPLIES the corpus (docker-compose.dev-lane.yml's
# cloud-migration runs as DB_USER=role_omninode precisely so every GRANT in the
# corpus points at the right principal and the applying session is not exempt
# from the RLS this lane is the proving ground for). This seam mirrors the
# bootstrap's own grant_role_to_database() for this principal and widens it by
# nothing.
#
# WHY IT RUNS HERE AND NOT IN SECTION 0
# -------------------------------------
# Same placement reasoning as the grant seam above: after the apply loop, before
# the sentinel. A failure leaves migrations_complete FALSE and migration-gate
# UNHEALTHY, so the lane refuses to start the runtime rather than starting it
# blind.
#
# ENTRY FORMAT: "<role>:<password_var>:<database>"
#
# GATES: an ABSENT credential and an ABSENT database are both legitimate states
#   and log a named skip -- a lane that has not provisioned this principal, and
#   a lane whose volume predates the database, are each fine and re-assert on
#   the next run. A MALFORMED (non-hex) credential is NOT: skipping there is how
#   a lane ends up looking provisioned while its API cannot connect, which is
#   the defect this seam exists to close.
reassert_service_role_database_access() {
  service_role_name="$1"
  service_password_var="$2"
  service_database="$3"
  service_role_password=""

  # Committed constants, but validated before either name reaches a SQL
  # identifier or a string literal, exactly as the two seams above do.
  case "$service_password_var" in
    ""|*[!A-Z0-9_]*)
      echo "[forward-migration]   FAIL: malformed password var '${service_password_var}'" >&2
      return 1
      ;;
  esac
  case "$service_role_name" in
    ""|*[!a-z0-9_]*)
      echo "[forward-migration]   FAIL: malformed role name '${service_role_name}'" >&2
      return 1
      ;;
  esac
  case "$service_database" in
    ""|*[!a-z0-9_]*)
      echo "[forward-migration]   FAIL: malformed database name '${service_database}'" >&2
      return 1
      ;;
  esac

  # POSIX sh has no ${!var}; eval is the portable indirection. The value is
  # never echoed, never passed in argv, and reaches psql only on stdin.
  eval "service_role_password=\${${service_password_var}:-}"

  if [ -z "$service_role_password" ]; then
    echo "[forward-migration]   skip  ${service_role_name} (${service_password_var} not set)"
    return 0
  fi

  case "$service_role_password" in
    *[!0-9a-fA-F]*)
      echo "[forward-migration]   FAIL: ${service_password_var} is not hex — refusing to set ${service_role_name}'s credential" >&2
      return 1
      ;;
  esac

  # The target database is created by the bootstrap on a fresh volume. A warm
  # volume that predates that entry has neither the database nor anything that
  # needs it; name the skip and re-assert next run rather than turning the
  # migration gate UNHEALTHY on a lane that is fine.
  service_database_present=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -tAc \
    "SELECT 1 FROM pg_database WHERE datname = '${service_database}'")
  if [ "$service_database_present" != "1" ]; then
    echo "[forward-migration]   skip  ${service_role_name} (database ${service_database} absent on this lane)"
    unset service_role_password service_database_present
    return 0
  fi

  # Defence in depth: hex-only means a quote cannot appear, but double any
  # single quote anyway before interpolating into the SQL literal.
  service_escaped_password=$(printf '%s' "$service_role_password" | sed "s/'/''/g")

  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q <<EOSQL
DO \$reassert_service_role\$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = '${service_role_name}') THEN
    CREATE ROLE "${service_role_name}" WITH
      LOGIN
      NOSUPERUSER
      NOBYPASSRLS
      NOCREATEDB
      NOCREATEROLE
      NOREPLICATION
      PASSWORD '${service_escaped_password}';
  ELSE
    -- Pre-existing role: touch LOGIN + PASSWORD only, for 094's reason. Every
    -- other attribute is asserted where the role is defined.
    ALTER ROLE "${service_role_name}" WITH LOGIN PASSWORD '${service_escaped_password}';
  END IF;
END
\$reassert_service_role\$;
EOSQL

  # The credential is no longer needed; drop it before the grants below rather
  # than leave it live for the rest of the run.
  unset service_role_password service_escaped_password

  # Database-scoped access, mirroring the bootstrap's grant_role_to_database()
  # for this principal and widening it by nothing. CONNECT is issued from the
  # runner's own database; the schema grants must be issued against the target.
  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q <<EOSQL
GRANT CONNECT ON DATABASE "${service_database}" TO "${service_role_name}";
EOSQL

  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "${service_database}" -v ON_ERROR_STOP=1 -q <<EOSQL
GRANT USAGE, CREATE ON SCHEMA public TO "${service_role_name}";
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO "${service_role_name}";
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO "${service_role_name}";
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO "${service_role_name}";
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO "${service_role_name}";
EOSQL

  # READ THE GRANTS BACK. A GRANT issued without grant option on the object
  # warns and returns success rather than raising -- the trap the OMN-18060 seam
  # documents. Without this, a seam that granted nothing would log success.
  service_connect_ok=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -tAc \
    "SELECT has_database_privilege('${service_role_name}', '${service_database}', 'CONNECT')")
  if [ "$service_connect_ok" != "t" ]; then
    echo "[forward-migration]   FAIL: ${service_role_name} still lacks CONNECT on ${service_database} after the grant" >&2
    unset service_connect_ok
    return 1
  fi

  service_schema_ok=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "${service_database}" -tAc \
    "SELECT has_schema_privilege('${service_role_name}', 'public', 'USAGE') AND has_schema_privilege('${service_role_name}', 'public', 'CREATE')")
  if [ "$service_schema_ok" != "t" ]; then
    echo "[forward-migration]   FAIL: ${service_role_name} still lacks USAGE+CREATE on ${service_database}.public after the grant" >&2
    unset service_connect_ok service_schema_ok
    return 1
  fi

  echo "[forward-migration]   ok    ${service_role_name} LOGIN + CONNECT/USAGE/CREATE on ${service_database} asserted"

  unset service_connect_ok service_schema_ok service_database_present
}

echo "[forward-migration] Re-asserting service-role database access..."
# SERVICE_ROLE_DB_ACCESS_MAP — entries quoted individually so the loop needs no
# word splitting to stay correct, matching the two maps above. A subset of the
# bootstrap's SERVICE_DB_MAP: only the principals this deployment actually owns
# the credential for belong here, and
# tests/unit/infra/test_service_role_db_access_omn18438.py pins the membership.
# OMN-15359: the operator lane's existing role_omnidash is NOLOGIN. Its volume
# predates ROLE_OMNIDASH_PASSWORD, so initdb cannot reassert that credential.
# The same warm seam must provision this SERVICE_DB_MAP principal before the
# lane-local onex-api starts; this is the bootstrap's existing role/database
# pair, not a new grant to an RLS-governed runtime or tenant writer.
if [ "$SLOT_ACTIVE" -eq 1 ]; then
  slot_skip_role_seam "service-role database access (OMN-18438)"
else
  for service_role_entry in \
    "role_omninode:ROLE_OMNINODE_PASSWORD:omninode_cloud" \
    "role_omnidash:ROLE_OMNIDASH_PASSWORD:omnidash_analytics" \
  ; do
    entry_service_role=${service_role_entry%%:*}
    entry_service_rest=${service_role_entry#*:}
    entry_service_password_var=${entry_service_rest%%:*}
    entry_service_database=${entry_service_rest#*:}
    reassert_service_role_database_access \
      "$entry_service_role" "$entry_service_password_var" "$entry_service_database"
  done
fi
# ---- END service-role database access seam (OMN-18438) ----

# ---- BEGIN corpus-applier database CREATE seam (OMN-18508) ----
# The warm-volume half of the fresh-volume phase of the same name in
# docker/migrations/forward/000_create_multiple_databases.sh. Postgres runs that
# bootstrap from /docker-entrypoint-initdb.d only when the data directory is
# empty, so on every lane that already exists it has never run and never will.
#
# WHAT IT ADDS, AND WHY THE SEAM ABOVE IS NOT ENOUGH. The OMN-18438 seam grants
# CONNECT on the database and USAGE, CREATE on schema public. CREATE on a SCHEMA
# is a different privilege from CREATE on a DATABASE, and a trusted extension
# needs the latter: `CREATE EXTENSION` installs a database-level object, and
# `trusted = t` waives only the SUPERUSER requirement, never the privilege
# requirement. The omninode_cloud corpus opens with
# `CREATE EXTENSION IF NOT EXISTS pgcrypto`, so without this seam the apply dies
# on its first statement -- and the seam above reads its OWN grants back
# successfully while it happens, which is why the failure looked like a migrate
# image problem rather than a provisioning one.
#
# Measured on the .201 compose dev lane, Postgres 16.15, 2026-09-16, read-only:
# has_database_privilege('role_omninode','omninode_cloud','CREATE') was f, with
# the same expression for 'postgres' returning t as the positive control, while
# has_schema_privilege(...,'public','CREATE') was already t.
#
# ITS OWN MAP, not a fourth field on the seam above. That map means "this
# deployment owns this principal's credential"; this one means "this principal
# APPLIES this database's corpus", which is a property of the migration one-shot
# (docker-compose.dev-lane.yml's cloud-migration sets DB_USER: role_omninode),
# not of the credential. Five of the six service databases are applied by the
# POSTGRES_USER superuser and must not gain this grant.
# tests/unit/infra/test_corpus_applier_database_create_omn18508.py pins this map
# equal to the bootstrap's and derives the requirement by parsing each
# one-shot's own DB_USER out of the compose files.
grant_corpus_applier_database_create() {
  corpus_database="$1"
  corpus_role="$2"

  # A lane that has not provisioned the role is a legitimate state: name the
  # skip and re-assert next run. Failing here would turn the migration gate
  # UNHEALTHY on a lane that needs nothing from this seam.
  corpus_role_present=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -tAc \
    "SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = '${corpus_role}'")
  if [ "$corpus_role_present" != "1" ]; then
    echo "[forward-migration]   skip  ${corpus_role} (role absent on this lane)"
    unset corpus_role_present
    return 0
  fi

  corpus_database_present=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -tAc \
    "SELECT 1 FROM pg_database WHERE datname = '${corpus_database}'")
  if [ "$corpus_database_present" != "1" ]; then
    echo "[forward-migration]   skip  ${corpus_role} (database ${corpus_database} absent on this lane)"
    unset corpus_role_present corpus_database_present
    return 0
  fi

  # GRANT is idempotent in Postgres, so this is safe to re-assert on every
  # compose up -- which is the point: it is how an existing warm volume picks
  # the privilege up without anyone typing psql at a lane.
  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q <<EOSQL
GRANT CREATE ON DATABASE "${corpus_database}" TO "${corpus_role}";
EOSQL

  # READ IT BACK. A GRANT issued without grant option on the object warns and
  # returns success rather than raising -- the trap the two seams above both
  # document. Without this, a seam that granted nothing would log ok.
  corpus_create_ok=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -tAc \
    "SELECT has_database_privilege('${corpus_role}', '${corpus_database}', 'CREATE')")
  if [ "$corpus_create_ok" != "t" ]; then
    echo "[forward-migration]   FAIL: ${corpus_role} still lacks CREATE on ${corpus_database} after the grant -- its corpus would die on CREATE EXTENSION" >&2
    unset corpus_role_present corpus_database_present corpus_create_ok
    return 1
  fi

  echo "[forward-migration]   ok    ${corpus_role} holds CREATE on ${corpus_database} (applies its corpus)"
  unset corpus_role_present corpus_database_present corpus_create_ok
}

if [ "$SLOT_ACTIVE" -eq 1 ]; then
  slot_skip_role_seam "corpus-applier database CREATE (OMN-18508)"
else
  echo "[forward-migration] Re-asserting database CREATE for corpus appliers..."
  # CORPUS_APPLIER_DB_CREATE_MAP -- "database:role", entries quoted individually so
  # the loop needs no word splitting to stay correct, matching the three maps above.
  for corpus_applier_entry in \
    "omninode_cloud:role_omninode" \
  ; do
    entry_corpus_database=${corpus_applier_entry%%:*}
    entry_corpus_role=${corpus_applier_entry#*:}
    grant_corpus_applier_database_create "$entry_corpus_database" "$entry_corpus_role"
  done
fi
# ---- END corpus-applier database CREATE seam (OMN-18508) ----

# ---- BEGIN directive-created database PUBLIC revocation seam (OMN-18892) ----
# EVERY database this repository creates must have PUBLIC's default CONNECT
# revoked. Two seams already do that for the databases named in the bootstrap's
# maps. NOTHING did it for a database created by an `onex-create-database`
# directive, and that gap was measured live rather than reasoned about.
#
# MEASURED ON THE .201 DEV LANE, 2026-09-20, read-only:
#
#     datname      datacl
#     -----------  ------------------------------------------------
#     keycloak     <null>            <- PUBLIC holds the default CONNECT
#     omniclaude   =T/postgres ...   <- TEMP only; CONNECT revoked
#
# `keycloak` is created by 042_create_keycloak_db.sql's directive and appears in
# no bootstrap map, so the bootstrap's `REVOKE CONNECT ... FROM PUBLIC` loop over
# ALL_MANAGED_DBS never reaches it. The consequence, read from the catalog: 22
# non-superuser login roles held CONNECT on the identity provider's database,
# including the two read-only collaborator identities, none of which has any
# business there. The database is reached in practice only by `postgres`
# (KC_DB_USERNAME=postgres, and the only live session on it is that superuser),
# so the revocation costs nothing a consumer was using -- superusers bypass
# privilege checks entirely.
#
# FOUND BY THE SLOT ISOLATION PROOF, WHICH IS WHY IT IS FIXED HERE. A pre-PR
# verify slot's principal inherits PUBLIC like every other role, so on its first
# live run scripts/provision_db_slot.sh refused: the slot could reach `keycloak`.
# The remedy for a principal reaching a database it should not is to close the
# database, never to narrow the test.
#
# WHY A STANDING RE-ASSERT AND NOT A LINE IN ensure_directive_database(). That
# helper runs only for a migration about to be APPLIED. 042 applied long ago on
# every warm lane, so a fix there would close the hole on a fresh volume and
# leave it open on every lane that already exists -- which is all of them.
#
# The directive list is read from the corpus on disk rather than hardcoded, so a
# database added by a future directive is covered the day it lands.
echo "[forward-migration] Revoking PUBLIC CONNECT on directive-created databases..."
directive_databases="$(
  grep -rhiE '^--[[:space:]]*onex-create-database[[:space:]]*:' "$MIGRATIONS_DIR" 2>/dev/null     | sed -E 's/^--[[:space:]]*[Oo][Nn][Ee][Xx]-[Cc][Rr][Ee][Aa][Tt][Ee]-[Dd][Aa][Tt][Aa][Bb][Aa][Ss][Ee][[:space:]]*:[[:space:]]*//; s/[[:space:]]*$//'     | sort -u
)"
# AN EMPTY RESULT IS NOT EVIDENCE OF ABSENCE, AND THE POSITIVE CONTROL IS THE
# CORPUS, NOT THE DIRECTIVE COUNT. A broken scan and a corpus that legitimately
# declares no directive both return nothing, and a broken scan that revokes
# nothing reads exactly like a clean bill of health. What separates them is
# whether the directory holds migrations at all.
#
# This distinction was learned the hard way rather than designed in: the first
# revision failed the run on a zero directive count, and the OMN-15422
# fresh-plus-legacy fixture -- which points the runner at a synthetic corpus of
# one flat and one node migration, carrying no directive by design -- went red
# on a correct corpus. A gate that fires on a legitimate input is a defect in
# the gate.
directive_corpus_size="$(find "$MIGRATIONS_DIR" -name '*.sql' 2>/dev/null | head -1)"
if [ -z "$directive_corpus_size" ]; then
  echo "[forward-migration] FATAL: no .sql files under ${MIGRATIONS_DIR} -- the directive scan has nothing to read, so its empty result is a broken scan rather than a corpus without directives" >&2
  exit 1
fi
if [ -z "$directive_databases" ]; then
  echo "[forward-migration]   none  this corpus declares no onex-create-database directive (corpus is non-empty, so this is an absence rather than a failed scan)"
fi
for directive_db in $directive_databases; do
  validate_database_identifier "$directive_db"
  if [ "$SLOT_ACTIVE" -eq 1 ]; then
    directive_db="${directive_db}_${ONEX_DB_SLOT}"
    slot_fence_assert "$directive_db" "directive database"
  fi
  directive_db_present="$(
    psql -X -qAt -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB"       -c "SELECT 1 FROM pg_database WHERE datname = '${directive_db}'"
  )"
  if [ "$directive_db_present" != "1" ]; then
    echo "[forward-migration]   skip  ${directive_db} (absent on this lane)"
    continue
  fi
  psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q     -c "REVOKE CONNECT ON DATABASE \"${directive_db}\" FROM PUBLIC;"
  # READ IT BACK. A REVOKE issued by a role without the privilege on the object
  # returns success rather than raising -- the same trap the OMN-18060 and
  # OMN-18508 seams both document. The readback asks the question that matters:
  # can an arbitrary role still reach it?
  directive_public_connect="$(
    psql -X -qAt -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB"       -c "SELECT has_database_privilege('public', '${directive_db}', 'CONNECT')"
  )"
  if [ "$directive_public_connect" != "f" ]; then
    echo "[forward-migration]   FAIL: PUBLIC still holds CONNECT on ${directive_db} after the revoke" >&2
    exit 1
  fi
  echo "[forward-migration]   ok    ${directive_db}: PUBLIC holds no CONNECT"
done
unset directive_databases directive_db directive_db_present directive_public_connect directive_corpus_size

# THE CLUSTER'S MAINTENANCE DATABASE, AND WHY IT IS FAIL-SOFT WHILE THE ABOVE IS
# FAIL-CLOSED. `postgres` ships with PUBLIC's default CONNECT on any stock
# server and is created by the server, not by this repository, so no seam here
# owns it. The bootstrap's ALL_MANAGED_DBS was meant to cover the default
# database and covers ${POSTGRES_DB}, which on every compose lane is
# `omnibase_infra` -- so the literal `postgres` database was never closed on any
# lane.
#
# It is not empty, and that is the reason to close it. Measured on the .201 dev
# lane, 2026-09-20: five application tables, an `omninode_internal` schema
# duplicated there with 0 rows (the live one, with rows, is in
# `omnidash_analytics`, which is what 098's and 099's directives name and what
# OMNINODE_INTERNAL_DB_URL points at) plus four tables in a leftover test
# schema. A stray schema from a mis-targeted run is still a table an arbitrary
# role can read.
#
# FAIL-SOFT, unlike the loop above: this repository OWNS the databases its own
# directives create and a failed revoke there is a real defect, but it does not
# own the maintenance database, and on a lane where the connecting role is not
# its owner the REVOKE legitimately cannot be issued. Failing a whole migration
# run over the ACL of a database that carries no lane data would be a gate that
# is harder to satisfy than the mistake it prevents. The outcome is named either
# way, and scripts/provision_db_slot.sh holds the fail-closed half: a slot is
# refused if it can reach this database AND this database holds any application
# table, so a lane where the revoke did not land is still not silently
# un-isolated.
maintenance_db="postgres"
if [ "$SLOT_ACTIVE" -eq 0 ]; then
  maintenance_db_present="$(
    psql -X -qAt -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
      -c "SELECT 1 FROM pg_database WHERE datname = '${maintenance_db}'"
  )"
  if [ "$maintenance_db_present" = "1" ]; then
    if psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q \
         -c "REVOKE CONNECT ON DATABASE \"${maintenance_db}\" FROM PUBLIC;" 2>/dev/null
    then
      maintenance_public_connect="$(
        psql -X -qAt -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" \
          -c "SELECT has_database_privilege('public', '${maintenance_db}', 'CONNECT')"
      )"
      if [ "$maintenance_public_connect" = "f" ]; then
        echo "[forward-migration]   ok    ${maintenance_db}: PUBLIC holds no CONNECT"
      else
        echo "[forward-migration]   WARNING: PUBLIC still holds CONNECT on ${maintenance_db} after the revoke -- this lane cannot host an isolated verify slot until it is closed" >&2
      fi
    else
      echo "[forward-migration]   WARNING: could not revoke PUBLIC CONNECT on ${maintenance_db} (not its owner on this lane) -- this lane cannot host an isolated verify slot until it is closed" >&2
    fi
  fi
fi
unset maintenance_db maintenance_db_present maintenance_public_connect
# ---- END directive-created database PUBLIC revocation seam (OMN-18892) ----

# ---------------------------------------------------------------------------
# 4. Set the sentinel TRUE only after ALL migrations succeed (OMN-13062)
# ---------------------------------------------------------------------------
# This is the FINAL act. Any earlier failure leaves migrations_complete=FALSE.
# runner_completed_at records the timestamp of this successful completion.
#
# The lock must still be ours at this point (OMN-15291): flipping the gate
# HEALTHY after a run that may have been unserialized is exactly the false
# green this lock exists to prevent.
assert_migration_lock_still_held "the sentinel was set"
echo "[forward-migration] All migrations complete. Setting sentinel TRUE..."
psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -c "
UPDATE public.db_metadata
SET migrations_complete = TRUE,
    runner_completed_at = NOW(),
    updated_at = NOW()
WHERE id = TRUE;
"
echo "[forward-migration] Sentinel set. Migration gate will report HEALTHY."
