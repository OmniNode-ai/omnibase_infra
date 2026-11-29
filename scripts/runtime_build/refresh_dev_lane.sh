#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
#
# refresh_dev_lane.sh -- OMN-14889: health-gated refresh of the .201 `dev`
# lab lane to a named ref, driven by a release-train tag push.
#
# Dev-lane analog of refresh_stability_lane.sh (OMN-14873). Mirrors its
# health-gate / receipt shape but is COLD-AWARE (OMN-13414): the dev lane is
# the one lane in the lane table explicitly marked ephemeral ("2 desired, not
# in last census") -- it is routinely GC/idle-reclaimed down to zero core
# containers between uses, unlike the always-warm stability-test lane. This
# script probes live container state instead of assuming a hardcoded
# container map or a permanently-warm lane:
#
#   - resolves each of the 4 core services' running container ID via
#     `docker compose ps -q` (NOT a hardcoded name map -- the dev lane's
#     compose file does not set an explicit container_name for
#     runtime-worker, so its name is compose-assigned; resolving live avoids
#     hardcoding a name that could silently drift),
#   - if ALL 4 core containers are already running: WARM path, identical
#     shape to refresh_stability_lane.sh (pre-image capture, preflight
#     rollback tag, ancestry assertion, scoped --restart, rollback-on-fail),
#   - if ANY core container is missing: COLD-AWARE path -- there is no
#     baseline image for at least one service, so digest-changed / ancestry /
#     image-retag-rollback are not meaningful. Uses onex-runtime-deploy's
#     --cold full bring-up if the baseline deps (postgres) are ALSO down,
#     else its scoped --restart (which creates-or-recreates via
#     `up -d --no-deps --force-recreate`, fine whether or not the target
#     already exists). No rollback is attempted in this branch -- a failure
#     is reported as FAILED (STOP AND REPORT), matching the "never mask a
#     failure as success" rule; there is nothing prior to roll back to.
#
# Intended to run ON the host where the lane's containers live (.201) from
# the canonical omnibase_infra clone -- same constraint as
# refresh_stability_lane.sh: NOT from a worktree, NOT over ssh wrapping.
#
# Usage:
#   refresh_dev_lane.sh [--ref <ref>] [--min-contracts <n>] [--execute]
#       [--lock-timeout <seconds>]
#   refresh_dev_lane.sh --census-gate [--execute]
#       Run only the closing step of a refresh (OMN-20876): remove the dev
#       lane's leftover recreate containers (--execute; without it they are only
#       named), read the lane census, and exit with the census's code. Starts
#       nothing and rebuilds nothing, so it is also how a lane that already
#       carries the drift is repaired without a refresh.
#   refresh_dev_lane.sh --print-rollback-cmd
#       Print the exact `docker compose` command the failure rollback would
#       run, and exit. Reads nothing live, takes no lane lock, mutates nothing.
#       OMN-16729: the rollback recreate is the one compose invocation that only
#       ever runs when something has already gone wrong, so it is the one whose
#       argv must be inspectable WITHOUT provoking a failure to see it.
#
# Exit codes:
#   0  plan printed (dry-run), rollback command printed, or refresh SUCCEEDED
#      (health-gate PASS)
#   1  refresh FAILED and the lane is HEALTHY -- either the rollback restored it
#      (FAILED_ROLLED_BACK) or no rollback was needed because the only failing
#      dimensions were build provenance on an otherwise healthy lane
#      (FAILED_BUILD_PROVENANCE; the lane was left exactly as it was)
#      or the runtime family refreshed and the health-gate passed, but the
#      omninode_cloud migration one-shot failed and onex-api was stopped
#      (FAILED_CLOUD_MIGRATION; no rollback)
#   2  refresh FAILED and could not be confirmed healthy (warm-rollback also
#      unhealthy, OR cold-aware path failed with nothing to roll back to) --
#      STOP AND REPORT, do not retry-until-green
#   30 the refresh landed (health-gate PASS) but the closing lane census found
#      drift -- a required container absent, or an unexpected container carrying
#      the lane label. The census's own drift code, passed through unchanged.
#   4/5 the closing census could not run (inventory unobservable / host
#      undeclared); the census's own codes, passed through unchanged.
#      After a failed refresh, its original exit code (1/2) takes precedence;
#      lane_census in the receipt records the closing census's own code.
#   64 usage / precondition error, including a --ref whose commit is not
#      contained in origin/dev (OMN-21272; refused before the lane lock)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# OMN-16729: per-compose-project host lane lock. This wrapper holds it across
# its WHOLE critical section -- pre-state capture, build, health gate, readback,
# receipt -- which is the window onex-runtime-deploy's own .deploy.lock never
# covered and in which two sanctioned refreshes collided on 2026-09-08.
# shellcheck source=./lane_lock.sh
source "${SCRIPT_DIR}/lane_lock.sh"

# OMN-16729: the ONE derivation of this lane's `docker compose -f ...` token
# sequence, shared with onex-runtime-deploy. This script's own compose calls --
# service-id resolution and the failure ROLLBACK recreate -- used to spell a
# single `-f docker-compose.infra.yml` by hand, which is how the 18:48:59Z
# rollback recreated the runtime family without docker-compose.dev-lane.yml and
# its KAFKA_SASL_* environment. Nothing here spells a compose file by hand.
# shellcheck source=./compose_files.sh
source "${SCRIPT_DIR}/compose_files.sh"
# OMN-20864: the runtime's OWN declared start budget, read by the same helpers
# the deploy agent and onex-runtime-deploy wait on (OMN-18349/OMN-19374).
# shellcheck source=./runtime_health_wait.sh
source "${SCRIPT_DIR}/runtime_health_wait.sh"
VERIFY_SCRIPT="${SCRIPT_DIR}/verify_dev_refresh.py"
# OMN-18061: the ONE rule that decides whether a failed refresh may DESTROY the
# lane, shared byte-for-byte with refresh_stability_lane.sh. OMN-16729 landed
# this rule here as a 45-line inline block and named the extraction as its
# residual; the stability lane then kept the pre-fix trigger for eight hours
# because a second lane cannot inherit a fix that lives in the first lane's
# body. It is now one object, called by both.
DECISION_SCRIPT="${SCRIPT_DIR}/lane_rollback_decision.py"
# OMN-17530: the required-compose-env preflight. Reports EVERY unset ${VAR:?}
# across the compose files this lane loads in ONE message, before compose
# validation reports only the first one and stops.
PREFLIGHT_REQUIRED_ENV_SCRIPT="${REPO_ROOT}/scripts/preflight_required_compose_env.py"

log() { printf '[refresh-dev-lane] %s\n' "$*" >&2; }
err() { printf '[refresh-dev-lane] ERROR: %s\n' "$*" >&2; }
# OMN-14984: fail-fast-by-name helper for values this script expects the
# already-sourced docker/runtime-policy.env (contracts/services/
# runtime_policy.contract.yaml) to have provided, instead of re-declaring a
# hardcoded default that silently drifts from the contract.
require_contract_var() {
    local var_name="$1"
    if [[ -z "${!var_name:-}" ]]; then
        err "${var_name} is not set -- expected from docker/runtime-policy.env"
        err "  (generated from contracts/services/runtime_policy.contract.yaml)."
        err "  Verify docker/runtime-policy.env exists and was sourced above, and"
        err "  that the contract still renders ${var_name} for the dev lane."
        exit 64
    fi
}

# Same runtime-policy + operator-env sourcing as refresh_stability_lane.sh --
# this script also issues direct `docker compose` calls (container
# resolution, rollback recreate) that need the same vars in scope.
_OPERATOR_OMNI_HOME="${OMNI_HOME:-}"
# OMN-14958: operator env path is parameterized (same knob as onex-runtime-deploy)
# so the containerized deploy runner can point at its provisioned read-only
# mount instead of a ${HOME} that carries no operator env.
OMNIBASE_OPERATOR_ENV_FILE="${OMNIBASE_OPERATOR_ENV_FILE:-${HOME}/.omnibase/.env}"
if [[ -f "${REPO_ROOT}/docker/runtime-policy.env" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "${REPO_ROOT}/docker/runtime-policy.env"
    set +a
fi
# OMN-14983: a bare `-f` (exists) check silently treats an EXISTING but
# UNREADABLE file the same as an absent one -- the operator env file is then
# just skipped with no error, and the real failure surfaces later and
# misleadingly (e.g. a missing POSTGRES_PASSWORD during compose
# interpolation) instead of here, at the actual root cause. Distinguish
# "missing" (still optional -- unchanged behavior) from "present but
# unreadable" (always a fail-fast error, never silent).
if [[ -e "${OMNIBASE_OPERATOR_ENV_FILE}" ]]; then
    if [[ ! -r "${OMNIBASE_OPERATOR_ENV_FILE}" ]]; then
        {
            echo "[refresh-dev-lane] ERROR: OPERATOR_ENV_UNREADABLE -- operator env file exists but this process cannot read it:"
            echo "  ${OMNIBASE_OPERATOR_ENV_FILE}"
            echo "  effective uid=$(id -u) ($(id -un 2>/dev/null || echo unknown))"
            echo "  Check the file's ownership/permissions. A silent skip here would let the"
            echo "  refresh proceed without the operator env (POSTGRES_PASSWORD etc.) and fail"
            echo "  later at a less obvious point (OMN-14983)."
        } >&2
        exit 64
    fi
    set -a
    # shellcheck source=/dev/null
    source "${OMNIBASE_OPERATOR_ENV_FILE}"
    set +a
fi
if [[ -n "${_OPERATOR_OMNI_HOME}" ]]; then
    export OMNI_HOME="${_OPERATOR_OMNI_HOME}"
fi

# --- hardcoded lane identity (no --lane flag; dev ONLY) ---------------------
# OMN-14984: COMPOSE_PROJECT duplicated the contract-rendered
# DEV_COMPOSE_PROJECT (docker/runtime-policy.env, generated from
# contracts/services/runtime_policy.contract.yaml) as a second, independently
# hand-maintained bash literal -- re-render the contract and this script goes
# stale silently. Read it from the file this script already sources above
# instead; fail fast BY NAME (rule 8) if the sourced file didn't provide it,
# rather than falling back to a hardcoded default.
require_contract_var DEV_COMPOSE_PROJECT
readonly LANE="dev"
readonly COMPOSE_PROJECT="${DEV_COMPOSE_PROJECT}"
# REDPANDA_CONTAINER / POSTGRES_CONTAINER / CORE_SERVICES / MIN_CONTRACTS below
# are NOT currently rendered into docker/runtime-policy.env -- verified
# against contracts/services/runtime_policy.contract.yaml (OMN-14984 recon):
# only compose_project/main_port/effects_port are declared per lane there.
# These stay hardcoded here (no contract-rendered source to read from without
# fabricating one); a future lane-descriptor YAML analogous to
# consumer_groups_stability.yaml, or a contract schema extension, is the
# correct home for them, out of scope for this config-duplication kill.
readonly REDPANDA_CONTAINER="omnibase-infra-redpanda"
readonly POSTGRES_CONTAINER="omnibase-infra-postgres"
# OMN-22930 (T8), OMN-21288 (T9): a lane whose rendered policy folds the effects or workers
# role into main has no runtime-effects or runtime-worker container, so each is left out of
# the services this refresh builds, gates, snapshots and rolls back. The verifier reads the
# same set from --container-ids.
# shellcheck disable=SC2046,SC2207
readonly CORE_SERVICES=(omninode-runtime $([[ ",${DEV_RUNTIME_MAIN_FOLDED_PROFILES:-}," == *,effects,* ]] || echo runtime-effects) $([[ ",${DEV_RUNTIME_MAIN_FOLDED_PROFILES:-}," == *,workers,* ]] || echo runtime-worker) projection-api)
# OMN-18496: must equal CLOUD_MIGRATION_FAILED_EXIT_CODE in
# src/omnibase_infra/handlers/handler_runtime_deploy.sh.
readonly CLOUD_MIGRATION_FAILED_DEPLOY_EXIT=3

# OMN-17448: BUILD/RESTART scope, deliberately WIDER than CORE_SERVICES and
# deliberately not merged into it.
#
# The two standalone projection writers are declared only in
# docker/docker-compose.dev-lane.yml, so they exist on this lane and no other.
# They must be rebuilt and recreated by a governed refresh or they keep running
# a stale image forever: this script exports
# RUNTIME_BUILD_SERVICES_OVERRIDE, and onex-runtime-deploy treats an explicit
# override as an instruction to touch ONLY the named services -- so a writer
# absent from that list is never rebuilt. `restart: unless-stopped` means it
# survives the refresh, which makes the failure quiet: a running writer on
# last-release code, indistinguishable from a current one.
#
# They are NOT added to CORE_SERVICES because that array drives the health
# gate, the pre-image-id capture and the rollback anchors, and
# verify_dev_refresh.py carries its own CORE_SERVICE_NAMES that must stay
# matched to it. Widening the VERIFICATION surface is a separate change with
# its own live proof; widening the BUILD surface is what stops the drift, and
# it is the half that is provable here.
readonly REFRESH_BUILD_SERVICES=(
    "${CORE_SERVICES[@]}"
    redpanda-scram-user
    # OMN-18012 phase B -- the SASL flip. In the scope for a DIFFERENT reason
    # than the writers below: it is a one-shot on a pinned upstream image, so it
    # cannot go stale. It is here because a governed refresh must RE-ASSERT the
    # flip. `enable_sasl` and `superusers` live in the controller log, and a
    # refresh that recreates every client with SASL credentials while never
    # re-running the readback would leave the lane's central claim -- that the
    # listener refuses a plaintext client -- unverified after the one operation
    # most likely to have disturbed it.
    redpanda-sasl-enable
    projection-tenant-registry-writer
    projection-delegation-writer
    projection-registration-writer
    projection-savings-writer
    projection-tenant-credentials-writer
    projection-live-events-writer
    # OMN-17530 -- the tenant-scoped control plane. Here for redpanda-sasl-enable's
    # reason and NOT the writers'. All three are TAG-REFERENCED -- onex-api from
    # the omninode_infra clone, the migrate image from that repo's
    # docker/Dockerfile.migrate, postgres:16 pinned upstream -- so `docker compose
    # build` has nothing to build for them and they cannot go stale on a rebuild.
    # What a governed refresh owes them is a RE-ASSERT: onex-api must be recreated
    # to read a changed environment, and the two one-shots must re-run so a new
    # migrate image tag actually reaches the database. That recreate is driven by
    # DEV_LANE_ONLY_RUNTIME_SERVICES in scripts/onex-runtime-deploy; membership here
    # keeps the two arrays reading the same and keeps the OMN-17448 drift check
    # able to see the whole lane-only surface in one place.
    #
    # NOTE for a future editor: the OMN-17448 drift check reads this array with a
    # regex whose body is a negated character class excluding the closing round
    # bracket, so ANY round bracket in these comments truncates what the check can
    # see and it silently stops covering the tail of the array. Keep the prose in
    # this array free of round brackets. Measured here: a single parenthesised
    # aside hid the last two entries and the check reported them as missing.
    cloud-migration-files
    cloud-migration
    onex-api
    # OMN-18114 -- the tenant-projection profile CARRIER. Here for a DIFFERENT
    # reason than the six writers above, stated separately so the two do not
    # merge. Those exist only in this lane's overlay; this one is declared in
    # docker/docker-compose.infra.yml behind the inert `profile-carrier-optin`
    # compose profile, and what makes it a real service HERE is this lane's
    # `profiles: !override` promoting it into `runtime`.
    #
    # Membership is mandatory, not tidiness. onex-runtime-deploy keeps the same
    # name in DEV_LANE_ONLY_RUNTIME_SERVICES, but resolve_lane_runtime_services
    # returns early whenever RUNTIME_BUILD_SERVICES_OVERRIDE is set -- and this
    # script ALWAYS sets it. So that array is unreachable on the governed path
    # and THIS array is the whole restart set. OMN-18114 landed the carrier
    # everywhere except here, which left it declared, censused as critical
    # drift, and never running on either lab lane.
    tenant-projection-writer
    # OMN-21279 -- build-only infra half of the composed runtime image;
    # scale 0 in the overlay, so up starts no container for it.
    dev-lane-infra-runtime-image
    # OMN-21481 -- the public cost estimator page. TAG-REFERENCED like onex-api,
    # its image built from the web front end's repository, so there is nothing
    # to build here; naming it gets it RECREATED on every governed refresh,
    # which is what brings the page back with no manual step. Its image is
    # built on the lab host, not here: a host without it fails this refresh
    # at the recreate with No such image, and the recovery is the build the
    # docker-compose.dev-lane.yml comment spells, then the refresh again.
    # OMN-26774 -- the dev settings store's own Valkey, named on the next line
    # beside the cost estimator. Pinned upstream image, so it cannot go stale on
    # a rebuild. Named here so a governed refresh brings it up and recreates it
    # when its compose declaration changes, with no manual start. It holds the
    # settings, so the recreate keeps its named volume.
    cost-estimator-web settings-store-valkey
)
# The clones this refresh records prior HEADs for and moves to the deployed
# ref: SIBLING_LANE_REFRESH_REPOS from sibling_clone_manifest.sh, the single
# place a sibling set is spelled (OMN-19072). Same membership as the literal
# list it replaced; omnibase_spi is excluded there, by name, with its reason.
# shellcheck source=./sibling_clone_manifest.sh
source "${SCRIPT_DIR}/sibling_clone_manifest.sh"
readonly ALL_TRACKED_REPOS=("${SIBLING_LANE_REFRESH_REPOS[@]}")

# OMN-14958: probe host parameterized -- localhost is only correct ON the lane
# host; inside the containerized deploy runner it is the runner container and
# every probe dies ECONNREFUSED (false "lane unhealthy"). The runner compose
# sets LANE_PROBE_HOST=host.docker.internal; flags still override.
# OMN-14984: the manifest/health default port duplicated the contract-rendered
# DEV_RUNTIME_MAIN_PORT as a hardcoded 8085 literal in these two URLs. Read it
# from the sourced runtime-policy.env instead; fail fast BY NAME if absent.
# --manifest-url/--health-url still fully override these defaults.
require_contract_var DEV_RUNTIME_MAIN_PORT
# OMN-17427: the effects runtime is the lane's second runtime and the gate
# probes it too. Its port is contract-rendered like the main one; no literal.
require_contract_var DEV_RUNTIME_EFFECTS_PORT
LANE_PROBE_HOST="${LANE_PROBE_HOST:-localhost}" # fallback-ok: localhost IS the lane host in the documented primary context (script runs ON .201); containerized runner overrides via compose env (OMN-14958)
REF="origin/dev"
MIN_CONTRACTS=288
MANIFEST_URL="http://${LANE_PROBE_HOST}:${DEV_RUNTIME_MAIN_PORT}/v1/introspection/manifest"
HEALTH_URL="http://${LANE_PROBE_HOST}:${DEV_RUNTIME_MAIN_PORT}/health"
EFFECTS_HEALTH_URL="http://${LANE_PROBE_HOST}:${DEV_RUNTIME_EFFECTS_PORT}/health"
MODE="plan"
CENSUS_ONLY=false
# OMN-16729: bounded wait for the per-lane host lock, in seconds. 15 minutes by
# default -- long enough to queue behind a legitimate peer refresh of the same
# lane, short enough that a wedged holder surfaces as a named refusal, never a
# hang. The lock is never stolen at any timeout value.
LANE_LOCK_TIMEOUT_SECONDS="${LANE_LOCK_TIMEOUT_SECONDS:-900}"
TRIGGERING_TAG=""

usage() {
    sed -n '4,69p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ref)
            [[ -n "${2:-}" ]] || { err "--ref requires a value"; exit 64; }
            REF="$2"; shift 2 ;;
        --min-contracts)
            [[ -n "${2:-}" ]] || { err "--min-contracts requires a value"; exit 64; }
            MIN_CONTRACTS="$2"; shift 2 ;;
        --manifest-url)
            [[ -n "${2:-}" ]] || { err "--manifest-url requires a value"; exit 64; }
            MANIFEST_URL="$2"; shift 2 ;;
        --health-url)
            [[ -n "${2:-}" ]] || { err "--health-url requires a value"; exit 64; }
            HEALTH_URL="$2"; shift 2 ;;
        --effects-health-url)
            [[ -n "${2:-}" ]] || { err "--effects-health-url requires a value"; exit 64; }
            EFFECTS_HEALTH_URL="$2"; shift 2 ;;
        --triggering-tag)
            [[ -n "${2:-}" ]] || { err "--triggering-tag requires a value"; exit 64; }
            TRIGGERING_TAG="$2"; shift 2 ;;
        --lock-timeout)
            [[ -n "${2:-}" ]] || { err "--lock-timeout requires a value"; exit 64; }
            [[ "$2" =~ ^[0-9]+$ ]] || { err "--lock-timeout must be a non-negative integer number of seconds"; exit 64; }
            LANE_LOCK_TIMEOUT_SECONDS="$2"; shift 2 ;;
        --execute)
            MODE="execute"; shift ;;
        --print-rollback-cmd)
            MODE="print-rollback-cmd"; shift ;;
        --census-gate)
            CENSUS_ONLY=true; shift ;;
        --help|-h)
            usage 0 ;;
        *)
            err "unknown option: $1"; usage 64 ;;
    esac
done

OMNI_HOME="${OMNI_HOME:-}"
if [[ -z "${OMNI_HOME}" ]]; then
    err "OMNI_HOME must be set (the ambient clones under it are the deploy source)."
    exit 64
fi

if [[ -n "${OMNIBASE_INFRA_COMPOSE_PROJECT:-}" && "${OMNIBASE_INFRA_COMPOSE_PROJECT}" != "${COMPOSE_PROJECT}" ]]; then
    err "OMNIBASE_INFRA_COMPOSE_PROJECT='${OMNIBASE_INFRA_COMPOSE_PROJECT}' is set but this script"
    err "  ONLY drives '${COMPOSE_PROJECT}' (dev). Unset it before calling this script."
    exit 64
fi

# --- the ref must be on dev (OMN-21272) -------------------------------------
# This script drives ONLY the dev compose project, so it deploys only what dev
# carries. On 2026-10-21 a `--ref 30baa7158ea2` -- a feature-branch merge commit
# not on dev -- held the dev lane lock from 10:51:31Z; the deploy agent's job for
# the next dev merge ended lane_lock_contended, and the guard wrote a FAIL about
# a deploy that never happened. A --ref whose commit is not contained in
# origin/dev is refused HERE, in every mode and before the lane lock is taken,
# so it never holds the lane window. The fetch is the same one the refresh makes
# below; it only moves remote-tracking refs.
if [[ "${CENSUS_ONLY}" != true && "${MODE}" != "print-rollback-cmd" ]]; then
    REF_GUARD_CLONE="${OMNI_HOME}/omnibase_infra"
    if [[ ! -d "${REF_GUARD_CLONE}/.git" ]]; then
        err "Expected clone not found: ${REF_GUARD_CLONE} (needed to check --ref is on dev)."
        exit 64
    fi
    ref_guard_git() { git -c "safe.directory=${REF_GUARD_CLONE}" -C "${REF_GUARD_CLONE}" "$@"; }
    if ! ref_guard_git fetch origin --prune; then
        err "could not fetch origin in ${REF_GUARD_CLONE}; cannot check --ref '${REF}' is on dev."
        err "  Nothing was locked, read, built or recreated."
        exit 64
    fi
    if ! REF_GUARD_SHA="$(ref_guard_git rev-parse --verify --quiet "${REF}^{commit}")"; then
        err "REF_NOT_ON_DEV: --ref '${REF}' does not resolve to a commit in ${REF_GUARD_CLONE}."
        err "  Nothing was locked, read, built or recreated."
        exit 64
    fi
    if ! ref_guard_git merge-base --is-ancestor "${REF_GUARD_SHA}" origin/dev; then
        err "REF_NOT_ON_DEV: --ref '${REF}' (${REF_GUARD_SHA}) is not contained in origin/dev."
        err "  This script drives only the dev lane, which deploys only what dev carries;"
        err "  refusing before the lane lock so this ref never holds the lane (OMN-21272)."
        err "  Nothing was locked, read, built or recreated."
        exit 64
    fi
    log "--ref '${REF}' (${REF_GUARD_SHA:0:12}) is contained in origin/dev"
fi

# --- the closing lane census (OMN-20876) -----------------------------------
# A recreate leaves drift nothing repaired: on 2026-10-09 the dev lane was
# degraded (a required container absent) with a temp-hash-named leftover
# (`b4320b97cc9a_omnibase-infra-forward-migration`) within hours of a warm
# refresh. A refresh now ends by READING the census -- the one reader that
# already exists, lane-census-check.sh over lane_census_plan.py; there is no
# second one -- and its exit code is the refresh's.
#
# The only repair is the one that is unambiguous: a container that carries THIS
# lane's label, is named `<12 hex>_<name>` and has a name the manifest declares
# for this lane under the hash is the old container of an interrupted
# `up --force-recreate`, renamed aside. The census names it as an unexpected
# container; it is removed, and the census is read again. Every other finding
# (an absent container, an unexpected container of any other shape) is drift and
# stays drift: it is reported, never guessed at. A container labelled for another
# lane is never a candidate -- the census is read for this lane only, and the
# label is read again from the container itself immediately before the removal.
LANE_CENSUS_PYTHON="${LANE_CENSUS_PYTHON:-python3}"
# lane-census-check.sh reads the host registry from the file LANE_CENSUS_REGISTRY
# names or, unset, from the lane census node's overlay under ONEX_SKILL_OVERLAY_ROOTS,
# in this environment (OMN-22152): the refresh supplies nothing itself, and with
# neither present the driver exits 3 before reading Docker.
CENSUS_SCRIPT="${REPO_ROOT}/scripts/lane-census-check.sh"
CENSUS_EXIT=0
CENSUS_REMOVED=()

# Read the census for this lane into $1 (the plan document, then the drift event
# when there is drift). --dry-run: the hourly census owns publication, and a
# refresh is not a second publisher. Returns the census's own exit code.
read_lane_census() {
    local out="$1" rc=0
    LANE_CENSUS_PYTHON="${LANE_CENSUS_PYTHON}" \
        bash "${CENSUS_SCRIPT}" --lane "${LANE}" --dry-run --json > "${out}" || rc=$?
    return "${rc}"
}

# Print the census findings of $1 that name a leftover recreate container.
census_leftovers() {
    "${LANE_CENSUS_PYTHON}" - "$1" "${LANE}" "${REPO_ROOT}/scripts" <<'PY'
import json
import re
import sys

plan_path, lane, scripts_dir = sys.argv[1:4]
sys.path.insert(0, scripts_dir)
from lane_census_plan import load_manifest

with open(plan_path, encoding="utf-8") as fh:
    plan, _ = json.JSONDecoder().raw_decode(fh.read().lstrip())
declared = {s["name"] for s in load_manifest()["lanes"][lane].get("services") or []}
hashed = re.compile(r"^[0-9a-f]{12}_(.+)$")
for finding in plan["findings"]:
    if finding["lane"] != lane or finding["kind"] != "unexpected_container":
        continue
    match = hashed.match(finding["container"])
    if match and match.group(1) in declared:
        print(finding["container"])
PY
}

# Remove one leftover, after re-reading the lane label from the container.
remove_leftover() {
    local name="$1" label
    label="$(docker inspect --format '{{index .Config.Labels "com.omninode.lane"}}' "${name}")" || {
        err "could not read the lane label of ${name}; not removing it."
        return 1
    }
    if [[ "${label}" != "${LANE}" ]]; then
        err "${name} carries lane label '${label}', not '${LANE}'; not removing it."
        return 1
    fi
    docker rm -f "${name}" >/dev/null
}

# Remove this lane's leftovers (execute mode; plan mode only names them), then
# read the census. Returns the census's exit code, read AFTER the removals.
lane_census_close() {
    local scratch plan rc=0 leftover removed_any=false
    local -a leftovers=()
    scratch="$(mktemp -d "${TMPDIR:-/tmp}/refresh-dev-lane-census.XXXXXX")"
    plan="${scratch}/plan.json"
    CENSUS_REMOVED=()

    read_lane_census "${plan}" || rc=$?
    # Only drift can carry a leftover; any other code means there is no plan.
    if [[ "${rc}" -eq 30 ]]; then
        mapfile -t leftovers < <(census_leftovers "${plan}")
        for leftover in "${leftovers[@]}"; do
            [[ -n "${leftover}" ]] || continue
            if [[ "${MODE}" != "execute" ]]; then
                log "would remove leftover recreate container ${leftover} (re-run with --execute)"
            elif remove_leftover "${leftover}"; then
                log "removed leftover recreate container ${leftover}"
                CENSUS_REMOVED+=("${leftover}")
                removed_any=true
            fi
        done
        if [[ "${removed_any}" == true ]]; then
            rc=0
            read_lane_census "${plan}" || rc=$?
        fi
    fi
    rm -rf "${scratch}"
    return "${rc}"
}

if [[ "${CENSUS_ONLY}" == true ]]; then
    # The census reader needs docker; nothing else of the refresh does.
    if [[ "${MODE}" == "execute" ]]; then
        # Removing a leftover while a refresh is mid-recreate would take away the
        # container it is about to put back.
        if ! lane_lock_acquire "${COMPOSE_PROJECT}" "${LANE}" "census-gate" "${LANE_LOCK_TIMEOUT_SECONDS}" "refresh_dev_lane.sh" "--census-gate"; then
            err "lane '${COMPOSE_PROJECT}' is held by another process; not touching it."
            exit 2
        fi
        trap 'lane_lock_release' EXIT
    fi
    lane_census_close || CENSUS_EXIT=$?
    exit "${CENSUS_EXIT}"
fi

for cmd in docker git curl jq; do
    command -v "${cmd}" >/dev/null 2>&1 || { err "'${cmd}' is required but not found in PATH."; exit 64; }
done
resolve_runtime_deploy
if ! command -v "${DEPLOY_RUNTIME}" >/dev/null 2>&1; then
    err "onex-runtime-deploy not found; looked in: ${DEPLOY_RUNTIME_TRIED}"; exit 64
fi
if [[ ! -f "${VERIFY_SCRIPT}" ]]; then
    err "verify_dev_refresh.py not found at ${VERIFY_SCRIPT}"; exit 64
fi

PYTHON_BIN=""
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif command -v uv &>/dev/null; then
    PYTHON_BIN="uv-run"
elif command -v python3 &>/dev/null; then
    PYTHON_BIN="python3"
else
    err "No Python interpreter available to run the health-gate."; exit 64
fi

run_verify() {
    run_python "${VERIFY_SCRIPT}" "$@"
}

# OMN-20864: seconds left of a container's declared start budget
# (start_period + retries x (interval + timeout)), less its age. The health
# gate does not spend its verdict wait while the runtime answers "still
# starting" inside this window. On 2026-10-11 the gate read 503 "still
# starting" for its whole 600 s and the receipt said FAILED over a runtime that
# was HEALTHY 10 minutes after it started, inside its declared 2000 s. Prints 0
# when anything is unreadable, which keeps the gate's previous behaviour.
runtime_boot_window_seconds() {
    local container="$1" budget started started_epoch now_epoch left
    [[ -n "${container}" ]] || { echo 0; return 0; }
    budget="$(runtime_health_budget_seconds "${container}")"
    started="$(runtime_started_at "${container}")"
    if [[ ! "${budget}" =~ ^[0-9]+$ ]] || [[ -z "${started}" ]] \
        || ! started_epoch="$(date -u -d "${started}" +%s 2>/dev/null)"; then
        echo 0
        return 0
    fi
    now_epoch="$(date -u +%s)"
    left=$(( budget - (now_epoch - started_epoch) ))
    (( left > 0 )) || left=0
    echo "${left}"
}

run_python() {
    # Run a sibling python script under whichever interpreter this host has.
    # OMN-18061: extracted from run_verify() so the shared rollback decision
    # reaches the SAME interpreter selection rather than growing a second one.
    local script="$1"; shift
    if [[ "${PYTHON_BIN}" == "uv-run" ]]; then
        uv run --project "${REPO_ROOT}" python "${script}" "$@"
    else
        "${PYTHON_BIN}" "${script}" "$@"
    fi
}

# OMN-17530: stdlib-only, so it deliberately does NOT go through `uv run` --
# a missing project venv must not be the reason an operator never sees the
# missing-variable list.
run_preflight_required_env() {
    local py="${PYTHON_BIN}"
    if [[ "${py}" == "uv-run" ]]; then
        py="python3"
    fi
    "${py}" "${PREFLIGHT_REQUIRED_ENV_SCRIPT}" \
        --lane "${LANE}" \
        --runtime-policy-env "${REPO_ROOT}/docker/runtime-policy.env" \
        --compose-file "${INFRA_CLONE}/docker/docker-compose.infra.yml" \
        --compose-file "${INFRA_CLONE}/docker/docker-compose.dev-lane.yml" \
        --compose-file "${INFRA_CLONE}/docker/docker-compose.dev-tenant-fold.yml"
}

# OMN-20867: the lane's env fragment from the private deployment overlay clone,
# overlaid on the operator env sourced above for the keys it sets -- the same
# fragment, read the same way (the clone's origin/dev, the routing table's
# default instance), as the deploy agent's compose env, so a warm refresh never
# undoes what the agent applied. The clone is the one under OMNI_HOME that
# carries fragments. No clone or no fragment exports nothing; a fragment the
# reader refuses (a key outside its schema's allowlist, an empty value, two
# clones that both carry fragments) stops the refresh here, before anything is
# built.
# OMN-24081: the same call renders the dev lane's embedding address and the lane bifrost
# overlay it binds from the llm_endpoints overlay, over the operator env sourced above, so a
# warm refresh never puts back an address a person once typed into that file; an overlay that
# cannot be rendered stops the refresh here too. STATE_DIR is where the rewritten lane overlay
# directory is written.
STATE_DIR="${HOME}/.omnibase/state/dev_lane_refresh"
if ! LANE_ENV_EXPORTS="$(PYTHONPATH="${REPO_ROOT}/scripts/deploy-agent${PYTHONPATH:+:${PYTHONPATH}}" \
        run_python -c 'import os
import sys
from pathlib import Path
from deploy_agent import executor
from deploy_agent.instance_lanes import default_instance_lane_env_exports
llm = executor.load_dev_boot_guard(executor._LLM_ENV_MODULE)
sys.stdout.write(default_instance_lane_env_exports(sys.argv[1], Path(sys.argv[2])) + llm.refresh_exports(executor, dict(os.environ), Path(sys.argv[2]), Path(sys.argv[3]), mounts_lane_declaration=True))' \
        "${REPO_ROOT}" "${OMNI_HOME}" "${STATE_DIR}")"; then
    err "LANE_ENV_FRAGMENT_REFUSED: the lane env fragment or the LLM endpoint env could not be applied"
    err "  (reason above); nothing was built or restarted."
    exit 64
fi
# shellcheck source=/dev/null
source <(printf '%s' "${LANE_ENV_EXPORTS}")
export ONEX_DEPLOY_LANE_ENV_EXPORTS="${LANE_ENV_EXPORTS}"
log "lane env applied from the overlays: $(printf '%s' "${LANE_ENV_EXPORTS}" | sed -e 's/^export //' | tr '\n' ' ')"

INFRA_CLONE="${OMNI_HOME}/omnibase_infra"

# The lane's compose file list, resolved ONCE, here, and used by every compose
# invocation this script makes (OMN-16729). Never spell a `-f` path inline
# below: docker-compose.dev-lane.yml is the sole declaration of the runtime
# family's KAFKA_SECURITY_PROTOCOL / KAFKA_SASL_* environment, and a compose
# call that omits it recreates the runtime against a SASL-required broker with
# no credentials.
declare -a LANE_COMPOSE_FILE_ARGS
resolve_compose_file_args LANE_COMPOSE_FILE_ARGS "${INFRA_CLONE}" "${COMPOSE_PROJECT}"

# --- ambient-clone git wrapper ----------------------------------------------
# The ambient clones under OMNI_HOME are owned by the uid that provisioned them
# (deploy-agent), but this script can run as a DIFFERENT uid -- e.g. inside the
# self-hosted runner container. git then refuses every operation on them with
# "fatal: detected dubious ownership in repository at '<clone>'" and exits 128.
# Run 29799976126 died exactly there, on ${OMNI_HOME}/omnibase_infra, before a
# single fetch happened.
#
# That was relieved out-of-band on the host with an ad hoc `git config --global
# --add safe.directory ...`, but that relief is NOT DURABLE: the runner's
# /home/runner is not a named volume, so the global gitconfig -- and with it the
# exemption -- is lost on any `--force-recreate` of the runner container, and the
# next tag push fails the same way. Carry the exemption in-repo instead, scoped
# per invocation: `-c safe.directory=<clone>` is protected configuration git
# honours from the command line, applies to exactly one git process and one
# path, requires no host change, writes nothing to the user's global gitconfig,
# and is never the blanket `safe.directory=*`.
git_clone() {
    local clone="$1"
    shift
    git -c "safe.directory=${clone}" -C "${clone}" "$@"
}

compose_ps_q() {
    # Resolve a service's RUNNING container ID (empty string if not running).
    # Never hardcode a container name for this lane -- see file header.
    # Drives the WARM vs COLD-AWARE branch decision, so it must stay
    # running-only: a container sitting in State=created is not a warm lane.
    docker compose -p "${COMPOSE_PROJECT}" \
        "${LANE_COMPOSE_FILE_ARGS[@]}" \
        --profile runtime \
        ps -q "$1" 2>/dev/null || true
}

compose_ps_q_any() {
    # Resolve a service's container ID in ANY state -- running, created, exited
    # (empty string only if compose has no container for the service at all).
    #
    # OMN-16753/OMN-15837: `ps -q` hides a container stranded in State=created
    # behind an unmet `depends_on`. Such a container has ZERO log lines, so it
    # is invisible to every log-grep triage, and the health gate saw only "no
    # container resolved" -- a message that reads like a cold lane rather than
    # the stranded one it was. Feeding the gate the ALL-states id lets it read
    # `.State.Status` and NAME the stranded service. Deliberately NOT used for
    # the warm/cold branch decision above.
    docker compose -p "${COMPOSE_PROJECT}" \
        "${LANE_COMPOSE_FILE_ARGS[@]}" \
        --profile runtime \
        ps -aq "$1" 2>/dev/null || true
}

rollback_recreate_argv() {
    # Echo the EXACT argv of the failure-rollback recreate, one token per line.
    # Single source for both the live rollback below and --print-rollback-cmd,
    # so the printed command can never drift from the executed one.
    local tok
    for tok in docker compose -p "${COMPOSE_PROJECT}" \
        "${LANE_COMPOSE_FILE_ARGS[@]}" \
        --profile runtime \
        up -d --no-deps --no-build --force-recreate \
        "${CORE_SERVICES[@]}"; do
        printf '%s\n' "${tok}"
    done
}

if [[ "${MODE}" == "print-rollback-cmd" ]]; then
    # Read-only, lock-free, no docker invoked. Prints the argv the failure
    # rollback would run so the file list can be inspected without provoking a
    # failure to see it (OMN-16729).
    printf 'lane=%s compose_project=%s\n' "${LANE}" "${COMPOSE_PROJECT}" >&2
    rollback_recreate_argv | paste -sd' ' -
    exit 0
fi

HISTORY_DIR="${STATE_DIR}/history"
mkdir -p "${HISTORY_DIR}"
UTC_NOW="$(date -u +%Y%m%dT%H%M%SZ)"
WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/refresh-dev-lane.XXXXXX")"
trap 'rm -rf "${WORKDIR}"' EXIT

# --- required compose env preflight (OMN-17530) -----------------------------
# The dev lane brings up TWO compose files -- docker-compose.infra.yml plus
# docker-compose.dev-lane.yml (onex-runtime-deploy resolve_compose_file_args()) --
# and a ${VAR:?} in either is a hard requirement. `docker compose config`
# reports the FIRST unset one and stops, so a host missing N of them fails N
# deploys in a row, each naming one name. Two dev-lane deploy commands died that
# way ~14 minutes apart on 2026-09-08, on two variables added by the same PR;
# the real count turned out to be ten.
#
# This runs in BOTH dry-run and execute mode, and BEFORE the lane lock is
# acquired: a refresh that cannot possibly validate must not take the lane
# window away from one that can. It reads names only -- never values.
if [[ -f "${PREFLIGHT_REQUIRED_ENV_SCRIPT}" ]]; then
    log "=== Required compose env preflight ==="
    if ! run_preflight_required_env; then
        err "REQUIRED_COMPOSE_ENV_MISSING -- see the full list above."
        err "  Nothing was probed, locked, built or recreated. Set every name listed"
        err "  in the store file named beside it, then re-run. Supplying only the"
        err "  first will not get further (OMN-17530)."
        exit 64
    fi
else
    err "preflight script not found: ${PREFLIGHT_REQUIRED_ENV_SCRIPT}"
    err "  Refusing to continue: skipping it silently is exactly the failure mode"
    err "  OMN-17530 closed."
    exit 64
fi

# --- lane lock (OMN-16729) --------------------------------------------------
# Taken before ANY live read of lane state, because the collision this closes
# severed a post-deploy readback, not a build. Held until this script exits;
# onex-runtime-deploy below inherits ONEX_LANE_LOCK_HELD and re-enters without
# deadlocking. Plan mode takes nothing -- it mutates nothing, and a dry run must
# not be blocked by a legitimately running refresh.
if [[ "${MODE}" == "execute" ]]; then
    if ! lane_lock_acquire "${COMPOSE_PROJECT}" "${LANE}" "${REF}" "${LANE_LOCK_TIMEOUT_SECONDS}" "refresh_dev_lane.sh" "--ref" "${REF}"; then
        err "lane '${COMPOSE_PROJECT}' is held by another process; refusing to start a second refresh on it."
        err "  Nothing was read, built, recreated or rolled back. See the holder named above."
        exit 2
    fi
    trap 'lane_lock_release; rm -rf "${WORKDIR}"' EXIT
fi


log "lane            : ${LANE} (compose project ${COMPOSE_PROJECT})"
log "ref             : ${REF}"
log "min contracts   : ${MIN_CONTRACTS}"
log "core services   : ${CORE_SERVICES[*]}"
log "build scope     : ${REFRESH_BUILD_SERVICES[*]}"
log "mode            : ${MODE}"

# --- probe live state to decide WARM vs COLD-AWARE --------------------------
declare -A PRE_CONTAINER_IDS
CORE_ALL_RUNNING=true
for svc in "${CORE_SERVICES[@]}"; do
    cid="$(compose_ps_q "${svc}")"
    PRE_CONTAINER_IDS["${svc}"]="${cid}"
    if [[ -z "${cid}" ]]; then
        CORE_ALL_RUNNING=false
        log "  ${svc}: NOT running"
    else
        log "  ${svc}: running (${cid:0:12})"
    fi
done

DEPS_RUNNING=true
if [[ -z "$(docker inspect "${POSTGRES_CONTAINER}" --format '{{.Id}}' 2>/dev/null || true)" ]]; then
    DEPS_RUNNING=false
fi
log "baseline deps (${POSTGRES_CONTAINER}) running: ${DEPS_RUNNING}"

if [[ "${CORE_ALL_RUNNING}" == true ]]; then
    BRANCH="warm"
elif [[ "${DEPS_RUNNING}" == true ]]; then
    BRANCH="cold-aware-restart"   # deps up, core down: scoped restart still applies
else
    BRANCH="cold-aware-full"      # whole lane reclaimed (OMN-13414): full --cold bring-up
fi
log "branch selected : ${BRANCH}"

if [[ "${MODE}" != "execute" ]]; then
    log "dry-run: no fetch/checkout/build/restart performed. Re-run with --execute."
    case "${BRANCH}" in
        warm)
            log "would run (warm): OMNI_HOME=${OMNI_HOME} OMNIBASE_INFRA_COMPOSE_PROJECT=${COMPOSE_PROJECT} \\"
            log "  BUILD_SOURCE=workspace DEPLOY_REF=${REF} RUNTIME_BUILD_SERVICES_OVERRIDE=\"${REFRESH_BUILD_SERVICES[*]}\" \\"
            log "  ${DEPLOY_RUNTIME} --execute --force --restart" ;;
        cold-aware-restart)
            log "would run (cold-aware, deps up): same as warm but no pre-image/ancestry/rollback capture" ;;
        cold-aware-full)
            log "would run (cold-aware, whole lane down): OMNI_HOME=${OMNI_HOME} OMNIBASE_INFRA_COMPOSE_PROJECT=${COMPOSE_PROJECT} \\"
            log "  DEPLOY_REF=${REF} ${DEPLOY_RUNTIME} --execute --force --cold" ;;
    esac
    exit 0
fi

# OMN-14900: ensure the private runner clones exist before any git operation.
# Idempotent: clones any of the 5 repos missing under OMNI_HOME (the deploy
# runner's PRIVATE bind mount) and asserts each is operable by this euid.
OMNI_HOME="${OMNI_HOME}" bash "${SCRIPT_DIR}/ensure_runner_clones.sh"

declare -A PRE_IMAGE_IDS
OLD_INFRA_REVISION=""
declare -A PRIOR_REFS
ANCESTRY_OK=true
ANCESTRY_COMMANDS=()
ROLLBACK_TRIGGERED=false
GATE2_JSON=""

if [[ "${BRANCH}" == "warm" ]]; then
    # ============================================================
    # 1. Capture PRE-STATE (identical shape to refresh_stability_lane.sh)
    # ============================================================
    log "=== Capture pre-state ==="
    for svc in "${CORE_SERVICES[@]}"; do
        image_id="$(docker inspect "${PRE_CONTAINER_IDS[${svc}]}" --format '{{.Image}}' 2>/dev/null || true)"
        if [[ -z "${image_id}" ]]; then
            err "Could not resolve running image ID for ${svc}. Is the lane up?"
            exit 64
        fi
        PRE_IMAGE_IDS["${svc}"]="${image_id}"
        log "  ${svc}: pre_image_id=${image_id}"
    done
    OLD_INFRA_REVISION="$(docker inspect "${PRE_CONTAINER_IDS[omninode-runtime]}" \
        --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' 2>/dev/null || true)"
    log "  current org.opencontainers.image.revision=${OLD_INFRA_REVISION:-<none>}"

    for repo in "${ALL_TRACKED_REPOS[@]}"; do
        clone="${OMNI_HOME}/${repo}"
        [[ -d "${clone}/.git" ]] || { err "Expected clone not found: ${clone}"; exit 64; }
        PRIOR_REFS["${repo}"]="$(git_clone "${clone}" rev-parse HEAD)"
        log "  ${repo} prior HEAD: ${PRIOR_REFS[${repo}]:0:12}"
    done

    log "=== Tag preflight rollback anchor (${UTC_NOW}) ==="
    for svc in "${CORE_SERVICES[@]}"; do
        image_tag="${COMPOSE_PROJECT}-${svc}"
        docker tag "${image_tag}:latest" "${image_tag}:preflight-${UTC_NOW}"
        log "  tagged ${image_tag}:latest -> ${image_tag}:preflight-${UTC_NOW}"
    done
else
    log "=== Cold-aware branch: skipping pre-image capture / preflight rollback tag ==="
    log "  (at least one core container is not running -- no baseline image to snapshot)"
    for repo in "${ALL_TRACKED_REPOS[@]}"; do
        clone="${OMNI_HOME}/${repo}"
        [[ -d "${clone}/.git" ]] || { err "Expected clone not found: ${clone}"; exit 64; }
        PRIOR_REFS["${repo}"]="$(git_clone "${clone}" rev-parse HEAD)"
    done
fi

# Refresh the omnibase_infra ambient clone itself to --ref.
# (onex-runtime-deploy reads its own git_sha from THIS clone's HEAD; DEPLOY_REF
# below only pins the SIBLING repos staged by stage_workspace.sh -- it does not
# touch omnibase_infra's own tree.)
#
# This clone's local `dev` branch may already be checked out in a SIBLING
# worktree on the same host (deploy-agent's
# runtime-sync-worktrees/OMN-12618/omni_home/omnibase_infra) -- git refuses to
# check that branch out a second time ("fatal: 'dev' is already checked out at
# <path>"), hard-failing this whole script on an environment collision that has
# nothing to do with lane health. Runs 29800684577 and 29800954943 died exactly
# there. refresh_stability_lane.sh already retired the checkout+`reset --hard`
# pair for this reason (OMN-12618); the dev lane mirrors it rather than
# reintroducing the retired pattern. Resolve --ref to a commit SHA first and
# check it out DETACHED: a detached HEAD carries no branch identity, so it can
# never collide with another worktree regardless of what branch that worktree
# holds. --force discards any local modifications the same way the previous
# checkout+`reset --hard` pair did.
log "=== Refresh omnibase_infra ambient clone to ${REF} ==="
git_clone "${INFRA_CLONE}" fetch origin --prune
RESOLVED_REF_SHA="$(git_clone "${INFRA_CLONE}" rev-parse "${REF}^{commit}")"
git_clone "${INFRA_CLONE}" checkout --force --detach "${RESOLVED_REF_SHA}"
NEW_INFRA_SHA="$(git_clone "${INFRA_CLONE}" rev-parse HEAD)"
NEW_INFRA_SHA_SHORT="$(git_clone "${INFRA_CLONE}" rev-parse --short=12 HEAD)"
log "  omnibase_infra now at ${NEW_INFRA_SHA_SHORT} (full: ${NEW_INFRA_SHA})"

log "=== Refresh tracked sibling ambient clones ==="
for repo in "${ALL_TRACKED_REPOS[@]}"; do
    [[ "${repo}" == "omnibase_infra" ]] && continue
    clone="${OMNI_HOME}/${repo}"
    [[ -d "${clone}/.git" ]] || { err "Expected clone not found: ${clone}"; exit 64; }
    git_clone "${clone}" fetch origin --prune
    sibling_ref="${REF}"
    if ! sibling_sha="$(git_clone "${clone}" rev-parse "${sibling_ref}^{commit}" 2>/dev/null)"; then
        sibling_ref="origin/dev"
        sibling_sha="$(git_clone "${clone}" rev-parse "${sibling_ref}^{commit}")"
    fi
    git_clone "${clone}" checkout --force --detach "${sibling_sha}"
    log "  ${repo} now at $(git_clone "${clone}" rev-parse --short=12 HEAD) via ${sibling_ref}"
done

# --- OMN-18113: advance the onex-api pin BEFORE the bring-up -----------------
# onex-api is TAG-REFERENCED, not lane-built: the compose file renders
# `image: ${ONEX_API_IMAGE:?...}` and the value comes from the operator env file.
# Membership in REFRESH_BUILD_SERVICES above gets the container RECREATED, which
# is the half that was already working -- and recreating it on an unchanged tag
# is exactly the silent staleness this ticket names. Measured 2026-09-10: a full
# refresh advanced all eight other dev-lane-only services and the string
# `onex-api` appeared nowhere in the run log.
#
# ORDER IS THE POINT. The pin is advanced here, before onex-runtime-deploy, and the
# in-process value is re-exported with it -- this shell sourced the operator env
# under `set -a` long before the rewrite, so a file-only write would leave the
# compose invocation below interpolating the OLD tag from an already-exported
# variable and the receipt would record an advance that did not reach the lane.
#
# A REFUSAL IS NOT A REFRESH FAILURE. The repoint refuses on every ambiguous
# input -- no applier-built image resident, a collected tag, a lineage that is
# not a commit, a missing or duplicated key. None of those is a reason to stop
# refreshing the other services, and all of them are recorded in the receipt
# below by name, which is what AC1 asks for: a detected, named condition instead
# of silence.
ONEX_API_SERVICE="onex-api"
ONEX_API_PIN_BEFORE="${ONEX_API_IMAGE:-}"
ONEX_API_CID_BEFORE="$(compose_ps_q "${ONEX_API_SERVICE}")"
ONEX_API_PIN_AFTER="${ONEX_API_PIN_BEFORE}"
ONEX_API_REPOINT_JSON='null'
REPOINT_SCRIPT="${SCRIPT_DIR}/repoint_dev_lane_onex_api.py"
REPOINT_OUT="${WORKDIR}/onex-api-repoint.json"
log "=== Advance onex-api pin (OMN-18113) ==="
log "  pin before: ${ONEX_API_PIN_BEFORE:-<unset>}"
if python3 "${REPOINT_SCRIPT}" \
        --env-file "${OMNIBASE_OPERATOR_ENV_FILE}" \
        --omninode-clone "${OMNI_HOME}/omninode_infra" \
        --execute > "${REPOINT_OUT}" 2>&1; then
    ONEX_API_REPOINT_JSON="$(cat "${REPOINT_OUT}")"
    ONEX_API_PIN_AFTER="$(jq -r '.pin_after' "${REPOINT_OUT}")"
    export ONEX_API_IMAGE="${ONEX_API_PIN_AFTER}"
    log "  result    : $(jq -r '.result' "${REPOINT_OUT}")"
    log "  pin after : ${ONEX_API_PIN_AFTER}"
else
    # The script prints a JSON refusal on its own stdout; keep it verbatim when
    # it is parseable and synthesise one when the interpreter itself failed, so
    # the receipt never carries a bare `null` that reads as "not attempted".
    if jq -e . "${REPOINT_OUT}" >/dev/null 2>&1; then
        ONEX_API_REPOINT_JSON="$(cat "${REPOINT_OUT}")"
    else
        ONEX_API_REPOINT_JSON="$(jq -n --arg reason "$(head -c 800 "${REPOINT_OUT}")" \
            '{result: "REFUSED", reason: $reason}')"
    fi
    err "  onex-api pin NOT advanced: $(printf '%s' "${ONEX_API_REPOINT_JSON}" | jq -r '.reason // .result')"
    err "  the refresh continues; this is recorded in the receipt as a named condition."
fi

log "=== Build + bring-up (branch: ${BRANCH}) ==="
DEPLOY_EXIT=0
if [[ "${BRANCH}" == "cold-aware-full" ]]; then
    (
        export OMNI_HOME
        # shellcheck disable=SC2030,SC2031 # deliberately subshell-local; only
        # this "${DEPLOY_RUNTIME}" --repository-root "${REPO_ROOT}" invocation ever reads these two exports.
        export OMNIBASE_INFRA_COMPOSE_PROJECT="${COMPOSE_PROJECT}"
        # shellcheck disable=SC2030,SC2031
        export DEPLOY_REF="${REF}"
        "${DEPLOY_RUNTIME}" --repository-root "${REPO_ROOT}" --execute --force --cold
    ) || DEPLOY_EXIT=$?
else
    (
        export OMNI_HOME
        # shellcheck disable=SC2030,SC2031 # deliberately subshell-local; only
        # this "${DEPLOY_RUNTIME}" --repository-root "${REPO_ROOT}" invocation ever reads these exports.
        export OMNIBASE_INFRA_COMPOSE_PROJECT="${COMPOSE_PROJECT}"
        export BUILD_SOURCE="workspace"
        # shellcheck disable=SC2030,SC2031
        export DEPLOY_REF="${REF}"
        export RUNTIME_BUILD_SERVICES_OVERRIDE="${REFRESH_BUILD_SERVICES[*]}"
        "${DEPLOY_RUNTIME}" --repository-root "${REPO_ROOT}" --execute --force --restart
    ) || DEPLOY_EXIT=$?
fi
if [[ "${DEPLOY_EXIT}" -ne 0 ]]; then
    log "onex-runtime-deploy exited ${DEPLOY_EXIT} -- proceeding to health-gate anyway"
fi

# OMN-18113 AC4: the two facts about onex-api that a refresh must be able to
# state SEPARATELY. They come apart in both directions and the pair is what makes
# either one readable: recreated-and-not-advanced is the defect this ticket was
# filed on -- a faithful restart onto the same stale tag -- and
# advanced-but-not-recreated is a pin written into a file that never reached a
# running container. The container id is the evidence for the first: a recreate
# mints a new one, a restart does not.
ONEX_API_CID_AFTER="$(compose_ps_q "${ONEX_API_SERVICE}")"
ONEX_API_JSON="$(jq -n \
    --arg service "${ONEX_API_SERVICE}" \
    --arg pin_before "${ONEX_API_PIN_BEFORE}" \
    --arg pin_after "${ONEX_API_PIN_AFTER}" \
    --arg cid_before "${ONEX_API_CID_BEFORE}" \
    --arg cid_after "${ONEX_API_CID_AFTER}" \
    --argjson repoint "${ONEX_API_REPOINT_JSON}" \
    '{
        service: $service,
        pin_before: (if $pin_before == "" then null else $pin_before end),
        pin_after: (if $pin_after == "" then null else $pin_after end),
        tag_advanced: ($pin_before != $pin_after),
        container_before: (if $cid_before == "" then null else $cid_before end),
        container_after: (if $cid_after == "" then null else $cid_after end),
        recreated: ($cid_after != "" and $cid_after != $cid_before),
        repoint: $repoint
    }')"
log "onex-api: tag_advanced=$(printf '%s' "${ONEX_API_JSON}" | jq -r '.tag_advanced') recreated=$(printf '%s' "${ONEX_API_JSON}" | jq -r '.recreated')"

declare -A NEW_REFS
if [[ "${BRANCH}" == "warm" ]]; then
    for repo in "${ALL_TRACKED_REPOS[@]}"; do
        clone="${OMNI_HOME}/${repo}"
        NEW_REFS["${repo}"]="$(git_clone "${clone}" rev-parse HEAD)"
        cmd="git -c safe.directory=${clone} -C ${clone} merge-base --is-ancestor ${PRIOR_REFS[${repo}]} ${NEW_REFS[${repo}]}"
        ANCESTRY_COMMANDS+=("${cmd}")
        if git_clone "${clone}" merge-base --is-ancestor "${PRIOR_REFS[${repo}]}" "${NEW_REFS[${repo}]}"; then
            log "  ${repo}: ${PRIOR_REFS[${repo}]:0:12} -> ${NEW_REFS[${repo}]:0:12} (forward progress OK)"
        else
            err "  ${repo}: ${PRIOR_REFS[${repo}]:0:12} -> ${NEW_REFS[${repo}]:0:12} is NOT forward progress!"
            ANCESTRY_OK=false
        fi
    done
    if [[ "${ANCESTRY_OK}" != true ]]; then
        err "Forward-progress assertion FAILED for at least one repo. Refusing to certify success."
    fi
else
    for repo in "${ALL_TRACKED_REPOS[@]}"; do
        NEW_REFS["${repo}"]="$(git_clone "${OMNI_HOME}/${repo}" rev-parse HEAD)"
    done
    log "cold-aware branch: no prior running state to compare -- ancestry check N/A"
fi

log "=== Health-gate ==="
PRE_IMAGE_IDS_JSON="{}"
REQUIRE_DIGEST_CHANGE="--no-require-digest-change"
if [[ "${BRANCH}" == "warm" ]]; then
    PRE_IMAGE_IDS_JSON="$(
        printf '%s\n' "${!PRE_IMAGE_IDS[@]}" | while read -r k; do
            printf '%s\t%s\n' "${k}" "${PRE_IMAGE_IDS[${k}]}"
        done | jq -Rn '[inputs | split("\t") | {(.[0]): .[1]}] | add'
    )"
    REQUIRE_DIGEST_CHANGE=""
fi

# OMN-16753: the gate is handed the ALL-states id, not the running-only one, so
# a service stranded in State=created behind an unmet depends_on is a NAMED
# not-running finding instead of an anonymous "no container resolved".
declare -A NEW_CONTAINER_IDS
for svc in "${CORE_SERVICES[@]}"; do
    NEW_CONTAINER_IDS["${svc}"]="$(compose_ps_q_any "${svc}")"
done
CONTAINER_IDS_JSON="$(
    printf '%s\n' "${!NEW_CONTAINER_IDS[@]}" | while read -r k; do
        printf '%s\t%s\n' "${k}" "${NEW_CONTAINER_IDS[${k}]}"
    done | jq -Rn '[inputs | split("\t") | {(.[0]): .[1]}] | add'
)"

GATE1_JSON="${WORKDIR}/gate1.json"
GATE_EXIT=0
BOOT_WINDOW_SECONDS="$(runtime_boot_window_seconds "${NEW_CONTAINER_IDS[omninode-runtime]:-}")"
log "runtime boot window: ${BOOT_WINDOW_SECONDS}s left of omninode-runtime's declared start budget"
run_verify \
    --lane "${LANE}" \
    --expected-revision "${NEW_INFRA_SHA_SHORT}" \
    --pre-image-ids "${PRE_IMAGE_IDS_JSON}" \
    --container-ids "${CONTAINER_IDS_JSON}" \
    --manifest-url "${MANIFEST_URL}" \
    --health-url "${HEALTH_URL}" \
    --effects-health-url "${EFFECTS_HEALTH_URL}" \
    --broker-container "${REDPANDA_CONTAINER}" \
    --min-contracts "${MIN_CONTRACTS}" \
    --boot-window-seconds "${BOOT_WINDOW_SECONDS}" \
    ${REQUIRE_DIGEST_CHANGE:+"${REQUIRE_DIGEST_CHANGE}"} \
    --json > "${GATE1_JSON}" || GATE_EXIT=$?

if ! jq -e . "${GATE1_JSON}" >/dev/null 2>&1; then
    err "health-gate did not produce valid JSON (exit ${GATE_EXIT}) -- writing INFRA_ERROR placeholder"
    jq -n --arg lane "${LANE}" '{lane: $lane, overall: "INFRA_ERROR", errors: ["health-gate produced no valid JSON output"]}' > "${GATE1_JSON}"
fi

GATE1_OVERALL="$(jq -r '.overall // "INFRA_ERROR"' "${GATE1_JSON}" 2>/dev/null || echo "INFRA_ERROR")"
log "health-gate result: ${GATE1_OVERALL} (exit ${GATE_EXIT})"
cat "${GATE1_JSON}" >&2

# --- the shared rollback decision (OMN-16729, extracted OMN-18061) ----------
# The rollback below is DESTRUCTIVE -- it recreates every core container. It is
# therefore gated on the dimensions that describe whether the lane is SERVING
# (health probe, contract manifest, broker cluster, every core container
# running, and the gate's own ability to run its probes at all), and on nothing
# else. The provenance dimensions -- which revision label the running
# containers carry, whether any image digest changed, whether the tracked
# clones moved forward -- say what the lane is running, never whether it is up,
# and no container recreate repairs any of them.
#
# That rule used to live inline here. It now lives in lane_rollback_decision.py
# and refresh_stability_lane.sh calls the SAME object: this rule was correct in
# this file for eight hours while the stability lane -- the surface every live
# prod grant's `stability-proven` premise resolves from -- still rolled a
# serving lane back on a revision-label mismatch, because a fix in one script's
# body cannot reach the other.
DECISION_JSON="${WORKDIR}/rollback_decision.json"
run_python "${DECISION_SCRIPT}" \
    --gate-json "${GATE1_JSON}" \
    --ancestry-ok "${ANCESTRY_OK}" \
    --branch "${BRANCH}" > "${DECISION_JSON}"
DECISION_RESULT="$(jq -r '.result' "${DECISION_JSON}")"
LANE_IS_HEALTHY="$(jq -r '.lane_is_healthy' "${DECISION_JSON}")"
DECISION_UNHEALTHY="$(jq -r '.unhealthy_dimensions | join(", ")' "${DECISION_JSON}")"
DECISION_PROVENANCE="$(jq -r '.provenance_failures | join(", ")' "${DECISION_JSON}")"
log "rollback decision: ${DECISION_RESULT}"
log "lane health dimensions: healthy=${LANE_IS_HEALTHY} failing=[${DECISION_UNHEALTHY}]"
log "build provenance      : failing=[${DECISION_PROVENANCE}]"

RESULT="FAILED"
if [[ "${GATE1_OVERALL}" == "PASS" && "${ANCESTRY_OK}" == true ]]; then
    RESULT="SUCCESS"
    log "=== SUCCESS: health-gate PASS ==="
    if [[ "${BRANCH}" == "warm" ]]; then
        for svc in "${CORE_SERVICES[@]}"; do
            image_tag="${COMPOSE_PROJECT}-${svc}"
            old_tags="$(docker images --format '{{.Tag}}' "${image_tag}" | grep '^preflight-' | sort -r | tail -n +4 || true)"
            for t in ${old_tags}; do
                docker rmi "${image_tag}:${t}" >/dev/null 2>&1 || true
            done
        done
    fi
elif [[ "${DECISION_RESULT}" == "FAILED_BUILD_PROVENANCE" ]]; then
    # ============================================================
    # BUILD-PROVENANCE FINDING -- report, do NOT recreate (OMN-16729)
    # ============================================================
    # The gate says this lane is serving: health_ok, manifest_ok and
    # cluster_healthy are all true and it recorded no probe errors. The ONLY
    # dimensions that failed are provenance ones -- the running containers do
    # not carry the revision this refresh expected, and/or no image digest
    # changed, and/or a tracked clone did not move forward.
    #
    # A container recreate cannot repair any of those. It can only take a
    # serving lane down, which is exactly what happened on 2026-09-08: a no-op
    # rebuild (digest_changed=false) produced revision_readback_ok=false on a
    # lane with health_ok=true, manifest_ok=true and errors=[], the rollback
    # fired on that alone, and the lane was destroyed by the repair rather than
    # by the fault. Receipt 20260908T184841Z-5773ffb03a82.json.
    #
    # So: a DESTRUCTIVE rollback is gated on the health dimensions only. A
    # provenance mismatch is a finding in the receipt and a non-zero exit. It
    # is never a reason to touch a healthy lane's containers.
    RESULT="FAILED_BUILD_PROVENANCE"
    log "=== FAILURE: build-provenance only -- lane is healthy, NOT rolling back ==="
    log "  failing provenance dimensions: ${DECISION_PROVENANCE:-<none named>}"
    log "  every lane-health dimension held; see rollback.decision in the receipt"
    log "  the lane was NOT recreated and NOT retagged; it is exactly as this run found it."
    err "STOP AND REPORT: the refresh did not land the ref it intended, but the"
    err "lane is SERVING. Investigate the build/staging provenance -- do not"
    err "recreate containers to 'fix' a label mismatch."
elif [[ "${DECISION_RESULT}" == "ROLLBACK_REQUIRED" ]]; then
    log "=== FAILURE: lane is not healthy (${DECISION_UNHEALTHY:-unknown}) -- triggering rollback ==="
    ROLLBACK_TRIGGERED=true
    for svc in "${CORE_SERVICES[@]}"; do
        image_tag="${COMPOSE_PROJECT}-${svc}"
        docker tag "${image_tag}:preflight-${UTC_NOW}" "${image_tag}:latest"
        log "  rolled back ${image_tag}:latest <- ${image_tag}:preflight-${UTC_NOW}"
    done
    ROLLBACK_RECREATE_EXIT=0
    # Argv from rollback_recreate_argv() -- the same function --print-rollback-cmd
    # prints -- so the recreate can never lose the lane overlay (OMN-16729).
    declare -a _rollback_argv=()
    while IFS= read -r _tok; do _rollback_argv+=("${_tok}"); done < <(rollback_recreate_argv)
    log "  rollback argv: ${_rollback_argv[*]}"
    "${_rollback_argv[@]}" || ROLLBACK_RECREATE_EXIT=$?
    if [[ "${ROLLBACK_RECREATE_EXIT}" -ne 0 ]]; then
        err "rollback targeted-recreate exited ${ROLLBACK_RECREATE_EXIT} -- proceeding to health-gate anyway"
    fi

    log "=== Re-verifying health after rollback ==="
    ROLLBACK_CONTAINER_IDS_JSON="$(
        for svc in "${CORE_SERVICES[@]}"; do
            printf '%s\t%s\n' "${svc}" "$(compose_ps_q_any "${svc}")"
        done | jq -Rn '[inputs | split("\t") | {(.[0]): .[1]}] | add'
    )"
    GATE2_JSON="${WORKDIR}/gate2.json"
    GATE2_EXIT=0
    ROLLBACK_BOOT_WINDOW_SECONDS="$(runtime_boot_window_seconds "$(compose_ps_q_any omninode-runtime)")"
    run_verify \
        --lane "${LANE}" \
        --expected-revision "${OLD_INFRA_REVISION:-unknown}" \
        --pre-image-ids '{}' \
        --container-ids "${ROLLBACK_CONTAINER_IDS_JSON}" \
        --manifest-url "${MANIFEST_URL}" \
        --health-url "${HEALTH_URL}" \
        --effects-health-url "${EFFECTS_HEALTH_URL}" \
        --broker-container "${REDPANDA_CONTAINER}" \
        --min-contracts "${MIN_CONTRACTS}" \
        --boot-window-seconds "${ROLLBACK_BOOT_WINDOW_SECONDS}" \
        --no-require-digest-change \
        --json > "${GATE2_JSON}" || GATE2_EXIT=$?

    if ! jq -e . "${GATE2_JSON}" >/dev/null 2>&1; then
        err "post-rollback health-gate did not produce valid JSON (exit ${GATE2_EXIT}) -- writing INFRA_ERROR placeholder"
        jq -n --arg lane "${LANE}" '{lane: $lane, overall: "INFRA_ERROR", errors: ["post-rollback health-gate produced no valid JSON output"]}' > "${GATE2_JSON}"
    fi
    GATE2_OVERALL="$(jq -r '.overall // "INFRA_ERROR"' "${GATE2_JSON}" 2>/dev/null || echo "INFRA_ERROR")"
    log "post-rollback health-gate result: ${GATE2_OVERALL} (exit ${GATE2_EXIT})"
    cat "${GATE2_JSON}" >&2

    if [[ "${GATE2_OVERALL}" == "PASS" ]]; then
        RESULT="FAILED_ROLLED_BACK"
        log "Rollback restored a healthy lane. Refresh FAILED but the lane is HEALTHY."
    elif [[ "${GATE2_OVERALL}" == "INFRA_ERROR" ]]; then
        # OMN-14958: INFRA_ERROR = probes could not RUN (lane unreachable from
        # this probe context) -- never claim lane damage the gate never saw.
        RESULT="FAILED"
        err "=============================================================="
        err "STOP AND REPORT: post-rollback health-gate is INFRA_ERROR -- the"
        err "lane is UNREACHABLE FROM THIS PROBE CONTEXT, not proven unhealthy."
        err "Probes attempted: ${HEALTH_URL} / ${MANIFEST_URL}. If this ran"
        err "inside the containerized deploy runner, set LANE_PROBE_HOST (or"
        err "--health-url/--manifest-url) to a host reachable from here, and"
        err "verify the lane's true state from a host that can reach it before"
        err "treating this as lane damage. Do not retry automatically."
        err "=============================================================="
    else
        RESULT="FAILED"
        err "=============================================================="
        err "STOP AND REPORT: rollback did NOT restore a healthy lane."
        err "The dev lane may be UNHEALTHY right now (observed-unhealthy gate"
        err "readback, not a probe-context error). Do not retry automatically."
        err "=============================================================="
    fi
else
    RESULT="FAILED"
    err "=============================================================="
    err "STOP AND REPORT: cold-aware refresh FAILED health-gate and there is"
    err "no prior running state to roll back to. Manual intervention required."
    err "=============================================================="
fi

# --- cloud migration one-shot (OMN-18496) -----------------------------------
# The deploy restarted and verified the runtime family and stopped onex-api.
# The health gate does not cover onex-api; the refresh must not certify it.
# No rollback, because the lane is serving.
if [[ "${RESULT}" == "SUCCESS" && "${DEPLOY_EXIT}" -eq "${CLOUD_MIGRATION_FAILED_DEPLOY_EXIT}" ]]; then
    RESULT="FAILED_CLOUD_MIGRATION"
    err "=============================================================="
    err "STOP AND REPORT: onex-runtime-deploy exited ${DEPLOY_EXIT}: the omninode_cloud"
    err "migration one-shot failed. The runtime family was restarted and the"
    err "health-gate passed; ${ONEX_API_SERVICE} was stopped and is not serving."
    err "The one-shot's exit code and log tail are in the deploy output above."
    err "=============================================================="
fi

# --- close with the lane census (OMN-20876) ----------------------------------
# Reconcile leftover recreates after recovery too (OMN-19998). A failed refresh
# keeps its result and exit code; the receipt also records any remaining drift
# or unreadable inventory. Only a SUCCESS can become FAILED_CENSUS_DRIFT.
CENSUS_RAN=true
log "=== Lane census ==="
lane_census_close || CENSUS_EXIT=$?
if [[ "${RESULT}" == "SUCCESS" && "${CENSUS_EXIT}" -ne 0 ]]; then
    RESULT="FAILED_CENSUS_DRIFT"
    err "=============================================================="
    err "STOP AND REPORT: the health-gate passed but the lane census exited"
    err "${CENSUS_EXIT} -- the dev lane does not match its manifest (findings"
    err "above). The refresh does not certify a lane that has drifted."
    err "=============================================================="
elif [[ "${CENSUS_EXIT}" -ne 0 ]]; then
    err "STOP AND REPORT: recovery census exited ${CENSUS_EXIT} (findings above); preserving refresh result ${RESULT}."
fi
if [[ "${#CENSUS_REMOVED[@]}" -gt 0 ]]; then
    CENSUS_REMOVED_JSON="$(printf '%s\n' "${CENSUS_REMOVED[@]}" | jq -Rn '[inputs]')"
else
    CENSUS_REMOVED_JSON='[]'
fi

# --- emit receipt ------------------------------------------------------------
PRIOR_REFS_JSON="$(for r in "${ALL_TRACKED_REPOS[@]}"; do printf '%s\t%s\n' "${r}" "${PRIOR_REFS[${r}]}"; done | jq -Rn '[inputs | split("\t") | {(.[0]): .[1]}] | add')"
NEW_REFS_JSON="$(for r in "${ALL_TRACKED_REPOS[@]}"; do printf '%s\t%s\n' "${r}" "${NEW_REFS[${r}]:-${PRIOR_REFS[${r}]}}"; done | jq -Rn '[inputs | split("\t") | {(.[0]): .[1]}] | add')"
if [[ "${#ANCESTRY_COMMANDS[@]}" -gt 0 ]]; then
    ANCESTRY_COMMANDS_JSON="$(printf '%s\n' "${ANCESTRY_COMMANDS[@]}" | jq -Rn '[inputs]')"
else
    ANCESTRY_COMMANDS_JSON='[]'
fi
BUILD_SCOPE_JSON="$(printf '%s\n' "${CORE_SERVICES[@]}" | jq -Rn '[inputs]')"
ROLLBACK_GATE_JSON="null"
if [[ -n "${GATE2_JSON}" && -f "${GATE2_JSON}" ]]; then
    ROLLBACK_GATE_JSON="$(cat "${GATE2_JSON}")"
fi

# OMN-16729: the receipt records WHY the rollback did or did not fire, so a
# reader can tell a suppressed-by-design rollback from one that never got the
# chance to run. `suppressed_reason` is null whenever the branch was not taken.
# OMN-18061: all three now come from the shared decision verbatim, so the
# receipt cannot disagree with the rule that produced the outcome.
ROLLBACK_SUPPRESSED_REASON="$(jq -c '.suppressed_reason' "${DECISION_JSON}")"
PROVENANCE_FAILURES_JSON="$(jq -c '.provenance_failures' "${DECISION_JSON}")"
UNHEALTHY_DIMENSIONS_JSON="$(jq -c '.unhealthy_dimensions' "${DECISION_JSON}")"
DECISION_RECORD_JSON="$(cat "${DECISION_JSON}")"
ROLLBACK_ARGV_JSON="$(rollback_recreate_argv | jq -Rn '[inputs]')"

RECEIPT_PATH="${HISTORY_DIR}/${UTC_NOW}-${NEW_INFRA_SHA_SHORT}.json"
jq -n \
    --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg lane "${LANE}" \
    --arg branch "${BRANCH}" \
    --arg triggering_tag "${TRIGGERING_TAG:-}" \
    --argjson prior_refs "${PRIOR_REFS_JSON}" \
    --argjson new_refs "${NEW_REFS_JSON}" \
    --argjson ancestry_ok "${ANCESTRY_OK}" \
    --argjson ancestry_cmds "${ANCESTRY_COMMANDS_JSON}" \
    --argjson build_scope "${BUILD_SCOPE_JSON}" \
    --slurpfile health_gate "${GATE1_JSON}" \
    --argjson rollback_triggered "${ROLLBACK_TRIGGERED}" \
    --argjson rollback_gate "${ROLLBACK_GATE_JSON}" \
    --argjson rollback_suppressed_reason "${ROLLBACK_SUPPRESSED_REASON}" \
    --argjson rollback_argv "${ROLLBACK_ARGV_JSON}" \
    --argjson lane_is_healthy "${LANE_IS_HEALTHY}" \
    --argjson unhealthy_dimensions "${UNHEALTHY_DIMENSIONS_JSON}" \
    --argjson provenance_failures "${PROVENANCE_FAILURES_JSON}" \
    --argjson decision "${DECISION_RECORD_JSON}" \
    --argjson onex_api "${ONEX_API_JSON}" \
    --argjson deploy_exit "${DEPLOY_EXIT}" \
    --argjson census_ran "${CENSUS_RAN}" \
    --argjson census_exit "${CENSUS_EXIT}" \
    --argjson census_removed "${CENSUS_REMOVED_JSON}" \
    --arg result "${RESULT}" \
    '{
        ts_utc: $ts,
        lane: $lane,
        triggering_tag: (if $triggering_tag == "" then null else $triggering_tag end),
        branch: $branch,
        prior_refs: $prior_refs,
        new_refs: $new_refs,
        ancestry_proof: {merge_base_is_ancestor: $ancestry_ok, commands: $ancestry_cmds},
        build_scope: $build_scope,
        health_gate: $health_gate[0],
        lane_health: {healthy: $lane_is_healthy, failing_dimensions: $unhealthy_dimensions},
        build_provenance: {failing_dimensions: $provenance_failures},
        onex_api: $onex_api,
        deploy_exit: $deploy_exit,
        lane_census: {ran: $census_ran, exit: $census_exit, leftovers_removed: $census_removed},
        rollback: {
            triggered: $rollback_triggered,
            gate: $rollback_gate,
            suppressed_reason: $rollback_suppressed_reason,
            argv: $rollback_argv,
            decision: $decision
        },
        result: $result
    }' > "${RECEIPT_PATH}"

cp "${RECEIPT_PATH}" "${STATE_DIR}/latest.json"
log "=== Receipt written: ${RECEIPT_PATH} (and ${STATE_DIR}/latest.json) ==="
log "result: ${RESULT}"

case "${RESULT}" in
    SUCCESS) exit 0 ;;
    # 1 == refresh failed, lane HEALTHY. FAILED_ROLLED_BACK got there by being
    # restored; FAILED_BUILD_PROVENANCE got there by never being touched.
    # FAILED_CLOUD_MIGRATION: lane serving, onex-api stopped by a failed cloud
    # migration one-shot.
    FAILED_ROLLED_BACK|FAILED_BUILD_PROVENANCE|FAILED_CLOUD_MIGRATION) exit 1 ;;
    # The lane is serving and the refresh landed; the census disagrees with the
    # manifest. The census's own code, so a caller can tell drift (30) from an
    # unreadable census (4, 5).
    FAILED_CENSUS_DRIFT) exit "${CENSUS_EXIT}" ;;
    *) exit 2 ;;
esac
