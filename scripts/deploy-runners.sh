#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# deploy-runners.sh
# Single-command deploy entry point for OmniNode self-hosted GitHub Actions runners
# Ticket: OMN-3277 / Epic: OMN-3273
#
# Usage:
#   ./scripts/deploy-runners.sh [--dry-run] [--skip-build] [--soft] [--rolling [--limit=N] [--only=NAME]]
#   ./scripts/deploy-runners.sh --add=<service>[,<service>...] [--dry-run] [--skip-build]
#   ./scripts/deploy-runners.sh --retire-surplus [--dry-run]
#   ./scripts/deploy-runners.sh --relabel[=<label>] [--host=<declared host> [--pool=<pool prefix>]]
#                               [--limit=N] [--only=NAME] [--drain-timeout=SECONDS] [--dry-run]
#   ./scripts/deploy-runners.sh --host=<declared host> [--pool=<pool prefix>] [--limit=N] [--dry-run] [--skip-build]
#
# --host=<non-primary host> mode (OMN-19895, secondary-host stand-up):
#   1. Rsync runner artifacts, plus that host's (or pool's) compose file and,
#      when the pool declares one, its slice unit
#   2. Build the runner image on that host unless --skip-build
#   3. Install and read back the pool's slice (docker/runners/systemd/pools/
#      <prefix>/omnirunners.slice), when there is one
#   4. Mint ONE org registration token, and for each <prefix>-1..N (N is the
#      declared count, or --limit): a runner already online is not touched at
#      all; any other is created or recreated
#      (`up -d --no-deps --force-recreate`), under its own compose project
#      (`-p <prefix>`) so it never shares one with another file in the same
#      directory
#   5. Wait until every targeted runner reads online (--ephemeral: or has finished its job and exited 0)
#   Skips: every cron install (they belong to the primary host and a local
#   crontab entry per host would replace the primary's), --remove-orphans, the
#   stale report. Refuses --soft, --rolling, --retire-surplus and --add, which
#   are written against the primary host's compose file.
#   OMN-19998, a host the settings store cannot serve: MQ_RUNNER_GROUP and GITHUB_ORG_URL set in this
#   script's environment lead every remote command (the store read keeps them); no default is baked in.
#   The registration token is read from --token-file=<file>, or the file REG_TOKEN_FILE names, when given
#   (never an argument or a log line); without one it is minted through gh as before.
#   --pool=<prefix> selects one of the host row's `pools:` (config/runner_fleet.yaml)
#   instead of the row's own prefix. Pools on the PRIMARY host live in the
#   primary compose file and are stood up with --add, so --pool refuses it.
#
# What it does (in order):
#   1. Fetch a fresh GitHub Actions registration token (valid 1 hour)
#   2. Hand the token to the host on ssh stdin (never in the ssh command string)
#   3. Rsync runner artifacts to 192.168.86.201:~/.omnibase/runners/
#   4. Build the versioned runner image via scripts/ci/build_runner_image.sh
#   5. Deploy via SSH: docker compose up -d --force-recreate --remove-orphans
#   6. Install docker prune cron idempotently (build cache + untagged images, tee)
#   7. Install runner health monitor timers (Slack alerts on state transitions)
#   8. Poll GitHub API until the configured runner fleet is online
#      (max 5 min, 15s interval)
#   9. Retry once with fresh token if poll times out
#   10. Print stale runner report (offline runners with no host container)
#
# --artifacts-only mode (OMN-19998; the runner hook directory only):
#   1. Rsync runner artifacts to the host, or the --host host
#   2. On a --host host, run the host-settings convergence the stand-up runs (OMN-24239): the preparation
#      effect copies the lab host table and the store identity, strips the table key from the host's
#      docker/.env and removes that file once the settings store serves every name left in it, so a host
#      whose pool is not rolled stops reporting the file as drift. No token is read.
#   (The host's own copy of the pool's Compose file is the one rendered; a stand-up or roll syncs it.)
#   Touches no container, image, token or cron. A runner reads the hook file from
#   its bind mount at each job start, so a hook change is live at the next job.
#   Rollback: rerun from the previous revision. Wins over every other mode flag.
#
# --install-crons mode (OMN-27551; the primary host's crons only):
#   Runs install_host_artifact_freshness_cron alone: the artifact-freshness, hook-converge, hook-mount-drift and
#   runner-host-config-drift (OMN-26105) entries, replaced idempotently by marker. Reads no token and touches no
#   container, image, rsync or other cron, so the config drift cron that rolls every secondary pool onto a merged
#   Compose change no longer waits for a token-bearing full deploy. Primary host only. Wins over every other mode flag.
#
# --soft mode (entrypoint-only update, no recreate):
#   1. Rsync runner artifacts to host
#   2. Rebuild the Docker image (for future containers)
#   3. docker cp the new entrypoint into each running container
#   4. docker restart each container (preserves filesystem + cached credentials)
#   Skips: registration token fetch, force-recreate, cron installs
#   Use when: updating entrypoint logic without needing fresh registration
#
# --rolling on the primary host (one runner at a time, busy-checked):
#   1. Rsync runner artifacts to host
#   2. For each fleet service in turn: confirm it is idle on TWO independent
#      signals, recreate that ONE service, wait for it to come back online
#   3. Skip (and retry later) any runner executing a job; HALT if a recreated
#      runner does not return
#   Before each recreate it waits until `docker ps -a` on the host lists no Dead
#   container (OMN-21807): a pending layer delete holds containerd's metadata lock
#   and blocks every docker rm, so a second removal queued behind it only
#   lengthens the stall. It HALTS, recreating nothing more, if one is still
#   listed after ROLL_DEAD_MAX_SECONDS (default 3600).
#   Skips: image build, cron installs, --remove-orphans
#   Use when: a container-env change must reach live runners. Env is frozen at
#   container creation, so a recreate is the only way; --soft cannot carry one.
#   --limit=N stops after N successful recreates. --only=NAME selects exactly
#   one declared service. Primary dry runs still read the busy signals.
#   Requires DEPLOY_RUNNER_TOKEN or --token-file, including for --dry-run.
#   A retired or absent runner is created with the supplied token.
#
# --host/--pool with --rolling: roll an existing secondary CI pool onto the
#   checked-in image lock using its installed Compose configuration. Requires
#   --token-file before SSH or registry access. --dry-run plans locally.
#   --limit counts verified recreates. --skip-build requires the bound image
#   to exist on the host. Unreadable and busy runners stay untouched.
#   RUNNER_REGISTRY_SNAPSHOT=<file> (OMN-24139): read the org runner registry from that
#   file (gh api --paginate --slurp /orgs/<org>/actions/runners?per_page=100) instead of
#   gh, for a lab host whose GitHub shim refuses the raw read. A stale file refuses.
#
# --add=<service>[,...] mode (additive stand-up of declared NON-pool services):
#   1. Rsync runner artifacts to host (the compose file must reach the host
#      before any service can be created from it)
#   2. Build the image unless --skip-build
#   3. docker compose up -d --no-deps <service>...  -- with NEITHER
#      --force-recreate NOR --remove-orphans
#   4. Wait for exactly those runners to come online
#   IDLE FIRST, TOKEN SUPPLIED (OMN-22604). Every target that already exists
#   must read idle on the container's own evidence (running, no Runner.Worker in
#   `docker top`, no unfinished "Running job:" in its listener log) before
#   compose touches it, waiting up to RELABEL_DRAIN_TIMEOUT_SECONDS (default
#   1800); a target still busy or unreadable is left running and the run ends
#   non-zero. The registration token is the supplied one (DEPLOY_RUNNER_TOKEN or
#   --token-file); this mode does not mint one through gh and refuses, naming the
#   operator's command, when none is given.
#   Skips: the fleet-wide poll, every cron install, the stale report.
#   Use when: standing up or converging ONE non-general-pool runner
#   (omninode-deploy-runner, omninode-verify-runner-1, the customer-plane pair).
#
#   WHY A FOURTH MODE (OMN-18408). None of the three above can create a
#   container that does not exist yet without collateral. The default path
#   force-recreates the WHOLE project: ~3h serialised across the 88-runner
#   fleet (OMN-18188), with the monitor's auto-bounce cron racing anything left
#   offline past 300s. --soft never creates a container at all. And --rolling
#   --only=NAME refuses this twice by design -- fleet_services() enumerates only
#   ${RUNNER_NAME_PREFIX}-N, and roll_one_runner() requires the target to be
#   online and idle first, which a container that does not exist can never be.
#   Those refusals are correct and are NOT relaxed; this is a separate verb.
#
#   Additive by construction: no --force-recreate, so running it against an
#   already-converged runner is a no-op rather than an outage, and no
#   --remove-orphans, which compose evaluates against the whole project even
#   when services are named.
#
#   REFUSED, deliberately: a general-pool ${RUNNER_NAME_PREFIX}-N service (those
#   belong to the fleet and --rolling paths, which bracket recreates with the
#   toolcache seeding and the two-signal busy check this mode has neither of);
#   a service the compose file does not declare (fail closed on a typo BEFORE
#   the rsync touches the host); and --add combined with --soft or --rolling.
#
# --retire-surplus mode (OMN-19077, scale-DOWN of the general pool):
#   1. Rsync runner artifacts to host, so the host's fleet config and compose
#      already declare the smaller count BEFORE any container goes away (the
#      monitor's auto-bounce iterates 1..expected_count from the host copy and
#      would recreate a removed runner it still believes should exist)
#   2. Install and read back the runner slice (install_runner_slice)
#   3. For each ${RUNNER_NAME_PREFIX}-N container on the host with N greater
#      than expected_count, one at a time: idle on the container's own evidence
#      (relabel_container_idle, no GitHub read, OMN-24864: a STOPPED container
#      counts as idle; a RUNNING one needs no Runner.Worker and no unfinished
#      "Running job:" in its listener log), re-checked immediately before stop, then
#      `docker stop` + `docker rm` of that ONE container. Never `rm -v`: the
#      runner's named creds volume is left in place (volumes are data).
#   4. Once GitHub reports that runner offline, delete ITS registration by id
#      (best effort: left in place when gh cannot read it).
#      Only a runner this invocation just removed is deregistered, which is why
#      this is not the blanket auto-delete the stale report below refuses.
#   Skips: image build, token fetch, every cron install, --remove-orphans.
#   Refuses: running when the compose file and config disagree (fleet_services
#   fails closed), and combining with --soft, --rolling or --add.
#   A runner busy through every retry pass is reported and left running; rerun.
#
# --relabel[=<label>] mode (OMN-19998, drain-then-relabel roll, any declared host):
#   Re-registers an ALREADY ONLINE pool with the label set its compose file now
#   renders, which carries <label> (default omnibase-ci-multiarch), at an
#   UNCHANGED runner count. Works on the primary host's general pool and, with
#   --host (and --pool), on a secondary host, where the default stand-up path
#   deliberately never touches an online runner.
#   1. Rsync the compose declarations only (never the entrypoint, healthcheck or
#      monitor the containers bind-mount: a relabel changes the registration and
#      nothing else)
#   2. One uncached registry read: each runner's status and custom labels
#   3. Per runner, one at a time, so the pool never drops by more than 1:
#      - render its compose config; refuse unless RUNNER_LABELS carries <label>
#        and keeps every custom label the registry shows today (additive only)
#      - skip it when it is already online with <label>
#      - DRAIN: wait until it is idle, judged from the container itself
#        (running, and `docker top` shows no Runner.Worker). No per-runner
#        registry read, so the poll costs no API quota; a runner busy this pass
#        is revisited, and the others are not held up behind it
#      - re-check idle, stop it, mint (or take the supplied) registration token,
#        recreate it so it re-registers under the new label set, wait until the
#        container is healthy
#   4. Readback: the pool's registered count equals the count before, every
#      target is online and carries <label>
#   A runner that does not come back healthy HALTS the roll. Registry reads are
#   capped by RELABEL_API_READ_BUDGET per invocation (default 10). A token comes
#   from DEPLOY_RUNNER_TOKEN or --token-file when given, else one is minted per
#   runner just before its recreate; it reaches the host on stdin, never argv,
#   and is never logged. --dry-run runs every read-only probe and the registry
#   read, mints nothing and changes nothing.
#
# Requirements:
#   - gh CLI authenticated with org admin scope
#   - SSH access to 192.168.86.201 (key-based, no password prompts)
#   - rsync installed locally
#
# See also: docker/runners/Dockerfile, docker/docker-compose.runners.yml,
# scripts/ci/build_runner_image.sh
#
# Trap for on-host operators (OMN-15142): this script is written to run from
# an OPERATOR WORKSTATION that SSHes into the runner host (see run_ssh/
# the ssh helpers below). It cannot be run directly ON the runner host targeting
# itself via its own Tailscale MagicDNS hostname -- self-ssh fails "Host key
# verification failed" (no known_hosts entry for the box's own hostname).
# Run the rsync/build/compose steps directly on-host instead in that case.
#
# CONSOLIDATED REQUIRED ENV VARS for docker-compose.runners.yml's
# omninode-deploy-runner service (OMN-15142 -- previously undocumented in one
# place; compose interpolates the ENTIRE file before selecting services, so
# ANY `docker compose -f docker-compose.runners.yml ...` invocation --
# including one scoped to the shared omninode-runner-N fleet -- fails
# closed if these are unset). This script does NOT set any of them; it only
# handles RUNNER_TOKEN for the shared fleet. Anyone standing up
# omninode-deploy-runner fresh (or running any compose command against this
# file at all) must export all three first:
#   - DEPLOY_RUNNER_OMNI_HOME       Private, runner-uid-owned OMNI_HOME clone
#                                   tree (e.g. /data/omninode/runner_omni_home).
#                                   Fail-fast `:?` in compose.
#   - DEPLOY_RUNNER_TOKEN           ORG registration token for OmniNode-ai
#                                   (mint via
#                                   `gh api -X POST orgs/OmniNode-ai/actions/runners/registration-token`,
#                                   valid 1h). OMN-18386 moved this runner from
#                                   a repository-scoped registration on
#                                   omnibase_infra to an org-scoped one in the
#                                   `omnibase-deploy` runner group, so a REPO
#                                   token no longer works here.
#                                   NOT `:?`-guarded in compose --
#                                   an unset value silently becomes an empty
#                                   RUNNER_TOKEN and fails later at container
#                                   registration, not at `up -d` interpolation
#                                   time like the other two.
#   - DEPLOY_RUNNER_OPERATOR_ENV_FILE  Host path of the operator env file
#                                   (e.g. /home/<operator>/.omnibase/.env).
#                                   Fail-fast `:?` in compose.
#
# FOURTH AND FIFTH REQUIRED VARS, satisfied by a FILE rather than an export
# (OMN-18415). Both belong to the same call path and both fail closed: the
# reviewer signs every local LLM request and refuses to send one outside a
# declared trust boundary, so provisioning either alone just moves the failure
# a few seconds later with the same empty log.
#   - LLM_ENDPOINT_CIDR_ALLOWLIST   Network boundary for local LLM calls (not a
#                                   secret). The transport refuses to default
#                                   it -- a boundary nobody declared is not a
#                                   boundary -- so compose refuses too.
#   - LOCAL_LLM_SHARED_SECRET       HMAC signing key for the local LLM
#                                   inference endpoint, consumed by the
#                                   omninode-runner-N fleet (the Hostile
#                                   Review Gate's reviewer fails closed
#                                   without it). Fail-fast `:?` in compose,
#                                   like the two above. It comes from the
#                                   settings store (OMN-24239, operator
#                                   rulings 2026-12-08): every remote command
#                                   this script runs, and runner-monitor.sh,
#                                   first runs REMOTE_STORE_ENV, which reads
#                                   it with the host's bootstrap identity and
#                                   exports it, so compose interpolates it
#                                   from the process and the host's
#                                   `docker/.env` needs no line for it. A
#                                   value the remote environment already sets
#                                   is kept. GITHUB_ORG_URL,
#                                   LLM_ENDPOINT_CIDR_ALLOWLIST and
#                                   UV_HTTP_TIMEOUT come from the store the same
#                                   way (a second reader call, so a name the
#                                   store lacks never blanks the key), and the
#                                   lab host table copy's path is exported
#                                   from where the deploy puts it, so a host
#                                   keeps no `docker/.env`: an operator env
#                                   file is a drift item (OMN-24239). The
#                                   host's `docker/.env` is deliberately absent
#                                   from SYNC_PATHS below so an rsync from this
#                                   repo can never recreate it.
# See knowledge-base-internal:runbooks/omnibase-infra-release-train-lab.md for the full recreate procedure.

set -euo pipefail

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNNER_FLEET_CONFIG="${RUNNER_FLEET_CONFIG_PATH:-${RUNNER_FLEET_CONFIG:-${REPO_ROOT}/config/runner_fleet.yaml}}"

runner_config_field() {
    local field="${1}"
    [[ -f "${RUNNER_FLEET_CONFIG}" ]] || {
        echo "[deploy-runners] ERROR: runner fleet config not found: ${RUNNER_FLEET_CONFIG}" >&2
        exit 1
    }
    local value
    value=$(awk -F':[[:space:]]*' -v key="${field}" '
        $1 == key {
            gsub(/^[[:space:]"]+|[[:space:]"]+$/, "", $2)
            print $2
            found=1
        }
        END { if (!found) exit 1 }
    ' "${RUNNER_FLEET_CONFIG}") || {
        echo "[deploy-runners] ERROR: missing ${field} in ${RUNNER_FLEET_CONFIG}" >&2
        exit 1
    }
    echo "${value}"
}

# OMN-17477 -- read one field from one row of the declared `hosts:` inventory.
#
# Deliberately a second reader rather than a generalisation of
# runner_config_field: that function matches a key ANYWHERE in the file, which
# is safe for top-level scalars and actively wrong inside a list of mappings
# (it would return the first host's value for every host). This one anchors on
# the `- host: <name>` line and reads only until the next list item.
runner_host_field() {
    local host="${1}" field="${2}"
    [[ -f "${RUNNER_FLEET_CONFIG}" ]] || {
        echo "[deploy-runners] ERROR: runner fleet config not found: ${RUNNER_FLEET_CONFIG}" >&2
        exit 1
    }
    local value
    value=$(awk -v want="${host}" -v key="${field}" '
        /^  - host:[[:space:]]*/ {
            split($0, parts, /:[[:space:]]*/)
            gsub(/^[[:space:]"]+|[[:space:]"]+$/, "", parts[2])
            inrow = (parts[2] == want)
            next
        }
        /^[^[:space:]]/ { inrow = 0 }
        inrow && $0 ~ "^    " key ":" {
            sub("^[[:space:]]*" key ":[[:space:]]*", "")
            gsub(/^[[:space:]"\[]+|[[:space:]"\]]+$/, "", $0)
            print
            found = 1
            exit
        }
        END { if (!found) exit 1 }
    ' "${RUNNER_FLEET_CONFIG}") || {
        echo "[deploy-runners] ERROR: host ${host} has no ${field} in ${RUNNER_FLEET_CONFIG}" >&2
        echo "[deploy-runners] declared hosts:" >&2
        awk '/^  - host:[[:space:]]*/ { print "  " $3 }' "${RUNNER_FLEET_CONFIG}" >&2
        exit 1
    }
    echo "${value}"
}

# OMN-19895 -- read one field of one pool under one host row. Anchored on the
# host row, then on the pool's `- runner_name_prefix: <prefix>` item, and it
# stops at the next pool item or the next host row. A pool nobody declared
# fails closed and lists what the row does declare.
runner_pool_field() {
    local host="${1}" pool="${2}" field="${3}"
    local value
    value=$(awk -v want="${host}" -v pool="${pool}" -v key="${field}" '
        /^  - host:[[:space:]]*/ {
            split($0, parts, /:[[:space:]]*/)
            gsub(/^[[:space:]"]+|[[:space:]"]+$/, "", parts[2])
            inrow = (parts[2] == want)
            inpool = 0
            next
        }
        /^[^[:space:]]/ { inrow = 0; inpool = 0 }
        inrow && /^      - runner_name_prefix:[[:space:]]*/ {
            v = $0
            sub(/^.*runner_name_prefix:[[:space:]]*/, "", v)
            gsub(/^[[:space:]"]+|[[:space:]"]+$/, "", v)
            inpool = (v == pool)
            if (inpool && key == "runner_name_prefix") { print v; found = 1; exit }
            next
        }
        inrow && inpool && $0 ~ "^        " key ":" {
            sub("^[[:space:]]*" key ":[[:space:]]*", "")
            gsub(/^[[:space:]"\[]+|[[:space:]"\]]+$/, "", $0)
            print
            found = 1
            exit
        }
        END { if (!found) exit 1 }
    ' "${RUNNER_FLEET_CONFIG}") || {
        echo "[deploy-runners] ERROR: host ${host} declares no pool ${pool} with a ${field} in ${RUNNER_FLEET_CONFIG}" >&2
        echo "[deploy-runners] pools declared under ${host}:" >&2
        awk -v want="${host}" '
            /^  - host:[[:space:]]*/ { split($0, p, /:[[:space:]]*/); gsub(/^[[:space:]"]+|[[:space:]"]+$/, "", p[2]); inrow = (p[2] == want); next }
            /^[^[:space:]]/ { inrow = 0 }
            inrow && /^      - runner_name_prefix:/ { sub(/^.*runner_name_prefix:[[:space:]]*/, ""); print "  " $0 }
        ' "${RUNNER_FLEET_CONFIG}" >&2
        exit 1
    }
    echo "${value}"
}

RUNNER_HOST="$(runner_config_field runner_host)"
# Remote path on the CI host — NOT local $HOME (which differs between macOS and Linux)
RUNNER_HOST_DIR="${RUNNER_HOST_HOME:-/home/jonah}/.omnibase/runners"
RUNNER_ORG="$(runner_config_field github_org)"
RUNNER_GROUP="$(runner_config_field runner_group)"
RUNNER_NAME_PREFIX="$(runner_config_field runner_name_prefix)"
RUNNER_COUNT="$(runner_config_field expected_count)"
COMPOSE_FILE="docker/docker-compose.runners.yml"
# OMN-19998: compose service names are `<COMPOSE_SERVICE_PREFIX>-<N>`. They equal
# the runner and container names (`<RUNNER_NAME_PREFIX>-<N>`) unless the host row
# declares `compose_service_prefix`, so a service can take a host-neutral name
# while the registered runner keeps the name it registered under.
COMPOSE_SERVICE_PREFIX="${RUNNER_NAME_PREFIX}"
POLL_MAX_SECONDS=300
POLL_INTERVAL_SECONDS=15

# Artifacts to sync to the host (relative to repo root).
#
# NOTE (OMN-15114 follow-up): scripts/ci/check_runner_host_artifact_freshness.py
# is deliberately NOT in this list. That checker's whole job is to diff a
# local (assumed-current) repo checkout against its rsynced copy on the
# runner host over ssh -- it is installed as a LOCAL cron on the
# operator/dev machine (see install_host_artifact_freshness_cron below,
# "same model as step 10/11") and never executes on the runner host itself.
# Adding it here made the checker report its own absence as drift on every
# host that had not yet received it -- a self-referential false positive
# fixed by removal, not by syncing it. scripts/ci/check_runner_fleet_image_drift.py
# is different and correctly stays synced: it docker-execs into containers
# running ON the host, so it must exist there.
SYNC_PATHS=(
    "${RUNNER_FLEET_CONFIG}"
    ".github/actions/setup-python-uv/action.yml"
    "pyproject.toml"
    "uv.lock"
    "src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py"
    "docker/runners/Dockerfile"
    "docker/runners/runner-image.lock.json"
    "docker/runners/entrypoint.sh"
    # OMN-19960: the Dockerfile COPYs it and entrypoint.sh sources it, so the
    # host build context needs it or the image build fails at that COPY layer.
    "docker/runners/cgroup-cpu-env.sh"
    "docker/runners/runner-job-started.sh"
    "docker/runners/runner-monitor.sh"
    # OMN-18819: absent until 2026-09-19, which is the mechanical reason
    # OMN-16056's four added mirrors never reached the fleet while that ticket
    # read Done for a month. Nothing else carries this file.
    "docker/runners/git-mirror-refresh.sh" "docker/runners/git-mirror-repos.txt"
    "docker/runners/toolcache-seed.sh"
    "docker/runners/healthcheck.sh"
    "docker/runners/model-review-healthcheck.sh"
    "docker/runners/model-review-observation.json"
    # OMN-19659: the in-image Playwright/Chromium launch smoke run inside the
    # built image via stdin from runner-image-build-smoke and the canary
    # workflow. It bind-mounts under docker/runners/ like every other hook
    # script here, so it must converge the same way or it silently drifts
    # from the fleet the way OMN-16056 did.
    "docker/runners/playwright-smoke.sh"
    # OMN-19077: the aggregate cgroup the general pool runs in. install_runner_slice
    # copies it into /etc/systemd/system on the host and reads it back.
    "docker/runners/systemd/omnirunners.slice"
    # OMN-15142: docker/runners/Dockerfile does `COPY omni-curl
    # /usr/local/bin/omni-curl` -- both the built binary shim and its source
    # script must be synced or a rebuild against a fresh/empty deployment dir
    # fails with "/omni-curl": not found at the COPY layer.
    "docker/runners/omni-curl"
    "docker/runners/omni-curl.sh"
    "docker/docker-compose.runners.yml"
    "docker/docker-compose.model-review-canary.yml"
    "docker/compose-overrides.list"
    # OMN-18768: the fleet-observation event builder. runner-monitor.sh
    # resolves it at ../../scripts/ relative to its own deployed location and
    # skips the bus emit with a log line when it is absent, so a missing sync
    # is a silently unobservable fleet rather than a failed monitor -- which
    # is exactly why it is declared here.
    "scripts/runner_fleet_event.py"
    "scripts/ci/build_runner_image.sh"
    "scripts/ci/ci_env_digest.py"
    "scripts/ci/ensure_ci_env.sh"
    "scripts/ci/runner_image_identity.py"
    "scripts/ci/check_runner_fleet_image_drift.py"
)

# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------

DRY_RUN=false SKIP_BUILD=false SOFT_DEPLOY=false
ARTIFACTS_ONLY=false INSTALL_CRONS=false ROLLING_DEPLOY=false
# OMN-19077: scale the general pool DOWN to expected_count, one idle runner at
# a time. See the --retire-surplus block in the header.
RETIRE_SURPLUS=false RETIRE_POOL=false
# 0 means the whole fleet; --limit=N stops after N successful recreates.
ROLL_LIMIT=0
# Empty means the whole fleet; --only=<service> converges exactly one runner.
ROLL_ONLY=""
# OMN-18408. Space-separated, declared, NON-general-pool compose services to
# stand up additively. Empty means this mode is off.
ADD_SERVICES=""
# OMN-17477: which declared host this invocation targets. Empty means the
# PRIMARY host, which is what every pre-inventory invocation meant, so an
# existing call site is unchanged.
TARGET_HOST=""
# OMN-19895: one of the target host row's `pools:`, by prefix. Empty means the
# row's own prefix.
TARGET_POOL=""
# OMN-19998: --ephemeral stands a secondary host's pool up from docker/docker-compose.runners-<prefix>-ephemeral.yml, runners <prefix>-eph-N.
EPHEMERAL_INFIX="" EPHEMERAL_SUFFIX="" RUNNER_BUILD_TAG="omninode-runner:latest"
# True when --host names a host other than the primary.
SECONDARY_HOST=false
# OMN-19895: the slice unit a pool declares, when it has one.
POOL_SLICE_SOURCE=""
# OMN-19998: drain-then-relabel roll. Empty RELABEL_LABEL means the mode is off.
RELABEL_ROLL=false
RELABEL_LABEL=""
RELABEL_DEFAULT_LABEL="omnibase-ci-multiarch"
# Total time the roll waits for busy runners to go idle before it reports them.
RELABEL_DRAIN_TIMEOUT_SECONDS="${RELABEL_DRAIN_TIMEOUT_SECONDS:-1800}"
# An operator-supplied file is an alternative to DEPLOY_RUNNER_TOKEN.
# This script only reads it; it never obtains or persists a registration token.
# OMN-19998: REG_TOKEN_FILE names the file when --token-file is not given, so the path (never the token) can be set in the environment.
TOKEN_FILE="${REG_TOKEN_FILE:-}"

for arg in "$@"; do
    case "${arg}" in
        --dry-run)    DRY_RUN=true ;;
        --skip-build) SKIP_BUILD=true ;;
        --soft)       SOFT_DEPLOY=true ;;
        --artifacts-only) ARTIFACTS_ONLY=true ;;
        --install-crons) INSTALL_CRONS=true ;;
        --rolling)    ROLLING_DEPLOY=true ;;
        --retire-surplus) RETIRE_SURPLUS=true ;;
        --retire-pool) RETIRE_POOL=true ;;
        --relabel)    RELABEL_ROLL=true; RELABEL_LABEL="${RELABEL_DEFAULT_LABEL}" ;;
        --relabel=*)  RELABEL_ROLL=true; RELABEL_LABEL="${arg#*=}" ;;
        --drain-timeout=*) RELABEL_DRAIN_TIMEOUT_SECONDS="${arg#*=}"; ROLL_DRAIN_WAIT_SECONDS="${arg#*=}" ;;
        --limit=*)    ROLL_LIMIT="${arg#*=}" ;;
        --only=*)     ROLL_ONLY="${arg#*=}" ;;
        --token-file=*) TOKEN_FILE="${arg#*=}" ;;
        --add=*)      ADD_SERVICES="${arg#*=}" ; ADD_SERVICES="${ADD_SERVICES//,/ }" ;;
        --host=*)     TARGET_HOST="${arg#*=}" ;;
        --pool=*)     TARGET_POOL="${arg#*=}" ;;
        --ephemeral)  EPHEMERAL_INFIX="-eph" EPHEMERAL_SUFFIX="-ephemeral" ;;
        --help|-h)
            echo "Usage: $0 [--dry-run] [--skip-build] [--soft] [--rolling]"
            echo "  --dry-run     Print actions without executing remote commands"
            echo "  --skip-build  Skip docker build (use existing image)"
            echo "  --install-crons  Install the primary host's crons (incl. runner-host-config-drift) only: no token, no container."
            echo "  --soft        Update entrypoint in-place, no container destroyed (no token)"
            echo "  --rolling     Recreate one idle runner at a time and wait for it online."
            echo "                Primary: DEPLOY_RUNNER_TOKEN or --token-file. Secondary: a 0600 --token-file, even for --dry-run."
            echo "                A runner on the declared image is recreated too when its mounts or"
            echo "                declared env differ from the synced Compose (never the token)."
            echo "  --limit=N, --only=NAME  With --rolling or --retire-pool: stop after N runners (1 is a canary) / act on one pool service."
            echo "  --add=LIST    Additively stand up the named DECLARED non-general-pool services (no recreate, no cron"
            echo "                installs). Refuses a ${RUNNER_NAME_PREFIX}-N service (use --rolling), an undeclared one, --soft/--rolling."
            echo "  --retire-surplus  Scale the general pool DOWN to expected_count: each ${RUNNER_NAME_PREFIX}-N above it is"
            echo "                idle-checked, stopped and removed one at a time (creds volume kept), then deregistered."
            echo "  --retire-pool With --host/--pool: drain, deregister and remove a whole CI pool, one idle runner at a time (no token)."
            echo "  --relabel[=LABEL]  Drain-then-relabel roll: re-register the ONLINE pool with"
            echo "                the labels its compose renders (must carry LABEL, default"
            echo "                ${RELABEL_DEFAULT_LABEL}), one idle runner at a time, count unchanged."
            echo "  --drain-timeout=SECONDS  With --relabel: wait for busy runners (default 1800). With --host and --rolling: wait at each runner for the gap between two jobs, at most 3600 (default 0). --token-file=PATH: registration token file (over SSH stdin)."
            echo "  --host=NAME   Select a declared fleet host (default: the primary; a secondary stands up additively)."
            echo "  --pool=PREFIX Select a declared additional pool of a secondary host."
            echo "  --ephemeral   With --host and --pool: stand the pool up as throwaway runners (<prefix>-eph-N), same labels."
            exit 0
            ;;
        *)
            echo "[deploy-runners] Unknown argument: ${arg}" >&2
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Host targeting (OMN-17477)
# ---------------------------------------------------------------------------
#
# The fleet config's scalar fields are the PRIMARY host's values, so leaving
# --host unset reproduces every pre-inventory invocation exactly. Naming a host
# re-points the four values that are per-host -- address, name prefix, declared
# count and compose file -- and nothing else.
#
# FAIL CLOSED ON AN UNKNOWN NAME. A typo that fell through to the primary host
# would deploy to .201 while its operator believed they were deploying
# elsewhere, which is the one outcome a host flag must never produce.
[[ -z "${EPHEMERAL_INFIX}" || -n "${TARGET_POOL}" ]] || { echo "[deploy-runners] ERROR: --ephemeral needs a non-primary --host and a --pool." >&2; exit 1; }
if [[ -n "${TARGET_POOL}" && ( -z "${TARGET_HOST}" || "${TARGET_HOST}" == "${RUNNER_HOST}" ) ]]; then
    echo "[deploy-runners] ERROR: --pool needs a non-primary --host. The primary host's pools are services in docker/docker-compose.runners.yml; stand them up with --add." >&2
    exit 1
fi
if [[ -n "${TARGET_HOST}" && "${TARGET_HOST}" != "${RUNNER_HOST}" ]]; then
    SECONDARY_HOST=true
    RUNNER_NAME_PREFIX="$(runner_host_field "${TARGET_HOST}" runner_name_prefix)"
    counts="$(uv run --frozen --project "${REPO_ROOT}" python -m omnibase_infra.nodes.node_deploy_runners.runtime_runner_jobs_at_once "${RUNNER_FLEET_CONFIG}" "${TARGET_HOST}" "${TARGET_POOL}")" || exit 1; DECLARED_COUNT="${counts% *}"; RUNNER_COUNT="${counts#* }"
    RUNNER_HOST_ARCH="$(runner_host_field "${TARGET_HOST}" arch)"
    if [[ -n "${TARGET_POOL}" ]]; then
        RUNNER_NAME_PREFIX="$(runner_pool_field "${TARGET_HOST}" "${TARGET_POOL}" runner_name_prefix)"
        RUNNER_COUNT="$(runner_pool_field "${TARGET_HOST}" "${TARGET_POOL}" expected_count)"
        if [[ -f "${REPO_ROOT}/docker/runners/systemd/pools/${RUNNER_NAME_PREFIX}/omnirunners.slice" ]]; then
            POOL_SLICE_SOURCE="${REPO_ROOT}/docker/runners/systemd/pools/${RUNNER_NAME_PREFIX}/omnirunners.slice"
        fi
    fi
    RUNNER_HOST="${TARGET_HOST}"
    # Each non-primary host brings its own compose file. The primary host's
    # file hand-writes 60 literal service blocks bound to its own container
    # names, so reusing it on a second host would collide on every one of them.
    # OMN-19998: a host row (never a pool) may declare `compose_file` and
    # `compose_service_prefix`; an undeclared field keeps the derived name.
    COMPOSE_FILE="docker/$([[ -z "${TARGET_POOL}" ]] && (runner_host_field "${TARGET_HOST}" compose_file) 2>/dev/null || echo "docker-compose.runners-${RUNNER_NAME_PREFIX}${EPHEMERAL_SUFFIX}.yml")"
    COMPOSE_SERVICE_PREFIX="$([[ -z "${TARGET_POOL}" ]] && (runner_host_field "${TARGET_HOST}" compose_service_prefix) 2>/dev/null || echo "${RUNNER_NAME_PREFIX}${EPHEMERAL_INFIX}")"; [[ -z "${EPHEMERAL_INFIX}" ]] || RUNNER_BUILD_TAG="omninode-runner-${RUNNER_NAME_PREFIX}:v$(jq -r '"\(.image_version)-\(.identity_digest)"' docker/runners/runner-image.lock.json)"; ! grep -q RUNNER_MEM_LIMIT_ "${REPO_ROOT}/${COMPOSE_FILE}" || RUNNER_MEM_ENV="$(uv run --frozen --project "${REPO_ROOT}" python -c 'import sys; from pathlib import Path; from omnibase_infra.models.model_runner_memory_policy import ModelRunnerMemoryPolicy as M; from omnibase_infra.models.model_runner_lab_host_table_policy import ModelRunnerLabHostTablePolicy as T; print(M.from_contract().env_prefix(Path(sys.argv[1]).read_text(), T().store_read_fragment))' "${REPO_ROOT}/${COMPOSE_FILE}")"
    # OMN-19998: an ephemeral pool builds and runs the persistent pool's own versioned image (the tag handler_runner_image_roll.py derives from the lock), never an omninode-runner:latest the host does not hold.
    [[ -f "${COMPOSE_FILE}" ]] || {
        echo "[deploy-runners] ERROR: host ${RUNNER_HOST} declares prefix ${RUNNER_NAME_PREFIX} but ${COMPOSE_FILE} does not exist" >&2
        exit 1
    }
    # The targeted host's compose file has to reach that host, and SYNC_PATHS
    # was built before the flag was parsed. Appended rather than substituted
    # for the primary file: the runner artifacts beside it are the same on
    # every host, and only the service definitions are per-host.
    SYNC_PATHS+=("${COMPOSE_FILE}")
    # The remote artifact root is under the REMOTE account's home, which is not
    # the same path on a Linux host and a macOS host. Resolve it rather than
    # assuming, and fail if it cannot be resolved -- a wrong path here rsyncs
    # the fleet's artifacts into a directory nothing reads.
    # The image roll resolves its host paths through its own handler.
    if ! "${ROLLING_DEPLOY}" && ! "${RETIRE_POOL}" && { ! "${DRY_RUN}" || "${RELABEL_ROLL}"; }; then
        remote_home="$(ssh "${RUNNER_HOST}" 'printf %s "$HOME"')" || {
            echo "[deploy-runners] ERROR: cannot resolve \$HOME on ${RUNNER_HOST}" >&2
            exit 1
        }
        [[ -n "${remote_home}" ]] || {
            echo "[deploy-runners] ERROR: ${RUNNER_HOST} reported an empty \$HOME" >&2
            exit 1
        }
        RUNNER_HOST_DIR="${remote_home}/.omnibase/runners"
    fi
else
    RUNNER_HOST_ARCH="$(runner_host_field "${RUNNER_HOST}" arch)"
fi
export RUNNER_HOST_ARCH

if [[ -n "${TOKEN_FILE}" ]]; then
    [[ -f "${TOKEN_FILE}" ]] || {
        echo "[deploy-runners] ERROR: --token-file=${TOKEN_FILE} does not exist." >&2
        exit 1
    }
    [[ -s "${TOKEN_FILE}" ]] || {
        echo "[deploy-runners] ERROR: --token-file=${TOKEN_FILE} is empty." >&2
        exit 1
    }
fi

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

log()  { echo "[deploy-runners] $*"; }
warn() { echo "[deploy-runners] WARN: $*" >&2; }
err()  { echo "[deploy-runners] ERROR: $*" >&2; exit 1; }

run_ssh() {
    # Run a command on the runner host via SSH
    # Usage: run_ssh "command string"
    if "${DRY_RUN}"; then log "[DRY RUN] ssh ${RUNNER_HOST}: $1"; return 0; fi
    ssh "${RUNNER_HOST}" "${REMOTE_STORE_ENV}$1"
}

# ---------------------------------------------------------------------------
# Step 1: Fetch registration token
# ---------------------------------------------------------------------------

fetch_registration_token() {
    log "Fetching GitHub Actions registration token for org ${RUNNER_ORG}..." >&2
    local token
    token=$(gh api --method POST "/orgs/${RUNNER_ORG}/actions/runners/registration-token" --jq .token) \
        || err "gh api failed. Check gh auth and org admin permissions (need admin:org scope)."
    [[ -n "${token}" ]] || err "Registration token is empty. Check gh auth and org admin permissions."
    echo "${token}"
}

# ---------------------------------------------------------------------------
# Step 2: Hand the token to the host on ssh stdin (OMN-21765)
# ---------------------------------------------------------------------------
# The command string given to `ssh` becomes the argv of the remote shell, and
# `ps` shows every argv to every login on the host for as long as the process
# lives. A registration token (or a base64 of it, which is the same secret)
# inside that string was therefore readable for the whole image build and
# compose up. The token now travels on ssh stdin, which is not in any argv, and
# is read into the remote shell's environment, where /proc/<pid>/environ is
# mode 400 for its owner. printf is a builtin, so it is not in the local argv
# either. The remote script text carries only the read, never a value.

# Remote shell fragment: read the token from stdin into RUNNER_TOKEN and export
# it. Single-quoted on purpose: it is expanded by the REMOTE shell.
REMOTE_READ_TOKEN='RUNNER_TOKEN=$(cat); if [ -z "${RUNNER_TOKEN}" ]; then echo "[deploy-runners] no registration token arrived on stdin" >&2; exit 64; fi; export RUNNER_TOKEN'

# OMN-24239: remote shell fragment that exports the fleet's LLM signing key from the settings
# store before any compose command, so the runner host's docker/.env needs no line for it.
# It reads the host's bootstrap identity file (the store address and machine identity are
# all a host keeps) and leaves a value the remote environment already sets. Single-quoted
# on purpose: the REMOTE shell expands it. Before the first sync the reader is absent and
# this does nothing; compose then refuses the unset name, naming it.
# OMN-24239: the fragment's end is the other half of what the host's docker/.env used to hold. The pool settings the compose files
# read (ModelRunnerLabHostTablePolicy.store_setting_names) come from the store in a read of their own, so a name the
# store does not hold yet never blanks the signing key, and the lab host table copy's path is exported from where the
# deploy puts it. The text is ModelRunnerLabHostTablePolicy.compose_env_prefix(), held equal by
# tests/unit/handlers/test_runner_host_settings_from_store_omn24239.py. No host file carries either.
# OMN-26893: the uv cache limit of the job-start hook is read in a call of its own, so a store that lacks it blanks nothing else.
# OMN-20266: the merge-queue pools' runner group name (MQ_RUNNER_GROUP) is read between the two, in a call of its own, so a
# store that lacks it blanks neither the key nor the shared settings, and compose refuses the unset name, naming it.
REMOTE_STORE_ENV='r="$HOME/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py"; if [ -f "$r" ]; then eval "$(python3 "$r" --folder /shared/env --timeout-seconds 10 --only-unset "$HOME/.omnibase/.env" LOCAL_LLM_SHARED_SECRET)"; fi; r="$HOME"/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py; if [ -f "$r" ]; then eval "$(python3 "$r" --folder /shared/env --timeout-seconds 10 --only-unset "$HOME"/.omnibase/.env RUNNER_UV_CACHE_MAX_MB)"; fi; docker() { case " $* " in *docker-compose.runners.yml\ *) h="${ONEX_LEDGER_HOST_NAME:-}"; [ -n "$h" ] || h="$(sed -n "s/^export //; s/^ONEX_LEDGER_HOST_NAME=//p" "$HOME"/.omnibase/.env | tr -d \")" || h=; if [ -z "$h" ] && [ -f "$HOME"/.omnibase/runners/config/runner_fleet.yaml ]; then onex_p="$(sed -n "s/^runner_host: *//p" "$HOME"/.omnibase/runners/config/runner_fleet.yaml)"; if [ "${onex_p%%.*}" != "$(hostname | cut -d. -f1)" ]; then onex_p=; for onex_a in $(hostname -I); do if grep -qxF "  - host: $onex_a" "$HOME"/.omnibase/runners/config/runner_fleet.yaml; then onex_p="$onex_a"; fi; done; fi; if [ -n "$onex_p" ]; then h="$(sed -n "/^  - host: $onex_p\$/,/^  - host:/s/^    short_name: *//p" "$HOME"/.omnibase/runners/config/runner_fleet.yaml)"; fi; fi; p="$(printf %s "$h" | tr a-z A-Z | tr -c A-Z0-9 _)"; p="${p:-NO_ONEX_LEDGER_HOST_NAME_DECLARED}"; fleet="$(python3 "$HOME"/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py --folder /shared/env --timeout-seconds 10 --only-unset "$HOME"/.omnibase/.env "DEPLOY_RUNNER_OMNI_HOME=${p}_DEPLOY_RUNNER_OMNI_HOME" "DEPLOY_RUNNER_OPERATOR_ENV_FILE=${p}_DEPLOY_RUNNER_OPERATOR_ENV_FILE" "OMNI_PYPI_CACHE_INDEX=${p}_OMNI_PYPI_CACHE_INDEX" "INFISICAL_ADDR=${p}_ENV_INFISICAL_ADDR" "INFISICAL_PROJECT_ID=${p}_ENV_INFISICAL_PROJECT_ID" "INFISICAL_CLIENT_ID=${p}_ENV_INFISICAL_CLIENT_ID" "INFISICAL_CLIENT_SECRET=${p}_ENV_INFISICAL_CLIENT_SECRET")" || return 1; eval "$fleet";; *docker-compose.runners-omnipc2-verify-runner.yml\ *) h="${ONEX_LEDGER_HOST_NAME:-}"; [ -n "$h" ] || h="$(sed -n "s/^export //; s/^ONEX_LEDGER_HOST_NAME=//p" "$HOME"/.omnibase/.env | tr -d \")" || h=; if [ -z "$h" ] && [ -f "$HOME"/.omnibase/runners/config/runner_fleet.yaml ]; then onex_p="$(sed -n "s/^runner_host: *//p" "$HOME"/.omnibase/runners/config/runner_fleet.yaml)"; if [ "${onex_p%%.*}" != "$(hostname | cut -d. -f1)" ]; then onex_p=; for onex_a in $(hostname -I); do if grep -qxF "  - host: $onex_a" "$HOME"/.omnibase/runners/config/runner_fleet.yaml; then onex_p="$onex_a"; fi; done; fi; if [ -n "$onex_p" ]; then h="$(sed -n "/^  - host: $onex_p\$/,/^  - host:/s/^    short_name: *//p" "$HOME"/.omnibase/runners/config/runner_fleet.yaml)"; fi; fi; p="$(printf %s "$h" | tr a-z A-Z | tr -c A-Z0-9 _)"; p="${p:-NO_ONEX_LEDGER_HOST_NAME_DECLARED}"; if fleet="$(python3 "$HOME"/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py --folder /shared/env --timeout-seconds 10 --only-unset "$HOME"/.omnibase/.env "INFISICAL_ADDR=${p}_ENV_INFISICAL_ADDR" "INFISICAL_PROJECT_ID=${p}_ENV_INFISICAL_PROJECT_ID" "INFISICAL_CLIENT_ID=${p}_ENV_INFISICAL_CLIENT_ID" "INFISICAL_CLIENT_SECRET=${p}_ENV_INFISICAL_CLIENT_SECRET")"; then eval "$fleet"; else for onex_n in INFISICAL_ADDR INFISICAL_PROJECT_ID INFISICAL_CLIENT_ID INFISICAL_CLIENT_SECRET; do grep -Eq "^(export )?$onex_n=.*[[:alnum:]]" "$HOME"/.omnibase/runners/docker/.env || return 1; done; fi;; esac; command docker "$@"; }; r="$HOME"/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py; if [ -f "$r" ]; then eval "$(python3 "$r" --folder /shared/env --timeout-seconds 10 --only-unset "$HOME"/.omnibase/.env MQ_RUNNER_GROUP)"; fi; r="$HOME"/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py; if [ -f "$r" ]; then eval "$(python3 "$r" --folder /shared/env --timeout-seconds 10 --only-unset "$HOME"/.omnibase/.env GITHUB_ORG_URL LLM_ENDPOINT_CIDR_ALLOWLIST UV_HTTP_TIMEOUT)"; fi; export RUNNER_LAB_HOST_TABLE="$HOME"/.omnibase/runners/lab-host-table/lab_run_hosts.yaml; export RUNNER_STORE_READER="$HOME"/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py; export RUNNER_STORE_BOOTSTRAP="$HOME"/.omnibase/runners/store-bootstrap/bootstrap.env; '

# OMN-19998: the merge-queue group and the org URL the settings store serves, taken from this installer's own environment
# when it sets them, so a pool can be stood up while the store host is down. Each is exported ahead of the store reads, which
# run with --only-unset and so keep it; a name left unset or empty is not exported and no default is supplied. The two are not
# secrets (this text is an ssh argv); the signing key is never forwarded. The names in the loop are held equal to
# ModelRunnerLabHostTablePolicy.forwarded_setting_names by tests/unit/scripts/test_deploy_runners_env_fallback_omn19998.py.
fwd=""; for fwd_name in MQ_RUNNER_GROUP GITHUB_ORG_URL; do [[ -z "${!fwd_name:-}" ]] || fwd+="export ${fwd_name}=$(printf %q "${!fwd_name}"); "; done
REMOTE_STORE_ENV="${fwd}${REMOTE_STORE_ENV}"

# ssh_token_stdin <token> <remote script> [<prefix for the remote script>]
ssh_token_stdin() {
    local token="${1}" script="${2}" prefix="${3:-}"
    if "${DRY_RUN}"; then log "[DRY RUN] ssh ${RUNNER_HOST}: ${script} (registration token on stdin)"; return 0; fi
    printf '%s' "${token}" | ssh "${RUNNER_HOST}" "${prefix}${REMOTE_STORE_ENV}${RUNNER_MEM_ENV-}${script}"
}

# ---------------------------------------------------------------------------
# OMN-19274 -- credential-cache pre-flight for --rolling
# ---------------------------------------------------------------------------
#
# entrypoint.sh restores a runner's registration from a per-runner named
# volume, keyed on sha256(RUNNER_LABELS:GITHUB_ORG_URL) (see its _cache_key()).
# A --force-recreate always picks up the CURRENTLY rendered compose env, so a
# runner recreated after RUNNER_LABELS changes needs a cache entry under the
# NEW key -- which only exists if that runner has been registered (with a
# real token) since the label change. Previously --rolling passed an empty
# RUNNER_TOKEN, so before the cache pre-flight a
# runner missing that entry force-recreated straight into
# "No credentials found and RUNNER_TOKEN is not set", stranded offline with
# no automatic way back (discovered rolling OMN-19206's runner image onto
# .201: two runners, both with intact OLD-key credentials, both still
# registered under the old label set on GitHub, were left down this way).
#
# These helpers identify cache migrations before recreating. A cache directory
# is not proof that restoration will succeed, so every roll now also requires
# an operator-supplied registration token before it touches the fleet.

# Render one service's compose config remotely and print its would-be cache
# key. Two services can differ (docker-compose.model-review-canary.yml pins
# omninode-runner-1's RUNNER_LABELS to a legacy set), so this is computed per
# service rather than assumed fleet-uniform.
_runner_cache_key_for_service() {
    local name="${1}"
    local compose_cmd="docker compose -f ${RUNNER_HOST_DIR}/docker/docker-compose.runners.yml -f ${RUNNER_HOST_DIR}/docker/docker-compose.model-review-canary.yml"
    local rendered labels org
    rendered=$(ssh "${RUNNER_HOST}" "${compose_cmd} config ${COMPOSE_SERVICE_PREFIX}-${name##*-} 2>/dev/null") || return 1
    labels=$(printf '%s\n' "${rendered}" | awk -F': ' '/^[[:space:]]*RUNNER_LABELS:/ {print $2; exit}')
    org=$(printf '%s\n' "${rendered}" | awk -F': ' '/^[[:space:]]*GITHUB_ORG_URL:/ {print $2; exit}')
    [[ -n "${labels}" && -n "${org}" ]] || return 1
    printf '%s:%s' "${labels}" "${org}" | sha256sum | awk '{print $1}'
}

# True (rc 0) iff ${name}'s creds volume already holds a directory for
# ${key}. Peeks via the fleet's own image (already present, so this adds no
# pull) rather than execing into the live runner container.
_runner_cache_ready() {
    local name="${1}" key="${2}"
    ssh "${RUNNER_HOST}" "docker run --rm --entrypoint test -v ${name}-creds:/data:ro omninode-runner:latest -d /data/${key}" \
        >/dev/null 2>&1
}

# ---------------------------------------------------------------------------
# Step 3: Rsync artifacts to host
# ---------------------------------------------------------------------------

rsync_artifacts() {
    log "Rsyncing runner artifacts to ${RUNNER_HOST}:${RUNNER_HOST_DIR}/ ..."

    # Ensure remote directory structure exists
    run_ssh "mkdir -p ${RUNNER_HOST_DIR}/config ${RUNNER_HOST_DIR}/docker/runners ${RUNNER_HOST_DIR}/docker/runners/systemd ${RUNNER_HOST_DIR}/docker ${RUNNER_HOST_DIR}/scripts/ci ${RUNNER_HOST_DIR}/.github/actions/setup-python-uv ${RUNNER_HOST_DIR}/src/omnibase_infra/nodes/node_setup_local_provision_effect"

    if "${DRY_RUN}"; then
        log "[DRY RUN] rsync ${SYNC_PATHS[*]} -> ${RUNNER_HOST}:${RUNNER_HOST_DIR}/"
        return 0
    fi

    # Sync fleet config, versioned image contract inputs, Dockerfile, entrypoint,
    # and monitor. The runner image build is contract-bound; do not rely on
    # whatever files happen to be present on the host from an earlier deploy.
    rsync -av --checksum \
        "${RUNNER_FLEET_CONFIG}" \
        "${RUNNER_HOST}:${RUNNER_HOST_DIR}/config/runner_fleet.yaml"

    # OMN-24239: the settings store reader lands at its repository path on the host, where
    # runner-monitor.sh and every remote compose command (REMOTE_STORE_ENV) run it. Two plain
    # copies with explicit destinations, not `rsync --relative` with a `/./` marker: the
    # rsync that ships with macOS (openrsync) ignores the marker and recreates the operator's
    # whole absolute path under the host directory, leaving pyproject.toml and uv.lock stale
    # there and the reader missing, so the image build verified a stale shared-env digest.
    rsync -av --checksum "${REPO_ROOT}/pyproject.toml" "${REPO_ROOT}/uv.lock" "${RUNNER_HOST}:${RUNNER_HOST_DIR}/"
    rsync -av --checksum "${REPO_ROOT}/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py" "${RUNNER_HOST}:${RUNNER_HOST_DIR}/src/omnibase_infra/nodes/node_setup_local_provision_effect/"

    rsync -av --checksum \
        "${REPO_ROOT}/.github/actions/setup-python-uv/action.yml" \
        "${RUNNER_HOST}:${RUNNER_HOST_DIR}/.github/actions/setup-python-uv/action.yml"

    rsync -av --checksum \
        "${REPO_ROOT}/docker/runners/Dockerfile" \
        "${REPO_ROOT}/docker/runners/runner-image.lock.json" \
        "${REPO_ROOT}/docker/runners/entrypoint.sh" \
        "${REPO_ROOT}/docker/runners/cgroup-cpu-env.sh" \
        "${REPO_ROOT}/docker/runners/runner-job-started.sh" \
        "${REPO_ROOT}/docker/runners/runner-monitor.sh" "${REPO_ROOT}/docker/runners/git-mirror-refresh.sh" "${REPO_ROOT}/docker/runners/git-mirror-repos.txt" \
        "${REPO_ROOT}/docker/runners/healthcheck.sh" \
        "${REPO_ROOT}/docker/runners/model-review-healthcheck.sh" \
        "${REPO_ROOT}/docker/runners/omni-curl" \
        "${REPO_ROOT}/docker/runners/omni-curl.sh" \
        "${RUNNER_HOST}:${RUNNER_HOST_DIR}/docker/runners/"

    rsync -av --checksum \
        "${REPO_ROOT}/docker/runners/systemd/omnirunners.slice" \
        "${RUNNER_HOST}:${RUNNER_HOST_DIR}/docker/runners/systemd/"

    rsync -av --checksum \
        "${REPO_ROOT}/scripts/runner_fleet_event.py" \
        "${RUNNER_HOST}:${RUNNER_HOST_DIR}/scripts/"

    rsync -av --checksum \
        "${REPO_ROOT}/scripts/ci/build_runner_image.sh" \
        "${REPO_ROOT}/scripts/ci/ci_env_digest.py" \
        "${REPO_ROOT}/scripts/ci/ensure_ci_env.sh" \
        "${REPO_ROOT}/scripts/ci/runner_image_identity.py" \
        "${RUNNER_HOST}:${RUNNER_HOST_DIR}/scripts/ci/"

    # Sync compose file into docker/
    rsync -av --checksum \
        "${REPO_ROOT}/docker/docker-compose.runners.yml" \
        "${REPO_ROOT}/docker/docker-compose.model-review-canary.yml" \
        "${REPO_ROOT}/docker/compose-overrides.list" \
        "${RUNNER_HOST}:${RUNNER_HOST_DIR}/docker/"

    log "Rsync complete."
}

# ---------------------------------------------------------------------------
# Step 3b: Install the general pool's aggregate cgroup (OMN-19077)
# ---------------------------------------------------------------------------
# x-runner-base names `cgroup_parent: omnirunners.slice`. With the systemd
# cgroup driver, systemd CREATES a slice that has no unit file on demand, with
# no limits at all -- so a runner recreated before this install would land in
# an unbounded slice and look correct. That is why this runs before every path
# that creates a runner, and why it reads the live values back and fails
# closed on any difference instead of trusting the copy.
#
# Primary (Linux, systemd) host only. The arm64 hosts are Docker Desktop, have
# their own compose files and never merge x-runner-base.
readonly RUNNER_SLICE_NAME="omnirunners.slice"
readonly RUNNER_SLICE_SOURCE="${REPO_ROOT}/docker/runners/systemd/${RUNNER_SLICE_NAME}"

runner_slice_expected() {
    # Echo "Key=Value" lines for every limit the unit file declares, in the
    # form `systemctl show` prints them (sizes as bytes). OMN-19895: the source
    # is an argument so a secondary pool's own slice file reads the same way.
    local source="${1:-${RUNNER_SLICE_SOURCE}}"
    awk -F= '/^(MemoryHigh|MemoryMax|MemorySwapMax|CPUWeight)=/ {print $1"="$2}' \
        "${source}" | while IFS='=' read -r key value; do
        case "${value}" in
            *G) value=$(( ${value%G} * 1024 * 1024 * 1024 )) ;;
            *M) value=$(( ${value%M} * 1024 * 1024 )) ;;
        esac
        printf '%s=%s\n' "${key}" "${value}"
    done
}

install_runner_slice() {
    # OMN-19895: a secondary pool installs its OWN slice file under the same
    # unit name; the remote copy lives beside the pool's name.
    local source="${RUNNER_SLICE_SOURCE}"
    local remote_source="${RUNNER_HOST_DIR}/docker/runners/systemd/${RUNNER_SLICE_NAME}"
    if "${SECONDARY_HOST}"; then
        if [[ -z "${POOL_SLICE_SOURCE}" ]]; then
            log "Runner slice: ${RUNNER_NAME_PREFIX} on ${RUNNER_HOST} declares none; nothing to install."
            return 0
        fi
        source="${POOL_SLICE_SOURCE}"
        remote_source="${RUNNER_HOST_DIR}/docker/runners/systemd/pools/${RUNNER_NAME_PREFIX}/${RUNNER_SLICE_NAME}"
    fi
    [[ -f "${source}" ]] || err "missing ${source}"

    local expected
    expected=$(runner_slice_expected "${source}" | sort)
    [[ -n "${expected}" ]] || err "${source} declares no limits; refusing to install an unbounded slice."

    log "Installing ${RUNNER_SLICE_NAME} on ${RUNNER_HOST} ..."
    if "${DRY_RUN}"; then
        log "[DRY RUN] would install ${remote_source} -> /etc/systemd/system/${RUNNER_SLICE_NAME}, daemon-reload, start, and read back:"
        printf '%s\n' "${expected}" | sed 's/^/[DRY RUN]   /'
        return 0
    fi

    ssh "${RUNNER_HOST}" "
        set -euo pipefail
        sudo -n install -m 0644 ${remote_source} /etc/systemd/system/${RUNNER_SLICE_NAME}
        sudo -n systemctl daemon-reload
        sudo -n systemctl start ${RUNNER_SLICE_NAME}
    " || err "could not install ${RUNNER_SLICE_NAME} on ${RUNNER_HOST} (needs passwordless sudo for install/systemctl)."

    local keys live
    keys=$(printf '%s\n' "${expected}" | cut -d= -f1 | sed 's/^/-p /' | tr '\n' ' ')
    live=$(ssh "${RUNNER_HOST}" "systemctl show ${RUNNER_SLICE_NAME} ${keys}" | sort) \
        || err "could not read ${RUNNER_SLICE_NAME} back from ${RUNNER_HOST}."
    if [[ "${live}" != "${expected}" ]]; then
        err "${RUNNER_SLICE_NAME} on ${RUNNER_HOST} does not match ${source}. Expected: $(echo ${expected}) -- live: $(echo ${live})"
    fi
    log "Runner slice read back: $(echo ${live})"
}

# ---------------------------------------------------------------------------
# Step 4: Deploy via SSH
# ---------------------------------------------------------------------------

deploy_runners() {
    local token="${1}"

    # Keep the inactive candidate overlay on the normal deploy path as well as
    # the monitor repair path. Its defaults preserve the generic fleet, while
    # dropping the file here would make a later authorized activation vanish on
    # the next force-recreate.
    local compose_cmd="docker compose -f ${RUNNER_HOST_DIR}/docker/docker-compose.runners.yml -f ${RUNNER_HOST_DIR}/docker/docker-compose.model-review-canary.yml"

    log "Deploying runners on ${RUNNER_HOST} (force-recreate ensures fresh env)..."

    ssh_token_stdin "${token}" "
        set -euo pipefail
        ${REMOTE_READ_TOKEN}
        cd ${RUNNER_HOST_DIR}
        if [ '${SKIP_BUILD}' = 'false' ]; then
            bash scripts/ci/build_runner_image.sh --tag omninode-runner:latest
        fi
        ${compose_cmd} up -d --force-recreate --remove-orphans
    "

    log "Docker compose deploy complete."
}

# ---------------------------------------------------------------------------
# Step 5: Install prune cron idempotently
# ---------------------------------------------------------------------------

install_prune_cron() {
    log "Skipping legacy docker-prune cron install."
    log "Host cleanup is owned by deploy/disk-gc/install-host-maintenance.sh."
    log "Run that installer on ${RUNNER_HOST} to install onex-disk-gc and onex-worktree-reaper timers."
}

# ---------------------------------------------------------------------------
# Step 6: Install runner health monitor timers
# ---------------------------------------------------------------------------
# Deploys the runner-monitor.sh script with a user timer that runs every 3 minutes.
# Fires Slack alerts on state transitions (healthy→unhealthy, recovery).
# Requires SLACK_BOT_TOKEN and SLACK_CHANNEL_ID in ~/.omnibase/.env.

install_monitor_timers() {
    log "Installing runner health monitor on ${RUNNER_HOST}..."

    # Source local .env to get Slack credentials
    local slack_bot_token=""
    local slack_channel_id=""
    local runner_github_token="${RUNNER_GITHUB_TOKEN:-${GH_PAT:-${GITHUB_TOKEN:-}}}"
    if [[ -f "${HOME}/.omnibase/.env" ]]; then
        # shellcheck disable=SC1091
        set +u
        set -a
        source "${HOME}/.omnibase/.env"
        set +a
        set -u
        slack_bot_token="${SLACK_BOT_TOKEN:-}"
        slack_channel_id="${SLACK_CHANNEL_ID:-}"
        runner_github_token="${RUNNER_GITHUB_TOKEN:-${GH_PAT:-${GITHUB_TOKEN:-${runner_github_token}}}}"
    fi

    if [[ -z "${slack_bot_token}" ]] || [[ -z "${slack_channel_id}" ]]; then
        warn "SLACK_BOT_TOKEN or SLACK_CHANNEL_ID not set in ~/.omnibase/.env"
        warn "Skipping monitor timer install. Monitor script is deployed but the timers won't work without credentials."
        return 0
    fi
    if [[ -z "${runner_github_token}" ]]; then
        runner_github_token="$(gh auth token 2>/dev/null || true)"
    fi
    if [[ -z "${runner_github_token}" ]]; then
        warn "RUNNER_GITHUB_TOKEN/GH_PAT/GITHUB_TOKEN not set and gh auth token unavailable"
        warn "Skipping monitor timer install. GitHub-aware monitor requires org runner API access."
        return 0
    fi

    # Make monitor executable on remote
    run_ssh "chmod +x ${RUNNER_HOST_DIR}/docker/runners/runner-monitor.sh"

    # Deploy Slack credentials to a separate env file (not in compose or main .env)
    if "${DRY_RUN}"; then
        log "[DRY RUN] Would write .monitor-env with Slack credentials"
    else
        # Write credentials via SSH to avoid them appearing in rsync'd files
        ssh "${RUNNER_HOST}" "cat > ${RUNNER_HOST_DIR}/.monitor-env" <<ENVEOF
SLACK_BOT_TOKEN=${slack_bot_token}
SLACK_CHANNEL_ID=${slack_channel_id}
RUNNER_GITHUB_TOKEN=${runner_github_token}
RUNNER_FLEET_CONFIG_PATH=${RUNNER_HOST_DIR}/config/runner_fleet.yaml
ENVEOF
        ssh "${RUNNER_HOST}" "chmod 600 ${RUNNER_HOST_DIR}/.monitor-env"
    fi

    # OMN-20805: systemd USER timers, not crontab lines. A cron line records a
    # start and no end; a oneshot service under a timer leaves the start, the end
    # and the exit status of every run in the journal, which is the completion
    # record the automation monitor reads. The commands, the calendar slots
    # (every 3 and every 10 minutes) and the log files are the cron lines'.
    #
    # Force bash (-l, as the cron lines did): the monitor sources ${monitor_env}
    # with `source`, which a POSIX sh does not have, and setup failures must land
    # in the fleet's own log directory, which OMN-18819 moved off /tmp so it
    # survives a reboot.
    local monitor_script="${RUNNER_HOST_DIR}/docker/runners/runner-monitor.sh"
    local monitor_env="${RUNNER_HOST_DIR}/.monitor-env"
    local log_dir="${RUNNER_HOST_DIR}/.onex_state/runner-fleet-logs"
    local unit_dir='${HOME}/.config/systemd/user'

    # name | calendar | extra environment (KEY=VALUE, space separated) | log file.
    # The environment is Environment= lines, not an inline prefix on the command,
    # so a host that tunes the repair pass overrides it with a drop-in rather than
    # by editing the unit this installer owns.
    local specs=(
        "omninode-runner-monitor|*:0/3||runner-monitor.log"
        "omninode-runner-repair|*:0/10|MONITOR_AUTO_BOUNCE=1 OFFLINE_IDLE_RECREATE_AGE_SECONDS=600|runner-repair.log"
    )
    local spec name calendar extra logfile unit_text timer_text env_lines kv
    local -a kvs
    for spec in "${specs[@]}"; do
        IFS='|' read -r name calendar extra logfile <<<"${spec}"
        env_lines=""
        read -r -a kvs <<<"${extra}"
        for kv in ${kvs[@]+"${kvs[@]}"}; do
            env_lines+="Environment=${kv}"$'\n'
        done
        unit_text="[Unit]
Description=ONEX runner fleet monitor, ${name} (OMN-20805)

[Service]
Type=oneshot
${env_lines}ExecStart=/bin/bash -lc 'set -a; source ${monitor_env}; set +a; ${monitor_script}'
StandardOutput=append:${log_dir}/${logfile}
StandardError=append:${log_dir}/${logfile}
SyslogIdentifier=${name}
"
        timer_text="[Unit]
Description=Schedule ${name} (OMN-20805)

[Timer]
OnCalendar=${calendar}
AccuracySec=1s
Unit=${name}.service

[Install]
WantedBy=timers.target
"
        if "${DRY_RUN}"; then
            log "[DRY RUN] Would install user timer ${name}.timer (OnCalendar=${calendar})"
        else
            ssh "${RUNNER_HOST}" "mkdir -p ${log_dir} ${unit_dir} && cat > ${unit_dir}/${name}.service" <<<"${unit_text}"
            ssh "${RUNNER_HOST}" "cat > ${unit_dir}/${name}.timer" <<<"${timer_text}"
        fi
    done

    # Enable the timers BEFORE the legacy lines are removed, and remove the
    # lines only when both timers are active: a failed enable must leave the old
    # schedule running, not the host with none.
    run_ssh "
        set -e
        systemctl --user daemon-reload
        systemctl --user enable --now omninode-runner-monitor.timer omninode-runner-repair.timer
        systemctl --user is-active --quiet omninode-runner-monitor.timer
        systemctl --user is-active --quiet omninode-runner-repair.timer
        EXISTING=\$(crontab -l 2>/dev/null || true)
        echo \"\${EXISTING}\" | grep -Ev 'runner-monitor|runner-repair-check' | crontab -
    "

    log "Runner health monitor timers installed (alerts every 3 minutes, repair every 10 minutes)."
}

# ---------------------------------------------------------------------------
# Step 7: Poll GitHub API until the configured runner fleet is online
# and validated
# ---------------------------------------------------------------------------

poll_runners_online() {
    log "Polling GitHub API for ${RUNNER_COUNT} online runners in group '${RUNNER_GROUP}'..."
    log "Max wait: ${POLL_MAX_SECONDS}s, interval: ${POLL_INTERVAL_SECONDS}s"

    if "${DRY_RUN}"; then
        log "[DRY RUN] Would poll until ${RUNNER_COUNT} runners online."
        return 0
    fi

    local elapsed=0
    while true; do
        local online
        online=$(
            gh api --paginate "/orgs/${RUNNER_ORG}/actions/runners?per_page=100" |
                jq -s --arg prefix "${RUNNER_NAME_PREFIX}" --arg group "${RUNNER_GROUP}" '
                  [.[].runners[] |
                   select(.name | startswith($prefix)) |
                   select(.status == "online") |
                   select(any(.labels[]; .name == $group))] | length
                '
        )

        log "Online runners validated: ${online}/${RUNNER_COUNT} (${elapsed}s elapsed)"

        if [[ "${online}" -ge "${RUNNER_COUNT}" ]]; then
            log "All ${RUNNER_COUNT} runners online and validated."
            return 0
        fi

        if [[ ${elapsed} -ge ${POLL_MAX_SECONDS} ]]; then
            warn "Poll timed out after ${POLL_MAX_SECONDS}s. Only ${online}/${RUNNER_COUNT} runners online."
            return 1
        fi

        sleep "${POLL_INTERVAL_SECONDS}"
        elapsed=$((elapsed + POLL_INTERVAL_SECONDS))
    done
}

# ---------------------------------------------------------------------------
# Soft deploy: update entrypoint in-place, restart containers
# ---------------------------------------------------------------------------
# Preserves container filesystems (and cached runner credentials).
# Use when updating entrypoint logic without needing fresh registration.
#
# Flow: rsync → rebuild image → docker cp entrypoint → docker restart
# Skips: registration token, force-recreate, cron installs

soft_deploy() {
    log "=== Soft deploy (entrypoint-only update) ==="

    rsync_artifacts

    # Rebuild the image so future containers (from force-recreate deploys) use it.
    log "Rebuilding versioned runner image on ${RUNNER_HOST}..."
    run_ssh "cd ${RUNNER_HOST_DIR} && bash scripts/ci/build_runner_image.sh --tag omninode-runner:latest"

    # Ensure entrypoint is executable on host (docker cp preserves source permissions)
    run_ssh "chmod +x ${RUNNER_HOST_DIR}/docker/runners/entrypoint.sh"

    # Copy the new entrypoint into each container and restart.
    # docker cp works on both running and stopped containers.
    # docker stop first to avoid the container restarting mid-copy.
    log "Updating entrypoint in ${RUNNER_COUNT} containers..."
    for i in $(seq 1 "${RUNNER_COUNT}"); do
        local container="${RUNNER_NAME_PREFIX}-${i}"
        log "  Updating ${container}..."
        run_ssh "docker stop ${container} 2>/dev/null || true"
        run_ssh "docker cp ${RUNNER_HOST_DIR}/docker/runners/entrypoint.sh ${container}:/usr/local/bin/entrypoint.sh"
        run_ssh "docker start ${container}"
    done

    log "Soft deploy complete. Waiting for runners to come online..."
}

# ---------------------------------------------------------------------------
# Step 8: Retry once with fresh token if poll fails
# ---------------------------------------------------------------------------

deploy_with_retry() {
    local attempt=1

    while true; do
        log "=== Deploy attempt ${attempt} ==="

        local token
        if "${DRY_RUN}"; then
            token="dry-run-token"
        else
            token=$(fetch_registration_token)
        fi

        rsync_artifacts
        install_runner_slice
        deploy_runners "${token}"
        install_prune_cron
        install_monitor_timers
        install_health_cron
        install_network_janitor_cron
        install_host_artifact_freshness_cron

        if poll_runners_online; then
            log "Deploy succeeded on attempt ${attempt}."
            return 0
        fi

        if [[ ${attempt} -ge 2 ]]; then
            err "Deploy failed after ${attempt} attempts. Check runner logs on ${RUNNER_HOST}."
        fi

        warn "Retrying deploy with fresh token (attempt $((attempt + 1)))..."
        attempt=$((attempt + 1))
    done
}

# ---------------------------------------------------------------------------
# Step 9: Stale runner report
# ---------------------------------------------------------------------------
# Reports offline GitHub runners with no matching container on the host.
# ACTION IS MANUAL — do NOT auto-delete runners.
# Reason: GitHub API has no reliable age gate; auto-delete risks removing
# runners that are between jobs or restarting.

print_stale_runner_report() {
    log "=== Stale Runner Report ==="
    log "Checking for offline runners with no matching container..."

    if "${DRY_RUN}"; then
        log "[DRY RUN] Would query GitHub API and host containers for stale runner report."
        return 0
    fi

    # Get all offline runners matching our prefix
    local offline_runners
    offline_runners=$(
        gh api --paginate "/orgs/${RUNNER_ORG}/actions/runners?per_page=100" |
            jq -s --arg prefix "${RUNNER_NAME_PREFIX}" '
              [.[].runners[] |
               select(.name | startswith($prefix)) |
               select(.status == "offline")] |
              .[] | {id: .id, name: .name, status: .status}
            ' 2>/dev/null || echo ""
    )

    if [[ -z "${offline_runners}" ]]; then
        log "No offline runners found. All runners appear healthy."
        return 0
    fi

    # Get running containers on the host
    local host_containers
    host_containers=$(run_ssh "docker ps --format '{{.Names}}'" 2>/dev/null || echo "")

    local stale_found=false

    while IFS= read -r runner_json; do
        [[ -z "${runner_json}" ]] && continue
        local runner_id runner_name
        runner_id=$(echo "${runner_json}" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['id'])")
        runner_name=$(echo "${runner_json}" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['name'])")

        # Check if a matching container exists on the host
        if ! echo "${host_containers}" | grep -q "^${runner_name}$"; then
            stale_found=true
            warn "Stale runner detected: ${runner_name} (id=${runner_id}) — offline, no host container"
            warn "  To remove manually:"
            warn "    gh api /orgs/${RUNNER_ORG}/actions/runners/${runner_id} --method DELETE"
        fi
    done <<< "${offline_runners}"

    if ! "${stale_found}"; then
        log "No stale runners found (all offline runners have matching containers)."
    else
        warn "Stale runners reported above require MANUAL deletion."
        warn "Do not auto-delete: runners may be restarting between jobs."
    fi
}

# ---------------------------------------------------------------------------
# Step 10: Install local runner health check cron (OMN-6083)
# ---------------------------------------------------------------------------
# Installs a LOCAL cron (on this dev machine) that runs the runner health
# CLI every 3 minutes. The CLI SSHes to RUNNER_HOST for Docker status.
# Uses marker-based idempotence: exactly one entry managed via
# '# runner-health-check' comment, never clobbers unrelated cron entries.

install_health_cron() {
    log "Installing LOCAL runner health check cron..."

    if "${DRY_RUN}"; then
        log "[DRY RUN] Would install local runner-health-check cron (every 3 min)."
        return 0
    fi

    # Determine the repo root (this script lives in scripts/)
    local repo_root
    repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    mkdir -p "${repo_root}/.onex_state/runner-fleet-logs"

    local cron_line="*/3 * * * * set -a && . ~/.omnibase/.env && set +a && cd ${repo_root} && PYTHONPATH=${repo_root}/src RUNNER_FLEET_CONFIG_PATH=${RUNNER_FLEET_CONFIG} RUNNER_HEALTH_HOST=${RUNNER_HOST} uv run python -m omnibase_infra.observability.runner_health.cli_runner_health --emit --alert >> ${repo_root}/.onex_state/runner-fleet-logs/runner-health.log 2>&1 # runner-health-check"

    # Filter out any existing runner-health-check line, then append new one
    local existing
    existing=$(crontab -l 2>/dev/null || true)
    echo "${existing}" | grep -v 'runner-health-check' | { cat; echo "${cron_line}"; } | crontab -

    log "Runner health check cron installed locally (every 3 minutes)."
}

# ---------------------------------------------------------------------------
# Step 11: Install bounded Docker network janitor cron (OMN-12566)
# ---------------------------------------------------------------------------
# Installs a LOCAL cron (on this dev machine) that runs the bounded Docker
# network janitor + subnet-pool collection every 15 minutes. The CLI SSHes to
# RUNNER_HOST to inspect networks, classify them against the declared
# ownership contract, emit pool occupancy to the durable network-pool-status
# topic, and alert before subnet-pool exhaustion.
#
# Reclaim default: DRY-RUN. The cron runs WITHOUT --reclaim so the steady
# state is observe-and-alert only. Enabling destructive reclaim on the live
# fleet (adding --reclaim) is a deliberate, separately-approved live step —
# not flipped on automatically by deploy.
#
# Marker-based idempotence via '# network-janitor-check'.

install_network_janitor_cron() {
    log "Installing LOCAL Docker network janitor cron (dry-run)..."

    if "${DRY_RUN}"; then
        log "[DRY RUN] Would install local network-janitor-check cron (every 15 min, dry-run)."
        return 0
    fi

    local repo_root
    repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    mkdir -p "${repo_root}/.onex_state/runner-fleet-logs"

    # NOTE: no --reclaim — observe + alert only. Live reclaim is gated.
    local cron_line="*/15 * * * * set -a && . ~/.omnibase/.env && set +a && cd ${repo_root} && PYTHONPATH=${repo_root}/src RUNNER_FLEET_CONFIG_PATH=${RUNNER_FLEET_CONFIG} RUNNER_HEALTH_HOST=${RUNNER_HOST} uv run python -m omnibase_infra.observability.runner_health.cli_runner_health --network --emit --alert >> ${repo_root}/.onex_state/runner-fleet-logs/network-janitor.log 2>&1 # network-janitor-check"

    local existing
    existing=$(crontab -l 2>/dev/null || true)
    echo "${existing}" | grep -v 'network-janitor-check' | { cat; echo "${cron_line}"; } | crontab -

    log "Network janitor cron installed locally (every 15 minutes, dry-run)."
}

# ---------------------------------------------------------------------------
# Step 12: Install local runner host artifact-freshness cron (OMN-15114)
# ---------------------------------------------------------------------------
# Installs a LOCAL cron (on this dev machine, same model as step 10/11) that
# runs scripts/ci/check_runner_host_artifact_freshness.py every 30 minutes.
# That script diffs every SYNC_PATHS entry (sha256) between this repo
# checkout and RUNNER_HOST's rsynced copy under RUNNER_HOST_DIR, and reports
# any path that has drifted.
#
# Root cause this closes: the SYNC_PATHS rsync above only runs as part of
# this script's full (disruptive, force-recreate-all) pipeline, which
# operators routinely avoid for a small fix by rebuilding the image and
# recreating containers directly on the host instead. That leaves the
# host-staged checkout free to drift indefinitely with zero signal -- the
# checked-in runner-image.lock.json sat at image_version 5 on the host for
# 19 days after origin/dev moved to image_version 6 (OMN-15114) before
# anything noticed, exactly the "merged fix silently never lands on the
# artifact that matters" defect class OMN-15104 exists to close, one layer
# further out (host checkout, not container).
#
# Marker-based idempotence via '# runner-host-artifact-freshness-check'.

install_host_artifact_freshness_cron() {
    log "Installing LOCAL runner host artifact-freshness cron..."

    if "${DRY_RUN}"; then
        log "[DRY RUN] Would install local runner-host-artifact-freshness-check cron (every 30 min) and the hook mount drift and config drift crons (every 15 min)."
        return 0
    fi

    local repo_root
    repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

    # OMN-18819: logs live under the workspace, never /tmp -- a standing rule
    # on this host, and self-defeating besides, because the evidence of a
    # drift run should outlive a reboot.
    local log_dir="${repo_root}/.onex_state/runner-fleet-logs" uv_dir
    mkdir -p "${log_dir}"; uv_dir="$(command -v uv)"; uv_dir="${uv_dir%/*}" # OMN-28172: cron's PATH lacks a user's uv

    local cron_line="*/30 * * * * cd ${repo_root} && ${uv_dir}/uv run python scripts/ci/check_runner_host_artifact_freshness.py --runner-host ${RUNNER_HOST} --runner-host-dir ${RUNNER_HOST_DIR} >> ${log_dir}/freshness.log 2>&1 # runner-host-artifact-freshness-check"

    # The converge half. Reporting drift and not fixing it is what left a
    # merged hook sitting un-deployed until somebody copied it by hand.
    # Resolved from origin/dev, so an in-flight local edit is never pushed to
    # the fleet; the fetch is part of the entry so the ref is not itself stale.
    local converge_line="*/30 * * * * cd ${repo_root} && git fetch --quiet origin dev && ${uv_dir}/uv run python scripts/ci/check_runner_host_artifact_freshness.py --mode converge --ref origin/dev --runner-host ${RUNNER_HOST} --runner-host-dir ${RUNNER_HOST_DIR} >> ${log_dir}/converge.log 2>&1 # runner-host-hook-converge"

    # OMN-22478: the hook mount drift check, tracked here. It reads the hook
    # path each runner container EXECUTES (not the unused copy baked into the
    # image) and alerts on a change in the finding count, as the host-only
    # script it replaces did. That script's crontab entry (tag hook-mount-drift)
    # is dropped below in the same write, so the alert has one source.
    local drift_line="*/15 * * * * cd ${repo_root} && (${uv_dir}/uv run python -m omnibase_infra.nodes.node_deploy_runners.runtime_hook_mount_drift --hook-dir ${RUNNER_HOST_DIR}/docker/runners --container-match '^omninode-(runner-|deploy-runner$|verify-runner-|customer-plane-runner-)' --state-file ${log_dir}/hook-mount-drift.state --alert-env-file ${RUNNER_HOST_DIR}/.monitor-env --docker-timeout 60 --notify-timeout 20) >> ${log_dir}/hook-mount-drift.log 2>&1 # runner-host-hook-mount-drift"

    # OMN-26105: the config drift pass. Host drift counts running containers per pool, so a runner created before a
    # pool Compose change (the OMN-19311 store mounts) reads healthy for weeks. Each pass reads every secondary CI
    # pool's mounts and declared env against the synced Compose (ModelRunnerConfigDriftPolicy), rolls ONE idle runner of
    # a pool that differs with no registration token (a runner holding cached credentials needs none; any other is
    # refused naming --token-file), and appends one ledger STATUS carrying installed= and the observed= readback.
    local config_drift_line="*/15 * * * * set -a && . ~/.omnibase/.env && set +a && cd ${repo_root} && ${uv_dir}/uv run python -m omnibase_infra.nodes.node_deploy_runners.runtime_runner_config_drift --repo-root ${repo_root} --fleet-config ${RUNNER_FLEET_CONFIG} --ledger-append-cmd \"\${ONEX_RUNNER_DRIFT_LEDGER_CMD:-}\" >> ${log_dir}/config-drift.log 2>&1 # runner-host-config-drift"

    local existing
    existing=$(crontab -l 2>/dev/null || true)
    echo "${existing}" \
        | grep -Ev 'runner-host-artifact-freshness-check|runner-host-hook-converge|runner-host-hook-mount-drift|runner-host-config-drift|# hook-mount-drift$' \
        | { cat; echo "${cron_line}"; echo "${converge_line}"; echo "${drift_line}"; echo "${config_drift_line}"; } | crontab -

    log "Runner host artifact-freshness + hook-converge crons installed locally (every 30 minutes), hook mount drift and config drift every 15."
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Rolling deploy: recreate the fleet one runner at a time, never a busy one
# ---------------------------------------------------------------------------
# Additive stand-up of declared non-general-pool services (OMN-18408)
# ---------------------------------------------------------------------------

declared_compose_services() {
    # Every `  <name>:` service key in the compose file. Derived from the file
    # rather than from a list here, so a service added to compose is usable
    # immediately and a typo is refused against reality.
    grep -E '^  [a-z0-9][a-z0-9_.-]*:$' "${REPO_ROOT}/${COMPOSE_FILE}" | tr -d ' :'
}

validate_add_services() {
    local declared name
    declared="$(declared_compose_services)"
    for name in ${ADD_SERVICES}; do
        if [[ "${name}" =~ ^${COMPOSE_SERVICE_PREFIX}-[0-9]+$ ]]; then
            err "--add refuses the general-pool service '${name}'. General-pool runners belong to the default path and to --rolling, which bracket a recreate with the toolcache seeding and the two-signal busy check --add has neither of. Use --rolling --only=${name}."
        fi
        if ! printf '%s\n' "${declared}" | grep -qx "${name}"; then
            err "--add: '${name}' is not a service declared in ${COMPOSE_FILE}. Refusing locally so a typo never reaches the host."
        fi
    done
}

add_wait_target_idle() {
    local name="${1}" waited=0
    [[ "$(runner_container_state "${name}")" == "absent" ]] && return 0
    until relabel_container_idle "${name}"; do
        [[ "${waited}" -lt "${RELABEL_DRAIN_TIMEOUT_SECONDS}" ]] || return 1
        sleep "${RELABEL_DRAIN_INTERVAL_SECONDS}"; waited=$((waited + RELABEL_DRAIN_INTERVAL_SECONDS))
    done
}

add_services_deploy() {
    log "=== Additive deploy of: ${ADD_SERVICES} ==="
    validate_add_services

    # A brand-new container has NO cached registration to restore from, so
    # unlike --rolling this path does need a real handle. It is the supplied one:
    # this mode does not mint a token through gh (OMN-22604). The operator's
    # command: gh api --method POST /orgs/OmniNode-ai/actions/runners/registration-token --jq .token > <token-file>
    local reg_handle="dry-run-handle"
    if ! "${DRY_RUN}"; then
        reg_handle="${DEPLOY_RUNNER_TOKEN:-}"
        [[ -z "${TOKEN_FILE}" ]] || reg_handle=$(<"${TOKEN_FILE}") || err "Cannot read --token-file=${TOKEN_FILE}."
        [[ -n "${reg_handle//[[:space:]]/}" ]] || err "--add requires DEPLOY_RUNNER_TOKEN or --token-file with an org registration token (it mints none through gh). The operator mints one: gh api --method POST /orgs/${RUNNER_ORG}/actions/runners/registration-token --jq .token > <token-file>, then --token-file=<token-file>."
    fi

    rsync_artifacts

    if ! "${SKIP_BUILD}"; then
        run_ssh "
            set -euo pipefail
            cd ${RUNNER_HOST_DIR}
            bash scripts/ci/build_runner_image.sh --tag omninode-runner:latest
        "
    fi

    local compose_cmd="docker compose -f ${RUNNER_HOST_DIR}/docker/docker-compose.runners.yml -f ${RUNNER_HOST_DIR}/docker/docker-compose.model-review-canary.yml"

    # No --force-recreate: additive means a converged container is left running.
    # No --remove-orphans: compose evaluates it against the WHOLE project even
    # when services are named, so it would delete containers this call never
    # looked at.
    # CONVERGE, per service, on the runner's LIVE registration state.
    #
    # `up -d` alone does NOT fix a container that was created with a bad
    # registration handle: compose finds the container present, starts it, and
    # reports success while the runner re-runs the same failing registration in
    # a restart loop. That is exactly what happened standing this runner up --
    # the container held a 14-character value where a registration token is 29,
    # and two successive `--add` runs both reported "Started" and changed
    # nothing, because neither recreated it.
    #
    # So an OFFLINE runner is recreated and an ONLINE one is never touched:
    #
    #   online  -> plain `up -d`. A registered runner may be mid-job, and its
    #              cached credentials are the thing a recreate would discard.
    #   not online -> `--force-recreate`. A runner that is not registered holds
    #              nothing worth preserving and takes no jobs, so recreating it
    #              costs nothing and is the only thing that re-reads the env.
    #
    # `unknown` counts as not-online, deliberately: a container that does not
    # exist yet reports exactly that, and so does one whose registration failed.
    # Both want the same treatment. This is the one place `--add` is allowed to
    # recreate, and it can never reach a general-pool runner -- those are
    # refused at flag-validation time, before this runs.
    # IDLE FIRST (OMN-22604): `up -d` recreates a running container whose
    # rendered config changed, and a not-online one is forced to recreate, so
    # either could kill a running job. Each existing target must read idle on the
    # container's own evidence (relabel_container_idle, fail closed); one that
    # stays busy or unreadable is left running and the run ends non-zero. The
    # probe is read-only, so --dry-run runs it too, as --rolling's busy probes do.
    local name state flags rc=0
    for name in ${ADD_SERVICES}; do
        if ! add_wait_target_idle "${name}"; then
            warn "  ${name} stayed busy or unreadable for ${RELABEL_DRAIN_TIMEOUT_SECONDS}s -- left running and untouched; rerun when it is idle."
            rc=1; continue
        fi
        state="$(github_runner_state "${name}")"
        [[ "${state%% *}" == "online" ]] && flags="--no-deps" || flags="--no-deps --force-recreate"
        log "  ${name} reads ${state%% *} on GitHub -- compose up -d ${flags} (an online runner is converged without recreate; one not registered is recreated so it re-reads its env)."

        ssh_token_stdin "${reg_handle}" "
        set -euo pipefail
        ${REMOTE_READ_TOKEN}
        # The non-general-pool services interpolate DEPLOY_RUNNER_TOKEN, not
        # RUNNER_TOKEN. Both are ORG registration tokens for the same org.
        DEPLOY_RUNNER_TOKEN=\"\${RUNNER_TOKEN}\"
        export DEPLOY_RUNNER_TOKEN
        cd ${RUNNER_HOST_DIR}
        ${compose_cmd} up -d ${flags} ${name}
    "
    done

    # Service name == container_name == RUNNER_NAME for every non-pool runner
    # in the compose file, which is what makes this an identity, not a lookup.
    for name in ${ADD_SERVICES}; do
        if "${DRY_RUN}"; then
            log "[DRY RUN] would wait for ${name} to come online."
            continue
        fi
        if wait_for_runner_online "${name}"; then
            log "  ${name} is online."
        else
            warn "  ${name} did not come online within ${ROLL_ONLINE_MAX_SECONDS}s."
            rc=1
        fi
    done
    return "${rc}"
}

# ---------------------------------------------------------------------------
#
# WHY THIS MODE EXISTS (OMN-18415). Container ENV is frozen at creation, so any
# change to the `&runner-env` block reaches a live runner only through a
# RECREATE. The default path above recreates every service in one compose call,
# which takes the whole fleet down; `--soft` does not recreate at all and so
# cannot carry an env change. Neither is usable for an env roll, and the
# procedure that is -- one service at a time, skipping runners that are
# executing someone else's job -- was until now a hand-typed loop, which is
# exactly the shape that produces a killed live job when somebody's busy check
# is subtly fail-open.
#
# WHAT IT COSTS. Roughly 60-100s per runner (stop, create, start, then the
# listener's reconnect to GitHub), measured over two full rolls. Batching buys
# nothing: `docker compose up -d --force-recreate` serialises container stop and
# start regardless of how many services are named, so a batch only puts more
# runners down at once. Serial keeps the rest of the fleet available throughout.
#
# THE BUSY CHECK FAILS CLOSED, and that is the load-bearing property. Two
# independent signals are consulted -- GitHub's own `busy` flag (authoritative)
# and the container's process list -- and a runner is touched only when BOTH
# say idle. An API error, a missing runner, a failed `docker top`, or any
# disagreement between the two yields UNKNOWN, and UNKNOWN skips. A fail-open
# `docker top` check is what killed a live job once already.
#
# A runner that does not come back online HALTS the roll rather than cascading:
# the remaining runners keep the old env, which is a partial roll, not an
# outage.
ROLL_ONLINE_MAX_SECONDS="${ROLL_ONLINE_MAX_SECONDS:-240}"
ROLL_ONLINE_INTERVAL_SECONDS="${ROLL_ONLINE_INTERVAL_SECONDS:-10}"
ROLL_SKIP_RETRY_PASSES="${ROLL_SKIP_RETRY_PASSES:-2}"
# OMN-21807: a recreate deletes the old container's layer, and containerd's
# garbage collector holds its metadata write lock for that whole delete, so
# every `docker rm` on the host blocks behind it. Docker lists the container
# as Dead while that delete is pending. The roll waits for none to be listed
# before it removes the next runner; the cap is generous because the measured
# delete of a cache-filled layer took about 28 minutes (lane dev-restore-1515).
ROLL_DEAD_MAX_SECONDS="${ROLL_DEAD_MAX_SECONDS:-3600}"

fleet_services() {
    # Enumerate fleet services from the compose file itself, then cross-check
    # the count against config/runner_fleet.yaml. Deriving the list from
    # `seq 1 ${RUNNER_COUNT}` would silently invent service names if the two
    # ever disagreed; this fails closed instead.
    local names
    names=$(grep -E "^  ${COMPOSE_SERVICE_PREFIX}-[0-9]+:$" "${REPO_ROOT}/${COMPOSE_FILE}" \
        | tr -d ' :' || true)
    local count
    count=$(printf '%s\n' "${names}" | grep -c . || true)
    if [[ "${count}" -ne "${DECLARED_COUNT:-${RUNNER_COUNT}}" ]]; then
        err "compose declares ${count} ${COMPOSE_SERVICE_PREFIX}-N services but config/runner_fleet.yaml expects ${DECLARED_COUNT:-${RUNNER_COUNT}}; refusing to roll against a disagreeing fleet definition."
    fi
    printf '%s\n' "${names}" | awk -F- -v max="${RUNNER_COUNT}" '$NF + 0 <= max'
}

github_runner_state() {
    # Echo "<status> <busy>" for one runner name, or "unknown unknown".
    local name="${1}"
    local row
    row=$(gh api --paginate "/orgs/${RUNNER_ORG}/actions/runners?per_page=100" 2>/dev/null |
        jq -rs --arg name "${name}" '
          [.[].runners[] | select(.name == $name)][0]
          | if . == null then "unknown unknown"
            else "\(.status) \(.busy | tostring)" end
        ' 2>/dev/null) || row=""
    if [[ -z "${row}" ]]; then
        echo "unknown unknown"
        return 0
    fi
    echo "${row}"
}

runner_container_state() {
    # OMN-19397. Echo exactly one of running | stopped | absent | unknown for
    # one runner container on the host. "absent" only when docker ANSWERED and
    # listed no container of that exact name; an ssh or daemon failure is
    # "unknown", never "absent". Paused, restarting and removing count as
    # running: none of them is safe to replace.
    local name="${1}" out cname cstate state=""
    out=$(ssh "${RUNNER_HOST}" "docker ps -a --filter 'name=^${name}\$' --format '{{.Names}} {{.State}}'" 2>/dev/null) || {
        echo unknown
        return 0
    }
    # The name filter is a regex; compare exactly so omninode-runner-4 never
    # reads omninode-runner-41's state.
    while IFS=' ' read -r cname cstate; do
        [[ "${cname}" == "${name}" ]] && state="${cstate}"
    done <<< "${out}"
    case "${state}" in
        "") echo absent ;;
        running|restarting|paused|removing) echo running ;;
        exited|created|dead) echo stopped ;;
        *) echo unknown ;;
    esac
}

runner_is_idle() {
    # Fail CLOSED: returns 0 (idle, safe to recreate) only when GitHub says
    # online+not-busy AND the container's process list carries no job worker.
    # Anything else -- API failure, unknown runner, docker failure, the two
    # signals disagreeing -- returns non-zero and the caller skips.
    local name="${1}"

    # OMN-19274 follow-up: a container that is not running at all cannot be
    # mid-job, so it is idle by construction -- and the GitHub-state check
    # below can never read it "online" to confirm that, which otherwise
    # locks a runner already left offline (by a prior recreate that failed
    # to restore credentials -- exactly the OMN-19206 rollout's
    # omninode-runner-3/4) out of ever being reachable again, migration
    # token or not. Checked first, ahead of the two-signal busy check, on
    # purpose: a stopped container has no signals to disagree over.
    local running
    running=$(ssh "${RUNNER_HOST}" "docker inspect --format '{{.State.Running}}' ${name} 2>/dev/null" 2>/dev/null) || running=""
    [[ "${running}" == "false" ]] && return 0

    # OMN-19397: a container that does not exist runs no job either. This is
    # the state --retire-surplus leaves (container removed, registration
    # deleted), and GitHub has no runner to report online, so without this
    # branch --rolling read a retired runner "unknown" on every pass and could
    # never bring it back. Asked of docker explicitly: an empty inspect is
    # also what an unreachable host or daemon looks like, and that is not
    # absent -- runner_container_state says "unknown" for it and we fall
    # through to the fail-closed check below.
    [[ -z "${running}" ]] && [[ "$(runner_container_state "${name}")" == "absent" ]] && return 0

    local state status busy
    state=$(github_runner_state "${name}")
    status="${state%% *}"
    busy="${state##* }"
    if [[ "${status}" != "online" ]] || [[ "${busy}" != "false" ]]; then
        return 1
    fi

    local worker_lines
    if ! worker_lines=$(ssh "${RUNNER_HOST}" "docker top ${name} 2>/dev/null | grep -c 'Runner.Worker' || true" 2>/dev/null); then
        return 1
    fi
    worker_lines="${worker_lines//[$'\r\n ']/}"
    # An empty answer means `docker top` produced nothing we can read. That is
    # UNKNOWN, not idle.
    [[ -n "${worker_lines}" ]] || return 1
    [[ "${worker_lines}" == "0" ]] || return 1
    return 0
}

wait_for_runner_online() {
    local name="${1}" elapsed=0 state
    while [[ "${elapsed}" -lt "${ROLL_ONLINE_MAX_SECONDS}" ]]; do
        sleep "${ROLL_ONLINE_INTERVAL_SECONDS}"
        elapsed=$((elapsed + ROLL_ONLINE_INTERVAL_SECONDS))
        state=$(github_runner_state "${name}")
        if [[ "${state%% *}" == "online" ]]; then
            log "  ${name} back online after ~${elapsed}s."
            return 0
        fi
    done
    return 1
}

wait_for_no_dead_containers() {
    # OMN-21807: block until `docker ps -a` on the runner host lists no Dead
    # container, so a roll never queues a second removal behind the previous
    # one's pending layer delete. Read-only, so it runs for real under --dry-run
    # like the busy probes. A listing that cannot be read counts as not empty
    # (fail closed): the lock that holds a delete can also stall the listing.
    local elapsed=0
    until [[ -z "$(ssh "${RUNNER_HOST}" "docker ps -a --filter status=dead --format '{{.Names}}'" 2>/dev/null || echo unreadable)" ]]; do
        [[ "${elapsed}" -lt "${ROLL_DEAD_MAX_SECONDS}" ]] || return 1
        log "  ${RUNNER_HOST} lists a Dead container (a layer delete is pending) or the listing is unreadable; waiting ..."
        sleep "${ROLL_ONLINE_INTERVAL_SECONDS}"
        elapsed=$((elapsed + ROLL_ONLINE_INTERVAL_SECONDS))
    done
}

roll_one_runner() {
    local name="${1}"
    local compose_cmd="docker compose -f ${RUNNER_HOST_DIR}/docker/docker-compose.runners.yml -f ${RUNNER_HOST_DIR}/docker/docker-compose.model-review-canary.yml"
    local mig_token="${2:-${DEPLOY_RUNNER_TOKEN:-}}"
    if [[ -z "${2:-}" && -n "${TOKEN_FILE}" ]]; then
        mig_token=$(<"${TOKEN_FILE}") || return 3
    fi
    if [[ -z "${mig_token//[[:space:]]/}" ]]; then
        warn "  ${name}: DEPLOY_RUNNER_TOKEN or --token-file is required -- refusing to recreate."
        return 3
    fi

    # OMN-21807: wait for the previous runner's layer delete to finish BEFORE the
    # idle re-check, which must stay immediately ahead of the stop: the wait can
    # take most of an hour and a job can start in that time. Exit 4: not recreated.
    wait_for_no_dead_containers || return 4

    # Re-check immediately before stopping: a job can start between the
    # selection pass and this call.
    if ! runner_is_idle "${name}"; then
        log "  ${name} became busy (or its state is unknown) -- skipped."
        return 2
    fi

    # OMN-19274 pre-flight: would the recreate be able to restore credentials?
    # A recreate always picks up the CURRENTLY rendered label set (env is
    # frozen at creation), so check THAT key's cache entry, not whatever key
    # the running container was created with. Read-only; safe under
    # --dry-run too, matching the existing busy-probe behaviour (dry-run
    # probes are real, nothing is ever recreated here).
    local key=""
    key=$(_runner_cache_key_for_service "${name}") || {
        warn "  ${name}: could not render its compose config to compute a cache key -- skipping rather than guessing."
        return 3
    }
    # OMN-19397: a runner with NO container is being created, not recreated,
    # and always needs a registration token, whatever its creds volume holds.
    # --retire-surplus keeps the volume but deletes the GitHub registration,
    # so the cache the pre-flight below would call "ready" restores
    # credentials for a registration that no longer exists, and an empty
    # token leaves the entrypoint nothing to re-register with.
    local needs_token_reason=""
    if [[ "$(runner_container_state "${name}")" == "absent" ]]; then
        needs_token_reason="no container on ${RUNNER_HOST} (retired or never created), so its cached registration cannot be trusted"
    elif ! _runner_cache_ready "${name}" "${key}"; then
        needs_token_reason="no credential-cache entry for its current label set (key=${key:0:12}...)"
    fi
    if [[ -n "${needs_token_reason}" ]]; then
        log "  ${name}: ${needs_token_reason} -- registering with the supplied token."
    fi

    log "  Recreating ${name} ..."
    if "${DRY_RUN}"; then
        log "[DRY RUN] would run: ${compose_cmd} up -d --force-recreate --no-deps ${name} (with supplied registration token)"
        return 0
    fi

    # ONE service name, always. No --remove-orphans on this path: a rolling
    # call names a single service, and an orphan sweep during a partial roll
    # would delete containers this pass has not reached yet.
    # Pass the supplied handle at recreate time, without obtaining or persisting
    # one. The entrypoint can register even when its cache cannot be restored.
    ssh_token_stdin "${mig_token}" "
        set -euo pipefail
        ${REMOTE_READ_TOKEN}
        cd ${RUNNER_HOST_DIR}
        ${compose_cmd} up -d --force-recreate --no-deps --no-build ${name}
    " || return 1

    wait_for_runner_online "${name}" || return 1
    return 0
}

rolling_deploy() {
    # OMN-18877: reject the entire roll before syncing artifacts, installing
    # the slice, or recreating any runner. Dry runs obey the same precondition.
    local registration_token="${DEPLOY_RUNNER_TOKEN:-}"
    if [[ -n "${TOKEN_FILE}" ]]; then
        registration_token=$(<"${TOKEN_FILE}") || err "Cannot read --token-file=${TOKEN_FILE}; DEPLOY_RUNNER_TOKEN or --token-file is required."
    fi
    [[ -n "${registration_token//[[:space:]]/}" ]] || err "--rolling requires DEPLOY_RUNNER_TOKEN or --token-file with a registration token before recreating any container (also in --dry-run)."
    log "=== Rolling deploy (one runner at a time, busy-checked, fail-closed) ==="
    rsync_artifacts
    install_runner_slice

    local services total
    services=$(fleet_services)
    total=$(printf '%s\n' "${services}" | grep -c .)
    log "Rolling ${total} fleet services on ${RUNNER_HOST}. Expect roughly $((total * 100 / 60)) minutes."

    local pending=() name
    while IFS= read -r name; do
        [[ -n "${name}" ]] || continue
        pending+=("${name}")
    done <<< "${services}"

    if [[ -n "${ROLL_ONLY}" ]]; then
        # Fail closed on an unknown name: silently rolling nothing and printing
        # "Rolled 0/0" reads exactly like a converged fleet.
        local found=false
        for name in "${pending[@]}"; do
            [[ "${name}" == "${ROLL_ONLY}" ]] && found=true
        done
        "${found}" || err "--only=${ROLL_ONLY} is not a fleet service declared in ${COMPOSE_FILE}."
        pending=("${ROLL_ONLY}")
        total=1
        log "Converging a single runner: ${ROLL_ONLY}."
    fi

    local pass=0 done_count=0 failed="" rc skip_migration=()
    while [[ "${#pending[@]}" -gt 0 ]] && [[ "${pass}" -le "${ROLL_SKIP_RETRY_PASSES}" ]]; do
        [[ "${pass}" -eq 0 ]] || log "--- retry pass ${pass} for ${#pending[@]} runner(s) that were busy earlier ---"
        local next=()
        for name in "${pending[@]}"; do
            rc=0
            roll_one_runner "${name}" "${registration_token}" || rc=$?
            case "${rc}" in
                0) done_count=$((done_count + 1))
                   log "  [${done_count}/${total}] ${name} done."
                   # --limit=N is the canary step: stop after N successful
                   # recreates so the change can be proven on one runner before
                   # the remaining 59 are touched.
                   if [[ "${ROLL_LIMIT}" -gt 0 ]] && [[ "${done_count}" -ge "${ROLL_LIMIT}" ]]; then
                       log "Reached --limit=${ROLL_LIMIT}; stopping. The rest of the fleet keeps its previous container env until the next roll."
                       return 0
                   fi ;;
                2) next+=("${name}") ;;
                # A failed compose/cache-key probe is never recreated or retried --
                # a busy runner can become idle on the next pass, but
                # an unreadable configuration will not, so retrying it would just
                # repeat the same read-only probe for nothing.
                3) skip_migration+=("${name}") ;;
                *) failed="${name}"; break ;;
            esac
        done
        [[ -z "${failed}" ]] || break
        pending=(${next[@]+"${next[@]}"})
        pass=$((pass + 1))
    done

    if [[ -n "${failed}" ]]; then
        err "HALTED at ${failed}: it did not come back online within ${ROLL_ONLINE_MAX_SECONDS}s, or the host still lists a Dead container (an earlier removal is still deleting its layer) after ${ROLL_DEAD_MAX_SECONDS}s, in which case nothing was recreated. ${done_count}/${total} rolled; the rest still carry the previous container env. Investigate that container before resuming -- do NOT retry blindly, a wedged removal spawns another wedged container."
    fi

    log "Rolled ${done_count}/${total} runners."
    if [[ "${#pending[@]}" -gt 0 ]]; then
        warn "Still busy after ${ROLL_SKIP_RETRY_PASSES} retry pass(es), NOT rolled: ${pending[*]}"
        warn "Re-run with --rolling to converge; a runner already rolled is recreated again, which is idempotent."
    fi
    if [[ "${#skip_migration[@]}" -gt 0 ]]; then
        warn "Skipped (could not validate recreate inputs): ${skip_migration[*]}"
        warn "Check the compose configuration before re-running --rolling with DEPLOY_RUNNER_TOKEN or --token-file."
    fi
}

# ---------------------------------------------------------------------------
# Retire surplus runners (OMN-19077): scale the general pool DOWN
# ---------------------------------------------------------------------------
# The other three modes can only create or recreate. Scaling down used to mean
# a default deploy, whose `--remove-orphans` deletes every surplus container in
# one call with no busy check -- killing whatever jobs they were running. This
# mode removes them the way --rolling recreates them: one at a time, idle on
# two signals, re-checked immediately before the stop.

host_surplus_runners() {
    # Echo the names of ${RUNNER_NAME_PREFIX}-N containers on the host (running
    # or not) whose N is above ${RUNNER_COUNT}, lowest first. Fail closed if the
    # host cannot be read: an empty answer from a failed ssh is not "none".
    local names
    names=$(ssh "${RUNNER_HOST}" "docker ps -a --format '{{.Names}}'") \
        || err "could not list containers on ${RUNNER_HOST}; refusing to decide what is surplus."
    printf '%s\n' "${names}" \
        | grep -E "^${RUNNER_NAME_PREFIX}-[0-9]+$" \
        | awk -F- -v max="${RUNNER_COUNT}" '{ if ($NF + 0 > max) print $NF" "$0 }' \
        | sort -n | cut -d' ' -f2 || true
}

surplus_runner_is_idle() {
    # Judged on the container's own evidence (OMN-24864), as --relabel and --add
    # do: a stopped container runs no job; a running one needs no Runner.Worker
    # in `docker top` AND no unfinished "Running job:" in its listener log.
    # No GitHub read, so a caller without org admin read (a lane, a host timer)
    # can retire a surplus runner, and a dead listener (OMN-22478, GitHub
    # "offline") reads idle on the same evidence. Unreadable is not idle.
    relabel_container_idle "${1}"
}

github_runner_id() {
    gh api --paginate "/orgs/${RUNNER_ORG}/actions/runners?per_page=100" 2>/dev/null |
        jq -rs --arg name "${1}" '[.[].runners[] | select(.name == $name)][0].id // empty' 2>/dev/null
}

deregister_retired_runner() {
    # Delete the GitHub registration of a runner whose container THIS
    # invocation just removed, and only once GitHub reports it offline -- an
    # online registration under that name is somebody else's live listener.
    local name="${1}" elapsed=0 state id
    while [[ "${elapsed}" -le "${ROLL_ONLINE_MAX_SECONDS}" ]]; do
        state=$(github_runner_state "${name}")
        case "${state%% *}" in
            offline) break ;;
            unknown)
                log "  ${name}: no GitHub registration under that name; nothing to deregister."
                return 0 ;;
        esac
        sleep "${ROLL_ONLINE_INTERVAL_SECONDS}"
        elapsed=$((elapsed + ROLL_ONLINE_INTERVAL_SECONDS))
    done
    if [[ "${state%% *}" != "offline" ]]; then
        warn "  ${name}: GitHub still reports '${state}' ${ROLL_ONLINE_MAX_SECONDS}s after its container was removed; registration LEFT in place. It shows in the stale report below."
        return 1
    fi
    id=$(github_runner_id "${name}")
    if [[ -z "${id}" ]]; then
        warn "  ${name}: could not resolve its GitHub runner id; registration left in place."
        return 1
    fi
    gh api -X DELETE "/orgs/${RUNNER_ORG}/actions/runners/${id}" >/dev/null \
        || { warn "  ${name}: DELETE of GitHub runner ${id} failed; registration left in place."; return 1; }
    log "  ${name}: GitHub registration ${id} deleted."
}

retire_one_runner() {
    local name="${1}"
    if ! surplus_runner_is_idle "${name}"; then
        log "  ${name} is busy (or its state is unknown) -- skipped."
        return 2
    fi
    if "${DRY_RUN}"; then
        log "[DRY RUN] would run on ${RUNNER_HOST}: docker stop ${name} && docker rm ${name} (creds volume kept), then delete its GitHub registration once offline"
        return 0
    fi
    # Re-check immediately before the stop: a job can be assigned between the
    # selection pass and this call.
    if ! surplus_runner_is_idle "${name}"; then
        log "  ${name} became busy -- skipped."
        return 2
    fi
    log "  Retiring ${name} ..."
    # One container, by name. `docker rm` without -v: the named creds volume
    # is not an anonymous volume and survives either way; -v is omitted so no
    # future volume change turns this into a data deletion.
    ssh "${RUNNER_HOST}" "docker stop -t 60 ${name} >/dev/null && docker rm ${name} >/dev/null" || return 1
    deregister_retired_runner "${name}" || true
    return 0
}

retire_surplus() {
    log "=== Retire surplus runners (scale down to ${RUNNER_COUNT}, one at a time, busy-checked) ==="
    # Fail closed on a disagreeing definition BEFORE anything reaches the host.
    fleet_services >/dev/null
    rsync_artifacts
    install_runner_slice

    local surplus
    surplus=$(host_surplus_runners)
    if [[ -z "${surplus}" ]]; then
        log "No ${RUNNER_NAME_PREFIX}-N container above ${RUNNER_COUNT} on ${RUNNER_HOST}; nothing to retire."
        return 0
    fi
    local pending=() name
    while IFS= read -r name; do
        [[ -n "${name}" ]] && pending+=("${name}")
    done <<< "${surplus}"
    log "Retiring ${#pending[@]} surplus runner(s): ${pending[*]}"

    local pass=0 done_count=0 failed=""
    while [[ "${#pending[@]}" -gt 0 ]] && [[ "${pass}" -le "${ROLL_SKIP_RETRY_PASSES}" ]]; do
        if [[ "${pass}" -gt 0 ]]; then
            log "Retry pass ${pass}: ${#pending[@]} runner(s) were busy; waiting ${ROLL_SKIP_RETRY_SLEEP_SECONDS:-120}s."
            "${DRY_RUN}" || sleep "${ROLL_SKIP_RETRY_SLEEP_SECONDS:-120}"
        fi
        local next=()
        for name in "${pending[@]}"; do
            local rc=0
            retire_one_runner "${name}" || rc=$?
            case "${rc}" in
                0) done_count=$((done_count + 1)) ;;
                2) next+=("${name}") ;;
                *) failed="${name}"; break ;;
            esac
        done
        [[ -z "${failed}" ]] || break
        pending=(${next[@]+"${next[@]}"})
        pass=$((pass + 1))
    done

    [[ -z "${failed}" ]] || err "HALTED at ${failed}: its stop/remove failed. ${done_count} retired. Investigate that container before resuming."
    log "Retired ${done_count} runner(s)."
    if [[ "${#pending[@]}" -gt 0 ]]; then
        warn "Still busy after ${ROLL_SKIP_RETRY_PASSES} retry pass(es), NOT retired: ${pending[*]}. Re-run --retire-surplus."
    fi
}

# ---------------------------------------------------------------------------
# Secondary-host stand-up (OMN-19895)
# ---------------------------------------------------------------------------
# Every other mode is written against the PRIMARY host's compose file: the
# default path force-recreates its whole project and installs crons for it,
# --rolling and --retire-surplus enumerate its general pool, --add validates
# against it. Before this function a non-primary --host fell into those paths
# with only the prefix and count re-pointed, so the .101, .105, .200 and .202
# runners were each stood up by a hand-typed compose call on the host. This is
# the fleet path for them.

# Commands for a non-primary host run with the docker CLI's usual install
# locations on PATH: a macOS host's non-interactive ssh shell has neither.
#
# And, when the host provides one, with a docker CLI config of its own. On a
# Docker Desktop host the operator's ~/.docker/config.json names the `desktop`
# credential store, which lives in the login keychain, and a non-interactive
# ssh session may not open the keychain: every build and compose call then
# fails "error getting credentials" before it reaches the daemon (measured on
# .200, 2026-09-28). The fleet pulls public images only, so the host keeps a
# config at ~/.omnibase/runners/docker-cli/config.json with no credential
# store and cliPluginsExtraDirs naming Docker Desktop's plugin directory. It
# must also carry one placeholder `auths` entry: a config with no auth entry at
# all makes the CLI auto-detect a keychain store again on macOS. The .200 copy:
#   {"auths": {"fleet-no-credential-store.invalid": {}},
#    "cliPluginsExtraDirs": ["<home>/.docker/cli-plugins"]}
# The operator's own config is not touched.
SECONDARY_PATH_PREAMBLE='export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"; if [ -f "$HOME/.omnibase/runners/docker-cli/config.json" ]; then export DOCKER_CONFIG="$HOME/.omnibase/runners/docker-cli"; fi;'

secondary_ssh() {
    if "${DRY_RUN}"; then
        log "[DRY RUN] ssh ${RUNNER_HOST}: $1"
        return 0
    fi
    # stdin from /dev/null: the per-runner loop below reads its targets from a
    # here-string, and an ssh that inherits stdin swallows every line after the
    # first (the first 16-runner run on .202 created one runner and waited on 15).
    ssh "${RUNNER_HOST}" "${SECONDARY_PATH_PREAMBLE} ${REMOTE_STORE_ENV}${RUNNER_MEM_ENV-}$1" </dev/null
}

secondary_target_names() {
    local count="${RUNNER_COUNT}" i
    if [[ "${ROLL_LIMIT}" -gt 0 && "${ROLL_LIMIT}" -lt "${count}" ]]; then
        count="${ROLL_LIMIT}"
    fi
    for i in $(seq 1 "${count}"); do
        echo "${RUNNER_NAME_PREFIX}${EPHEMERAL_INFIX}-${i}"
    done
}

# OMN-19998: dispatch preparation through the contract-backed effect.
ensure_runner_tmp_dirs() {
    jq -n --arg host "${RUNNER_HOST}" --arg host_dir "${RUNNER_HOST_DIR}" --arg compose_file "${REPO_ROOT}/${COMPOSE_FILE}" --arg prefix "${RUNNER_NAME_PREFIX}${EPHEMERAL_INFIX}" --argjson count "${RUNNER_COUNT}" --argjson dry_run "${DRY_RUN}" --argjson secondary "${SECONDARY_HOST}" --arg fleet_config "${RUNNER_FLEET_CONFIG}" --arg clone_root "${OMNI_HOME:-}" --arg lab_host_table_projection "${RUNNER_LAB_HOST_TABLE_PROJECTION:-}" --arg MQ_RUNNER_GROUP "${MQ_RUNNER_GROUP:-}" --arg GITHUB_ORG_URL "${GITHUB_ORG_URL:-}" --arg org "${RUNNER_ORG}" --argjson artifacts_only "${ARTIFACTS_ONLY}" '$ARGS.named | .group_check = (.artifacts_only | not) | del(.artifacts_only) | {forwarded_environment: ({MQ_RUNNER_GROUP, GITHUB_ORG_URL} | with_entries(select(.value != "")))} + del(.MQ_RUNNER_GROUP, .GITHUB_ORG_URL) | with_entries(select(.value != ""))' | uv run --frozen --project "${REPO_ROOT}" python -c 'from omnibase_infra.cli.cli_node import run_node_by_name; run_node_by_name()' node_deploy_runners --contract "${REPO_ROOT}/src/omnibase_infra/nodes/node_deploy_runners/contract.yaml" --input /dev/stdin --backend event_bus=inmemory --state-root "${ONEX_STATE_DIR:-${REPO_ROOT}/.onex_state}/runner-tmp"
}

# One registry read, then "<name> <status>" per target name ("unknown" when the
# registry has no runner of that name). One read per poll rather than one per
# runner: a 16-runner wait at one read per runner per 10s is ~100 reads a
# minute against the operator's shared GitHub quota.
secondary_registry_states() {
    local names_json
    names_json=$(secondary_target_names | jq -R . | jq -s .)
    gh api --paginate "/orgs/${RUNNER_ORG}/actions/runners?per_page=100" 2>/dev/null |
        jq -rs --argjson names "${names_json}" '
          ([.[].runners[]] | map({(.name): .status}) | add // {}) as $by
          | $names[] | "\(.) \($by[.] // "unknown")"
        '
}

# Called plainly from main, never under `||` or `if`: bash suspends errexit for
# a whole function body in that position, which is how a failed image build
# on .200 was followed by a token mint and a compose call (2026-09-28). Every
# failure in here exits through errexit or through err.
secondary_deploy() {
    log "=== Secondary-host stand-up: ${RUNNER_NAME_PREFIX} on ${RUNNER_HOST} ==="
    local token_vars
    token_vars=$(relabel_token_vars)
    [[ -n "${token_vars}" ]] || err "${COMPOSE_FILE} reads no RUNNER_TOKEN variable; refusing to create runners that cannot register."

    local names
    names=$(secondary_target_names)
    log "Targets: $(echo ${names})"

    rsync_artifacts
    if ! "${DRY_RUN}"; then
        rsync -av --checksum "${REPO_ROOT}/${COMPOSE_FILE}" "${RUNNER_HOST}:${RUNNER_HOST_DIR}/docker/"
        if [[ -n "${POOL_SLICE_SOURCE}" ]]; then
            ssh "${RUNNER_HOST}" "mkdir -p ${RUNNER_HOST_DIR}/docker/runners/systemd/pools/${RUNNER_NAME_PREFIX}"
            rsync -av --checksum "${POOL_SLICE_SOURCE}" \
                "${RUNNER_HOST}:${RUNNER_HOST_DIR}/docker/runners/systemd/pools/${RUNNER_NAME_PREFIX}/"
        fi
    else
        log "[DRY RUN] rsync ${COMPOSE_FILE}${POOL_SLICE_SOURCE:+ and ${POOL_SLICE_SOURCE#${REPO_ROOT}/}} -> ${RUNNER_HOST}:${RUNNER_HOST_DIR}/"
    fi

    ensure_runner_tmp_dirs

    if ! "${SKIP_BUILD}"; then
        secondary_ssh "set -euo pipefail; cd ${RUNNER_HOST_DIR} && bash scripts/ci/build_runner_image.sh --tag ${RUNNER_BUILD_TAG}"
    fi

    install_runner_slice

    local compose_cmd="docker compose -p ${RUNNER_NAME_PREFIX}${EPHEMERAL_INFIX} -f ${RUNNER_HOST_DIR}/${COMPOSE_FILE}"

    # The preparation effect already rendered the host variable contract.
    local states
    if "${DRY_RUN}"; then
        states=$(printf '%s unknown\n' ${names})
    else
        states=$(secondary_registry_states) || err "could not read the org runner registry"
        [[ -n "${states}" ]] || err "the org runner registry read came back empty; refusing to decide what to create"
    fi

    local reg_handle exports="" v
    # OMN-19998: a token file is the operator-minted token, never one minted here; it reaches the host on ssh stdin (an empty one is refused there).
    if "${DRY_RUN}"; then reg_handle="dry-run-handle"
    elif [[ -n "${TOKEN_FILE}" ]]; then reg_handle=$(tr -d '[:space:]' < "${TOKEN_FILE}")
    else reg_handle="$(fetch_registration_token)"; fi
    for v in ${token_vars}; do
        exports="${exports} ${v}=\"\${handle}\"; export ${v};"
    done

    # An ONLINE runner is not handed to compose at all. `up -d` without
    # --force-recreate still recreates a container whose rendered config
    # changed, and the freshly minted token is part of the rendered env, so
    # every call carries a changed config: on 2026-09-28 a "converge" of the
    # online omnipc2-ci-runner-1 recreated it, which would have killed any job
    # it was running. A registered, online runner needs nothing from this path.
    local name status flags
    while read -r name status; do
        [[ -n "${name}" ]] || continue
        if [[ "${status}" == "online" ]]; then
            log "  ${name} is registered and online -- left untouched."
            continue
        fi
        log "  ${name} is ${status} -- creating it so it registers with a fresh token."
        flags="--no-deps --force-recreate"
        # stdin carries the token, so the here-string loop's own stdin is not
        # inherited by this ssh (see secondary_ssh for why that matters).
        ssh_token_stdin "${reg_handle}" "
            set -euo pipefail
            handle=\$(cat)
            if [ -z \"\${handle}\" ]; then echo '[deploy-runners] no registration token arrived on stdin' >&2; exit 64; fi
            ${exports}
            ${compose_cmd} up -d ${flags} ${COMPOSE_SERVICE_PREFIX}-${name##*-}
        " "${SECONDARY_PATH_PREAMBLE} " || err "compose up failed for ${name} on ${RUNNER_HOST}"
    done <<< "${states}"

    if "${DRY_RUN}"; then
        log "[DRY RUN] would wait for $(echo ${names}) to read online."
        return 0
    fi
    local elapsed=0 pending
    while true; do
        pending=$(secondary_registry_states | awk '$2 != "online" {print $1}')
        [[ -z "${EPHEMERAL_INFIX}" || -z "${pending}" ]] || pending=$({ secondary_ssh "for n in $(echo ${pending}); do echo \$n \$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' \$n) \$(docker logs \$n 2>&1 | grep -cF '[entrypoint] Ephemeral runner finished (exit 0)'); done" || true; } | uv run --frozen --project "${REPO_ROOT}" python -m omnibase_infra.nodes.node_deploy_runners.runtime_runner_ephemeral_completion ${pending})
        if [[ -z "${pending}" ]]; then
            log "All targeted ${RUNNER_NAME_PREFIX} runners are online or finished (~${elapsed}s)."
            return 0
        fi
        if [[ "${elapsed}" -ge "${POLL_MAX_SECONDS}" ]]; then
            err "Not online after ${POLL_MAX_SECONDS}s: $(echo ${pending}). Check \`docker logs\` on ${RUNNER_HOST}."
        fi
        sleep "${POLL_INTERVAL_SECONDS}"
        elapsed=$((elapsed + POLL_INTERVAL_SECONDS))
    done
}

# ---------------------------------------------------------------------------
# Drain-then-relabel roll (OMN-19998)
# ---------------------------------------------------------------------------
# WHY A FIFTH MODE. The opt-in label omnibase-ci-multiarch is rendered into the
# amd64 pools' compose files, but a label reaches a LIVE runner only through a
# re-registration, and no existing path does that for an online runner:
# --rolling is written against the primary compose file and reads busy through
# the org registry (a cached registry read made every runner read "busy or
# unknown", so a roll touched 0 of 10), and the secondary stand-up path never
# touches an online runner at all, by design. This mode drains each runner on
# the container's own signal, re-registers it, and reads the pool back, on the
# primary host and on any --host/--pool.
#
# ONE RUNNER AT A TIME: the pool never drops by more than one. A runner busy on
# this pass is revisited, not waited on, so one long job does not hold up the
# rest; the roll ends when every target is done or RELABEL_DRAIN_TIMEOUT_SECONDS
# have passed. A runner that does not come back healthy HALTS the roll.
#
# REGISTRY READS ARE SCARCE. Idleness is judged from the container
# (docker inspect + docker top), never from the registry, so a drain poll costs
# no API quota. The registry is read uncached once before the roll and a few
# times after it; every read is counted against RELABEL_API_READ_BUDGET.
#
# THE TOKEN never touches argv, a file or a log: a supplied token is read from
# DEPLOY_RUNNER_TOKEN / --token-file, otherwise one is minted just before each
# runner's recreate, and either way it reaches the host on ssh stdin.
RELABEL_API_READ_BUDGET="${RELABEL_API_READ_BUDGET:-10}"
RELABEL_API_READS=0
RELABEL_DRAIN_INTERVAL_SECONDS="${RELABEL_DRAIN_INTERVAL_SECONDS:-5}"
RELABEL_READBACK_POLLS="${RELABEL_READBACK_POLLS:-4}"
RELABEL_READBACK_INTERVAL_SECONDS="${RELABEL_READBACK_INTERVAL_SECONDS:-20}"
RELABEL_SNAPSHOT_FILE=""
RELABEL_PLAN_FILE=""

# Read-only remote probe. Runs for real under --dry-run, as --rolling's busy
# probes do: a dry run is how an operator sees which runners are executing jobs.
relabel_remote() {
    local preamble=""
    if "${SECONDARY_HOST}"; then
        preamble="${SECONDARY_PATH_PREAMBLE} "
    fi
    ssh "${RUNNER_HOST}" "${preamble}${REMOTE_STORE_ENV}${RUNNER_MEM_ENV-}$1" </dev/null
}

relabel_compose_cmd() {
    if "${SECONDARY_HOST}"; then
        echo "docker compose -p ${RUNNER_NAME_PREFIX} -f ${RUNNER_HOST_DIR}/${COMPOSE_FILE}"
    else
        # The primary file plus every override docker/compose-overrides.list
        # names (read on the host, the way runner-monitor.sh layers them), so a
        # recreate keeps a deliberate canary wiring instead of stripping it.
        local dir="${RUNNER_HOST_DIR}/docker"
        echo "docker compose -f ${dir}/docker-compose.runners.yml \$(grep -vE '^[[:space:]]*(#|\$)' ${dir}/compose-overrides.list 2>/dev/null | while read -r f; do case \"\$f\" in /*) p=\"\$f\" ;; *) p=\"${dir}/\$f\" ;; esac; [ -f \"\$p\" ] && printf -- '-f %s ' \"\$p\"; done)"
    fi
}

# The compose variables the file reads a registration token from.
relabel_token_vars() {
    if "${SECONDARY_HOST}"; then
        grep -oE 'RUNNER_TOKEN:[[:space:]]*\$\{[A-Z0-9_]+' "${REPO_ROOT}/${COMPOSE_FILE}" | sed -E 's/.*\$\{//' | sort -u
    else
        echo "RUNNER_TOKEN"
    fi
}

# The pool's runners in order, one per line. Never truncated by --limit: here
# --limit counts runners relabelled, not runners considered.
relabel_targets() {
    local i
    if "${SECONDARY_HOST}"; then
        for i in $(seq 1 "${RUNNER_COUNT}"); do
            echo "${RUNNER_NAME_PREFIX}-${i}"
        done
    else
        fleet_services
    fi
}

# One uncached, counted registry read into ${RELABEL_SNAPSHOT_FILE}:
#   <name> TAB <status> TAB <busy> TAB <custom labels, lowercase, comma-joined>
# Callers must not run this in a command substitution: the read counter lives
# in this shell.
relabel_registry_snapshot() {
    local page=1 body rows
    : > "${RELABEL_SNAPSHOT_FILE}"
    while true; do
        RELABEL_API_READS=$((RELABEL_API_READS + 1))
        if [[ "${RELABEL_API_READS}" -gt "${RELABEL_API_READ_BUDGET}" ]]; then
            warn "registry read budget (${RELABEL_API_READ_BUDGET}) exhausted; refusing another read."
            return 1
        fi
        body=$(gh api -H 'Cache-Control: no-cache' \
            "/orgs/${RUNNER_ORG}/actions/runners?per_page=100&page=${page}&nocache=$(date +%s)") || return 1
        rows=$(printf '%s' "${body}" | jq -r '
            .runners[] | [.name, .status, (.busy | tostring),
              ([.labels[] | select(.type == "custom") | .name | ascii_downcase] | join(","))] | @tsv') || return 1
        [[ -z "${rows}" ]] || printf '%s\n' "${rows}" >> "${RELABEL_SNAPSHOT_FILE}"
        [[ "$(printf '%s' "${body}" | jq '.runners | length')" -ge 100 ]] || break
        page=$((page + 1))
    done
}

# "<status> <labels>" for one runner from the last snapshot, or "absent -".
relabel_snapshot_row() {
    awk -F'\t' -v n="${1}" '$1 == n { print $2, ($4 == "" ? "-" : $4); found = 1; exit } END { if (!found) print "absent -" }' \
        "${RELABEL_SNAPSHOT_FILE}"
}

# Registered runners of this pool, by exact `<prefix>-<N>` name.
relabel_pool_count() {
    awk -F'\t' -v p="^${RUNNER_NAME_PREFIX}-[0-9]+$" '$1 ~ p { c++ } END { print c + 0 }' "${RELABEL_SNAPSHOT_FILE}"
}

# The RUNNER_LABELS the host's compose renders for one service, or nothing.
relabel_rendered_labels() {
    local name="${1}" v exports=""
    for v in $(relabel_token_vars); do
        exports="${exports} export ${v}=preflight;"
    done
    relabel_remote "${exports} $(relabel_compose_cmd) config ${COMPOSE_SERVICE_PREFIX}-${name##*-} 2>/dev/null" |
        awk -F': ' '/^[[:space:]]*RUNNER_LABELS:/ { gsub(/["[:space:]]/, "", $2); print tolower($2); exit }'
}

# The runner listener's own record of its last job: "Running job:" with no later
# "completed with result" means a job is in hand, even in the moment before its
# Runner.Worker process appears. Prints "busy" or "free"; shell text, so it can
# run on the host both as a probe and inside the stop sequence.
relabel_job_log_probe() {
    printf '%s' "case \"\$(docker logs --tail 200 ${1} 2>&1 | grep -E 'Running job:|completed with result' | tail -1 || true)\" in *'Running job:'*) echo busy ;; *) echo free ;; esac"
}

# Idle on the container's own evidence. 0 = idle; anything unreadable is NOT
# idle. A container that is not running cannot be mid-job.
relabel_container_idle() {
    local name="${1}" running workers joblog
    running=$(relabel_remote "docker inspect --format '{{.State.Running}}' ${name} 2>/dev/null") || running=""
    running="${running//[$'\r\n ']/}"
    [[ "${running}" == "false" ]] && return 0
    [[ "${running}" == "true" ]] || return 1
    workers=$(relabel_remote "if t=\$(docker top ${name} 2>/dev/null); then printf '%s\n' \"\$t\" | grep -c 'Runner.Worker' || true; else echo TOPFAIL; fi") || return 1
    workers="${workers//[$'\r\n ']/}"
    [[ "${workers}" == "0" ]] || return 1
    joblog=$(relabel_remote "$(relabel_job_log_probe "${name}")") || return 1
    joblog="${joblog//[$'\r\n ']/}"
    [[ "${joblog}" == "free" ]]
}

relabel_wait_healthy() {
    local name="${1}" elapsed=0 state
    # Read before the first sleep, so a runner that is already healthy costs
    # no wait; the loop still gives up after ROLL_ONLINE_MAX_SECONDS.
    while true; do
        state=$(relabel_remote "docker inspect --format '{{if .State.Health}}health:{{.State.Health.Status}}{{else}}state:{{.State.Status}}{{end}}' ${name} 2>/dev/null") || state=""
        state="${state//[$'\r\n ']/}"
        if [[ "${state}" == "health:healthy" || "${state}" == "state:running" ]]; then
            log "  ${name} is ${state#*:} again after ~${elapsed}s."
            return 0
        fi
        [[ "${elapsed}" -lt "${ROLL_ONLINE_MAX_SECONDS}" ]] || break
        sleep "${ROLL_ONLINE_INTERVAL_SECONDS}"
        elapsed=$((elapsed + ROLL_ONLINE_INTERVAL_SECONDS))
    done
    return 1
}

# Stop ${name}, then recreate it so it re-registers under the rendered labels.
# The idle check runs HERE, on the host, immediately before the stop, and the
# stop is a bare `docker stop` (a compose CLI start-up is seconds of window in
# which a saturated pool hands the runner a job), so almost nothing sits between
# "no job" and SIGTERM. Exit 42: a job worker is running;
# 43: idleness could not be read. Either leaves the runner untouched. The token
# arrives on stdin and is exported only inside the remote shell.
relabel_recreate() {
    local name="${1}" token="${2}" v exports=""
    for v in $(relabel_token_vars); do
        exports="${exports} ${v}=\"\${handle}\"; export ${v};"
    done
    local preamble=""
    ! "${SECONDARY_HOST}" || preamble="${SECONDARY_PATH_PREAMBLE} "
    local compose_cmd
    compose_cmd=$(relabel_compose_cmd)
    printf '%s' "${token}" | ssh "${RUNNER_HOST}" "${preamble}
        set -euo pipefail
        handle=\$(cat)
        ${exports}
        if [ \"\$(docker inspect --format '{{.State.Running}}' ${name} 2>/dev/null)\" = true ]; then
            top=\$(docker top ${name} 2>/dev/null) || exit 43
            if printf '%s\\n' \"\${top}\" | grep -q 'Runner.Worker'; then exit 42; fi
            if [ \"\$($(relabel_job_log_probe "${name}"))\" = busy ]; then exit 42; fi
        fi
        docker stop -t 30 ${name}
        ${compose_cmd} up -d --force-recreate --no-deps --no-build --pull never ${COMPOSE_SERVICE_PREFIX}-${name##*-}
    "
}

# The image a recreate would start, as the host's compose renders it for ${1}.
# A relabel never builds or pulls: if the tag is not on the host, the stop would
# succeed and the start would not, so this is checked before any runner is touched.
relabel_require_image() {
    local name="${1}" image v exports=""
    for v in $(relabel_token_vars); do
        exports="${exports} export ${v}=preflight;"
    done
    image=$(relabel_remote "${exports} $(relabel_compose_cmd) config ${COMPOSE_SERVICE_PREFIX}-${name##*-} 2>/dev/null" |
        awk '/^[[:space:]]*image:/ { print $2; exit }') || image=""
    [[ -n "${image}" ]] || err "could not read the image ${name} would start from the host's compose."
    relabel_remote "docker image inspect ${image} >/dev/null 2>&1" ||
        err "image ${image} is not present on ${RUNNER_HOST}: a recreate would stop ${name} and then fail to start it. A relabel never builds or pulls; restore the tag first (build via the stand-up path, or re-tag the image the live runners already run)."
}

# Everything that can be decided before a runner is touched. Returns 0 eligible
# (its rendered labels are kept for the roll), 3 refused, 4 already online with
# the label.
relabel_preflight() {
    local name="${1}" rendered row status labels want
    rendered=$(relabel_rendered_labels "${name}") || rendered=""
    row=$(relabel_snapshot_row "${name}")
    status="${row%% *}"
    labels="${row#* }"

    if [[ -z "${rendered}" ]]; then
        warn "  ${name}: could not render its compose config -- left untouched."
        return 3
    fi
    if [[ ",${rendered}," != *",${RELABEL_LABEL},"* ]]; then
        if "${DRY_RUN}"; then
            warn "  ${name}: the host's compose renders [${rendered}] without ${RELABEL_LABEL}; a real run syncs the compose file first."
            rendered="${rendered},${RELABEL_LABEL}"
        else
            warn "  ${name}: its compose renders [${rendered}], which lacks ${RELABEL_LABEL} -- left untouched (fix the compose file, e.g. an overlay pinning RUNNER_LABELS)."
            return 3
        fi
    fi
    if [[ "${status}" == "online" && ",${labels}," == *",${RELABEL_LABEL},"* ]]; then
        log "  ${name} is online and already carries ${RELABEL_LABEL}."
        return 4
    fi
    # Additive only: a re-registration must not drop a label a job may select on.
    if [[ "${labels}" != "-" ]]; then
        for want in ${labels//,/ }; do
            if [[ ",${rendered}," != *",${want},"* ]]; then
                warn "  ${name}: registered with ${want}, which its compose labels [${rendered}] would drop -- left untouched."
                return 3
            fi
        done
    fi
    printf '%s\t%s\t%s\n' "${name}" "${status}" "${rendered}" >> "${RELABEL_PLAN_FILE}"
    return 0
}

# Returns 0 relabelled (or, under --dry-run, would be), 2 busy this pass, 1 failed (HALT).
relabel_one_runner() {
    local name="${1}" supplied_token="${2}" status rendered rc=0
    IFS=$'\t' read -r _ status rendered < <(awk -F'\t' -v n="${name}" '$1 == n' "${RELABEL_PLAN_FILE}")

    relabel_container_idle "${name}" || return 2
    if "${DRY_RUN}"; then
        log "[DRY RUN] ${name} (${status}) is idle: would stop it and recreate it with labels [${rendered}] and a registration token."
        return 0
    fi

    local token="${supplied_token}"
    if [[ -z "${token}" ]]; then
        token=$(fetch_registration_token) || return 1
    fi
    log "  Relabelling ${name} (${status}) -> [${rendered}] ..."
    relabel_recreate "${name}" "${token}" || rc=$?
    case "${rc}" in
        0) ;;
        42|43) log "  ${name} took a job (or its state is unreadable) -- left running, revisited later."; return 2 ;;
        *) return 1 ;;
    esac
    relabel_wait_healthy "${name}" || return 1
    return 0
}

# Sync ONLY the compose declarations that carry the label set. The full artifact
# sync (rsync_artifacts) would also replace the entrypoint, healthcheck and
# monitor that the runner containers bind-mount, and a host whose image is older
# than those scripts would then recreate runners onto a newer entrypoint than
# the image they run. A relabel changes the registration and nothing else.
relabel_sync_compose() {
    local files=() dir="${RUNNER_HOST_DIR}/docker"
    if "${SECONDARY_HOST}"; then
        files=("${REPO_ROOT}/${COMPOSE_FILE}")
    else
        files=("${REPO_ROOT}/docker/docker-compose.runners.yml"
               "${REPO_ROOT}/docker/docker-compose.model-review-canary.yml"
               "${REPO_ROOT}/docker/compose-overrides.list")
    fi
    log "Syncing the compose declarations only (${#files[@]} file(s)) -> ${RUNNER_HOST}:${dir}/"
    if "${DRY_RUN}"; then
        log "[DRY RUN] rsync skipped; the host's rendered labels below are its pre-sync copy."
        return 0
    fi
    relabel_remote "mkdir -p ${dir}"
    rsync -av --checksum "${files[@]}" "${RUNNER_HOST}:${dir}/"
}

relabel_roll() {
    log "=== Drain-then-relabel roll: ${RUNNER_NAME_PREFIX} on ${RUNNER_HOST}, adding ${RELABEL_LABEL} ==="
    [[ "${RELABEL_LABEL}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || err "--relabel label '${RELABEL_LABEL}' is not a plain label name."
    [[ "${RELABEL_DRAIN_TIMEOUT_SECONDS}" =~ ^[0-9]+$ ]] || err "--drain-timeout must be a whole number of seconds."
    [[ "${ROLL_LIMIT}" =~ ^[0-9]+$ ]] || err "--limit must be a whole number."

    local supplied_token="${DEPLOY_RUNNER_TOKEN:-}"
    if [[ -n "${TOKEN_FILE}" ]]; then
        supplied_token=$(<"${TOKEN_FILE}") || err "Cannot read --token-file=${TOKEN_FILE}."
    fi
    supplied_token="${supplied_token//[[:space:]]/}"

    local targets=() name listed
    listed=$(relabel_targets)
    while IFS= read -r name; do
        [[ -n "${name}" ]] || continue
        targets+=("${name}")
    done <<< "${listed}"
    if [[ -n "${ROLL_ONLY}" ]]; then
        local found=false
        for name in "${targets[@]}"; do
            [[ "${name}" == "${ROLL_ONLY}" ]] && found=true
        done
        "${found}" || err "--only=${ROLL_ONLY} is not a runner of ${RUNNER_NAME_PREFIX} on ${RUNNER_HOST}."
        targets=("${ROLL_ONLY}")
    fi
    local total="${#targets[@]}"
    log "Targets (${total}): ${targets[*]}"

    relabel_sync_compose
    ensure_runner_tmp_dirs

    RELABEL_SNAPSHOT_FILE=$(mktemp)
    RELABEL_PLAN_FILE=$(mktemp)
    trap 'rm -f "${RELABEL_SNAPSHOT_FILE}" "${RELABEL_PLAN_FILE}"' EXIT
    relabel_registry_snapshot || err "could not read the org runner registry."
    local count_before
    count_before=$(relabel_pool_count)
    log "Registry before: ${count_before} ${RUNNER_NAME_PREFIX}-N runner(s) registered, ${total} targeted."
    [[ "${count_before}" -ge 1 ]] || err "no ${RUNNER_NAME_PREFIX}-N runner is registered; this mode re-registers online runners and never stands one up."

    local pending=() refused=() verify=() converged=0 rc
    for name in "${targets[@]}"; do
        rc=0
        relabel_preflight "${name}" || rc=$?
        case "${rc}" in
            0) pending+=("${name}") ;;
            4) converged=$((converged + 1)); verify+=("${name}") ;;
            *) refused+=("${name}") ;;
        esac
    done

    [[ "${#pending[@]}" -eq 0 ]] || relabel_require_image "${pending[0]}"

    local deadline=$(( $(date +%s) + RELABEL_DRAIN_TIMEOUT_SECONDS ))
    local done_count=0 failed="" next progressed
    while [[ "${#pending[@]}" -gt 0 ]]; do
        next=()
        progressed=false
        for name in "${pending[@]}"; do
            rc=0
            relabel_one_runner "${name}" "${supplied_token}" || rc=$?
            case "${rc}" in
                0) done_count=$((done_count + 1)); progressed=true; verify+=("${name}")
                   log "  [${done_count}/${total}] ${name} done."
                   if [[ "${ROLL_LIMIT}" -gt 0 && "${done_count}" -ge "${ROLL_LIMIT}" ]]; then
                       log "Reached --limit=${ROLL_LIMIT}; stopping. The rest keep their current registration."
                       next=(); break
                   fi ;;
                2) next+=("${name}") ;;
                *) failed="${name}"; break ;;
            esac
        done
        [[ -z "${failed}" ]] || break
        pending=(${next[@]+"${next[@]}"})
        [[ "${#pending[@]}" -gt 0 ]] || break
        # A dry run reports who is busy now; it does not wait for them.
        "${DRY_RUN}" && break
        if [[ "$(date +%s)" -ge "${deadline}" ]]; then
            warn "Drain timeout (${RELABEL_DRAIN_TIMEOUT_SECONDS}s) reached; still busy: ${pending[*]}"
            break
        fi
        "${progressed}" || sleep "${RELABEL_DRAIN_INTERVAL_SECONDS}"
    done

    if [[ -n "${failed}" ]]; then
        err "HALTED at ${failed}: it did not come back healthy within ${ROLL_ONLINE_MAX_SECONDS}s (or its recreate failed). ${done_count}/${total} relabelled; the rest are untouched. Investigate that container before resuming -- do NOT retry blindly."
    fi

    if "${DRY_RUN}"; then
        log "[DRY RUN] ${done_count} runner(s) idle and relabellable now, ${converged} already labelled, ${#refused[@]} refused, ${#pending[@]} busy; registry reads used: ${RELABEL_API_READS}/${RELABEL_API_READ_BUDGET}."
        return 0
    fi

    # Readback: the registry is the judge, polled a bounded number of times.
    local poll=0 ok=false count_after="" bad row
    while [[ "${poll}" -lt "${RELABEL_READBACK_POLLS}" ]]; do
        poll=$((poll + 1))
        sleep "${RELABEL_READBACK_INTERVAL_SECONDS}"
        relabel_registry_snapshot || break
        count_after=$(relabel_pool_count)
        bad=""
        for name in ${verify[@]+"${verify[@]}"}; do
            row=$(relabel_snapshot_row "${name}")
            if [[ "${row%% *}" != "online" || ",${row#* }," != *",${RELABEL_LABEL},"* ]]; then
                bad="${bad} ${name}"
            fi
        done
        if [[ -z "${bad}" && "${count_after}" -eq "${count_before}" ]]; then
            ok=true
            break
        fi
        log "  readback ${poll}/${RELABEL_READBACK_POLLS}: count ${count_before}->${count_after}, not yet online with the label:${bad:- none}"
    done
    log "RELABEL-READBACK pool=${RUNNER_NAME_PREFIX} host=${RUNNER_HOST} label=${RELABEL_LABEL} count_before=${count_before} count_after=${count_after:-unread} relabelled=${done_count} already=${converged} refused=${#refused[@]} busy=${#pending[@]} reads=${RELABEL_API_READS}/${RELABEL_API_READ_BUDGET}"
    "${ok}" || err "readback did not confirm the pool: every touched runner must read online with ${RELABEL_LABEL} and the registered count must equal ${count_before}."
    [[ "${#refused[@]}" -eq 0 && "${#pending[@]}" -eq 0 ]] || warn "Not relabelled -- refused: ${refused[*]-none}; still busy: ${pending[*]-none}. Re-run with --relabel to converge them."
}

main() {
    log "Starting deploy-runners.sh (dry_run=${DRY_RUN}, skip_build=${SKIP_BUILD}, soft=${SOFT_DEPLOY}, rolling=${ROLLING_DEPLOY}, retire_surplus=${RETIRE_SURPLUS}, add=${ADD_SERVICES:-<none>})"
    log "Target host: ${RUNNER_HOST} | Org: ${RUNNER_ORG} | Group: ${RUNNER_GROUP} | Runner count: ${RUNNER_COUNT} | Compose file: ${COMPOSE_FILE}"

    if "${DRY_RUN}"; then log "[DRY RUN MODE] No remote commands will be executed."; fi

    if "${INSTALL_CRONS}"; then ! "${SECONDARY_HOST}" || err "--install-crons runs on the primary host: the crons are local to it."; install_host_artifact_freshness_cron; return 0; fi

    if "${RETIRE_POOL}"; then
        "${SECONDARY_HOST}" && ! "${ROLLING_DEPLOY}" && ! "${RELABEL_ROLL}" && ! "${SOFT_DEPLOY}" && ! "${RETIRE_SURPLUS}" && ! "${ARTIFACTS_ONLY}" && [[ -z "${ADD_SERVICES}" ]] || err "--retire-pool needs --host (a non-primary registry host) and is exclusive with every other deploy mode."
        jq -n --arg host "${RUNNER_HOST}" --arg prefix "${RUNNER_NAME_PREFIX}" --arg fleet_config "${RUNNER_FLEET_CONFIG}" --arg only "${ROLL_ONLY}" --arg limit "${ROLL_LIMIT}" --argjson dry_run "${DRY_RUN}" '$ARGS.named | .limit |= tonumber' | uv run --frozen --project "${REPO_ROOT}" python -c 'from omnibase_infra.cli.cli_node import run_node_by_name; run_node_by_name()' node_runner_pool_retire --contract "${REPO_ROOT}/src/omnibase_infra/nodes/node_runner_pool_retire/contract.yaml" --input /dev/stdin --backend event_bus=inmemory --timeout 9600 --state-root "${ONEX_STATE_DIR:-${REPO_ROOT}/.onex_state}/runner-pool-retire"
        return
    fi

    if "${SECONDARY_HOST}" && "${ROLLING_DEPLOY}"; then
        if "${RELABEL_ROLL}" || "${SOFT_DEPLOY}" || "${RETIRE_SURPLUS}" || "${ARTIFACTS_ONLY}" || [[ -n "${ADD_SERVICES}" ]]; then err "Secondary --rolling is mutually exclusive with every other deploy mode."; fi
        # OMN-26105: no --token-file is allowed. The roll then recreates only runners whose credential volume holds a
        # cached registration and refuses any other naming --token-file (HandlerRunnerImageRoll).
        [[ -z "${TOKEN_FILE}" ]] || SECONDARY_HOST=false ensure_runner_tmp_dirs >&2 || err "runner group check refused; no runner was registered."
        jq -n --arg host "${RUNNER_HOST}" --arg prefix "${RUNNER_NAME_PREFIX}" --arg repo_root "${REPO_ROOT}" --arg fleet_config "${RUNNER_FLEET_CONFIG}" --arg token_path "${TOKEN_FILE}" --arg only "${ROLL_ONLY}" --arg limit "${ROLL_LIMIT}" --arg lab_host_table_projection "${RUNNER_LAB_HOST_TABLE_PROJECTION:-}" --arg registry_snapshot "${RUNNER_REGISTRY_SNAPSHOT:-}" --arg drain_wait_seconds "${ROLL_DRAIN_WAIT_SECONDS:-0}" --argjson running_count "${RUNNER_COUNT}" --argjson dry_run "${DRY_RUN}" --argjson skip_build "${SKIP_BUILD}" '$ARGS.named | .limit |= tonumber | .drain_wait_seconds |= tonumber | if .token_path == "" then del(.token_path) else . end' |
            uv run --frozen --project "${REPO_ROOT}" python -c 'from omnibase_infra.cli.cli_node import run_node_by_name; run_node_by_name()' node_runner_image_roll --contract "${REPO_ROOT}/src/omnibase_infra/nodes/node_runner_image_roll/contract.yaml" --input /dev/stdin --backend event_bus=inmemory --timeout 9600 --state-root "${ONEX_STATE_DIR:-${REPO_ROOT}/.onex_state}/runner-image-roll"
        return
    fi

    # OMN-24239: the preparation runs as a plain call inside the branch, never in a `||` or `if` condition (errexit would be suspended).
    if "${ARTIFACTS_ONLY}"; then rsync_artifacts; if "${SECONDARY_HOST}"; then ensure_runner_tmp_dirs; fi; return 0; fi

    if "${RELABEL_ROLL}"; then
        if "${SOFT_DEPLOY}" || "${ROLLING_DEPLOY}" || "${RETIRE_SURPLUS}" || [[ -n "${ADD_SERVICES}" ]]; then
            err "--relabel is mutually exclusive with --soft, --rolling, --retire-surplus and --add: it re-registers the pool's ONLINE runners one at a time and never creates, retires or rewrites one."
        fi
        relabel_roll
        log "=== deploy-runners.sh complete (relabel ${RELABEL_LABEL}: ${RUNNER_NAME_PREFIX} on ${RUNNER_HOST}) ==="
        return 0
    fi

    if "${SECONDARY_HOST}"; then
        if "${SOFT_DEPLOY}" || "${RETIRE_SURPLUS}" || [[ -n "${ADD_SERVICES}" ]]; then
            err "--soft, --retire-surplus and --add require the primary host."
        fi
        secondary_deploy
        log "=== deploy-runners.sh complete (${RUNNER_NAME_PREFIX} on ${RUNNER_HOST}) ==="
        return 0
    fi

    if "${RETIRE_SURPLUS}"; then
        if "${SOFT_DEPLOY}" || "${ROLLING_DEPLOY}" || [[ -n "${ADD_SERVICES}" ]]; then
            err "--retire-surplus is mutually exclusive with --soft, --rolling and --add: it only removes containers above expected_count and never creates one."
        fi
        retire_surplus
        print_stale_runner_report
        log "=== deploy-runners.sh complete (retire-surplus) ==="
        return 0
    fi

    # OMN-28190: before add, rolling or a full deploy registers a runner; add and rolling refuse a missing token themselves.
    "${SOFT_DEPLOY}" || "${DRY_RUN}" || { [[ -z "${TOKEN_FILE}${DEPLOY_RUNNER_TOKEN:-}" ]] && { "${ROLLING_DEPLOY}" || [[ -n "${ADD_SERVICES}" ]]; }; } || ensure_runner_tmp_dirs >&2 || err "runner group check refused; no runner was registered."

    if "${SOFT_DEPLOY}" && "${ROLLING_DEPLOY}"; then
        err "--soft and --rolling are mutually exclusive: --soft never recreates a container, so it cannot carry a container-env change, which is the only reason to roll."
    fi

    if [[ -n "${ADD_SERVICES}" ]]; then
        # OMN-18408. Refused in combination rather than resolved by precedence:
        # each of the three is a different answer to "what happens to the
        # containers already running", and silently picking one is how an
        # operator gets a fleet roll they did not ask for.
        if "${SOFT_DEPLOY}" || "${ROLLING_DEPLOY}"; then
            err "--add is mutually exclusive with --soft and --rolling: --add creates or converges named non-pool services additively, --soft rewrites entrypoints in every running container, and --rolling recreates general-pool runners one at a time."
        fi
        add_services_deploy || err "Additive deploy of '${ADD_SERVICES}' did not come online. Check container logs on ${RUNNER_HOST}."
        log "=== deploy-runners.sh complete (added: ${ADD_SERVICES}) ==="
        return 0
    fi

    if "${ROLLING_DEPLOY}"; then
        rolling_deploy
    elif "${SOFT_DEPLOY}"; then
        soft_deploy
        poll_runners_online || warn "Not all runners came online. Check logs on ${RUNNER_HOST}."
    else
        deploy_with_retry
    fi

    print_stale_runner_report

    log "=== deploy-runners.sh complete ==="
}

main "$@"
