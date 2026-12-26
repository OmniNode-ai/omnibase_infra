#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# disk-watermark-check.sh — Disk-usage watermark alert ratchet (OMN-13008, OMN-13229).
#
# WHY: the 2026-06-11 outage had NO pre-detonation alert — /data silently filled
# until all three lanes crashed. This is the "pages before it detonates" fix.
# OMN-13229 extends this to the Mac Data volume (/System/Volumes/Data) which was
# at 91% on 2026-06-18. `df /` on macOS reports the sealed system snapshot and
# is misleading — always pass --mount /System/Volumes/Data on the Mac.
#
# Behavior (df on the target mount):
#   free_gb <  crit_free_gb (50): emit severity=critical, exit 20. THIS IS THE ONLY
#                       HALT. Admission is an absolute question -- does the next
#                       unit of work fit -- so the halt criterion is free space.
#   free_gb <  warn_free_gb (100): emit severity=warning, exit 10.
#   used_pct >= warn_pct (85): emit severity=warning, exit 10. The percentage is a
#                       SECONDARY signal only and can never, on its own, produce
#                       the critical exit code.
#   inode_used_pct >= warn_pct (85): emit severity=warning, exit 10 (OMN-17427).
#                       A filesystem out of inodes fails every write with ENOSPC
#                       while `df -h` looks healthy: on 2026-10-21 a lab host's
#                       CI runner scratch disk read 77% of bytes and 100% of inodes,
#                       every runner job that wrote a temp file failed, and
#                       nothing alarmed. The same declared warn_pct applies.
#                       Unreadable inode use (a df without -i) is logged and
#                       skipped; bytes still decide.
#   otherwise         : no-op (exit 0, quiet).
#
# WHY THE PERCENTAGE IS NOT THE HALT (OMN-17872). Until 2026-09-04 this script
# halted on percent-used alone -- a warning line at 85% and a critical line at
# 90% -- while AVAIL_KB was measured and then ignored. On the 3.6 TiB Mac Data volume that called 87 GiB
# free "critical" and stopped a lane at 2026-09-04T00:52:44Z, and still read
# critical at 276 GiB free. Percent-used is a ratio; ten points on a 3.6 TiB
# volume are 360 GB, two orders of magnitude more than any single lane needs.
# The runner-side gate (docker/runners/runner-job-started.sh, OMN-16363) already
# used an absolute floor; this is the repo-side guard converted to match.
#
# THRESHOLDS ARE NOT ENVIRONMENT-CONFIGURABLE. All three numbers, and the
# measurements they were derived from, are declared in the guard's own config,
# scripts/disk-watermark-thresholds.json, and read fail-fast at startup (Rule 8:
# a missing or malformed declaration aborts, it never falls back to a default).
#
# The bus is the transport (ONEX doctrine): this script publishes the typed event
# and does not itself talk to Linear. Ticket creation is the consumer's job, which
# keeps a single auto-ticket authority (the sweep) instead of a second one here.
#
# Publish path (in preference order):
#   1. rpk topic produce (present on .201 Redpanda hosts)
#   2. curl POST to ONEX_BUS_PUBLISH_URL (thin-publish over HTTP; used on the Mac)
#   3. Log-only if neither is available (event is durable in the log for replay)
# ONEX_BUS_PUBLISH_URL must be the full endpoint URL from the contract (Rule 6 / Rule 8):
#   shape: http://<publish host>:<port>/api/events
# The Docker dev runtime's endpoint is removed; the dev projection API now answers on the lab Kubernetes Service
# address the operator's settings carry (OMN-28088, parent OMN-24239).
# Never hardcode LAN IPs in source; the operator exports ONEX_BUS_PUBLISH_URL.
#
# EVERY PUBLISH STEP IS TIME-LIMITED (OMN-26097). A publish still running after
# PUBLISH_TIME_LIMIT_S is stopped, logged and treated as a failed publish. rpk has
# no limit of its own, so it runs only under `timeout` (or `gtimeout`); a host with
# neither cannot publish through rpk, and logs the failed publish. curl also carries
# --max-time. The broker login is passed by reference by onex-disk-gc.service.
#
# Usage:
#   ./scripts/disk-watermark-check.sh                                       # check /data (.201)
#   ./scripts/disk-watermark-check.sh --mount /System/Volumes/Data          # Mac Data volume
#   ./scripts/disk-watermark-check.sh --dry-run                             # print event, no publish
#   ./scripts/disk-watermark-check.sh --mount /scratch --mount-optional     # quiet no-op where absent
#
# --mount-optional (OMN-17427): when the named filesystem is not mounted on this host,
# exit 0 quietly instead of falling back to /. One hourly unit then checks
# /scratch (the CI runner scratch disk where a host has one) on every host without a second alarm
# on / where there is no /scratch.
#
# There is deliberately no --warn/--crit flag: a threshold an operator can retype
# per invocation is not a declared threshold. Edit the JSON, in a reviewed commit.
#
# Exit codes: 0 ok (under every threshold, published, or quiet --mount-optional
#             when the path is not a mount point), 10 warn breached,
#             20 crit breached (free space below the floor), 2 bad args, an
#             unreadable threshold declaration, or df cannot read or parse the
#             target (including a mounted --mount-optional filesystem that df
#             cannot read, which never falls back to /). (Non-zero breach codes
#             let the timer surface state in `systemctl --user status`.)
#
# Runs on .201 via deploy/disk-gc.timer (shares the GC timer). Log: ~/.local/log/onex/disk-watermark.log
# Runs on Mac via the reaper daemon (T4/OMN-13228) or operator invocation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MOUNT="/data"
DRY_RUN=false
MOUNT_OPTIONAL=false
TOPIC="onex.evt.infra.disk-watermark.v1"
THRESHOLDS_FILE="${SCRIPT_DIR}/disk-watermark-thresholds.json"
LOG_FILE="${HOME}/.local/log/onex/disk-watermark.log"
HOSTNAME_TAG="$(hostname -s 2>/dev/null || echo unknown)"
# Declared limit for one publish attempt: TERM at the limit, KILL 5s later.
PUBLISH_TIME_LIMIT_S=30
TIMEOUT_BIN="$(command -v timeout || command -v gtimeout || true)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mount) MOUNT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=true; shift ;;
    --mount-optional) MOUNT_OPTIONAL=true; shift ;;
    --help|-h) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$LOG_FILE")"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [disk-watermark] $*" | tee -a "$LOG_FILE" >&2; }

# Thresholds come from the guard's own declaration, fail-fast (Rule 8). A missing
# or malformed file aborts with exit 2 -- it never falls back to a built-in
# default, because a silently-defaulted admission threshold is the failure this
# ticket exists to remove.
if ! THRESHOLDS_RAW="$(python3 "${SCRIPT_DIR}/disk_watermark_thresholds.py" "$THRESHOLDS_FILE" 2>&1)"; then
  log "ERROR: unusable threshold declaration ${THRESHOLDS_FILE}: ${THRESHOLDS_RAW}"
  exit 2
fi
read -r CRIT_FREE_GB WARN_FREE_GB WARN_PCT <<<"$THRESHOLDS_RAW"

# Resolve usage for the mount (fall back to / if MOUNT absent).
#
# `-k` IS LOAD-BEARING, NOT DECORATION. POSIX `df -P` alone reports 512-byte
# blocks on BSD/macOS and 1024-byte blocks on GNU/Linux, so the same command
# returns figures a factor of two apart on the two hosts this guard runs on.
# While the halt was a percentage that never mattered; now that free space IS
# the halt, a 2x unit error would admit at half the real floor. Measured on the
# Mac 2026-09-04: `df -P` avail 579152816 vs `df -Pk` avail 289576408 for the
# same 276 GiB. The runner-side gate already used `df -Pk`
# (docker/runners/runner-job-started.sh:697); this matches it.
target="$MOUNT"
if [[ "$MOUNT_OPTIONAL" == true ]] && ! python3 -c 'import os, sys; sys.exit(0 if os.path.ismount(sys.argv[1]) else 1)' "$MOUNT"; then
  log "mount=$MOUNT not present on this host (--mount-optional) -- quiet"
  exit 0
fi
if ! df -Pk "$target" >/dev/null 2>&1; then
  if [[ "$MOUNT_OPTIONAL" == true ]]; then
    log "ERROR: could not read mounted filesystem $target (--mount-optional)"
    exit 2
  fi
  target="/"
fi
read -r USED_PCT AVAIL_KB <<<"$(df -Pk "$target" | awk 'NR==2 {gsub(/%/,"",$5); print $5, $4}')"

if ! [[ "$USED_PCT" =~ ^[0-9]+$ ]] || ! [[ "$AVAIL_KB" =~ ^[0-9]+$ ]]; then
  log "ERROR: could not parse df usage for $target"
  exit 2
fi

AVAIL_GB=$(( AVAIL_KB / 1024 / 1024 ))

# Inode use (OMN-17427). The header names the column (GNU: IUse%, BSD: %iused),
# so the parse does not depend on column order. Fail-soft: unreadable is logged
# and the byte checks still decide; it is never read as zero.
# BSD df can reject the POSIX/inode flag combination. Its native -i output
# includes byte columns too, so select the inode header explicitly.
for inode_flag in -Pi -i; do
  INODE_USED_PCT="$(df "$inode_flag" "$target" 2>/dev/null | awk '
    NR==1 { for (i = 1; i <= NF; i++) if ($i == "IUse%" || $i == "%iused") col = i; next }
    NR==2 && col { v = $col; gsub(/%/, "", v); print v }')" || INODE_USED_PCT=""
  [[ "$INODE_USED_PCT" =~ ^[0-9]+$ ]] && break
done
if ! [[ "$INODE_USED_PCT" =~ ^[0-9]+$ ]]; then
  log "mount=$target inode use unreadable -- byte checks only"
  INODE_USED_PCT=""
fi

log "mount=$target avail_gb=${AVAIL_GB} (crit_floor=${CRIT_FREE_GB} warn_floor=${WARN_FREE_GB}) used=${USED_PCT}% (advisory warn=${WARN_PCT}%) avail_kb=${AVAIL_KB} inode_used_pct=${INODE_USED_PCT:-unknown}%"

# Free space is the halt. The percentage only ever warns.
if (( AVAIL_GB < CRIT_FREE_GB )); then
  SEVERITY="critical"
  EXIT_CODE=20
  HALT_REASON="free_space_below_crit_floor"
elif (( AVAIL_GB < WARN_FREE_GB )); then
  SEVERITY="warning"
  EXIT_CODE=10
  HALT_REASON="free_space_below_warn_floor"
elif (( USED_PCT >= WARN_PCT )); then
  SEVERITY="warning"
  EXIT_CODE=10
  HALT_REASON="used_pct_advisory"
elif [[ -n "$INODE_USED_PCT" ]] && (( INODE_USED_PCT >= WARN_PCT )); then
  SEVERITY="warning"
  EXIT_CODE=10
  HALT_REASON="inode_used_pct_advisory"
else
  log "above both free-space floors and under the advisory percentage (bytes and inodes) -- quiet"
  exit 0
fi

# Build the typed event payload deterministically in Python so the schema is
# stable and unit-testable.
EVENT_JSON="$(
  USED_PCT="$USED_PCT" AVAIL_KB="$AVAIL_KB" AVAIL_GB="$AVAIL_GB" MOUNT="$target" \
  SEVERITY="$SEVERITY" HALT_REASON="$HALT_REASON" WARN_PCT="$WARN_PCT" \
  CRIT_FREE_GB="$CRIT_FREE_GB" WARN_FREE_GB="$WARN_FREE_GB" INODE_USED_PCT="$INODE_USED_PCT" \
  HOSTNAME_TAG="$HOSTNAME_TAG" TOPIC="$TOPIC" \
  python3 "${SCRIPT_DIR}/disk_watermark_event.py"
)"

log "event: $EVENT_JSON"

if [[ "$DRY_RUN" == true ]]; then
  echo "$EVENT_JSON"
  log "DRY-RUN — not publishing (severity=$SEVERITY)"
  exit "$EXIT_CODE"
fi

# Publish to the bus.
#
# Method 1: rpk (present on .201 Redpanda hosts). Broker address from KAFKA_BOOTSTRAP_SERVERS.
# Method 2: curl thin-publish to ONEX_BUS_PUBLISH_URL (Mac or any host without rpk).
# Method 3: log-only if neither is configured (event is durable in the log for replay).
#
# The broker/URL address MUST come from env — fail-fast, no localhost/default fallback
# (Rule 8, OMN-10741). We never hardcode broker addresses or LAN IPs in source.
_published=false
if command -v rpk >/dev/null 2>&1 && [[ -n "${KAFKA_BOOTSTRAP_SERVERS:-}" ]]; then
  _rc=0
  echo "$EVENT_JSON" | "${TIMEOUT_BIN:-timeout}" -k 5 "$PUBLISH_TIME_LIMIT_S" \
    rpk topic produce "$TOPIC" --brokers "$KAFKA_BOOTSTRAP_SERVERS" >>"$LOG_FILE" 2>&1 || _rc=$?
  if (( _rc == 0 )); then
    log "published $SEVERITY event to $TOPIC via rpk (broker=$KAFKA_BOOTSTRAP_SERVERS)"
    _published=true
  else
    log "FAILED to publish via rpk (broker=$KAFKA_BOOTSTRAP_SERVERS exit=$_rc; 124/137 = ${PUBLISH_TIME_LIMIT_S}s limit exceeded) — falling through to HTTP publish"
  fi
fi

if [[ "$_published" == false ]] && [[ -n "${ONEX_BUS_PUBLISH_URL:-}" ]]; then
  # HTTP thin-publish path (Mac / hosts without rpk).
  # ONEX_BUS_PUBLISH_URL must be the complete endpoint URL from the contract.
  # `||` catches a failing curl: under `set -e` it would end the script unlogged.
  _rc=0
  _http_status="$(
    ${TIMEOUT_BIN:+"$TIMEOUT_BIN" -k 5 "$PUBLISH_TIME_LIMIT_S"} \
      curl -sS -o /dev/null -w "%{http_code}" --max-time "$PUBLISH_TIME_LIMIT_S" "${ONEX_BUS_PUBLISH_URL}" \
      -H "Content-Type: application/json" -d "$EVENT_JSON" 2>>"$LOG_FILE"
  )" || _rc=$?
  if (( _rc == 0 )) && [[ "$_http_status" =~ ^2 ]]; then
    log "published $SEVERITY event to $TOPIC via HTTP (url=${ONEX_BUS_PUBLISH_URL} status=${_http_status})"
  else
    log "FAILED to publish via HTTP (url=${ONEX_BUS_PUBLISH_URL} status=${_http_status:-none} exit=$_rc; 28/124/137 = ${PUBLISH_TIME_LIMIT_S}s limit exceeded) — event logged above for manual replay"
  fi
fi

if [[ -z "${KAFKA_BOOTSTRAP_SERVERS:-}${ONEX_BUS_PUBLISH_URL:-}" ]]; then
  log "KAFKA_BOOTSTRAP_SERVERS and ONEX_BUS_PUBLISH_URL both unset — event logged above for manual replay."
fi

exit "$EXIT_CODE"
