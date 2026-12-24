#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
#
# Dev-lane broker readiness probe (OMN-18789).
#
# TWO SEPARATE QUESTIONS (OMN-27797)
# ----------------------------------
# With no flag, which is what a healthcheck or a kubelet probe runs, the verdict
# is about the BROKER only: metadata answers and a partition read returns
# numbers. No consumer group is listed, so none can change it. A pod that is not
# Ready is removed from its Service, so one stuck client there refuses every
# other client that dials the Service name: on 2026-12-23 the reply group of one
# finished delegation request held a lab broker NOT READY for twenty minutes
# while it served reads and writes.
# `--consumers` also asks whether a consumer group has stopped committing, and
# exits 1 with `group_not_synced` so that a scheduled caller can raise an alarm.
# Never wire `--consumers` to a readiness, liveness or container healthcheck.
#
# WHAT THIS REPLACES, AND WHY
# ---------------------------
# The dev lane's broker healthcheck was:
#
#     rpk cluster health | grep -q 'Healthy:.*true' || exit 1
#
# That is an ADMIN-API call. It never touches the Kafka data path. On
# 2026-09-18 the broker left partition reconciliation stuck for seventeen
# minutes and logged 5921 `error obtaining latest start offset -
# { error_code: not_leader_for_partition [6] }` lines in a five-minute slice,
# while that command stayed green, `docker ps` reported `healthy` with
# RestartCount 0, and `/v1/cluster/health_overview` returned `is_healthy true`
# with `leaderless_count 0` throughout. Ninety-seven minutes of total
# data-plane outage, invisible on every surface anyone watches.
#
# `leaderless_count: 0` was not even a lie. On a single-node cluster every
# partition nominally has node 0 as its leader. It answers a question no client
# asks. The question a client asks is "does a read return?", so that is the
# question this probe asks.
#
# THE TWO CHECKS
# --------------
# (1) A PARTITION READ. `rpk topic describe -p` against the declared probe
#     topic must return numeric offsets for every partition. This is the same
#     ListOffsets path that failed during the outage.
#
# (2) CONSUMER-GROUP SYNC, under `--consumers` only. A group that is
#     `Stable`, holds at least one member, is BEHIND, has committed at least
#     once, and has not moved its committed offset for longer than the declared
#     window is reported NOT READY. That is the
#     exact shape the outage left behind: `STATE Stable MEMBERS 1` at
#     CURRENT-OFFSET 7473 against LOG-END-OFFSET 7478, byte-identical across
#     two samples twenty-two seconds apart, for an hour.
#
# WHY "HAS COMMITTED AT LEAST ONCE" IS PART OF THE CONDITION AND NOT AN
# OVERSIGHT. Measured live on the dev lane 2026-09-19: the
# `local.omnimarket-projection-api.snapshot-cache...` group tails its topic
# without ever committing, so its lag grows without bound by design and every
# CURRENT-OFFSET reads `-`. It has no committed offset that could freeze. A
# probe that counted it would report a healthy lane broken permanently, which
# is a worse failure than the one being fixed. RESIDUAL, STATED: a group that
# wedges BEFORE its first commit is therefore invisible here. That class is the
# zero-member / never-joined shape the runtime health monitor's
# `empty_consumer_groups` dimension already carries, and OMN-18640 owns the
# consumer-side wedge.
#
# WHY A BASH SCRIPT. It runs inside `redpandadata/redpanda:v24.2.7` as that
# container's healthcheck. Measured in-container 2026-09-19: bash, sh, awk,
# sed, grep, curl, tr, cut and rpk are present; python3 is NOT. Nothing here
# imports anything.
#
# BLAST RADIUS. The `redpanda` service carries no `autoheal=true` label, so a
# NOT READY verdict makes `docker ps` say `unhealthy` and restarts nothing.
# This probe reports; it does not act.
#
# STATE. `--consumers` keeps one line per group in the state file. It measures
# how long an offset has stood still, so its caller hands it the same file on
# every run (`--state`); a discarded file starts the windows fresh.
#
# EXIT: 0 READY, 1 NOT READY. The reason token is printed on both streams so it
# survives `docker inspect`'s healthcheck log either way.

set -uo pipefail

DECLARATION_PATH="/etc/onex/broker_readiness_declaration.conf"
STATE_PATH="/tmp/onex-broker-readiness.state"
NOW=""
CONSUMERS=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --declaration) DECLARATION_PATH="$2"; shift 2 ;;
    --state)       STATE_PATH="$2";       shift 2 ;;
    --now)         NOW="$2";              shift 2 ;;
    --consumers)   CONSUMERS=1;           shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

not_ready() {
  echo "NOT_READY [$1] $2"
  echo "NOT_READY [$1] $2" >&2
  exit 1
}

ready() {
  echo "READY [$1] $2"
  exit 0
}

# --- the declaration is the only source of every bound (Operating Rule 8) ----
[ -r "$DECLARATION_PATH" ] || not_ready declaration_unreadable \
  "no readable declaration at ${DECLARATION_PATH}"

declared_keys="sync_window_seconds sync_exempt_group_suffixes sync_deferral_group_prefix sync_deferral_window_seconds sync_slow_group_prefix sync_slow_window_seconds probe_topic broker sasl_mechanism"
for key in $declared_keys; do printf -v "$key" '%s' ""; done
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|'#'*) continue ;; esac
  key="${line%%=*}"
  case " ${declared_keys} " in *" ${key} "*) printf -v "$key" '%s' "${line#*=}" ;; esac
done < "$DECLARATION_PATH"

for required in $declared_keys; do
  eval "declared=\${$required}"
  [ -n "$declared" ] || not_ready declaration_missing_key \
    "${required} is not declared in ${DECLARATION_PATH}"
done
case "${sync_window_seconds}${sync_deferral_window_seconds}${sync_slow_window_seconds}" in
  ''|*[!0-9]*) not_ready declaration_missing_key \
    "sync_window_seconds, sync_deferral_window_seconds and sync_slow_window_seconds must be whole numbers of seconds" ;;
esac
case "${sync_exempt_group_suffixes}|${sync_deferral_group_prefix}|${sync_slow_group_prefix}" in
  ,*|*,|*,,*|*,"|"*|*"|",*|*[[:space:]]*) not_ready declaration_invalid_value \
    "sync_exempt_group_suffixes, sync_deferral_group_prefix and sync_slow_group_prefix must contain only non-empty names with no whitespace" ;;
esac

[ -n "$NOW" ] || NOW="$(date +%s)"

# --- resolve how this broker will talk to us, authenticated or not -----------
# The dev lane runs SASL after the OMN-18012 flip and plaintext before it (and
# on a fresh volume, before the principal exists). Try the authenticated read
# first, fall back to the unauthenticated one, and be NOT READY only when
# neither answers. Credentials travel in the environment, never in argv.
#
# `-i` on the topic listing is load-bearing, not tidiness: `rpk topic list`
# omits INTERNAL topics, so `__consumer_offsets` -- the declared probe
# topic, and the one whose partitions the 2026-09-18 outage actually left
# stuck -- is invisible without it. Measured on the dev lane 2026-09-19:
# the bare listing matched it 0 times and `-i` matched it once, and the
# first draft of this probe silently read `_schemas` instead.
export RPK_BROKERS="$broker"
topics="" mode=""
if [ -n "${DEV_KAFKA_SASL_USERNAME:-}" ] && [ -n "${DEV_KAFKA_SASL_PASSWORD:-}" ]; then
  export RPK_USER="$DEV_KAFKA_SASL_USERNAME" RPK_PASS="$DEV_KAFKA_SASL_PASSWORD" RPK_SASL_MECHANISM="$sasl_mechanism"
  if topics="$(rpk topic list -i 2>/dev/null)"; then
    mode="sasl"
  fi
fi
if [ -z "$mode" ]; then
  unset RPK_USER RPK_PASS RPK_SASL_MECHANISM
  if topics="$(rpk topic list -i 2>/dev/null)"; then
    mode="plaintext"
  fi
fi
[ -n "$mode" ] || not_ready broker_unreachable \
  "no metadata read succeeded against ${broker}, authenticated or not"

# --- check 1: a partition read must actually return numbers ------------------
topic_names="$(printf '%s\n' "$topics" | awk 'NR>1 && NF>0 {print $1}')"
if [ -z "$topic_names" ]; then
  # A cluster that has formed but carries no topics has no partition to read,
  # so nothing here is proven broken. `redpanda-scram-user` gates on
  # `service_healthy`, so failing closed here would make a fresh volume
  # undeployable by the only sanctioned path to the lane.
  ready no_topics "broker answered over ${mode}; cluster carries no topics yet"
fi

# The declared probe topic when it is listed, else the first one that is.
target="$(printf '%s\n' "$topic_names" | grep -Fx -- "$probe_topic")" ||
  target="$(printf '%s\n' "$topic_names" | head -n 1)"

describe="$(rpk topic describe -p "$target" 2>&1)" ||
  not_ready partition_read_failed \
    "offset read on ${target} exited $?: $(printf '%s' "$describe" | head -n 1)"

# The verdict is the NUMBERS, not the exit code: rpk reports a per-partition
# error in an extra column and can still exit 0. Read the HIGH-WATERMARK column
# by its header position and require every data row to carry an integer there.
offsets_verdict="$(printf '%s\n' "$describe" | awk '
  /HIGH-WATERMARK/ && col == 0 {
    for (i = 1; i <= NF; i++) if ($i == "HIGH-WATERMARK") col = i
    next
  }
  col > 0 && NF > 0 {
    rows++
    if ($col !~ /^[0-9]+$/) bad++
  }
  END {
    if (col == 0)  { print "no_header"; exit }
    if (rows == 0) { print "no_rows";   exit }
    if (bad > 0)   { print "non_numeric"; exit }
    print "ok"
  }
')"
if [ "$offsets_verdict" != "ok" ]; then
  not_ready partition_read_failed \
    "offset read on ${target} returned ${offsets_verdict}: $(printf '%s' "$describe" | head -n 1)"
fi

# Readiness ends here: everything it read is the broker's own.
[ -n "$CONSUMERS" ] || ready broker_serving "offset read on ${target} returned over ${mode}"

# --- check 2: a group that has committed before must still be committing -----
# A group whose name ends in a declared exempt suffix is not judged (OMN-21789):
# a relay to the cloud (the gateway forwarder's outbound group) stops committing
# whenever the cloud link is down, which is the relay's own health and not this
# broker's. Judging it held `redpanda` unhealthy for hours, and every runtime
# container that depends on `redpanda: service_healthy` stayed in State=created.
# A group named with the declared deferral prefix is judged against the
# deferral window instead of the base one (OMN-19998): the deploy agent defers
# a command to the next recreate window by seeking back onto it and pausing the
# partition without committing, so its group is legitimately frozen and behind
# for up to one recreate window.
# A group named with the declared slow prefix is judged against the slow window
# (OMN-27797): the DoD verification node commits after a whole command, and one
# command builds a lock-exact environment per repository and runs every declared
# check, so on a host at load 24 to 30 its committed offset sat still for 546 s
# and more while its lag read 1240, and the broker answered every partition read.
# A longer bound for a named slow group, never an exemption.
# Pass the declaration through ENVIRON so awk does not decode backslashes in
# -v arguments; substr compares literal suffixes without a regex interpretation.
# `rpk group describe` exit status is deliberately not consulted: the broker has
# just proved it serves offsets, and a lane whose only fault is that one group
# listing errored should not be declared down. What is consulted is whatever it
# printed.
groups="$(rpk group describe -r '.*' 2>/dev/null)"

new_state="${STATE_PATH}.new"
stale="$(printf '%s\n' "$groups" | SYNC_EXEMPT_GROUP_SUFFIXES="$sync_exempt_group_suffixes" awk \
  -v now="$NOW" -v window="$sync_window_seconds" \
  -v deferral_prefix="$sync_deferral_group_prefix" -v deferral_window="$sync_deferral_window_seconds" \
  -v slow_prefix="$sync_slow_group_prefix" -v slow_window="$sync_slow_window_seconds" \
  -v statefile="$STATE_PATH" -v newstate="$new_state" '
  function bound(k) {
    if (substr(k, 1, length(deferral_prefix)) == deferral_prefix) return deferral_window
    if (substr(k, 1, length(slow_prefix)) == slow_prefix) return slow_window
    return window
  }
  function flush( i, suffix) {
    for (i in exempt) {
      suffix = exempt[i]
      if (length(g) >= length(suffix) && substr(g, length(g) - length(suffix) + 1) == suffix) return
    }
    if (g != "" && state == "Stable" && members > 0 && lag > 0 && committed > 0) cur[g] = progress
  }
  BEGIN {
    split(ENVIRON["SYNC_EXEMPT_GROUP_SUFFIXES"], exempt, ",")
    while ((getline line < statefile) > 0) {
      n = split(line, a, "\t")
      if (n == 3) { prev[a[1]] = a[2]; seen[a[1]] = a[3] }
    }
    close(statefile)
  }
  /^GROUP[ \t]/     { flush(); g = $2; state = ""; members = 0; lag = 0; progress = 0; committed = 0; next }
  /^STATE[ \t]/     { state = $2; next }
  /^MEMBERS[ \t]/   { members = $2 + 0; next }
  /^TOTAL-LAG[ \t]/ { lag = $2 + 0; next }
  NF >= 6 && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ { progress += $3 + 0; committed++; next }
  END {
    flush()
    for (k in cur) {
      if (k in prev && prev[k] == cur[k]) { first = seen[k] } else { first = now }
      print k "\t" cur[k] "\t" first > newstate
      if (now - first > bound(k)) print k "@" cur[k] "/" (now - first) "s"
    }
    close(newstate)
  }
')"

if [ -f "$new_state" ]; then mv -f "$new_state" "$STATE_PATH" 2>/dev/null; else : > "$STATE_PATH" 2>/dev/null; fi

if [ -n "$stale" ]; then
  not_ready group_not_synced \
    "committed offset unchanged past its declared window (base ${sync_window_seconds}s) while behind: $(printf '%s' "$stale" | tr '\n' ' ')"
fi

ready synced \
  "offset read on ${target} returned over ${mode}; every behind group that has committed is still committing"
