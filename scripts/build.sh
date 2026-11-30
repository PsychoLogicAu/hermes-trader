#!/usr/bin/env bash
# Build the hermes-trader image with the container user matched to this
# host's uid:gid, so the bind-mounted volume dirs (trader-logs, hf-cache,
# agent-state) stay writable from the container.
#
# Usage:
#   scripts/build.sh                 # build with $(id -u):$(id -g)
#   scripts/build.sh --no-cache
#
# Override the detected ids (e.g. building for a different user's host):
#   USER_ID=1000 GROUP_ID=1000 scripts/build.sh
#
# Manual equivalent:
#   docker compose build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) hermes-trader

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

USER_ID="${USER_ID:-$(id -u)}"
GROUP_ID="${GROUP_ID:-$(id -g)}"

echo "[build] container user will be ${USER_ID}:${GROUP_ID} (host user: $(id -un) = $(id -u):$(id -g))"

# --- Pre-flight: volume dirs must exist and be owned by the build user ---
# If a dir is missing, Docker auto-creates it as root:root on `up` and the
# container crash-loops with PermissionError. Fix that up front.
BAD=0
for dir in trader-logs hf-cache agent-state duel-logs dv-logs candlestore; do
  if [ ! -d "$dir" ]; then
    echo "[build] creating $dir"
    mkdir -p "$dir"
  fi
  owner="$(stat -c '%u:%g' "$dir" 2>/dev/null || stat -f '%u:%g' "$dir" 2>/dev/null || echo '?')"
  if [ "$owner" != "${USER_ID}:${GROUP_ID}" ]; then
    echo "[build] ! ${dir} is owned by ${owner}, expected ${USER_ID}:${GROUP_ID}"
    BAD=1
  fi
done
if [ "$BAD" -ne 0 ]; then
  echo "[build] fix with: sudo chown -R ${USER_ID}:${GROUP_ID} trader-logs hf-cache agent-state duel-logs"
  exit 1
fi

# --- Pre-flight: .agent-config.json bind SOURCE must be a regular file ---
# Incident 2026-10-25 (kanban t_693367d7): docker auto-creates a MISSING bind
# source as an empty root-owned dir. The running container keeps the old
# unlinked inode (bot looks healthy) while the next `up` would bind the empty
# dir = silent config loss. Refuse to build/recreate over a missing or
# non-file live path.
if [ ! -f ".agent-config.json" ]; then
  echo "[build] PRE-FLIGHT FAILED: .agent-config.json is $(stat -c '%F %U' .agent-config.json 2>/dev/null || echo 'MISSING') — expected regular file." >&2
  echo "[build] restore first: cp ~/src/hermes-trader-config/.agent-config.json .agent-config.json (see t_693367d7)" >&2
  exit 1
fi

# --- Pre-flight: marketd-config.json bind SOURCE must be a regular file ---
# Same empty-dir trap as .agent-config.json (t_693367d7): docker would
# auto-create a missing bind source as a root-owned dir and marketd would
# then boot on DEFAULTS silently (its loader swallows JSON errors).
# Unlike agent-config, the shipped example IS the inert P0 posture, so
# seeding when absent is safe; a present-but-broken path is refused.
if [ ! -e marketd-config.json ]; then
  cp marketd-config.example.json marketd-config.json
  echo "[build] seeded marketd-config.json from example (P0 posture: fetch off, reader-only)"
fi
if [ ! -f marketd-config.json ]; then
  echo "[build] PRE-FLIGHT FAILED: marketd-config.json is $(stat -c '%F %U' marketd-config.json 2>/dev/null || echo 'MISSING') — expected regular file." >&2
  exit 1
fi

# Pre-create the duel log file so the container's append writes never race a
# fresh-inode creation (same rationale as the directory pre-flight above).
touch duel-logs/hermes-trader-duel.jsonl
# Same for the decision-voice shadow log (clef-gate accrual; HERMES_DV_FILE).
touch dv-logs/hermes-trader-dv.jsonl

# --- Shadow stack preflight (compose profile "shadow"; board t_0070017c) ---
# Same empty-dir bind-source trap as t_693367d7, for the shadow stack. Runs
# only when compose defines the service. .env.shadow is NEVER auto-created
# (it is a filtered copy of the real .env.local minus every HYPERLIQUID_*/
# HL_ACCOUNT_NAME line); a missing shadow bind source is a hard refuse.
if docker compose --profile shadow config --services 2>/dev/null | grep -qx hermes-trader-shadow; then
  for _sf in .env.shadow .agent-config.shadow.json; do
    if [ ! -f "$_sf" ]; then
      echo "[build] PRE-FLIGHT FAILED: shadow bind source $_sf is $(stat -c '%F %U' "$_sf" 2>/dev/null || echo MISSING) — expected regular file." >&2
      echo "[build] .env.shadow = filtered .env.local (no HYPERLIQUID_*/HL_ACCOUNT_NAME); shadow config = config repo deploy TARGET=shadow." >&2
      exit 1
    fi
  done
  # config-models-shadow: must exist with >=1 .json BEFORE up. Never
  # mkdir-and-go: an empty profiles dir fail-opens to inline-only slots and
  # the seat goes dark silently (config_store.py read_model_profile).
  if [ ! -d config-models-shadow ] || ! ls config-models-shadow/*.json >/dev/null 2>&1; then
    echo "[build] PRE-FLIGHT FAILED: config-models-shadow/ is $(stat -c '%F %U' config-models-shadow 2>/dev/null || echo MISSING) — expected a directory with .json seat profiles." >&2
    echo "[build] Create via config repo: TARGET=shadow scripts/deploy.sh (deploys the config-models-shadow/ pair)." >&2
    exit 1
  fi
  mkdir -p trader-logs-shadow duel-logs-shadow dv-logs-shadow agent-state-shadow
  touch duel-logs-shadow/hermes-trader-duel.jsonl dv-logs-shadow/hermes-trader-dv.jsonl
fi

docker compose build "$@" --build-arg USER_ID="$USER_ID" --build-arg GROUP_ID="$GROUP_ID" hermes-trader