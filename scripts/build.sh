#!/usr/bin/env bash
# Build the hermes-trader SHADOW image (t_0070017c) with the container user
# matched to this host's uid:gid, so the bind-mounted volume dirs stay
# writable from the container. Same pipeline entrypoint as the live
# checkout's build.sh; the paths are THIS tree's shadow stack.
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
# fence 4: candlestore is deliberately ABSENT from the shadow stack (live
# main is the sole candle-store writer); it must never appear here.
BAD=0
for dir in trader-logs-shadow agent-state-shadow duel-logs-shadow dv-logs-shadow; do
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
  echo "[build] fix with: sudo chown -R ${USER_ID}:${GROUP_ID} trader-logs-shadow agent-state-shadow duel-logs-shadow dv-logs-shadow"
  exit 1
fi

# HF weights are SHARED with the live checkout (owner ruling: one weight
# cache on sauna). Compose binds ../hermes-trader/hf-cache; it must exist.
HF_SHARED="../hermes-trader/hf-cache"
if [ ! -d "$HF_SHARED" ]; then
  echo "[build] PRE-FLIGHT FAILED: shared HF cache $HF_SHARED is missing — the live checkout owns it." >&2
  exit 1
fi

# --- Pre-flight: .agent-config.json bind SOURCE must be a regular file ---
# Incident 2026-10-25 (kanban t_693367d7): docker auto-creates a MISSING bind
# source as an empty root-owned dir; the NEXT up binds the empty dir = silent
# config loss. Refuse to build/recreate over a missing or non-file path.
if [ ! -f ".agent-config.json" ]; then
  echo "[build] PRE-FLIGHT FAILED: .agent-config.json is $(stat -c '%F %U' .agent-config.json 2>/dev/null || echo 'MISSING') — expected regular file." >&2
  echo "[build] restore first: cd ~/src/hermes-trader-config && TARGET=shadow scripts/deploy.sh 'why: restore shadow pair'" >&2
  exit 1
fi

# --- Pre-flight: .env.shadow bind SOURCE must be a regular file ---
# Same empty-dir bind trap (t_693367d7). .env.shadow is NEVER auto-created
# (it is a filtered copy of the real .env.local minus every HYPERLIQUID_*/
# HL_ACCOUNT_NAME line — fence 2 of the shadow stack).
if [ ! -f ".env.shadow" ]; then
  echo "[build] PRE-FLIGHT FAILED: .env.shadow is $(stat -c '%F %U' .env.shadow 2>/dev/null || echo 'MISSING') — expected regular file." >&2
  echo "[build] .env.shadow = filtered .env.local (no HYPERLIQUID_*/HL_ACCOUNT_NAME lines); staged copy lives in the shadow-staging dir." >&2
  exit 1
fi
# Fence-2 self-audit: the shadow env must carry NO signing credential lines.
if grep -qE '^(HYPERLIQUID_|HL_ACCOUNT_NAME=)' .env.shadow; then
  echo "[build] PRE-FLIGHT FAILED: .env.shadow contains a HYPERLIQUID_*/HL_ACCOUNT_NAME line — the shadow stack must have NO signing credentials (fence 2, t_0070017c)." >&2
  exit 1
fi

# Pre-create the accrual log files so container append writes never race a
# fresh-inode creation (same rationale as the directory pre-flight above).
touch duel-logs-shadow/hermes-trader-duel.jsonl dv-logs-shadow/hermes-trader-dv.jsonl

docker compose build "$@" --build-arg USER_ID="$USER_ID" --build-arg GROUP_ID="$GROUP_ID" hermes-trader
