#!/usr/bin/env python3
"""Continuous trading loop for hermes-trader.

Per cycle: scan -> TA filter -> AI research -> execute. The TA filter
(`analyze_perception`, zero AI cost) gates the paid LLM call — only CONFIRMED
perceptions reach research. A perception whose `momentumBurst` trigger fired
bypasses the gate: a large fast move is always worth researching.

Every cycle and decision is appended to the session log (`session_log`), so
`status.py` and the hourly cron report show a live activity feed.

Flags (tolerant — unknown flags are ignored so legacy callers keep working):
  --env {prod,dev}  Currently informational; loaded from .env.local in CWD.
  --daemon          Currently informational; the loop already daemonizes via
                    `nohup ... &` / Hermes background. Kept for skill scripts.
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import logging
import logging.handlers
from concurrent.futures import ThreadPoolExecutor, as_completed

from hermes_trader.agents.research_concurrency import compute_research_workers, order_worklist
from hermes_trader.log_context import CoinLogFormatter, set_coin_context

# Load .env.local (CWD-relative, matches skill restart command).
env_path = '.env.local'
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, _, val = line.partition('=')
                os.environ[key.strip()] = val.strip()

# Tolerant argparse — `--env prod --daemon` were silently dropped before.
# Now they're parsed (and ignored) instead of raising on stray flags some
# future callers might add.
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--env", default="prod")
_parser.add_argument("--daemon", action="store_true")
_args, _unknown = _parser.parse_known_args()

# Log to both stdout and a file on the shared mount (./trader-logs)
LOG_DIR = "/app/log"
LOG_FILE = os.path.join(LOG_DIR, "trader.log")
LOG_FORMAT = "%(asctime)s %(levelname)s:%(name)s:%(message)s"
os.makedirs(LOG_DIR, exist_ok=True)

# Daily rotation with datestamped filenames: trader.log, trader.log.2026-08-06, ...
# backupCount=0 → never deletes old files (unlimited audit trail)
log_handler = logging.handlers.TimedRotatingFileHandler(
    LOG_FILE, when='D', interval=1, backupCount=0
)
log_handler.suffix = "%Y-%m-%d"
log_handler.setFormatter(CoinLogFormatter(LOG_FORMAT))

# Both handlers carry the coin-tagging formatter (CoinLogFormatter prepends
# "[COIN] " while a worker is researching/executing a coin), so trader.log and
# docker logs attribute interleaved parallel-research lines. explicit formatters
# mean basicConfig no longer needs a format string.
_stdout_handler = logging.StreamHandler(sys.stdout)
_stdout_handler.setFormatter(CoinLogFormatter(LOG_FORMAT))
logging.basicConfig(
    level=logging.INFO,
    handlers=[
        _stdout_handler,
        log_handler,
    ]
)
logger = logging.getLogger(__name__)

# T3.5 port (upstream 72e4ccce43bb): refuse to start on an unsafe credential
# setup. Runs before the first credential use (resolve_user_address) and
# before any network I/O. Fails CLOSED: a broken preflight module must block
# startup, not silently become a no-op.
# preflight_secrets.py is a sibling script; resolve it from this file's own
# directory. The container entrypoint (python -m hermes_trader start) loads
# this module via spec_from_file_location, which does NOT add scripts/ to
# sys.path the way `python scripts/trading_loop.py` would — so add it here,
# else the bare `import preflight_secrets` below fails at container boot.
# APPEND (not insert(0)): scripts/ contains a file (short_volume.py) that
# shares a name with a hermes_trader module; prepending scripts/ would shadow
# the package module for the life of the long-lived loop. preflight_secrets
# has no collision, so it still resolves as a last resort.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    import preflight_secrets
except Exception as _e:
    logger.critical(f"[preflight] preflight_secrets import FAILED — failing closed: {_e}")
    sys.exit(1)

_preflight_findings = preflight_secrets.run_preflight(os.environ)
_preflight_blocking = [f for f in _preflight_findings if preflight_secrets.is_blocking(f)]
for _f in _preflight_findings:
    _line = preflight_secrets._redact(_f, os.environ)
    if preflight_secrets.is_blocking(_f):
        logger.critical(f"[preflight] {_line}")
    else:
        logger.warning(f"[preflight] {_line}")
if _preflight_blocking:
    logger.critical(
        f"[preflight] refusing to start: {len(_preflight_blocking)} "
        f"credential/secret problem(s)")
    sys.exit(1)
logger.info(
    f"[preflight] credential setup OK ({len(_preflight_findings) - len(_preflight_blocking)} warning(s))")

from hermes_trader.agents.perception import scan_once, take_aligned_short_lane_candidates, resolve_scan_gate
from hermes_trader.agents.ta_filter import analyze_perception
from hermes_trader.agents.research import research
from hermes_trader.agents.executor import close_position_market, fast_exit_pass, maybe_execute, monitor_exits, momentum_reentry_allowed, route_verdict
from hermes_trader.agents.dsl_exit import active_position_coins, rehydrate_from_exchange
from hermes_trader.agents.config import get_config
from hermes_trader.agents.config_store import read_agent_config
from hermes_trader.agents.memory import memory
from hermes_trader.client.exchange import get_all_hl_mids, prewarm_meta_cache
from hermes_trader.client.universe import filter_universe, get_universe
from hermes_trader.client.hl_client import (fetch_account_state,
                                            fetch_aggregate_contributions_since,
                                            fetch_hl_candles,
                                            resolve_user_address)
from hermes_trader.positions_snapshot import write_snapshot
from hermes_trader.session_log import append as log_event
from hermes_trader.stale_close_settle import settle_scale_outs, settle_stale_closes

logger = logging.getLogger(__name__)


def _remaining_minutes(ms_remaining: float) -> int:
    """Human log label for a positive millisecond cooldown."""
    return max(1, int(math.ceil(max(0.0, ms_remaining) / 60_000)))

# ── Self-healing watchdog (armed FIRST, before any network I/O) ─────────────
# No external supervisor exists (restart.sh just launches). A local DNS/network
# outage froze the loop twice — once mid-scan, once during STARTUP (universe
# load / prewarm) where the watchdog wasn't armed yet, so it stayed hung ~58min.
# Arm it before any network call so BOTH a startup hang and a mid-scan hang
# self-heal via re-exec. `_last_progress_ts` is bumped after each COMPLETED coin
# in the research loop (perception.scan_once returns ~90s; the per-coin LLM
# research calls are the long pole, 20-40s each × up to ~23 triggers, so a full
# cycle can run 10min+ — longer than HERMES_WATCHDOG_TIMEOUT_S, default 600s).
# Bumping only at cycle end (the 2026-08-13 behavior) tripped the watchdog on
# every healthy long cycle and re-execed the loop mid-research every ~10min.
# A true hang (frozen network / dead LLM call) stops producing per-coin
# progress, so the 600s tripwire still catches it within two coin calls.
_last_progress_ts = time.time()
_watchdog_timeout_s = int(os.environ.get('HERMES_WATCHDOG_TIMEOUT_S', '600'))


def _watchdog() -> None:
    while True:
        time.sleep(60)
        if _watchdog_timeout_s <= 0:
            continue
        stalled = time.time() - _last_progress_ts
        if stalled >= _watchdog_timeout_s:
            logger.error(
                f"[watchdog] no progress for {stalled:.0f}s "
                f"(> {_watchdog_timeout_s}s) — HUNG (startup or scan); re-execing to self-heal")
            try:
                log_event({"event": "error", "scope": "watchdog",
                           "error": f"hung {stalled:.0f}s — re-exec"})
            except Exception:
                pass
            os.execv(sys.executable, [sys.executable] + sys.argv)


threading.Thread(target=_watchdog, name="hermes-watchdog", daemon=True).start()
logger.info(f"[watchdog] armed pre-startup: re-exec if no progress for {_watchdog_timeout_s}s")

logger.info("=== HERMES TRADER - Starting Continuous Trading Loop ===")

config = get_config()
startup_agent_config = read_agent_config()
startup_mode = str(startup_agent_config.get("mode", "OFF")).upper()
logger.info(f"Mode: {startup_mode}  env={_args.env}  daemon={_args.daemon}")
# HIP-3 toggle: read once at startup so the prefetched universe includes
# tokenized-equity / commodity perps if enabled. The agent config is
# hot-reloaded per cycle inside the executor / perception layer for other
# fields; the universe itself is fetched once at startup, so flipping
# enable_hip3 mid-run requires a loop restart to pick up new markets.
try:
    _enable_hip3 = bool(startup_agent_config.get("enable_hip3", False))
except Exception:
    _enable_hip3 = False
universe = get_universe(include_hip3=_enable_hip3)
# T4.4 port (upstream 16a2a0a98f9d, config-toggle shape): tradable_universe is an
# OPTIONAL allowlist. Empty/absent (default) = no restriction; the owner enables
# it in .agent-config.json with the exact majors list they want. Hot-read.
universe = filter_universe(universe, (read_agent_config() or {}).get("tradable_universe") or [])
logger.info(
    f"Universe loaded: {len(universe)} markets"
    + (f" (HIP-3 enabled — {sum(1 for m in universe if m.get('dex'))} tokenized markets)" if _enable_hip3 else "")
)
# Warm the per-dex meta cache BEFORE the first scan/execute so the restart-time
# 429 storm can't make coin resolution fall through to "Unknown coin" (which
# kills the HIP-3 backup stop-loss) or blank candle fetches. Bound it: the SDK
# meta call has hung during startup, which left the bot neither scanning nor
# monitoring exits until an external restart.
def _prewarm_meta_cache_bounded(timeout_s: float) -> None:
    state = {"done": False, "error": None}

    def _run() -> None:
        try:
            prewarm_meta_cache()
        except Exception as e:
            state["error"] = e
        finally:
            state["done"] = True

    t = threading.Thread(target=_run, name="hermes-meta-prewarm", daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        logger.warning(
            f"[startup] meta prewarm exceeded {timeout_s:.0f}s — continuing; "
            "coin metadata will warm lazily")
    elif state["error"] is not None:
        logger.warning(f"[startup] meta prewarm failed (will warm lazily): {state['error']}")


_prewarm_meta_cache_bounded(float(os.environ.get('HERMES_META_PREWARM_TIMEOUT_S', '3')))
# Preload the Chronos-2 pipeline OFF the first-scan critical path so the
# prompt-path sync call (in_prompt) never pays the one-time model load (~2-4s)
# mid-research. Bounded + lazy-fallback like the meta prewarm above. Skipped
# unless chronos_signal is enabled; env-overridable timeout.
try:
    if startup_agent_config.get("chronos_signal", {}).get("enabled", False):
        from hermes_trader.agents.chronos_signal import preload_model
        preload_model(float(os.environ.get('HERMES_CHRONOS_PRELOAD_TIMEOUT_S', '60')))
except Exception as e:
    logger.warning(f"[startup] chronos preload skipped (lazy fallback): {e}")
# Chronos-3 shadow signal (version-tagged 3.x model, logged only). Same bounded
# preload off the first-scan path; skipped unless chronos3_signal is enabled.
# The 3.x checkpoint is a different load from Chronos-2, so it gets its own env
# timeout and its own lazy fallback — enabling it does not change the chronos-2
# signal's config or cache.
try:
    if startup_agent_config.get("chronos3_signal", {}).get("enabled", False):
        from hermes_trader.agents.chronos3_signal import preload_model as _c3_preload
        _c3_preload(float(os.environ.get('HERMES_CHRONOS3_PRELOAD_TIMEOUT_S', '120')))
except Exception as e:
    logger.warning(f"[startup] chronos3 preload skipped (lazy fallback): {e}")
# TimesFM-3 shadow model (side-by-side with Chronos, logged only). Same
# bounded preload; longer default timeout because the 330M fp32 checkpoint
# (~1.3GB) takes noticeably longer to init than chronos on CPU, and the
# first-ever load also downloads into the hf-cache volume. Skipped unless
# timesfm_signal is enabled (it ships disabled).
try:
    if startup_agent_config.get("timesfm_signal", {}).get("enabled", False):
        from hermes_trader.agents.timesfm_signal import preload_model as _tfm_preload
        _tfm_preload(float(os.environ.get('HERMES_TIMESFM_PRELOAD_TIMEOUT_S', '180')))
except Exception as e:
    logger.warning(f"[startup] timesfm preload skipped (lazy fallback): {e}")
# MoiraiAgent expert-selection shadow: preload the candidate pool adapters
# (TiRex + moirai-2 are the new loads; chronos/timesfm borrow their already-
# loaded singletons) OFF the first-scan critical path. Bounded + lazy-fallback
# like the meta prewarm. Skipped unless expert_select is enabled (ships
# disabled); longer default timeout because the first-ever TiRex load also
# downloads its ~284MB checkpoint into the hf-cache volume.
try:
    if startup_agent_config.get("expert_select", {}).get("enabled", False):
        from hermes_trader.agents import expert_pool as _ep
        _ep.preload_all(timeout_s=float(os.environ.get('HERMES_EXPERT_PRELOAD_TIMEOUT_S', '240')))
except Exception as e:
    logger.warning(f"[startup] expert-select preload skipped (lazy fallback): {e}")
# TiRex 1.1 shadow signal. Shares the ONE loaded model with expert_pool via
# _ensure_loaded("tirex") — if expert_select preloaded first, this is a dict
# hit. Bounded + lazy-fallback like the others; skipped unless tirex_signal
# is enabled (ships disabled).
try:
    if startup_agent_config.get("tirex_signal", {}).get("enabled", False):
        from hermes_trader.agents.tirex_signal import preload_model as _tx_preload
        _tx_preload(float(os.environ.get('HERMES_TIREX_PRELOAD_TIMEOUT_S', '120')))
except Exception as e:
    logger.warning(f"[startup] tirex preload skipped (lazy fallback): {e}")
# Timestral shadow signal (Mistral, Oct 2026). Standalone singleton (not
# shared with expert_pool). Bounded + lazy-fallback like the others; longer
# default timeout because the first-ever load also downloads the ~837MB
# fp32 209M checkpoint into the hf-cache volume. Skipped unless
# timestral_signal is enabled (ships disabled).
try:
    if startup_agent_config.get("timestral_signal", {}).get("enabled", False):
        from hermes_trader.agents.timestral_signal import preload_model as _tms_preload
        _tms_preload(float(os.environ.get('HERMES_TIMESTRAL_PRELOAD_TIMEOUT_S', '180')))
except Exception as e:
    logger.warning(f"[startup] timestral preload skipped (lazy fallback): {e}")
# TiRex-2 shadow signal (NX-AI successor of TiRex 1.1). Standalone singleton
# (no expert_pool candidate yet; if pool-wired later, the pool borrows THIS
# loader). Bounded + lazy-fallback like the others; default timeout sized
# for the first-ever ~330MB checkpoint download into the hf-cache volume.
# Skipped unless tirex2_signal is enabled (ships disabled).
try:
    if startup_agent_config.get("tirex2_signal", {}).get("enabled", False):
        from hermes_trader.agents.tirex2_signal import preload_model as _tx2_preload
        _tx2_preload(float(os.environ.get('HERMES_TIREX2_PRELOAD_TIMEOUT_S', '180')))
except Exception as e:
    logger.warning(f"[startup] tirex2 preload skipped (lazy fallback): {e}")
# The universe carries prevDayPx / dayNtlVlm / funding which DRIFT over the
# day; fetched once here they'd freeze at loop-start for the whole process,
# so mover-selection + volume-ranking would rank stale 24h windows (a coin
# ripping now would never enter the movers slot). Re-fetch on a TTL so those
# fields track the live market. metaAndAssetCtxs is ~20 weight (+~8 POSTs for
# HIP-3) — trivial against HL's 1200 weight/min. Env-overridable; 0 disables.
universe_refresh_s = int(os.environ.get('HERMES_UNIVERSE_REFRESH_S', '1800'))
_last_universe_refresh = time.time()
memory.load()  # hydrate from .agent-memory.json so cache + flush work.


# ── Ledger reconciliation: backfill CLOSEs the bot never recorded ─────────────
# A CLOSE row is written ONLY from the executor's close path
# (close_position_market → record_close). An exit that happens WITHOUT that
# path running — most importantly an exchange-side SL/TP trigger fill that the
# DSL engine later drops as a "stale tracker" — leaves the ledger OPEN for a
# position that no longer exists. That poisons win-rate / payoff / risk-of-ruin
# (a never-closed trade is neither win nor loss) and skews the ledger-vs-book
# diff. Observed live: XMR 08-18 long stopped on-exchange 12:06:01, tracker
# dropped as stale 12:08, no CLOSE ever written.
#
# At startup, reconcile the ledger against the exchange's authoritative fill
# history: for each OPEN with no matching CLOSE, if a closing fill exists AND
# the coin no longer has a live position, append the missing CLOSE using the
# executor's exact record_close conventions (so stats treat it identically to
# a live close) plus a `backfilled: true` marker for audit. Idempotent: an
# already-recorded CLOSE (live or previously backfilled) means the open is
# matched, so a re-exec never double-appends. Never blocks startup on failure.
def _reconcile_ledger_closes() -> None:
    from datetime import datetime, timezone
    from typing import Dict
    import requests as _requests
    from hermes_trader.ledger import LEDGER_FILE

    try:
        with open(LEDGER_FILE) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return
    except Exception as e:
        logger.warning(f"[ledger-reconcile] could not read ledger: {e}")
        return

    # Per (coin, side), pair CLOSEs to OPENs chronologically (stack): each
    # CLOSE matches the most recent still-unmatched OPEN — a coin re-traded
    # later (OPEN, CLOSE, OPEN) must not have its NEW open covered by the OLD
    # close. Whatever OPENs are left on the stack are the unmatched ones.
    # Positions never overlap on one coin+side (no_pyramid gate), so the stack
    # stays depth ≤1 in practice; the stack is still correct if that ever
    # changes.
    events_by_key: Dict[tuple, list] = {}
    for r in rows:
        if r.get("event") in ("OPEN", "CLOSE") and r.get("coin") and r.get("side") and r.get("ts"):
            events_by_key.setdefault((r["coin"], r["side"]), []).append(r)

    unmatched_opens = []
    for key, evs in events_by_key.items():
        stack = []
        for r in sorted(evs, key=lambda r: r["ts"]):
            if r["event"] == "OPEN":
                stack.append(r)
            elif stack:
                stack.pop()  # this CLOSE settles the newest open
        unmatched_opens.extend(stack)
    if not unmatched_opens:
        return

    user = resolve_user_address()
    if not user:
        return
    try:
        fills = _requests.post("https://api.hyperliquid.xyz/info",
                               json={"type": "userFills", "user": user}, timeout=15).json()
        state = _requests.post("https://api.hyperliquid.xyz/info",
                               json={"type": "clearinghouseState", "user": user}, timeout=15).json()
    except Exception as e:
        logger.warning(f"[ledger-reconcile] exchange fetch failed (will retry next start): {e}")
        return
    if not isinstance(fills, list):
        logger.warning(f"[ledger-reconcile] userFills returned {type(fills).__name__} — skipping")
        return

    live_coins = {p.get("position", {}).get("coin") for p in state.get("assetPositions", [])
                  if float((p.get("position") or {}).get("szi", 0) or 0) != 0}
    close_dir = {"long": "Close Long", "short": "Close Short"}

    # Window per (coin, side): a backfill is only trustworthy when exactly ONE
    # closing fill sits between this open and the next open on the same coin+side.
    # More than one (pyramid-era net/aggregate closes, split fills) → skip: the
    # ledger alone can't attribute which open the fill settled.
    next_open_ts: Dict[tuple, Dict[int, int]] = {}
    max_open_ts: Dict[tuple, int] = {}
    for key, evs in events_by_key.items():
        open_ts_list = sorted(r["ts"] for r in evs if r["event"] == "OPEN")
        if open_ts_list:
            max_open_ts[key] = open_ts_list[-1]
        nxt = next_open_ts.setdefault(key, {})
        for i, t in enumerate(open_ts_list):
            nxt[t] = open_ts_list[i + 1] if i + 1 < len(open_ts_list) else 0

    appended = 0
    for o in sorted(unmatched_opens, key=lambda r: r["ts"], reverse=True):
        coin, side, ots = o["coin"], o["side"], int(o["ts"])
        # Skip ONLY the open that is the current live position (newest open on
        # this coin+side, if that coin is live on-exchange). Its window is
        # unbounded and has no close fill after it, so windowing already skips
        # it — this guard is explicit for clarity. OLDER unmatched opens on a
        # live coin were genuinely closed then re-entered (no_pyramid), so they
        # are real missing CLOSEs and fall through to be backfilled if clean.
        if coin in live_coins and ots == max_open_ts.get((coin, side)):
            logger.warning(f"[ledger-reconcile] {coin}_{side} has no CLOSE but is the current live position — skipping")
            continue
        want = close_dir.get(side)
        window_end = next_open_ts.get((coin, side), {}).get(ots, 0)
        cands = [f for f in fills
                 if f.get("coin") == coin and f.get("dir") == want
                 and ots < int(f.get("time") or 0)
                 and (not window_end or int(f.get("time") or 0) < window_end)]
        if not cands:
            logger.warning(f"[ledger-reconcile] {coin}_{side} no CLOSE in ledger and no closing fill in window — cannot backfill")
            continue
        if len(cands) > 1:
            logger.warning(f"[ledger-reconcile] {coin}_{side} has {len(cands)} closing fills in window — ambiguous, skipping")
            continue
        f = cands[0]
        entry_px_check = float(o.get("entry_px") or 0)
        if entry_px_check > 0:
            open_sz = float(o.get("notional_usd") or 0) / entry_px_check
            fill_sz = float(f.get("sz") or 0)
            if open_sz > 0 and abs(fill_sz - open_sz) / open_sz > 0.20:
                logger.warning(f"[ledger-reconcile] {coin}_{side} fill size {fill_sz} vs open ~{open_sz:.4f} — size mismatch, skipping")
                continue
        entry_px = float(o.get("entry_px") or 0)
        lev = int(o.get("leverage") or 1) or 1
        if entry_px <= 0:
            continue
        exit_px = float(f["px"])
        notional = round(float(o.get("notional_usd") or (float(f.get("sz") or 0) * entry_px)), 4)
        # Identical formula to executor.record_close (verified against
        # ledger CLOSE rows): leveraged P/L net of a 2x-taker-fee estimate.
        spot_pct = ((exit_px - entry_px) if side == "long" else (entry_px - exit_px)) / entry_px * 100
        spot_pct = round(spot_pct, 4)
        fees_pct = 0.025 * 2 * lev
        realized_pct = round(spot_pct * lev - fees_pct, 4)
        gross_usd = notional * spot_pct / 100.0
        fee_usd = round(notional * (fees_pct / max(lev, 1)) / 100.0, 4)
        net_usd = round(gross_usd - fee_usd, 4)
        ts_ms = int(f["time"])
        rec = {
            "event": "CLOSE",
            "ts": ts_ms,
            "ts_iso": datetime.fromtimestamp(ts_ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "coin": coin,
            "side": side,
            "entry_px": entry_px,
            "exit_px": exit_px,
            "notional_usd": notional,
            "realized_pnl_pct": realized_pct,
            "realized_pnl_usd": net_usd,
            "spot_pct": spot_pct,
            "hold_minutes": None,
            "leverage": lev,
            "fee_usd": fee_usd,
            "funding_cost_usd": None,
            "exit_reason": "backfilled at startup: exchange fill had no recorded CLOSE",
            "exit_type": None,
            "backfilled": True,
        }
        try:
            with open(LEDGER_FILE, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            appended += 1
            logger.warning(
                f"[ledger-reconcile] backfilled missing CLOSE for {coin}_{side}: "
                f"exit {exit_px} @ {rec['ts_iso']} ({realized_pct:+.2f}% leveraged, {net_usd:+.4f} USDC)")
        except Exception as e:
            logger.error(f"[ledger-reconcile] append failed for {coin}_{side}: {e}")

    if appended:
        log_event({"event": "ledger_reconcile", "backfilled_closes": appended})


_reconcile_ledger_closes()

# Startup grace: the prewarm burst above + the cold-cache first scan (every
# coin's candles fetched fresh) + any tail from the just-killed process all hit
# the SAME per-IP HL budget at once → the restart 429-storm (observed 2026-06-15:
# ~30% scan data-gaps for ~2min, loop stalled). Pause so the rate-limiter bucket
# refills before the first scan fires its full candle burst. Env-overridable;
# 0 disables. Cheap one-time cost; steady-state scans are unaffected.
_startup_grace_s = float(os.environ.get('HERMES_STARTUP_GRACE_S', '12'))
if _startup_grace_s > 0:
    logger.info(f"[startup] grace delay {_startup_grace_s:.0f}s — letting HL rate budget refill before the first cold scan")
    time.sleep(_startup_grace_s)

# ── Persistent candle cache (t_18e7517a) ────────────────────────────────
# Harvest rides every fetch inside hl_client.fetch_hl_candles (zero extra
# weight, no thread needed); this daemon thread only does paced gap-backfill
# + hard caps + the soft size cap. Posture is hot: candle_store.enabled in
# .agent-config.json + HERMES_CANDLESTORE_DIR mount; off => no thread, no
# store file. The thread's first cycle waits ~90s (past the grace + first
# cold-scan burst), then every backfill_interval_min.
try:
    from hermes_trader.client import candlestore as _candlestore
    if _candlestore.start_backfill_thread() is not None:
        logger.info("[candlestore] backfill thread armed "
                    f"(dir={_candlestore.store_dir()})")
except Exception as e:
    logger.warning(f"[candlestore] backfill thread not started (non-fatal): {e}")

# Scan cadence: env-overridable, default 60s. Keep it above the candle cache
# TTL (config.scan.cacheTtlMs) so every scan reads a fresh candle snapshot.
scan_interval = int(os.environ.get('HERMES_SCAN_INTERVAL', '60'))
# t_b1d64fe2: the scan composite gate is HOT-tunable via .agent-config.json
# scan.minCompositeScore (re-read every tick below via resolve_scan_gate).
# Pre-fix this line read the static TRIGGER_CONFIG ONCE at boot and the
# operator-visible key in .agent-config.json was a dead knob (config said 25,
# live gate was 54). Fallback stays the static default — never the old value.
_gate_static = float(config['scan']['minCompositeScore'])
min_score = resolve_scan_gate(startup_agent_config, _gate_static)

logger.info(f"Scan interval: {scan_interval}s, Min score: {min_score} "
            f"(static default {_gate_static})")
log_event({
    "event": "loop_start",
    "scan_interval": scan_interval,
    "min_score": min_score,
    # Full config snapshot at startup so the feed shows exactly what the bot
    # is configured to do — useful for postmortems ("what was the cap when
    # this trade happened?") and for the operator UI to surface drift.
    "config": startup_agent_config,
})


def _burst_fired(perception):
    """True if the perception's momentumBurst trigger fired (a large fast move)."""
    return any(t.get("name") == "momentumBurst" and t.get("fired")
               for t in perception.get("triggers", []))


def _sync_account_state():
    """Pull live aggregated equity + positions from HL, persist to memory.

    Returns (equity, positions, available, spot_usdc, queried_dexes, state).
    `state` is the full dict so callers can grab per-dex breakdowns
    (`dex_equity`, `dex_available`) without re-fetching.
    """
    user = resolve_user_address()
    if not user:
        # No user → no authoritative position view. Return an EMPTY queried-dexes
        # set (not {""}) so the DSL reconcile preserves existing trackers instead
        # of dropping them as "stale".
        return 0.0, [], 0.0, 0.0, set(), {}
    try:
        state = fetch_account_state(user, include_hip3=True)
    except Exception as e:
        # Fetch FAILED (e.g. API timeout storm). We did NOT successfully query any
        # dex, so report queried_dexes=set() — NOT {""}. Reporting the main dex as
        # "queried" while holding no position data caused live main-dex trackers
        # (e.g. NIL) to be falsely dropped and then re-synthesized with a looser
        # default stop. Empty set => rehydrate preserves every tracker this tick.
        logger.warning(f"[heartbeat] HL fetch_account_state failed: {e}")
        return 0.0, [], 0.0, 0.0, set(), {}

    equity = float(state.get("equity", 0) or 0)
    if equity <= 0:
        # A 'successful' fetch returning $0 equity while positions are open is a
        # degraded/empty API response (timeout-storm), not reality. Don't poison
        # memory — writing it would record a false equity=0 and dailyPnl=-SOD (which
        # also drags the daily-loss kill toward a false trip). Preserve last-known-good
        # by skipping the memory update this tick; queried_dexes=set() keeps DSL
        # trackers intact, and maybe_execute already refuses to size on equity<=0.
        logger.warning("[heartbeat] fetch returned equity<=0 (degraded API) — skipping memory update, preserving last-known-good")
        return 0.0, [], 0.0, 0.0, set(), {}
    # Heartbeat shows total-across-dexes free margin (what the operator
    # actually has trade-ready) — not the main-only number used internally
    # by the executor for native-crypto sizing.
    available = float(state.get("available_aggregated", state.get("available", 0)) or 0)
    spot_usdc = float(state.get("spot_usdc", 0) or 0)
    positions = state.get("asset_positions", []) or []
    queried_dexes = state.get("queried_dexes") or {""}

    # PARTIAL-DEX degraded-read guard: a 'successful' fetch where equity>0 (main
    # dex fine) but a HIP-3 dex FAILED to respond drops that dex's equity from
    # the aggregate — e.g. on 2026-06-03 a missing xyz dex made equity read
    # $56.65 instead of $187.42 (a phantom -$128/-69%). The equity<=0 guard
    # above can't catch it (main was funded). Left unguarded it poisons
    # memory equity/dailyPnl AND can FALSE-TRIP the daily-loss kill switch.
    # Detect it two ways: (a) any dex backing an open DSL tracker isn't in
    # queried_dexes, or (b) ANY dex query failed at all (failed_dexes) — (b)
    # is the 2026-10-03 hole: ~$948 of IDLE funds sat on a HIP-3 dex with no
    # open position, its query 429'd, and the held-dex-only check was blind;
    # the phantom -$948 daily PnL fired the HARD killswitch and flattened the
    # book on fiction. Either way the aggregate is incomplete → preserve
    # last-known-good (skip memory update, queried_dexes=set() keeps
    # trackers), same as the equity<=0 path.
    held_dexes = {(c.split(":", 1)[0] if ":" in c else "") for c in active_position_coins()}
    missing_dexes = held_dexes - set(queried_dexes)
    failed_dexes = set(state.get("failed_dexes") or ())
    if missing_dexes or failed_dexes:
        logger.warning(
            f"[heartbeat] partial-dex degraded read: failed dex(es) "
            f"{failed_dexes or missing_dexes} (queried {set(queried_dexes)}, "
            f"held {held_dexes or '{}'}) — equity read ${equity:.2f} may be "
            f"missing idle-fund dex equity; skipping memory update, "
            f"preserving last-known-good")
        return 0.0, [], 0.0, 0.0, set(), {}

    # Subtract net USDC contributions so transfers/deposits don't show
    # up as trading PnL in the equity-diff calculation.
    sod_ts_ms = memory.get_day_start_ts() * 1000
    contributions = 0.0
    if sod_ts_ms > 0:
        try:
            contributions = fetch_aggregate_contributions_since(user, sod_ts_ms)
        except Exception as e:
            logger.warning(f"[heartbeat] contribution fetch failed: {e}")

    memory.track_daily_pnl(equity, contributions)
    memory.update_open_positions(positions)
    memory.flush()
    return equity, positions, available, spot_usdc, queried_dexes, state


# When we last paid for AI research on each coin (this process). Throttles the
# AI close-check on coins we already hold so we don't research a "hold" every
# scan. Resets on restart (a fresh close-check on startup is harmless/useful).
_last_research_by_coin: dict = {}
_research_lock = threading.Lock()


def _forced_held_reeval(perceptions, cfg_cd, held_coins):
    """Guaranteed LLM re-evaluation for QUIET held positions.

    The normal close-check cadence (held branch in _process_coin_run) only fires
    when a coin SHOWS UP in the scan results AND passes the TA filter. A held
    coin that stops triggering — flat tape, no wick, no burst — goes silent and
    never gets a second opinion until something moves. 2026-08-26 ZEC short:
    held ~8h 21:17→05:17Z, ZERO LLM close-checks in the window (it simply
    stopped triggering), died on the 480min stale-flat backstop at -12.66%
    when a 2h "no progress" exit would have saved ~$0.9.

    So: every scan, each HELD coin that did NOT surface in this scan's triggers
    and hasn't been researched for at least `held_reval_min_age_min` (0 = off,
    default 120) gets a synthetic perception routed through the SAME
    _process_coin path — same research() prompt, same CLOSE/hold/PASS routing,
    same gates. A re-entry verdict on a held coin is blocked by the no_pyramid
    gate anyway; the CLOSE verdict is what matters here ("yeah this is going
    nowhere" → close). The held branch's 3min `held_research_interval_min`
    throttle still paces it, so the worst case is one extra paid check per
    held coin per interval.

    Mids are fetched lazily (one allMids call) only when there is at least one
    quiet held coin to check — the common case (no held positions, or every
    held coin triggered this scan) costs nothing.
    """
    try:
        # Missing key → the documented default (120min), NOT off. Only an
        # explicit 0 disables forced re-eval. (cfg.get(k, 120) alone would
        # yield 120 for a missing key but 0 for an explicit null — keep the
        # default applied to both so the knob can't be silently disabled.)
        _raw_age = cfg_cd.get("held_reval_min_age_min")
        if _raw_age is None:
            _raw_age = 120
        min_age_min = float(_raw_age or 0)
        if min_age_min <= 0:
            return []
        now_ms = int(time.time() * 1000)
        seen = {p["coin"] for p in perceptions}
        candidates = sorted(held_coins - seen)
        if not candidates:
            return []
        mids = {}
        try:
            mids = get_all_hl_mids(include_hip3=True)
        except Exception as e:
            logger.warning(f"[held-reval] mid fetch failed, skipping this pass: {e}")
            return []
        forced = []
        for coin in candidates:
            mid = mids.get(coin)
            if mid is None or float(mid) <= 0:
                continue  # no price (dex hiccup) — retry next scan
            with _research_lock:
                last = _last_research_by_coin.get(coin, 0)
            quiet_min = max(0, (now_ms - last) // 60_000)
            if quiet_min < min_age_min:
                continue  # researched recently (triggered or forced) — not quiet yet
            # Age + peak from the live DSL tracker (same process, same registry
            # the fast-exit daemon ratchets): the whole point of a dead-bag
            # check is "has this gone anywhere?", and without age/peak the LLM
            # literally cannot answer it — 2026-09-05 review: all six
            # stale-flat bags' forced checks saw only "Open positions: X long"
            # with no entry, age, or peak, and every one returned PASS.
            _age_min = None
            _peak_pct = None
            try:
                from hermes_trader.agents import dsl_exit as _dslx
                _side = held_coins.get(coin) if isinstance(held_coins, dict) else None
                _trk = (_dslx._active_positions.get(f"{coin}_{_side}")
                        if _side else
                        (_dslx._active_positions.get(f"{coin}_long")
                         or _dslx._active_positions.get(f"{coin}_short")))
                if _trk is not None:
                    _age_min = max(0, int((now_ms / 1000 - _trk.entry_time) // 60))
                    _e = float(_trk.entry_px or 0)
                    if _e > 0 and _trk.peak_px:
                        _pk = float(_trk.peak_px)
                        _peak_pct = (((_pk - _e) / _e * 100) if _trk.is_long()
                                     else ((_e - _pk) / _e * 100))
            except Exception:
                pass  # tracker gone/odd — perception still valid, just less context
            _reason = (f"no market trigger this scan — scheduled "
                       f"re-evaluation of the position we already "
                       f"hold ({quiet_min}min since last check")
            if _age_min is not None:
                _reason += f"; position age {_age_min}min"
            if _peak_pct is not None:
                _reason += (f", best move since entry was only {_peak_pct:.1f}% "
                            f"(a dead bag that never ran should be CLOSED)")
            _reason += "; CLOSE it if it is going nowhere)"
            forced.append({
                "id": "forced-reval-" + coin.lower(),
                "coin": coin,
                "type": "perp",
                "composite_score": 0,
                "triggers": [{"name": "heldReeval", "fired": True,
                              "reason": _reason}],
                "whale_signal": None,
                "mid": float(mid),
            })
            logger.info(f"[held-reval] forced re-eval: {coin} quiet {quiet_min}min, no scan trigger")
        return forced
    except Exception as e:
        # Never let the re-eval pass take the loop down; the normal path is
        # unaffected either way.
        logger.warning(f"[held-reval] skipped: {type(e).__name__}: {e}")
        return []


def _process_coin(perception, ctx):
    # Tag every log line emitted while this coin is researched + executed with
    # its ticker. research_max_workers > 1 interleaves the workers, so an
    # untagged "Verdict:" / "Trade result:" / LLM-failure line would be
    # unattributable. The contextvar is per-thread (a per-task context copy in
    # the pool), and set_coin_context resets it so the sequential (workers==1,
    # main-thread) path doesn't leak the last coin into cycle-level logging.
    with set_coin_context(perception['coin']):
        _process_coin_run(perception, ctx)


def _process_coin_run(perception, ctx):
    """Research + execute a single trigger; safe to run on a worker thread.

    The slow LLM call is isolated per coin (a fresh event loop per _call_ai),
    the HL client is a thread-safe Session, and shared mutable state (memory,
    _last_research_by_coin) is individually locked. `ctx` carries the per-scan
    snapshot (now_ms, held_coins, ...) computed once on the main thread so
    every worker reads a consistent view of that scan.
    """
    global _last_progress_ts
    now_ms = ctx["now_ms"]
    held_coins = ctx["held_coins"]
    held_research_ms = ctx["held_research_ms"]
    cooldown_ms = ctx["cooldown_ms"]
    recent_trades_by_coin = ctx["recent_trades_by_coin"]
    _blocklist = ctx["blocklist"]
    _cfg_cd = ctx["cfg_cd"]
    coin = perception['coin']
    score = perception.get('composite_score', 0)

    # Watchdog heartbeat: every coin processed proves the loop is alive,
    # so a healthy 10min+ research phase can't trip the 600s re-exec.
    _last_progress_ts = time.time()

    # Persist perceptions so memory/dashboard track real signal volume.
    try:
        memory.record_perception(perception)
    except Exception:
        pass

    if coin in held_coins:
        # Held position: research only every held_research_interval_min
        # so the AI can still issue a CLOSE without paying for a "hold"
        # PASS on every scan. (A re-entry is gate-blocked anyway.)
        with _research_lock:
            last_research = _last_research_by_coin.get(coin, 0)
        if (now_ms - last_research) < held_research_ms:
            remaining_min = _remaining_minutes(held_research_ms - (now_ms - last_research))
            logger.info(f"{coin}: held — next AI close-check in {remaining_min}min — skip")
            log_event({"event": "ta_skip", "coin": coin,
                       "signal": "HELD_THROTTLE",
                       "score": round(float(score), 1),
                       "trigger_score": round(float(score), 1)})
            return
        # Infancy hold: skip the AI close-check while the position is
        # younger than min_ai_close_hold_min (0=off). Measured churn
        # 2026-06-11/12: the FIRST 10-min close-check reversed the AI's
        # own fresh entry 3x (TON 2x, ZEC 1x, each ~-1% ROE incl. fees) —
        # flip-flopping on entry noise. DSL stop + backup SL still
        # protect an infant position; only the AI's second-guess waits.
        min_hold_min = float(_cfg_cd.get("min_ai_close_hold_min", 0) or 0)
        if min_hold_min > 0:
            from hermes_trader.agents import dsl_exit as _dsl
            _tr = (_dsl._active_positions.get(f"{coin}_long")
                   or _dsl._active_positions.get(f"{coin}_short"))
            if _tr is not None:
                age_min = (time.time() - _tr.entry_time) / 60
                if age_min < min_hold_min:
                    logger.info(f"{coin}: held {age_min:.0f}min < min_hold "
                                f"{min_hold_min:.0f}min — infancy, skip close-check")
                    return
    else:
        # Blocklisted + not held → coin_filter will reject any entry, so
        # skip the paid LLM research entirely (this coin keeps triggering
        # every scan otherwise). Held blocklisted coins took the held
        # branch above and still get their AI close-check.
        if coin in _blocklist:
            logger.info(f"{coin}: on coin blocklist — skip research")
            log_event({"event": "ta_skip", "coin": coin,
                       "signal": "BLOCKLISTED",
                       "score": round(float(score), 1),
                       "trigger_score": round(float(score), 1)})
            return
        # Not held but executed within cooldown_min → re-entry would be
        # gate-blocked, so skip the paid AI call.
        last_ms = recent_trades_by_coin.get(coin)
        if last_ms and (now_ms - last_ms) < cooldown_ms:
            remaining_min = _remaining_minutes(cooldown_ms - (now_ms - last_ms))
            logger.info(f"{coin}: pre-research cooldown ({remaining_min}min remaining) — skip")
            log_event({"event": "ta_skip", "coin": coin,
                       "signal": "COOLDOWN",
                       "score": round(float(score), 1),
                       "trigger_score": round(float(score), 1)})
            return
        # Not held but inside the 180min LOSS cooldown → the executor's
        # loss-cooldown gate would refuse the re-entry anyway (unless the
        # momentum re-entry bypass fires — preserved here so enabling
        # momentum_reentry later doesn't starve that path), so skip the paid
        # AI call. (2026-08-26 ZEC: this check was missing — 321 paid
        # researches burned across 08-25/26 inside active loss-cooldown
        # windows, every one correctly blocked at execution, every one
        # wasted; the log only showed whatever gate fired first.)
        _lc_remaining = memory.loss_cooldown_remaining_min(coin)
        if _lc_remaining > 0:
            _last_close = memory.last_close_for(coin) or {}
            _mr = momentum_reentry_allowed(
                _last_close.get("exit_px"), _last_close.get("side"),
                perception.get("mid"), score, _cfg_cd)
            if _mr.suppressed:
                # The re-entry condition FIRED but shadow_mode keeps it
                # log-only — accrue the counterfactual line, then the skip
                # below still applies (cooldown binds here too: the paid
                # research runs and is blocked at execution — exactly the
                # pre-8ac0b0b behavior, the correct shadow reference).
                logger.warning(_mr.shadow_accrual_line(coin))
            if not _mr.is_allowed():
                logger.info(f"{coin}: pre-research loss-cooldown ({_lc_remaining:.0f}min remaining) — skip")
                log_event({"event": "ta_skip", "coin": coin,
                           "signal": "LOSS_COOLDOWN",
                           "score": round(float(score), 1),
                           "trigger_score": round(float(score), 1)})
                return
        # T4.2 port (upstream cd6eaeec677f): min_history_bars preflight.
        # History-age floor: a high-volume NEW listing passes the volume floors
        # with ~6 daily bars; gate it on minimum completed DAILY bars. One
        # daily-candle fetch, short-TTL cached; only fresh candidates that already
        # cleared the held/blocklist/cooldown/loss-cooldown cheap checks reach this.
        # Fail-open on fetch error. Code default 0 = disabled.
        _min_hist = int(_cfg_cd.get("min_history_bars", 0) or 0)
        if _min_hist > 0:
            from hermes_trader.agents.risk_gates import history_floor_reason
            _hist_reason = history_floor_reason(coin, _min_hist,
                                                lambda _c, _n: fetch_hl_candles(_c, "1d", _n))
            if _hist_reason:
                logger.info(f"{coin}: pre-research {_hist_reason} — skip")
                log_event({"event": "ta_skip", "coin": coin,
                           "signal": "HISTORY_FLOOR",
                           "score": round(float(score), 1),
                           "trigger_score": round(float(score), 1)})
                return
        # T4.3 port (upstream 6181322895ab): per-coin re-entry cap preflight.
        # The book is fee-dominated by over-churned re-entries; block the
        # (cap+1)-th entry on a coin within the rolling window. Counts real
        # fills only (memory.record_trade fires on successful entries). Code
        # default: DISABLED (reentry_cap.enabled absent/false) — owner enables
        # in .agent-config.json (hot-read). Risk-REDUCING.
        _rc = _cfg_cd.get("reentry_cap") or {}
        if bool(_rc.get("enabled", False)):
            try:
                _cap = int(_rc.get("max_per_coin", 0) or 0)
                _win_ms = float(_rc.get("window_hours", 24.0) or 24.0) * 3_600_000
                _n_recent = memory.count_entries_since(coin, now_ms - _win_ms)
            except Exception:
                _cap, _n_recent = 0, 0
            from hermes_trader.agents.risk_gates import reentry_cap_reason
            _cap_reason = reentry_cap_reason(coin, _n_recent, _cap)
            if _cap_reason:
                logger.info(f"{coin}: pre-research {_cap_reason} — skip")
                log_event({"event": "ta_skip", "coin": coin,
                           "signal": "REENTRY_CAP",
                           "score": round(float(score), 1),
                           "trigger_score": round(float(score), 1)})
                return
    # TA filter — cheap statistical gate before the paid AI call.
    ta = analyze_perception(perception)
    if ta['signal'] != 'CONFIRMED' and not _burst_fired(perception):
        logger.info(f"{coin}: TA {ta['signal']} (score {ta['score']:.0f}) — skip AI research")
        log_event({"event": "ta_skip", "coin": coin,
                   "signal": ta['signal'],
                   "score": round(float(ta.get('score', 0)), 1),
                   "trigger_score": round(float(score), 1)})
        return
    gate = 'CONFIRMED' if ta['signal'] == 'CONFIRMED' else f"{ta['signal']}+burst"
    logger.info(f"Researching {coin} (trigger {score:.1f}, TA {gate})...")
    # Record the paid-research time so the held-coin throttle above can
    # pace the next AI close-check on this position. Locked: read on the
    # main thread by the skip-check and written by whichever worker finishes
    # research on this coin first.
    with _research_lock:
        _last_research_by_coin[coin] = now_ms

    try:
        analysis = research(coin, perception)
        # Model name on every verdict line — the model that ANSWERED this call
        # (carried on the analysis by research.research; resolved there from
        # the agent config's `llm.model` → env), so a config flip between
        # calls can never make this line lie.  SystemOne carries explicit
        # response identity and verification fields; never substitute the
        # configured slot for an unverified response.
        if "primary_model_configured" in analysis:
            _response = analysis.get("primary_response_model")
            _verified = analysis.get("primary_attribution_verified")
            _pm = _response if _verified is True else "unverified"
            _attribution = (
                f", response={_response!r}, configured="
                f"{analysis.get('primary_model_configured')!r}, verified={_verified!r}"
            )
        else:
            from hermes_trader.agents.duel_store import effective_primary_model as _epm
            _pm = analysis.get("primary_model") or _epm()
            _attribution = ""
        logger.info(
            f"Verdict: {analysis['verdict']}, Confidence: {analysis['confidence']} "
            f"(model: {_pm}{_attribution})"
        )
        # Store the full LLM reasoning verbatim — no character cap.
        # The feed shows the complete rationale.
        _r = (analysis.get('reasoning') or '').strip()
        log_event({"event": "research", "coin": coin,
                   "verdict": analysis['verdict'],
                   "confidence": round(float(analysis['confidence']), 2),
                   "reasoning": _r,
                   "news_risk": analysis.get('news_risk'),
                   "entry_px": analysis.get('entry_px'),
                   "stop_px": analysis.get('stop_px'),
                   "tp_px": analysis.get('tp_px')})

        # All verdict→action routing lives in executor.route_verdict
        # (unit-tested) so no verdict can be silently dropped again.
        # MoiraiAgent expert-selection shadow: fire the (heavy) selection
        # compute OFF the exec hot path — 4 candidates × (live + CV) + one LLM
        # call. The daemon thread warms the per-coin cache and logs the
        # `[expert]` accrual line; the route_verdict / maybe_execute attaches
        # read that cache (peek, never compute). Fire-and-forget; a disabled
        # config or any failure is a no-op (worker self-guards). Firing here
        # — not in the executor — so all 4 attach return paths + the PASS
        # branch share one warmed cache, and the candidate-level (not
        # perception-scan) cadence is preserved.
        # Defer pre-route model workers for an accrual-armed decision.  The
        # explicit analysis handoff is consumed by executor after the runner.
        _warmup_config = dict(startup_agent_config or {})
        _runtime_warmup_config = None
        try:
            _runtime_warmup_config = dict(read_agent_config() or {})
            _warmup_config.update(_runtime_warmup_config)
        except Exception:
            _runtime_warmup_config = None

        def _warmup_enabled(key):
            if (startup_agent_config.get(key, {}) or {}).get("enabled", False):
                return True
            # Keep HEAD's independent hot read for each startup-disabled
            # worker.  The runtime snapshot is only for accrual deferral.
            try:
                return bool((read_agent_config().get(key) or {}).get(
                    "enabled", False))
            except Exception:
                return False

        authority_read_failed = _runtime_warmup_config is None
        # If the authority read failed, defer rather than letting workers run
        # before a later executor read can arm accrual.  Their enablement is
        # still captured with the legacy per-key reads below.
        _defer_model_warmup = authority_read_failed
        if not authority_read_failed:
            try:
                from hermes_trader.agents.executor import _runner_shadow_accrual_requested
                # The executor arms accrual from the runtime config, not from
                # startup-only settings or a merged startup+runtime view.
                _defer_model_warmup = _runner_shadow_accrual_requested(
                    _runtime_warmup_config,
                    outer_mode=str(_runtime_warmup_config.get("mode", "OFF")).upper())
            except Exception as _e:
                logger.debug(f"[warmup] accrual policy check failed for {coin}: {_e}")
        if _defer_model_warmup:
            model_enabled = {
                key: _warmup_enabled(key)
                for key in (
                    "expert_select", "tirex_signal", "timestral_signal",
                    "tirex2_signal",
                )
            }
            analysis["_deferred_model_signal_warmup"] = {
                "config": _warmup_config,
                "runtime_config": _runtime_warmup_config or {},
                "startup_config": startup_agent_config,
                "model_enabled": model_enabled,
                "authority_read_failed": authority_read_failed,
                # The executor alone owns the legacy shadow launch.  A route
                # which never enters the executor must not launch it here.
                "shadow_reachable": False,
            }
        try:
            from hermes_trader.agents import expert_select as _es
            if not _defer_model_warmup and _warmup_enabled("expert_select"):
                _es.get_expert_select_async(coin, analysis.get("side", "long"))
                analysis["_runner_shadow_model_workers_launched"] = True
        except Exception as _e:
            logger.debug(f"[expert] async fire skipped for {coin}: {_e}")
        # TiRex 1.1 shadow signal: fire-and-forget on a daemon thread so the
        # `Trade result:` attaches and the PASS branch read a warm cache (the
        # attach is a sync cache-first read; without this fire, the first
        # call per coin per TTL would pay fetch+forecast on the hot path).
        # Logs one `[tirex]` accrual line per real compute; disabled config
        # or any failure is a no-op (worker self-guards).
        try:
            if not _defer_model_warmup and _warmup_enabled("tirex_signal"):
                from hermes_trader.agents import tirex_signal as _tx
                _tx.get_tirex_signal_async(coin, analysis.get("side", "long"))
                analysis["_runner_shadow_model_workers_launched"] = True
        except Exception as _e:
            logger.debug(f"[tirex] async fire skipped for {coin}: {_e}")
        # Timestral shadow signal: same fire-and-forget pattern so the
        # `Trade result:` attaches and the PASS branch read a warm cache.
        # Logs one `[timestral]` accrual line per real compute; disabled
        # config or any failure is a no-op (worker self-guards).
        try:
            if not _defer_model_warmup and _warmup_enabled("timestral_signal"):
                from hermes_trader.agents import timestral_signal as _tms
                _tms.get_timestral_signal_async(coin, analysis.get("side", "long"))
                analysis["_runner_shadow_model_workers_launched"] = True
        except Exception as _e:
            logger.debug(f"[timestral] async fire skipped for {coin}: {_e}")
        # TiRex-2 shadow signal: same fire-and-forget pattern so the
        # `Trade result:` attaches and the PASS branch read a warm cache.
        # Logs one `[tirex2]` accrual line per real compute; disabled
        # config or any failure is a no-op (worker self-guards).
        try:
            if not _defer_model_warmup and _warmup_enabled("tirex2_signal"):
                from hermes_trader.agents import tirex2_signal as _tx2
                _tx2.get_tirex2_signal_async(coin, analysis.get("side", "long"))
                analysis["_runner_shadow_model_workers_launched"] = True
        except Exception as _e:
            logger.debug(f"[tirex2] async fire skipped for {coin}: {_e}")
        try:
            routed = route_verdict(analysis)
        finally:
            # Routes which never enter the public executor still owe their
            # ordinary warm-up; executor paths have already consumed the marker.
            from hermes_trader.agents.executor import (
                _resume_deferred_workers,
            )
            _resume_deferred_workers(analysis)
        action = routed["action"]
        result = routed["result"] or {}
        if action == "execute":
            logger.info(f"Trade result: {result}")
            executed = bool(result.get("executed"))
            # Surface the regime decision so the log answers "why did a
            # counter-regime trade fire?" — via is one of aligned /
            # neutral / confidence / composite / trigger:<name> / blocked.
            mr = (result.get("gate_results") or {}).get("market_regime") or {}
            log_event({"event": "execute", "coin": coin,
                       "side": analysis['side'],
                       "executed": executed,
                       "llm_confidence": result.get("llm_confidence"),
                       "llm_model": result.get("llm_model"),
                       "ai_down": result.get("ai_down"),
                       "composite_score": result.get("composite_score"),
                       "volume_spike_fired": result.get("volume_spike_fired"),
                       "breakout_fired": result.get("breakout_fired"),
                       "momentum_burst_fired": result.get("momentum_burst_fired"),
                       "daily_mover_fired": result.get("daily_mover_fired"),
                       "slow_burn_count": result.get("slow_burn_count"),
                       "whale_fired": result.get("whale_fired"),
                       "detail": result.get("order_id")
                       or result.get("reason")
                       or result.get("blocked_by"),
                       "blocked_by": result.get("blocked_by") if not executed else None,
                       "size_usd": result.get("size_usd"),
                       "entry_px": result.get("entry_px"),
                       "stop_px": result.get("stop_px"),
                       "tp_px": result.get("tp_px"),
                       "regime": mr.get("regime"),
                       "funding_regime": mr.get("funding"),
                       "regime_via": mr.get("via"),
                       "counter_regime": mr.get("counter_trend") or mr.get("against_funding")})
        elif action == "close":
            logger.info(f"Closed {coin} per AI CLOSE verdict: {result}")
            log_event({"event": "ai_close", "coin": coin,
                       "executed": bool(result.get("ok")),
                       "detail": result.get("order_id")
                       or result.get("noop")
                       or result.get("error"),
                       "reasoning": (analysis.get("reasoning") or "")})
        elif action == "none":
            logger.info(f"Trade result: {routed}")
            log_event({"event": "pass", "coin": coin,
                       "reasoning": (analysis.get("reasoning") or "")[:500],
                       "llm_confidence": routed.get("llm_confidence"),
                       "llm_model": routed.get("llm_model"),
                       "ai_down": routed.get("ai_down"),
                       "composite_score": routed.get("composite_score"),
                       "volume_spike_fired": routed.get("volume_spike_fired"),
                       "breakout_fired": routed.get("breakout_fired"),
                       "momentum_burst_fired": routed.get("momentum_burst_fired"),
                       "daily_mover_fired": routed.get("daily_mover_fired"),
                       "slow_burn_count": routed.get("slow_burn_count"),
                       "whale_fired": routed.get("whale_fired"),
                       "chronos_median": routed.get("chronos_median_pct"),
                       "chronos_aligned_if_long": routed.get("chronos_aligned_if_long"),
                       "chronos_aligned_if_short": routed.get("chronos_aligned_if_short"),
                       "chronos_error": routed.get("chronos_error"),
                       "chronos3_median": routed.get("chronos3_median_pct"),
                       "chronos3_aligned_if_long": routed.get("chronos3_aligned_if_long"),
                       "chronos3_aligned_if_short": routed.get("chronos3_aligned_if_short"),
                       "chronos3_tail_pct": routed.get("chronos3_tail_pct"),
                       "chronos3_error": routed.get("chronos3_error")})
        elif action == "unknown":
            log_event({"event": "error", "coin": coin,
                       "error": f"unhandled verdict {routed['verdict']!r}"})
    except Exception as e:
        # repr(e) not str(e): a bare exception (e.g. some httpx errors)
        # stringifies to "" and produced blank "Error processing X:" lines.
        detail = repr(e) if str(e) == "" else str(e)
        logger.error(f"Error processing {coin}: {type(e).__name__}: {detail}")
        log_event({"event": "error", "coin": coin,
                   "error": f"{type(e).__name__}: {detail}"})


# ── Fast-exit daemon (lighter-cadence DSL pass for held positions) ──────────
# The main-loop DSL monitor pass samples once per full scan cycle (~3 min+
# under LLM load), so an intrabar spike that round-trips inside one candle
# can be missed entirely by the mid-only peak (GRASS 2026-08-26: price spiked
# +1.37% for ~10 min, the sampled peak only reached +0.73%, the phase-2
# trailing floor never armed, and the position rode out to the 240-min
# stale_flat_timeout at a loss instead of exiting at a small profit). This
# daemon closes that gap: while a position is open it re-checks the DSL floors
# every N seconds, ratcheting each tracker's peak from the FRESH 1m candle
# high/low (not just the sampled mid) so a wick can no longer be missed.
#
# Safety: it only (a) ratchets peaks — a monotonic, additive update — and
# (b) closes via the same idempotent close_position_market the main loop uses
# (reduce-only, verified-flat, @serialized + tracker-registry locks), so a
# rare daemon-vs-mainloop double close is a harmless no-op, never a double-spend.
def _fast_exit_daemon() -> None:
    while True:
        try:
            fe_cfg = (read_agent_config().get("dsl_exit") or {})
            interval_s = float(fe_cfg.get("fast_exit_interval_sec", 15) or 15)
            if interval_s <= 0:
                # Explicitly disabled via config.
                time.sleep(30)
                continue
            if not active_position_coins():
                # No position open — sleep and re-poll. This is the normal
                # idle state; active_position_coins() is an in-memory read.
                time.sleep(max(5.0, min(interval_s, 30.0)))
                continue
            exits = fast_exit_pass()
            for ex in exits:
                coin = ex["coin"]
                lev = ex.get("leverage", 1)
                lpct = ex.get("leveraged_pct", ex.get("unrealized_pct", 0) * lev)
                logger.info(f"[dsl-fast] Closing {coin} {ex.get('side','?')} ({lev}x): "
                            f"{ex['reason']} (margin {lpct:+.2f}% · spot {ex.get('unrealized_pct',0):+.2f}%)")
                res = close_position_market(coin, ex["reason"])
                evt = {
                    "event": "dsl_exit_fast",
                    "coin": coin,
                    "side": ex.get("side"),
                    "leverage": lev,
                    "reason": ex["reason"],
                    "unrealized_pct": round(ex.get("unrealized_pct", 0), 4),
                    "executed": bool(res.get("ok")),
                    "detail": res.get("order_id") or res.get("noop") or res.get("error"),
                }
                if res.get("realized_pnl_pct") is not None:
                    evt["fill_px"] = res.get("fill_px")
                    evt["entry_px"] = res.get("entry_px")
                    evt["realized_pnl_pct"] = res.get("realized_pnl_pct")
                log_event(evt)
        except Exception as e:
            # Never let the daemon die — a bad tick just logs and backs off.
            logger.error(f"[dsl-fast] pass error: {type(e).__name__}: {e}")
        time.sleep(max(5.0, min(float((read_agent_config().get("dsl_exit") or {}).get("fast_exit_interval_sec", 15) or 15), 60.0)))


threading.Thread(target=_fast_exit_daemon, name="hermes-fast-exit", daemon=True).start()
logger.info("[dsl-fast] fast-exit daemon started (lighter-cadence DSL checks for held positions)")


def _run_hard_killswitch(_cfg, equity, positions, daily_pnl):
    """The daily_loss GATE (risk_gates) only blocks NEW entries — it can't
    close what's already open, so a losing book OVERSHOOTS the limit as
    positions keep bleeding to their DSL stops (2026-06-09: hit -$35 vs a
    -$30 cap). Make the floor HARD: once the day's loss breaches the limit,
    FLATTEN every open position so the loss can't run further. The gate then
    keeps re-entry blocked while the halt timer runs (breakable on
    recovery — see risk_gates.daily_loss). Guarded by equity>0: every
    degraded/partial-read path in _sync_account_state returns equity=0 (and
    preserves last-known-good daily_pnl), so a bad read can NEVER trigger a
    flatten. Idempotent: after flattening, the next tick's positions are
    empty so it won't re-fire. 2026-09-02: the flatten uses
    flatten_daily_kill_usd = effective_daily_kill_usd × flatten_mult
    (default 1.25) — deliberately HIGHER than the entry gate / halt so
    the open book has a grace band (-T .. -mult*T) to claw the day back
    above the release band and clear the halt early; a flat flatten at
    T would pin the equity-based daily PnL red and make early release
    unreachable. pct=0 disables the gate, halt AND flatten.

    2026-10-03 (first-ever fire, on a phantom -$948.16 from a degraded
    partial-dex aggregate): two hardenings —
    (a) the decision goes through the pure hard_killswitch_should_fire(),
        which refuses to act while memory's plausibility filter has an
        outstanding REJECTED equity read (clean_read=False);
    (b) the flatten now ARMS the daily-halt timer (same timer the entry
        gate honors): the 10-03 kill flattened the book but left no halt,
        so the bot opened a new position 2 minutes later.
    """
    from hermes_trader.agents.risk_gates import hard_killswitch_should_fire
    _fire, _kill_thr = hard_killswitch_should_fire(
        _cfg, equity, positions, daily_pnl,
        clean_read=not memory.last_read_suspect())
    if not _fire:
        return
    logger.warning(
        f"[killswitch] HARD daily-loss floor breached: PnL ${daily_pnl:.2f} "
        f"<= -${_kill_thr:.2f} (equity-relative) — flattening {len(positions)} open "
        f"position(s) to cap the loss")
    for _p in positions:
        _coin = (_p.get("position") or {}).get("coin")
        if not _coin:
            continue
        try:
            _res = close_position_market(_coin, "killswitch_daily_loss")
            logger.warning(f"[killswitch] flattened {_coin}: ok={_res.get('ok')}")
        except Exception as _e:
            logger.error(f"[killswitch] failed to flatten {_coin}: {_e}")
    # Arm the daily-halt timer (risk_gates.daily_loss_kill_switch honors it;
    # the executor path clears it early on recovery). halt_min +
    # early-release semantics are identical to the entry-path halt
    # (memory.arm_daily_halt survives the UTC roll).
    from datetime import datetime as _dt_kill, timezone as _tz_kill
    _halt_cfg_k = _cfg.get("daily_loss_halt") or {}
    _halt_min_k = float(_halt_cfg_k.get("halt_min", 360) or 360)
    memory.arm_daily_halt(
        _halt_min_k,
        utc_day=_dt_kill.now(_tz_kill.utc).strftime("%Y-%m-%d"))
    log_event({"event": "hard_killswitch", "daily_pnl": round(daily_pnl, 2),
               "limit": _kill_thr, "flattened": len(positions),
               "halt_armed_min": _halt_min_k})


while True:
    try:
        # ── Heartbeat: refresh equity / positions before scanning ──────────
        equity, positions, available, spot_usdc, queried_dexes, state = _sync_account_state()
        daily_pnl = memory.get_daily_pnl()
        if equity <= 0 and spot_usdc > 0:
            logger.warning(
                f"[heartbeat] perp equity $0 but ${spot_usdc:.2f} USDC idle in "
                f"spot — transfer spot->perp to enable trading.")
        # Compact config snapshot for the heartbeat line — surfaces what the
        # bot is currently tuned to do without forcing the watcher to pop
        # open `.agent-config.json`. Read fresh each tick so a hot-reloaded
        # config is reflected in the next heartbeat.
        _cfg = read_agent_config()
        # Per-dex breakdown so the dashboard can show where USDC + free
        # margin actually sits (main vs xyz vs km, etc).
        dex_equity = {k: round(float(v), 2) for k, v in (state.get("dex_equity") or {}).items()}
        dex_available = {k: round(float(v), 2) for k, v in (state.get("dex_available") or {}).items()}
        log_event({
            "event": "loop_heartbeat",
            "equity": round(equity, 4),
            "available": round(available, 4),
            "dex_equity": dex_equity,
            "dex_available": dex_available,
            "spot_usdc": round(spot_usdc, 4),
            "daily_pnl": round(daily_pnl, 4),
            "open_positions": len(positions),
            "config": {
                "mode": _cfg.get("mode"),
                "frac": _cfg.get("equity_fraction_per_trade"),
                "lev": _cfg.get("leverage"),
                "max_conc": _cfg.get("max_concurrent"),
                "notional_cap": _cfg.get("max_total_notional_pct"),
                "cool_min": _cfg.get("cooldown_min"),
                "min_conf": _cfg.get("min_ai_confidence"),
                "kill": _cfg.get("daily_kill_pct_of_equity"),
                "crypto": bool(_cfg.get("enable_crypto", True)),
                "hip3": bool(_cfg.get("enable_hip3", False)),
            },
        })
        # Publish the position list so the dashboard can render the table
        # without its own fetch_account_state call (which, sharing this IP,
        # was doubling HL load and tripping per-IP rate limits).
        write_snapshot(positions)

        # ── HARD daily-loss kill-switch ─────────────────────────────────────
        # See _run_hard_killswitch below for the full rationale + history.
        _run_hard_killswitch(_cfg, equity, positions, daily_pnl)

        # ── DSL exit pass ───────────────────────────────────────────────────
        # Reconcile trackers with live exchange positions (handles restarts,
        # manual closes, externally-filled SLs), then market-close anything
        # whose dynamic floor was breached.
        try:
            _stale_recs = rehydrate_from_exchange(
                positions,
                default_leverage=int(_cfg.get("leverage", 1) or 1),
                queried_dexes=queried_dexes)
            # Two record kinds ride back (see rehydrate_from_exchange): whole
            # trackers dropped as stale, and live-position size SHRINKS.
            _scale_recs = [r for r in _stale_recs if r.get("kind") == "scale_out"]
            _stale_recs = [r for r in _stale_recs if r.get("kind") != "scale_out"]
            if _stale_recs:
                # A tracker vanished from the exchange without going through
                # close_position_market — usually an exchange-side SL/TP fill.
                # Settle it NOW (CLOSE row + outcome store + loss cooldown)
                # instead of leaving the ledger OPEN and re-entry unblocked
                # until the next restart's reconcile (ZETA 2026-09-13).
                settle_stale_closes(_stale_recs, memory=memory,
                                    read_agent_config=read_agent_config,
                                    log_event=log_event)
            # include_hip3=True so xyz:MU / vntl:* etc. get fresh mids each
            # cycle — without them, monitor_exits has no price for HIP-3
            # trackers and their peak/floor never advance (dashboard shows
            # "no DSL" indefinitely and DSL stop never fires on HIP-3).
            mids = get_all_hl_mids(include_hip3=True)
            if _scale_recs:
                # Exchange-side TP scale-out half booked NOW as a SCALE_OUT
                # ledger event (the final CLOSE only books the remainder —
                # TAO 2026-09-21 under-reported by its banked half). Mids are
                # the fallback estimate when no single fill attributes.
                settle_scale_outs(_scale_recs, mids=mids,
                                  log_event=log_event)
            exits = monitor_exits(mids)
            for ex in exits:
                coin = ex["coin"]
                lev = ex.get("leverage", 1)
                lpct = ex.get("leveraged_pct", ex["unrealized_pct"] * lev)
                logger.info(f"[dsl] Closing {coin} {ex.get('side','?')} ({lev}x): "
                            f"{ex['reason']} (margin {lpct:+.2f}% · spot {ex['unrealized_pct']:+.2f}%)")
                res = close_position_market(coin, ex["reason"])
                # The close response carries authoritative realized PnL when
                # the order filled with a parseable avgPx — prefer it over the
                # tick-time estimate, which is gross of fees and off by the
                # fill slippage.
                evt = {
                    "event": "dsl_exit",
                    "coin": coin,
                    "side": ex.get("side"),
                    "leverage": lev,
                    "reason": ex["reason"],
                    "unrealized_pct": round(ex["unrealized_pct"], 4),
                    "leveraged_pct": round(lpct, 4),
                    "executed": bool(res.get("ok")),
                    "detail": res.get("order_id") or res.get("noop") or res.get("error"),
                }
                if res.get("realized_pnl_pct") is not None:
                    evt["fill_px"] = res.get("fill_px")
                    evt["entry_px"] = res.get("entry_px")
                    evt["realized_spot_pct"] = res.get("spot_pct")
                    evt["realized_pnl_pct"] = res.get("realized_pnl_pct")
                    evt["fees_pct"] = res.get("fees_pct")
                log_event(evt)
        except Exception as e:
            logger.error(f"[dsl] monitor pass failed: {e}")
            log_event({"event": "error", "scope": "dsl_monitor", "error": str(e)})

        if str(_cfg.get("mode", "OFF")).upper() == "OFF":
            logger.info("[mode] OFF — skipping scan/research/execution; exits still monitored")
            _last_progress_ts = time.time()
            logger.info(f"Sleeping {scan_interval}s until next scan...")
            time.sleep(scan_interval)
            continue

        # Refresh the universe on a TTL so prevDayPx / dayNtlVlm / funding track
        # the live market instead of freezing at loop-start (stale fields make
        # the scanner rank yesterday's movers — see HERMES_UNIVERSE_REFRESH_S).
        if universe_refresh_s > 0 and (time.time() - _last_universe_refresh) >= universe_refresh_s:
            try:
                universe = get_universe(force_refresh=True, include_hip3=_enable_hip3)
                # T4.4 port (upstream 16a2a0a98f9d, config-toggle shape): apply the
                # optional tradable_universe allowlist (empty/absent = no
                # restriction). Reuses this tick's _cfg hot-read.
                universe = filter_universe(universe, _cfg.get("tradable_universe") or [])
                _last_universe_refresh = time.time()
                logger.info(f"Universe refreshed: {len(universe)} markets")
            except Exception as e:
                logger.warning(f"[universe] periodic refresh failed, keeping prior snapshot: {e}")

        logger.info("Scanning markets...")
        # Hot-read the scan gate from this tick's agent config (t_b1d64fe2);
        # log only when the effective bar actually moves.
        _gate_now = resolve_scan_gate(_cfg, _gate_static)
        if _gate_now != min_score:
            logger.info(f"[scan] composite gate hot-update: {min_score} -> {_gate_now}")
            min_score = _gate_now
        results = scan_once(universe=universe, min_score=min_score, config=config)
        _last_progress_ts = time.time()  # scan survived; research heartbeats per coin
        logger.info(f"Scan found {len(results)} triggers")
        # Per-cycle heartbeat — proof of life even when nothing triggers.
        # `coin_scores` carries the composite score for each trigger so the
        # feed can show *why* a coin was picked, not just that it was.
        log_event({"event": "scan", "triggers": len(results),
                   "coins": [p['coin'] for p in results],
                   "coin_scores": [{"coin": p['coin'],
                                    "score": round(p.get('composite_score', 0), 1),
                                    "triggers": [t['name'] for t in p.get('triggers', []) if t.get('fired')]}
                                   for p in results]})

        # Pre-research dedupe cache: coin → last research timestamp this run.
        # Prevents burning AI tokens on a setup that's still in cooldown from a
        # prior cycle. The execute-time `cooldown_gate` is still in place as the
        # authoritative backstop; this just stops the paid LLM call early.
        _cfg_cd = read_agent_config()
        cooldown_min = float(_cfg_cd.get("cooldown_min", 60))
        cooldown_ms = cooldown_min * 60_000
        # How often a HELD coin is re-researched for a possible AI CLOSE. We
        # don't pay for a "hold" PASS every scan — the DSL engine handles fast
        # exits in real time; the AI close-check is the slower structural-flip
        # judgment and only needs an occasional refresh.
        held_research_ms = float(_cfg_cd.get("held_research_interval_min", 10)) * 60_000
        # Newest trade timestamp per coin (NOT oldest — see the method docstring;
        # the prior inline `setdefault` kept the oldest, so a coin traded twice
        # in the window paid for redundant LLM research every cycle).
        # 2026-09-02: cooldown_floor_ts_by_coin — floors at the newest CLOSE
        # too, matching the executor's close-armed `cooldown_min` (a coin whose
        # position just exited stays in its cooldown window; research would
        # only be gate-refused anyway). Held coins are exempt below.
        recent_trades_by_coin = memory.cooldown_floor_ts_by_coin()
        held_coins = memory.open_position_coins()
        # Blocklisted coins can never execute (coin_filter gate blocks them), so
        # we skip the paid LLM research for any we don't hold — see the else
        # branch below. Held blocklisted coins are exempt (AI must keep the
        # ability to CLOSE). Read once per scan from the hot-reloaded config.
        _blocklist = set(_cfg_cd.get("coin_blocklist", []) or [])
        now_ms = int(time.time() * 1000)

        # ALIGNED-SHORT lane shadow accrual (board t_2e23804b): take this
        # scan's probe records right after scan_once (the probe list is the
        # per-cycle side channel, like the data-gap counters). Emission runs
        # AFTER the research phase below so conf-if-asked reflects this
        # cycle's seat calls. Take ALWAYS (even when the lane is disabled) to
        # keep the channel drained.
        _as_lane_cands = take_aligned_short_lane_candidates()

        # Research + execute on a bounded thread pool so the (slow) LLM calls
        # overlap instead of serializing. scan_once returns triggers sorted by
        # composite_score DESC, so submitting in order preserves priority (the
        # pool dispatches the highest-score coins first). research_max_workers
        # =1 keeps today's exact sequential behavior; set it to the LLM
        # server's slot count to actually parallelize the research phase.
        # Guaranteed re-evaluation for held coins that went QUIET (never
        # triggered this scan, no close-check for `held_reval_min_age_min`).
        # Runs AFTER the scan so `results` is known; empty list when nothing
        # qualifies, and the helper is failure-safe (never raises).
        _forced = _forced_held_reeval(results, _cfg_cd, held_coins)
        # Held positions get the FIRST worker slots (order_worklist): the
        # dsl-fast guard covers seconds, the research verdict covers
        # structure, and a held coin's verdict must never queue behind
        # fresh-entry candidates. Fresh candidates keep their composite-
        # score order within the fresh group.
        _worklist = order_worklist(list(results) + _forced, held_coins)
        _n_research = max(1, len(_worklist))
        # Clamp workers to [1, n_triggers]; a malformed config value falls back
        # to 1 (sequential) rather than blowing up the scan.
        _workers = compute_research_workers(_cfg_cd, _n_research)
        _ctx = {
            "now_ms": now_ms,
            "held_coins": held_coins,
            "held_research_ms": held_research_ms,
            "cooldown_ms": cooldown_ms,
            "recent_trades_by_coin": recent_trades_by_coin,
            "blocklist": _blocklist,
            "cfg_cd": _cfg_cd,
        }
        if _workers == 1:
            # Sequential path (default): exactly today's behavior.
            for perception in _worklist:
                _process_coin(perception, _ctx)
        else:
            logger.info(f"Research phase: {len(_worklist)} trigger(s) ({len(_forced)} forced re-eval) on {_workers} worker(s)")
            with ThreadPoolExecutor(max_workers=_workers, thread_name_prefix="research") as _pool:
                _futures = [_pool.submit(_process_coin, perception, _ctx) for perception in _worklist]
                # _process_coin swallows per-coin errors (logged + session event);
                # .result() still surfaces any uncaught one so it can't be lost.
                for _fut in as_completed(_futures):
                    _fut.result()
                    _last_progress_ts = time.time()
        # ALIGNED-SHORT lane WOULD-ADMIT emit (board t_2e23804b) — shadow
        # accrual only: risk_gates.aligned_short_lane_emit logs
        # [aligned-short-lane][SHADOW] lines for this scan's candidates with
        # live slot/position/conf context, and NOTHING here enters the entry
        # path. Failure-isolated: a broken lane pass must never break the
        # trading cycle.
        if _as_lane_cands:
            try:
                from hermes_trader.agents.risk_gates import aligned_short_lane_emit
                _open = memory.open_position_coins()
                _conf_map: dict = {}
                for _a in memory.get_recent_analyses(limit=64):
                    if _a.get("coin") and int(_a.get("created_at", 0) or 0) >= now_ms:
                        _conf_map[_a["coin"]] = _a.get("confidence")
                aligned_short_lane_emit(
                    _as_lane_cands,
                    _cfg_cd.get("aligned_short_lane") or {},
                    open_coins=_open,
                    slots_used=len(_open),
                    max_slots=int(_cfg_cd.get("max_concurrent", 8) or 8),
                    conf_by_coin=_conf_map,
                )
            except Exception as _ale:
                logger.warning(f"[aligned-short-lane] shadow emit pass failed: {_ale}")
        # ALIGNED-SHORT lane LIVE admission (board t_2e23804b) — the promotion
        # experiment, owner call 2026-10-30: aligned_short / aligned_dn4h,
        # deep bucket, mom6h_net <= mom_max_pct, ARMED tape
        # ((drift<=btc24_max_pct AND vol>=vol_min_pct) OR net6h<=net6h_max_pct)
        # with the btc24_min_pct depth ceiling, inside its OWN
        # max_lane_slots (5) on top of the shared max_concurrent pool. Inert
        # unless aligned_short_lane.live.enabled is true, and the entry itself
        # only clears the conf floors while
        # runner_entry_gate.cohort_admissions["mechanical/aligned_short_live"]
        # exists — so KILL SWITCH = drop that key or set live.enabled false;
        # either way it hot-reloads in ~60s, no recreate. Every other live gate
        # (incl. min_short_volume_usd) plus sizing, brackets and the DSL exit
        # applies unchanged; each entry lands in the ledger with
        # config_snapshot.lane so the lane's book is separable from seat trades.
        # Failure-isolated like the emit pass.
        _as_lane_live_cfg = _cfg_cd.get("aligned_short_lane") or {}
        _as_live = _as_lane_live_cfg.get("live")
        if _as_lane_cands and isinstance(_as_live, dict) and \
                bool(_as_live.get("enabled", False)):
            try:
                from hermes_trader.agents.risk_gates import (
                    aligned_short_lane_live_admit,
                    build_aligned_short_lane_analysis,
                    lane_reject_reason,
                )
                from hermes_trader.ledger import count_open_with_lane
                _lane_tag = str(_as_live.get("cohort_tag",
                                             "aligned_short_live")).strip().lower()
                _open_lane = memory.open_position_coins()
                _specs = aligned_short_lane_live_admit(
                    _as_lane_cands,
                    _as_lane_live_cfg,
                    open_coins=_open_lane,
                    slots_used=len(_open_lane),
                    max_slots=int(_cfg_cd.get("max_concurrent", 8) or 8),
                    lane_open=count_open_with_lane(_lane_tag),
                    last_entry_ts_by_coin=memory.latest_trade_ts_by_coin(200),
                )
                for _spec in _specs:
                    # Per-spec isolation (go-live review 2026-10-31): one bad
                    # order must not starve the rest of this cycle's admits.
                    # Failure direction stays safe — a throw loses that entry,
                    # it never force-enters one.
                    try:
                        _res = maybe_execute(build_aligned_short_lane_analysis(_spec))
                        # Gate blocks return `blocked_by` (list), not `reason` —
                        # printing only reason made every reject of the 9/10
                        # rejected LIVE admits invisible in the log (go-live
                        # accrual audit 2026-11-06; decode centralized + pinned
                        # board t_c777983d).
                        _why = lane_reject_reason(_res)
                        logger.warning(
                            f"[aligned-short-lane][LIVE] {_spec.get('coin')} "
                            f"maybe_execute -> executed={_res.get('executed')} "
                            f"reason={_why}")
                    except Exception as _lex:
                        logger.warning(
                            f"[aligned-short-lane][LIVE] {_spec.get('coin')} "
                            f"maybe_execute RAISED {_lex} — entry dropped, "
                            f"remaining specs continue")
            except Exception as _lle:
                logger.warning(f"[aligned-short-lane] live admit pass failed: {_lle}")
        _last_progress_ts = time.time()  # watchdog: a full cycle completed
        logger.info(f"Sleeping {scan_interval}s until next scan...")
        time.sleep(scan_interval)

    except KeyboardInterrupt:
        logger.info("Trading loop stopped by user")
        log_event({"event": "loop_stop"})
        break
    except Exception as e:
        logger.error(f"Trading loop error: {e}")
        log_event({"event": "error", "error": str(e)})
        logger.info("Sleeping 60s before retry...")
        time.sleep(60)
