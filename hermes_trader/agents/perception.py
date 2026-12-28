"""Perception scan engine — sweeps Hyperliquid markets for trigger signals.

Fetches candles, runs trigger detection, and returns candidates that meet the
composite-score threshold. Scans fan out across threads; volume pre-filtering
limits the sweep to the top-N markets by 24h volume to stay within HL's
1200 weight/minute rate limit (candle fetch = 20 weight each).
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from hermes_trader.agents.config import get_config
from hermes_trader.client.hl_client import fetch_all_mids, fetch_hl_candles
from hermes_trader.client.universe import get_universe
from hermes_trader.indicators import triggers as trigger_mod
from hermes_trader.indicators.math import atr, ema as _ema_fn
from hermes_trader.models.types import Candle, TriggerHit

logger = logging.getLogger(__name__)

# ── Feed freshness: data-gap accounting (Phase-0 hardening) ──────────────────
# A coin whose candle fetch comes back empty/short is treated as "no trigger"
# (perception returns (True, None)) — which is INDISTINGUISHABLE from a real
# no-signal. So a big mover we simply failed to read looks identical to one we
# evaluated and skipped. We now count those per scan (thread-safe; scan fans out
# over a ThreadPoolExecutor) and surface the count in the scan summary so a
# silent data gap is visible, not invisible. Observability only — no behavior
# change to what gets traded.
_data_gap_lock = threading.Lock()
_data_gap_count = 0


def _reset_data_gaps() -> None:
    global _data_gap_count
    with _data_gap_lock:
        _data_gap_count = 0


def _note_data_gap() -> None:
    global _data_gap_count
    with _data_gap_lock:
        _data_gap_count += 1


def _get_data_gaps() -> int:
    with _data_gap_lock:
        return _data_gap_count


# HIP-3 prefilter drop counter (same lock pattern as data gaps — the scan
# fans out across threads). Per-coin drop lines are DEBUG (invisible at the
# prod log level), so this aggregate on the INFO scan summary is the ONLY
# production visibility into how much research the prefilter saved.
_prefilter_lock = threading.Lock()
_prefilter_drop_count = 0


def _reset_prefilter_drops() -> None:
    global _prefilter_drop_count
    with _prefilter_lock:
        _prefilter_drop_count = 0


def _note_prefilter_drop() -> None:
    global _prefilter_drop_count
    with _prefilter_lock:
        _prefilter_drop_count += 1


def _get_prefilter_drops() -> int:
    with _prefilter_lock:
        return _prefilter_drop_count

# ── Candle cache (module-level, shared across ticks) ──────────────────────────

_candle_cache: Dict[str, Dict[str, Any]] = {}


def _make_cache_key(coin: str, interval: str, count: int) -> str:
    return f"{coin}:{interval}:{count}"


def _fetch_candles_sync(
    coin: str,
    interval: str,
    count: int,
    cache_ttl_ms: int,
    max_retries: int = 3,
    backoff_base: float = 2.0,
) -> Optional[List[Candle]]:
    """Fetch candles from the SDK with in-memory caching and retry on 429."""
    key = _make_cache_key(coin, interval, count)
    cached = _candle_cache.get(key)
    if cached and (time.time() * 1000 - cached["cached_at"]) < cache_ttl_ms:
        return cached["candles"]

    for attempt in range(max_retries):
        try:
            candles = fetch_hl_candles(coin, interval, count)
            if not candles:
                return None
            _candle_cache[key] = {"candles": candles, "cached_at": time.time() * 1000}
            return candles
        except Exception as e:
            err_str = str(e).lower()
            if attempt < max_retries - 1 and ("429" in err_str or "rate" in err_str or "connection" in err_str or "timeout" in err_str):
                wait = backoff_base ** attempt
                logger.warning(f"[candles] rate-limited/connection error for {coin} {interval}, retry {attempt+1}/{max_retries} in {wait:.1f}s")
                time.sleep(wait)
            else:
                logger.error(f"[candles] failed for {coin} {interval}: {e}")
                return None

    return None


# ── HIP-3 pre-research composite pre-filter ──────────────────────────────────

def _hip3_prefilter_verdict(score: float, hits: List[Any], market: Dict[str, Any],
                            config: Dict[str, Any]) -> Tuple[bool, bool]:
    """Decide whether a HIP-3 candidate dies at the executor's composite floor.

    Pure — no logging, no I/O (decision-function purity rule). Returns
    ``(drop, shadow)``:
      * ``drop=True, shadow=False`` — hard-drop this candidate pre-research;
      * ``drop=True, shadow=True``  — would drop; caller logs the accrual and
        lets it through (shadow counterfactual);
      * ``drop=False``              — no opinion (not HIP-3, feature off, or
        short lane open).

    Rationale (2026-09-22): while HIP-3 was on, the executor's long-side floor
    ``runner_entry_gate.min_hip3_composite`` sat AFTER full LLM research — 2,176
    research cycles completed and then died there (observed composite p50 25 /
    p90 38 / p99 43 vs bar 50; only 2/1908 blocks were at/over 50). Pre-applying
    the same rule in perception stops paying research for doomed candidates.

    The bar is read from the SAME key the executor uses, so scan and gate can
    never disagree. Fail-safe: no ``dex`` on the market or feature off ⇒ no-op.

    Short lane preserved: the executor's floor only guards LONGS (the short
    branch returns before it), so a candidate with a fired down-side surfacing
    trigger (downtrendMomentum / bearishReversalCandle) is NOT dropped — it can
    still reach research and be judged SHORT without ever facing the floor.
    """
    if not market.get("dex"):
        return (False, False)
    pf = config.get("hip3_scan_prefilter") or {}
    if not bool(pf.get("enabled", False)):
        return (False, False)
    bar = float((config.get("runner_entry_gate") or {}).get("min_hip3_composite", 50.0))
    short_lane = any(
        h["name"] in ("downtrendMomentum", "bearishReversalCandle") and h.get("fired")
        for h in hits)
    if score >= bar or short_lane:
        return (False, False)
    return (True, bool(pf.get("shadow_mode", False)))


# ── Lane shadow probe: ALIGNED-SHORT + EARLY-LONG tag variant ───────────────
# (board t_2e23804b; SPEC ADDENDUM 2026-10-22, review round-1)
# The probe evaluates BOTH sides of the lane family and rides the records on
# a side channel, with cut attributes so the accrual arbitrates sub-rules
# across regimes:
#   lane=aligned_short (the proven cell, entry rule UNCHANGED): dn-momentum
#   selloff (6h close-to-close net <= -mom_pct, momentum-shadow semantics)
#   ALIGNED with the 4h trend (ema8(4h) < ema21(4h)) — a SHORT the live path
#   never admits.
#   lane=early_long (TAG variant, tagged not filtered): up arm evaluated and
#   6h net >= +mom_pct and composite >= bar. The promising cells from the
#   early-upswing decomp are recorded in `variant` (momhi_1dF = 1d not
#   bullish + net >= +mom_hi; struct_1dT = 1d bullish + 1h-structure flags
#   fired; aligned = fully aligned 4hT+1dT); rows matching none ride as
#   other_upfired. Anti-rules (nearx bucket, tapeup-only aligned longs) are
#   RECORDED at emit time, never a block in shadow v1.
# The accrual question — would the live DSL exit mirror (max_loss 5 /
# protect 1 / retrace .25 / breach n=2 / stale 720m, per scratch/_optD2_walk
# books: NOTIONAL 316.86, FEE_RT 0.017) make money on these cohorts, in
# which slot order? — is priced offline by joining the WOULD ADMIT lines to
# 5m history (lane_priority on the line fixes the slot-order question).
# Observer plumbing, mirroring the data-gap counter pattern: the scan thread
# appends candidate records to a lock-guarded list; the trading loop takes
# them after scan_once and risk_gates.aligned_short_lane_emit turns them into
# [aligned-short-lane][SHADOW] lines with the live slot/position/conf
# context. Surfacing/research/execution bytes are UNTOUCHED — the probe
# never gates or bypasses anything, and it pays its extra 4h/1d candle
# fetches only for coins that already pass the cheap 5m preconditions.
_lane_lock = threading.Lock()
_lane_candidates: List[Dict[str, Any]] = []

# The 1h-structure flags that define the pullback-in-1d-uptrend early-long
# cell (parent t_757ed56a decomp 2026-10-22). Names are the trigger-engine
# hits; higherLows1h carries weight 0 but is still evaluated.
_LANE_STRUCT_FLAGS = ("higherLows1h", "trendFlip1h", "volumeBuildup1h")


def take_aligned_short_lane_candidates() -> List[Dict[str, Any]]:
    """Drain and return this scan's lane candidate probes (both lanes)."""
    with _lane_lock:
        out = list(_lane_candidates)
        _lane_candidates.clear()
    return out


def _note_lane_candidate(cand: Dict[str, Any]) -> None:
    with _lane_lock:
        _lane_candidates.append(cand)


# ── Shorter-timeline SHORT attributes (board CEILING-SOLIDARITY t_6c8beaa5) ──
# The 24h tape band is blind during a multi-day plummet; the probe records the
# SHORT-horizon legs the solidarity shadow lane prices, from the SAME 5m candle
# slice it already holds (no new fetch):
#   coin1h_net_pct   close-to-close net over 12 bars (~1h), %.
#   low4h_age_min    minutes since the lowest 5m LOW of the trailing 4h (48
#                    bars) — the front clock, same math as the regime tape.
#   vwap15_dist_pct  last close vs the 15m (3-bar) volume-weighted typical
#                    price, % — >= 0 means the bounce has already reclaimed
#                    the mean (the no-bounce arm wants it below 0).
# Missing/unreadable candle columns degrade each key to None (no-opinion),
# never a raise; attributes ride SHORT records only (early_long byte-identical).
_SOL_VWAP_BARS = 3   # 15m of 5m bars
_SOL_LOW_BARS = 48   # 4h of 5m bars


def _finite(raw: Any) -> Optional[float]:
    """Candle column -> finite float, anything else -> None.

    Bare float() accepts inf/nan (json and a poisoned feed both carry them),
    and those values poison comparisons/ratios downstream; the tag's own
    _as_finite_float would mask them as n/a, so filter here at the producer.
    """
    try:
        v = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _solidarity_short_attrs(candles: List[Candle]) -> Dict[str, Any]:
    """Record-only SHORT-horizon attributes for the solidarity shadow lane."""
    out: Dict[str, Any] = {"coin1h_net_pct": None, "low4h_age_min": None,
                           "vwap15_dist_pct": None}
    last_c = _finite(candles[-1].c) if candles else None
    try:
        closes = [v for v in (_finite(c.c) for c in candles)
                  if v is not None and v > 0]
        if last_c is not None and len(closes) >= 13 and closes[-13] > 0:
            out["coin1h_net_pct"] = round(
                (closes[-1] / closes[-13] - 1) * 100, 3)
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        seg = [v for v in (_finite(c.l) for c in candles[-_SOL_LOW_BARS:])
               if v is not None]
        if len(seg) >= _SOL_LOW_BARS:
            k = min(range(len(seg)), key=lambda j: seg[j])
            out["low4h_age_min"] = float((len(seg) - 1 - k) * 5)
    except (AttributeError, TypeError, ValueError):
        pass
    if last_c is not None:
        try:
            bars = []
            for c in candles[-_SOL_VWAP_BARS:]:
                h, l, cl, v = _finite(c.h), _finite(c.l), _finite(c.c), _finite(c.v)
                if None in (h, l, cl, v) or v <= 0:
                    bars = None
                    break
                bars.append((h, l, cl, v))
            if bars and len(bars) == _SOL_VWAP_BARS:
                den = sum(b[3] for b in bars)
                tp = sum(((b[0] + b[1] + b[2]) / 3.0) * b[3] for b in bars)
                vwap = tp / den
                if vwap > 0:
                    out["vwap15_dist_pct"] = round((last_c / vwap - 1) * 100, 3)
        except (AttributeError, TypeError, ValueError):
            pass
    return out


def _aligned_short_probe(
    coin: str,
    candles: List[Candle],
    mid: float,
    score: float,
    hits: List[TriggerHit],
    lane_cfg: Dict[str, Any],
    config: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Evaluate ONE lane candidate probe. None = no candidate / no opinion.

    Shared cheap stage (5m only): 6h close-to-close net (same primitive the
    [momentum-shadow] line uses, _sustained_move_pct over trendMomentumLook-
    back bars — deliberately NOT the arm's live fired flag: momentum_theil-
    sen is LIVE, so `fired` answers with the Theil-Sen scalar, while the lane
    cohort is defined by the net rule the accrual scripts price), composite
    >= comp_bar, and the relevant arm EVALUATED (not insufficient_history —
    keeps the probe honest about arm presence; the net rule carries the
    direction).

      side=short  -> lane=aligned_short, gated on ema8(4h) < ema21(4h)
                     (4h closes as fetched; last bar is the forming one —
                     the live read at scan time; the review re-derives both
                     EMAs from the logged values anyway, so both ride).
      side=long   -> lane=early_long, only when lane_cfg early_long_enabled
                     (code default OFF: a code deploy stays byte-identical
                     until the config flip). TAGGED not filtered: variant
                     tags the matched cells, everything else accrues as
                     other_upfired. Needs the 1d EMAs (same fast/slow pair) —
                     this branch alone pays the 1d fetch.

    Attributes on every record: ema4h_dist_pct (signed, (f-s)/s*100) and
    ema4h_bucket (deep = |dist| >= nearx_band_pct (0.7), nearx = the
    anti-cell near-cross band — recorded, never blocked).

    BTC tape is a LOG field, not a block, in shadow v1 — btc_tape_activity()
    is read by the emitter, not here.

    Pure w.r.t. everything but the TTL-cached 4h (both sides) and 1d
    (early-long only) candle fetches — only for coins that already passed
    the 5m preconditions."""
    thresholds = config.get("thresholds") or {}
    lookback = int(lane_cfg.get("mom_lookback_bars",
                                thresholds.get("trendMomentumLookback", 72)))
    mom_pct = float(lane_cfg.get("mom_pct",
                                 thresholds.get("trendMomentumPct", 3.0)))
    mom_hi = float(lane_cfg.get("mom_hi_pct", 6.0))
    nearx_band = float(lane_cfg.get("nearx_band_pct", 0.7))
    comp_bar = float(lane_cfg.get(
        "comp_bar",
        float((config.get("runner_entry_gate") or {}).get("min_composite", 30.0))))

    if len(candles) < lookback + 1:
        return None
    try:
        _start = float(candles[-lookback - 1].c)
        _end = float(candles[-1].c)
    except (AttributeError, TypeError, ValueError):
        return None
    if _start <= 0:
        return None
    net = (_end - _start) / _start * 100
    if score < comp_bar:
        return None

    dn_hit = next((h for h in hits if h["name"] == "downtrendMomentum"), None)
    up_hit = next((h for h in hits if h["name"] == "uptrendMomentum"), None)
    if net <= -mom_pct and dn_hit is not None and dn_hit.get("reason") != "insufficient_history":
        side = "short"
    elif (net >= mom_pct and bool(lane_cfg.get("early_long_enabled", False))
          and up_hit is not None and up_hit.get("reason") != "insufficient_history"):
        side = "long"
    else:
        return None

    fast_p = int(lane_cfg.get("ema_fast", 8))
    slow_p = int(lane_cfg.get("ema_slow", 21))
    _ttl = config["scan"].get("cacheTtlMs4h", 900_000)
    # 40 bars = ~160h: EMA21's first-value seed bias decays to ~2% by bar 40,
    # and both EMAs share the same seed so the COMPARISON is what matters.
    _c4 = _fetch_candles_sync(coin, "4h", fast_p + slow_p + 11, _ttl)
    if not _c4 or len(_c4) < slow_p + 5:
        return None  # data gap = no opinion (a gap can never admit a shadow)
    try:
        closes4 = [float(c.c) for c in _c4 if float(c.c) > 0]
    except (AttributeError, TypeError, ValueError):
        return None
    if len(closes4) < slow_p + 5:
        return None
    e_fast = _ema_fn(closes4, fast_p)
    e_slow = _ema_fn(closes4, slow_p)
    if math.isnan(e_fast[-1]) or math.isnan(e_slow[-1]):
        return None
    dist_pct = (e_fast[-1] - e_slow[-1]) / e_slow[-1] * 100.0
    rec = {
        "coin": coin,
        "ts": int(time.time() * 1000),
        "mid": mid,
        "comp": round(score, 1),
        "side": side,
        "mom6h_net": round(net, 2),
        "ema4h_fast": round(e_fast[-1], 8),
        "ema4h_slow": round(e_slow[-1], 8),
        "ema4h_pair": f"{fast_p}/{slow_p}",
        "ema4h_dist_pct": round(dist_pct, 3),
        "ema4h_bucket": "nearx" if abs(dist_pct) < nearx_band else "deep",
    }

    if side == "short":
        if not (e_fast[-1] < e_slow[-1]):
            return None  # 4h trend not aligned down — not this lane
        rec["lane"] = "aligned_short"
        rec["variant"] = ["aligned_dn4h"]
        rec.update(_solidarity_short_attrs(candles))
        return rec

    # early_long: 1d EMAs decide the variant cells (this branch pays the fetch)
    _c1d = _fetch_candles_sync(coin, "1d", fast_p + slow_p + 11, _ttl)
    if not _c1d or len(_c1d) < slow_p + 5:
        return None  # data gap = no opinion
    try:
        closes1d = [float(c.c) for c in _c1d if float(c.c) > 0]
    except (AttributeError, TypeError, ValueError):
        return None
    if len(closes1d) < slow_p + 5:
        return None
    f1 = _ema_fn(closes1d, fast_p)
    s1 = _ema_fn(closes1d, slow_p)
    if math.isnan(f1[-1]) or math.isnan(s1[-1]):
        return None
    struct = [h["name"] for h in hits
              if h["name"] in _LANE_STRUCT_FLAGS and h.get("fired")]
    bull1d = f1[-1] > s1[-1]
    variant: List[str] = []
    if not bull1d and net >= mom_hi:
        variant.append("momhi_1dF")
    if bull1d and struct:
        variant.append("struct_1dT")
    if bull1d and e_fast[-1] > e_slow[-1]:
        variant.append("aligned")
    rec.update({
        "lane": "early_long",
        "variant": variant or ["other_upfired"],  # TAGGED, not filtered
        "ema1d_fast": round(f1[-1], 8),
        "ema1d_slow": round(s1[-1], 8),
        "ema1d_pair": f"{fast_p}/{slow_p}",
        "struct_flags": struct,
    })
    return rec


# ── Scan single market (returns result or (False, error)) ────────────────────

def _momentum_shadow_line(coin: str, up_hit: TriggerHit,
                          dn_hit: TriggerHit, mode: str,
                          thr: float) -> Optional[str]:
    """Momentum arm-comparison accrual line (t_62c58463).

    ONE line per coin-scan (collapse landed 2026-10-19, board follow-up): the
    up/dn arms share ONE signed scalar each — both the close-to-close net and
    the Theil-Sen slope are compared against +/-trendMomentumPct — so at most
    one arm can be non-flat and the old per-arm pair carried an entailed
    duplicate mirror line (~41% of all [momentum-shadow] lines in trader.log).
    This helper is the single format owner and records BOTH scalars on one
    line (flight recorder — live mode keeps net, shadow mode keeps ts value):
    ts=/live= are the SIGNED SCALAR verdicts (UP/DN/flat), not per-arm state.

    Returns the line to log, or None when there is nothing to record (no data,
    or both scalars flat).
    """
    if mode == "live":
        net = up_hit.get("live_net_move")
        if net is None:
            return None
        fired = bool(up_hit["fired"] or dn_hit["fired"])
        if not (net != 0.0 or fired):
            return None
        net_side = "UP" if net >= thr else ("DN" if net <= -thr else "flat")
        ts_side = "UP" if up_hit["fired"] else ("DN" if dn_hit["fired"] else "flat")
        if net_side == ts_side and not fired:
            return None
        return (f"[momentum-shadow] {coin} mode=live "
                f"net={net:+.1f}%/{net_side} ts={ts_side}")
    ts_move = up_hit.get("shadow_ts_move")
    if ts_move is None or "shadow_ts_move" not in dn_hit:
        return None
    live_side = ("UP" if up_hit["fired"]
                 else "DN" if dn_hit["fired"] else "flat")
    ts_side = ("UP" if up_hit.get("shadow_ts_fired")
               else "DN" if dn_hit.get("shadow_ts_fired") else "flat")
    if live_side == ts_side == "flat":
        return None
    return (f"[momentum-shadow] {coin} mode=shadow "
            f"live={live_side} ts={ts_move:+.1f}%/{ts_side}")


# ── DN-arm flip event tracker (t_d8b728bb, breadth-onset shadow accrual) ──
# Detects per-coin flat->DN transitions of the downtrendMomentum arm across
# the universe scan. The lane emitter reads them for the burstcnt=/flip_age_m=
# tags on WOULD ADMIT lines (RECORD-ONLY — never affects firing, never
# blocks). Rationale: DN flips across many coins cluster on dump days and
# LEAD the BTC 24h-drift band arming; from that vantage the leg is ~2x
# deeper (med MFE12 -3.6% vs the lane's post-plunge ~-1.5, 9/9-candidate
# offline sample, scratch/_breadth_onset.py — suggestion-grade, prospective
# accrual is the validator). GIL-safe best-effort: coin scans run in a pool
# and a miscounted tag degrades the tag, never a trade decision.
_dn_arm_prev: Dict[str, bool] = {}
_dn_flip_at: Dict[str, float] = {}
_dn_flip_events: "deque" = deque(maxlen=1024)


def note_dn_arm_flips(hits: List[TriggerHit], coin: str,
                      now: Optional[float] = None) -> None:
    """Call once per coin-scan with that scan's trigger hits; records
    flat->DN transitions (and DN->flat resets) for the breadth tags."""
    dn = next((h for h in hits if h.get("name") == "downtrendMomentum"), None)
    if dn is None:
        return
    now = time.time() if now is None else now
    fired = bool(dn.get("fired"))
    if fired and not _dn_arm_prev.get(coin, False):
        _dn_flip_at[coin] = now
        _dn_flip_events.append((now, coin))
        cutoff = now - 3600.0
        while _dn_flip_events and _dn_flip_events[0][0] < cutoff:
            _dn_flip_events.popleft()
    _dn_arm_prev[coin] = fired


def dn_burst_count(window_s: float = 1800.0,
                   now: Optional[float] = None) -> int:
    """DN flips across the universe in the trailing window (default 30m).
    NOTE: event log prunes at a 1h cutoff — window_s > 3600 undercounts
    silently; support wider windows by raising the prune cutoff too.
    Snapshot (tuple) before summing: scan-pool threads append/popleft
    concurrently and CPython raises RuntimeError on deque-mutation-during-
    iteration (reviewer stress-reproduced); the snapshot removes even the
    try/except degrade-to-dash."""
    now = time.time() if now is None else now
    return sum(1 for t, _c in tuple(_dn_flip_events) if t >= now - window_s)


def dn_flip_age_s(coin: str, now: Optional[float] = None) -> Optional[float]:
    """Seconds since THIS coin's own last DN flip; None when untracked."""
    t = _dn_flip_at.get(coin)
    return None if t is None else (time.time() if now is None else now) - t


def resolve_scan_gate(agent_cfg: Optional[Dict[str, Any]],
                      static_default: float) -> float:
    """Resolve the scan composite gate per tick (t_b1d64fe2).

    Pure. `.agent-config.json` → scan.minCompositeScore wins when it parses
    to a positive number; anything else (missing key, garbage, <=0, NaN, no
    scan block) falls back to the static TRIGGER_CONFIG default.

    Why it exists: trading_loop used to read the gate from get_config() ONCE
    at boot, making the operator-visible key in .agent-config.json a dead
    knob (config said 25, live gate was 54 — nil 2026-10-23 post-mortem).
    The fallback is deliberately the static default, NEVER the old dead-knob
    value: a missing/garbage key must not silently change the live gate.
    """
    raw = ((agent_cfg or {}).get("scan") or {}).get("minCompositeScore")
    if raw is None:
        return float(static_default)
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return float(static_default)
    if not (v > 0):  # also rejects NaN (NaN > 0 is False)
        return float(static_default)
    return v


def _scan_single_market(
    market: Dict[str, Any],
    mid: float,
    config: Dict[str, Any],
    min_score: float,
    whale_signals: Optional[Dict[str, Dict[str, Any]]] = None,
    whale_scan_bypass: bool = False,
    trend_surface_enabled: bool = True,
) -> Tuple[bool, Dict[str, Any] | str | None]:
    """Run all triggers on a single market's candles.

    `whale_signals` is the per-scan whale_accumulation_map() result, keyed by
    coin. When present and the coin matches, the perception's `whale_signal`
    field carries the signal dict for downstream gating.

    Returns (success, perception_dict | None) on success, or (False, error_string).
    Designed to run inside a ThreadPoolExecutor worker.
    """
    try:
        candles = _fetch_candles_sync(
            market["coin"],
            config["scan"]["candleInterval"],
            config["scan"]["candleCount"],
            config["scan"]["cacheTtlMs"],
        )

        if not candles or len(candles) < 50:
            # Empty/short can mean genuine thin history OR a fetch failure that
            # survived retries (429/timeout). Either way we evaluated nothing
            # here — count it as a data gap so the scan summary distinguishes
            # "read it, no signal" from "couldn't read it". (Still returns the
            # same (True, None) — no behavior change.)
            _note_data_gap()
            return (True, None)  # Not an error, just no triggers

        # 1h candles for slow-burn / accumulation triggers. Cached far longer
        # than 5m (1h bars don't change intra-hour). 100 bars: the band
        # snapback (when on the 1h interval) needs 2*band_span+2 (34 for the
        # default span-16) for its band edges + drift reference. Failure here
        # doesn't block the scan — slow-burn triggers just won't fire.
        candles_1h = _fetch_candles_sync(
            market["coin"], "1h", 100,
            config["scan"].get("cacheTtlMs1h", 600_000),
        ) or []

        thresholds = config["thresholds"]
        # t_62c58463 momentum estimator mode: "off" (net only, default) |
        # "shadow" (net decides, Theil-Sen accrues) | "live" (Theil-Sen decides).
        # Hot-reloadable config knob — rollback is a flip, not a rebuild.
        _mts_mode = str((config.get("momentum_theilsen") or {}).get("mode", "off")).lower()
        if _mts_mode not in ("off", "shadow", "live"):
            _mts_mode = "off"
        # t_240a0d58 breakout width-rule mode: "off" (v1 rule, default) |
        # "shadow" (v1 decides, width arms accrue) | "live" (width rule
        # decides: last CLOSED bar beyond the edge by >= atr_mult x ATR14(5m)
        # = arm 2a; arm 2b uses the 1h ATR and keeps accruing for the
        # bake-off). Hot-reloadable config knob — rollback is a flip.
        _bw = config.get("breakout_width") or {}
        _bw_mode = str(_bw.get("mode", "off")).lower()
        if _bw_mode not in ("off", "shadow", "live"):
            _bw_mode = "off"
        _bw_mult = float(_bw.get("atr_mult", 0.25))
        _atr1h = None
        if _bw_mode != "off" and len(candles_1h) >= 16:
            _a1 = atr(candles_1h, 14)
            _atr1h = _a1[-1] if _a1 and not math.isnan(_a1[-1]) else None
        hits = [
            trigger_mod.pct_move_spike(candles, thresholds["sigmaThreshold"]),
            trigger_mod.volume_spike(candles, thresholds["sigmaThreshold"]),
            trigger_mod.breakout(candles, thresholds["breakoutLookback"],
                                 width_mode=_bw_mode, atr_mult=_bw_mult,
                                 atr1h=_atr1h),
            trigger_mod.range_compression(candles, thresholds["bbLength"], thresholds["bbStdDev"]),
            trigger_mod.trend_strength(candles, thresholds["adxPeriod"]),
            trigger_mod.momentum_burst(candles, thresholds["momentumLookback"], thresholds["momentumPct"]),
            trigger_mod.volume_buildup_1h(candles_1h, thresholds.get("volBuildupRatio", 2.5)),
            trigger_mod.trend_flip_1h(candles_1h, thresholds.get("trendFlipBars", 3)),
            trigger_mod.higher_lows_1h(candles_1h, thresholds.get("higherLowsRequired", 4)),
            # Symmetric directional surfacing (weight 0 → no composite-denominator
            # impact). uptrend/downtrend momentum surface a coin in a sustained
            # intraday trend for research REGARDLESS of the bullish-biased composite
            # gate — the down side is what lets us short selloffs (the weighted
            # triggers are all long-structured, so down-movers scored ~0 and never
            # reached the AI). Acts as a bypass below; the AI + aligned-conf bar +
            # short floor + counter-regime gate adjudicate direction/execution.
            #
            # theilsen_mode (t_62c58463): the live net (first→last close) reads a
            # pump's MEMORY, not a trend — NXPC 2026-10-15 fired uptrendMomentum
            # +13.3% UP through six red hours (t_38944f65). "shadow" accrues the
            # robust Theil-Sen comparison; "live" lets Theil-Sen decide fired/score
            # (hot-rollback via config). The [momentum-shadow] line records both
            # arms in either mode.
            trigger_mod.uptrend_momentum(candles, thresholds.get("trendMomentumLookback", 72),
                                         thresholds.get("trendMomentumPct", 3.0),
                                         theilsen_mode=_mts_mode),
            trigger_mod.downtrend_momentum(candles, thresholds.get("trendMomentumLookback", 72),
                                           thresholds.get("trendMomentumPct", 3.0),
                                           theilsen_mode=_mts_mode),
        ]

        # Breadth-onset tracker feed (t_d8b728bb): record DN-arm transitions
        # on EVERY scan (independent of theilsen_mode — the fired state of the
        # live arms is what the burst tags count). Record-only.
        note_dn_arm_flips(hits, market["coin"])

        # Momentum arm-comparison accrual (t_62c58463): ONE [momentum-shadow]
        # line per scan where either arm fires or the arms disagree — grep
        # "momentum-shadow" to join against forward returns. Both scalars
        # (net + signed Theil-Sen verdict) ride that one line; format owner is
        # _momentum_shadow_line (per-arm pair collapsed 2026-10-19 — the
        # mirror line was entailed duplication). Silent when both flat.
        if _mts_mode != "off":
            _m_up = next((h for h in hits if h["name"] == "uptrendMomentum"), None)
            _m_dn = next((h for h in hits if h["name"] == "downtrendMomentum"), None)
            if _m_up is not None and _m_dn is not None:
                _ms_line = _momentum_shadow_line(
                    market["coin"], _m_up, _m_dn, _mts_mode,
                    thresholds.get("trendMomentumPct", 3.0))
                if _ms_line:
                    logger.info(_ms_line)

        # breakout-width arm-comparison accrual line (t_240a0d58): one line
        # per scan where ANY arm fires — grep "breakout-width" to join
        # against forward returns. Records v1/2a/2b in every non-off mode
        # (flight recorder): "live" mode still logs what v1 WOULD have done
        # and what 2b would have suppressed, so the 2a-vs-2b bake-off keeps
        # accruing after the 2a flip. Silent when all arms are flat.
        if _bw_mode != "off":
            for h in hits:
                if h["name"] == "breakout" and "width_arms" in h:
                    _wa = h["width_arms"]
                    if _wa["v1"] or _wa["2a"] or _wa["2b"]:
                        def _arm_s(v):
                            return "FIRE" if v else ("na" if v is None else "flat")
                        logger.info(
                            f"[breakout-width] {market['coin']} mode={_bw_mode} "
                            f"v1={_arm_s(_wa['v1'])} 2a={_arm_s(_wa['2a'])} "
                            f"2b={_arm_s(_wa['2b'])} side={_wa['side'] or '-'} "
                            f"bp={_wa['bp']} thr2a={_wa['thr2a_bp']}bp "
                            f"thr2b={_wa['thr2b_bp']}bp")

        # Momentum-continuation trigger (LEAK #2) — OFF by default. Catches a coin
        # in a sustained multi-hour uptrend that is now consolidating (already-
        # extended movers that print no fresh 5m spike, so the other triggers miss
        # them). Gated so it has ZERO scoring effect when off: only when enabled is
        # the hit appended AND its weight added to the denominator. LONG-biased —
        # enable only when the macro regime is up/neutral (counter-trend gate backs it up).
        _mc = config.get("momentum_continuation", {}) or {}
        _score_weights = config["weights"]
        if _mc.get("enabled"):
            hits.append(trigger_mod.momentum_continuation_1h(
                candles_1h,
                _mc.get("min_trend_pct", 8.0),
                _mc.get("max_pullback_pct", 6.0),
            ))
            _score_weights = {**config["weights"],
                              "momentumContinuation1h": _mc.get("weight", 0.4)}

        # Candlestick reversal patterns — OFF by default. Shooting-star / bearish-
        # engulfing (top of an advance → SHORT) and hammer / bullish-engulfing
        # (bottom of a decline → LONG). The momentum/breakout triggers are weak at
        # calling tops & bottoms; these catch exhaustion/reversal. Surfacing bypass
        # (weight 0, like uptrend/downtrend) — the AI (which now also sees raw OHLC)
        # adjudicates direction/execution. Gated so it's reversible without code.
        _cp = config.get("candlestick_patterns", {}) or {}
        if _cp.get("enabled"):
            _wbr = _cp.get("wick_body_ratio", 2.0)
            _ctx_lb = int(_cp.get("context_lookback", 6))
            _ctx_pct = _cp.get("context_pct", 1.5)
            hits.append(trigger_mod.bearish_reversal_candle(candles, _wbr, _ctx_lb, _ctx_pct))
            hits.append(trigger_mod.bullish_reversal_candle(candles, _wbr, _ctx_lb, _ctx_pct))

        # Band snapback — OFF by default. MA-band poke-out + snapback in CHOP:
        # the band edges are the rolling `ma_type` average of the HIGHs (upper)
        # and LOWs (lower) over `band_span` bars — a CURVED band that hugs
        # price. A wick that pierces a band edge by >= min_poke_atr * ATR and
        # price back inside proposes a mean-reversion (lower poke -> LONG,
        # upper poke -> SHORT). The drift/direction verdict ("trending") is
        # measured over the SAME band_span window — no separate longer
        # lookback. Runs on its OWN interval (15m/1h are the primary
        # timeframes; 5m works too) so the timeframe is configurable,
        # independent of the 5m scan.
        # Surfacing bypass (weight 0) — the AI + risk gates adjudicate.
        _bs = config.get("band_snapback", {}) or {}
        if _bs.get("enabled"):
            # Per-coin overrides (asset-class separation): `overrides` is a
            # map of coin -> {interval, band_span, min_poke_atr, ...}.
            # The grid found 1h suits majors and 15m suits the choppy meme
            # coins, so each coin can run its own interval/params here. An
            # omitted key falls back to the base block.
            _ov = (_bs.get("overrides") or {}).get(market["coin"]) or {}
            _bs = {**_bs, **{k: v for k, v in _ov.items() if v is not None}}
            if _bs.get("enabled"):
                # (A per-coin override with enabled=false falls through here
                # and skips the fetch — that's the opt-out path.)
                _bs_interval = str(_bs.get("interval", "15m"))
                _bs_span = max(2, int(_bs.get("band_span", 16)))
                # Fetch the band interval's candles (TTL-cached, so a stable
                # interval costs one fetch per coin per scan window). We need
                # 2*band_span bars: the drift reference sits one full span
                # back in the fit, so the MA must be warm there. Reuse the 1h
                # fetch when the interval is 1h (100 bars fetched above covers
                # span up to 49).
                _band_candles = candles_1h if _bs_interval == "1h" else None
                if _band_candles is None:
                    _band_candles = _fetch_candles_sync(
                        market["coin"], _bs_interval, 2 * _bs_span + 4,
                        config["scan"].get("cacheTtlMs1h", 600_000),
                    )
                if _band_candles and len(_band_candles) >= 2 * _bs_span + 2:
                    _bs_hit = trigger_mod.band_snapback(
                        _band_candles,
                        band_span=_bs_span,
                        max_drift_pct=float(_bs.get("max_drift_pct", 1.5)),
                        min_poke_atr=float(_bs.get("min_poke_atr", 0.5)),
                        ma_type=str(_bs.get("ma_type", "ema")),
                        # Overshoot guard for the de-lagged band edge: clamp the
                        # 1-bar projection to this many ATR (0.25 = measured p99
                        # overshoot on 15m/1h). None/0 disables the cap.
                        max_project_atr=_bs.get("max_project_atr", 0.25),
                    )
                    hits.append(_bs_hit)
                    # P3 shadow accrual: with band_snapback.shadow_mode the
                    # prompt block and the surfacing bypass are BOTH suppressed,
                    # so this is the only visible trace of a FIRED snapback —
                    # the counterfactual accrual record the owner greps later.
                    # Emitted only when the umbrella flag is on AND the trigger
                    # fired; a trending/no-snapback band has no fired accrual.
                    # The trigger compute above is untouched (enabled still
                    # gates it) so `fired`/`reason` keep populating either way.
                    if _bs.get("shadow_mode") and _bs_hit.get("fired"):
                        _bs_reason = _bs_hit.get("reason", "")
                        _bs_side = _bs_reason.split(" ", 1)[0] if _bs_reason else ""
                        logger.warning(
                            f"[band-snapback][SHADOW] {market['coin']} {_bs_side} "
                            f"— {_bs_reason} (shadow: prompt+surfacing suppressed, "
                            f"gate log-only)"
                        )

        # RSI divergence — OFF by default. Price prints a new extreme (lower
        # low / higher high beyond min_extreme_atr x ATR) while RSI prints the
        # opposite — momentum fading into the push. The candlestick-pattern
        # triggers catch the SHAPE of a reversal bar; this catches the
        # momentum CONFIRMATION behind it. Surfacing bypass (weight 0) — the
        # AI + risk gates adjudicate. shadow_mode: trigger keeps computing and
        # accrues a [SHADOW] line, but the surfacing bypass is suppressed and
        # research.py filters the hit out of the prompt.
        _rd = config.get("rsi_divergence", {}) or {}
        _rd_hit = None
        if _rd.get("enabled"):
            _rd_hit = trigger_mod.rsi_divergence(
                candles,
                rsi_period=int(_rd.get("rsi_period", 14)),
                lookback=int(_rd.get("lookback", 48)),
                min_rsi_gap=float(_rd.get("min_rsi_gap", 3.0)),
                min_extreme_atr=float(_rd.get("min_extreme_atr", 0.25)),
                bull_rsi_max=float(_rd.get("bull_rsi_max", 45.0)),
                bear_rsi_min=float(_rd.get("bear_rsi_min", 55.0)),
            )
            hits.append(_rd_hit)
            if _rd.get("shadow_mode") and _rd_hit.get("fired"):
                # Shadow accrual record — the only visible trace while
                # shadow_mode suppresses surfacing + prompt.
                logger.warning(
                    f"[rsi-divergence][SHADOW] {market['coin']} "
                    f"{_rd_hit.get('reason', '')} "
                    f"(shadow: surfacing+prompt suppressed, log-only)"
                )

        # MFI extreme — OFF by default. Volume-weighted RSI pinned in a
        # washout (long) / euphoria (short) zone: the cumulative volume-flow
        # signal the instantaneous volume-z/buildup triggers cannot see.
        # Surfacing bypass (weight 0) — the AI + risk gates adjudicate.
        # shadow_mode: trigger keeps computing and accrues a [SHADOW] line,
        # but the surfacing bypass is suppressed and research.py filters the
        # hit out of the prompt.
        _mf = config.get("mfi_extreme", {}) or {}
        _mf_hit = None
        if _mf.get("enabled"):
            _mf_hit = trigger_mod.mfi_extreme(
                candles,
                mfi_period=int(_mf.get("mfi_period", 14)),
                oversold=float(_mf.get("oversold", 20.0)),
                overbought=float(_mf.get("overbought", 80.0)),
                vol_confirm_ratio=float(_mf.get("vol_confirm_ratio", 0.0)),
            )
            hits.append(_mf_hit)
            if _mf.get("shadow_mode") and _mf_hit.get("fired"):
                # Shadow accrual record — the only visible trace while
                # shadow_mode suppresses surfacing + prompt.
                logger.warning(
                    f"[mfi-extreme][SHADOW] {market['coin']} "
                    f"{_mf_hit.get('reason', '')} "
                    f"(shadow: surfacing+prompt suppressed, log-only)"
                )

        # VWAP deviation — OFF by default. Distance from the SWING-ANCHORED
        # VWAP (average cost basis since the last confirmed swing extreme)
        # in volume-weighted sigmas. FADE shape: capitulation/distribution
        # stretched past fade_z from that cost basis. RETEST shape: an
        # orderly pullback back to the VWAP mid-move. The volume-weighted
        # counterpart the EMA-band triggers (band_snapback) can't see: the
        # level is defined by a structural event and weighted by where the
        # dollars actually traded. Surfacing bypass (weight 0) — the AI +
        # risk gates adjudicate. shadow_mode: trigger keeps computing and
        # accrues a [SHADOW] line, but the surfacing bypass is suppressed
        # and research.py filters the hit out of the prompt.
        _vw = config.get("vwap_deviation", {}) or {}
        _vw_hit = None
        if _vw.get("enabled"):
            _vw_interval = str(_vw.get("interval", "15m"))
            _vw_max_age = int(_vw.get("max_anchor_age", 96))
            # Fetch the anchor interval's candles (TTL-cached). Need
            # max_anchor_age + wick + slack bars so the oldest allowed
            # anchor still has its full window. Reuse the 1h fetch when the
            # interval is 1h (100 bars fetched above covers age <= ~96).
            _vw_candles = candles_1h if _vw_interval == "1h" else None
            if _vw_candles is None:
                _vw_candles = _fetch_candles_sync(
                    market["coin"], _vw_interval, _vw_max_age + 8,
                    config["scan"].get("cacheTtlMs1h", 600_000),
                )
            if _vw_candles:
                _vw_hit = trigger_mod.vwap_deviation(
                    _vw_candles,
                    swing_wick=int(_vw.get("swing_wick", 2)),
                    min_anchor_age=int(_vw.get("min_anchor_age", 8)),
                    max_anchor_age=_vw_max_age,
                    fade_z=float(_vw.get("fade_z", 2.2)),
                    touch_z=float(_vw.get("touch_z", 0.4)),
                    min_trend_pct=float(_vw.get("min_trend_pct", 4.0)),
                )
                hits.append(_vw_hit)
                if _vw.get("shadow_mode") and _vw_hit.get("fired"):
                    if trigger_mod.vwap_hit_promoted(_vw, _vw_hit):
                        # B.46 selective promote: this shape-side surfaces
                        # despite shadow_mode (log line kept, tag flipped to
                        # SURFACE so cohort greps stay separable).
                        logger.warning(
                            f"[vwap-deviation][SURFACE] {market['coin']} "
                            f"{_vw_hit.get('reason', '')} "
                            f"(selective promote: {_vw_hit.get('shape')}-"
                            f"{_vw_hit.get('side')}, shadow_mode otherwise still on)"
                        )
                    else:
                        # Shadow accrual record — the only visible trace while
                        # shadow_mode suppresses surfacing + prompt.
                        logger.warning(
                            f"[vwap-deviation][SHADOW] {market['coin']} "
                            f"{_vw_hit.get('reason', '')} "
                            f"(shadow: surfacing+prompt suppressed, log-only)"
                        )

        # Daily mover surfacing: the scan already reserves slots for top 24h
        # movers, but the trigger gate can still drop an orderly runner once the
        # fresh spike/breakout bar has passed. Surface large liquid movers to AI
        # as a weight-0 trigger so SHADOW can tell us whether they are late-chase
        # junk or real continuation setups. Execution is still governed by the
        # runner gate, liquidity gate, AI confidence, and SHADOW/LIVE mode.
        _rms = config.get("runner_mover_surface") or {}
        daily_mover_fired = False
        daily_mover_reason = ""
        if bool(_rms.get("enabled", False)):
            prev = float(market.get("prevDayPx") or 0)
            cur = float(mid or market.get("midPx") or market.get("markPx") or 0)
            vol = float(market.get("dayNtlVlm") or 0)
            if prev > 0 and cur > 0:
                move_pct = (cur - prev) / prev * 100
                is_hip3 = bool(market.get("dex"))
                min_move = float(_rms.get(
                    "min_hip3_24h_pct" if is_hip3 else "min_crypto_24h_pct",
                    8.0 if is_hip3 else 10.0,
                ))
                min_vol = float(_rms.get("min_volume_usd", 3_000_000))
                daily_mover_fired = move_pct >= min_move and vol >= min_vol
                daily_mover_reason = (
                    f"{move_pct:+.1f}% 24h mover, vol ${vol/1e6:.2f}M"
                    if daily_mover_fired
                    else f"{move_pct:+.1f}% 24h / vol ${vol/1e6:.2f}M"
                )
        hits.append({
            "name": "dailyMover",
            "score": 10 if daily_mover_fired else 0,
            "reason": daily_mover_reason or "not a configured 24h mover",
            "fired": daily_mover_fired,
        })

        # Signed 24h move (cur vs prevDayPx) — attached to the perception dict
        # whenever the universe row carries both prices, INDEPENDENT of the
        # mover-surfacing gate above. The executor's falling-knife guard for the
        # long sidestep (upstream 51bc23b) reads it to block a PASS->LONG upgrade
        # on a violently negative 24h move; a missing value degrades that clause
        # to a no-op, leaving the downtrend clause as the guaranteed protection.
        daily_move_pct: Optional[float] = None
        _prev = float(market.get("prevDayPx") or 0)
        _cur = float(mid or market.get("midPx") or market.get("markPx") or 0)
        if _prev > 0 and _cur > 0:
            daily_move_pct = (_cur - _prev) / _prev * 100

        # Signed 3h tape move over the SAME 5m candles the triggers just read
        # (last close vs 36 bars back) — attached for the [setup-shadow]
        # setup-tag accrual (t_daf39dec). Log-only primitive: it rides the
        # perception dict but NEVER the state dict (tags must not change the
        # prompt bytes while the counterfactual accrues).
        chg3_pct: Optional[float] = None
        if len(candles) >= 40:
            try:
                _c_3h = float(candles[-37].c)
                _c_now = float(candles[-1].c)
                if _c_3h > 0 and _c_now > 0:
                    chg3_pct = (_c_now - _c_3h) / _c_3h * 100
            except (AttributeError, TypeError, ValueError):
                chg3_pct = None

        # At least one trigger must fire.
        fired_count = sum(1 for h in hits if h.get("fired"))
        if fired_count < 1:
            return (True, None)

        score = trigger_mod.composite_score(hits, _score_weights)
        # ALIGNED-SHORT lane shadow probe (board t_2e23804b) — runs BEFORE the
        # hip3-prefilter drop and the composite gate return on purpose: the
        # lane cohort must accrue whether or not the coin surfaces for research
        # (conf rides the line later IF-asked, coin+ts is the join key).
        # Observer-only: appended probes never gate anything downstream.
        _as_lane = config.get("aligned_short_lane") or {}
        if bool(_as_lane.get("enabled", False)):
            _as_probe = _aligned_short_probe(
                market["coin"], candles, mid, score, hits, _as_lane, config)
            if _as_probe:
                _note_lane_candidate(_as_probe)
        # HIP-3 pre-research drop (2026-09-22): apply the executor's long-side
        # composite floor HERE so doomed candidates never pay a research cycle
        # (measured: 2,176 full research runs ended at that one gate). Short
        # lane + shadow mode + fail-safes in the verdict helper. Runs BEFORE
        # every surfacing bypass — daily-mover/trend-bypass admits were exactly
        # the population that died downstream (composite p50 25 vs bar).
        _pf_drop, _pf_shadow = _hip3_prefilter_verdict(score, hits, market, config)
        if _pf_drop:
            if _pf_shadow:
                logger.warning(
                    f"[gate][SHADOW] hip3_scan_prefilter WOULD DROP {market['coin']} "
                    f"composite {score:.1f} < bar "
                    f"{float((config.get('runner_entry_gate') or {}).get('min_hip3_composite', 50.0)):.0f} "
                    f"— letting through to research (shadow accrual)")
            else:
                _note_prefilter_drop()
                logger.debug(
                    f"[scan] hip3_scan_prefilter dropped {market['coin']} "
                    f"composite {score:.1f} pre-research")
                return (True, None)
        # A confirmed momentum burst is always surfaced — a large, fast move is
        # exactly the signal the composite gate must never filter out.
        burst_fired = any(h["name"] == "momentumBurst" and h["fired"] for h in hits)
        # Whale-accumulation bypass (gated by whale_scan_bypass, default OFF).
        # oi_funding_anomaly / oi_surge_accumulation fire on FLAT price (smart
        # money loading vs crowded shorts), which by definition scores low on the
        # momentum/breakout triggers — so without this the coin is dropped here
        # and the executor's whale override (whale_force_execute / regime bypass)
        # never sees it. When enabled, surface the coin so the downstream whale
        # gates can decide; they still apply min_ai_confidence + all risk gates.
        whale_bypass = whale_scan_bypass and bool((whale_signals or {}).get(market["coin"]))
        # Directional-trend bypass: a sustained intraday up/down trend surfaces the
        # coin for research even below the composite gate (the gate is calibrated
        # for bullish multi-trigger setups; a lone trend signal can't clear it).
        # This is what unblocks shorting downtrends. Gated by trend_surface_enabled
        # (default ON) so it's reversible without a code change.
        trend_bypass = trend_surface_enabled and any(
            h["name"] in ("uptrendMomentum", "downtrendMomentum") and h["fired"] for h in hits)
        # Candlestick reversal bypass: a fired shooting-star/hammer/engulfing surfaces
        # the coin for AI research even below the composite gate (the gate is tuned for
        # momentum, not reversals). Gated by candlestick_patterns.enabled.
        pattern_bypass = bool(_cp.get("enabled")) and any(
            h["name"] in ("bearishReversalCandle", "bullishReversalCandle") and h["fired"] for h in hits)
        # Band-snapback bypass: a fired poke+snapback surfaces the coin for AI
        # research even below the composite gate (the gate is tuned for momentum
        # bursts, not chop mean-reversion). Gated by band_snapback.enabled; the
        # P3 umbrella band_snapback.shadow_mode additionally suppresses the
        # surfacing (the trigger still computes and accrues the [SHADOW] line).
        snapback_bypass = (bool(_bs.get("enabled"))
                           and not bool(_bs.get("shadow_mode"))
                           and any(
                               h["name"] == "bandSnapback" and h["fired"] for h in hits))
        daily_mover_bypass = any(h["name"] == "dailyMover" and h["fired"] for h in hits)
        # RSI-divergence bypass: a fired divergence surfaces the coin for AI
        # research even below the composite gate (the gate is tuned for momentum
        # bursts, not fading-momentum reversals). Gated by rsi_divergence.enabled;
        # rsi_divergence.shadow_mode suppresses the surfacing (the trigger still
        # computes and accrues the [SHADOW] line).
        divergence_bypass = (bool(_rd.get("enabled"))
                             and not bool(_rd.get("shadow_mode"))
                             and _rd_hit is not None and _rd_hit.get("fired"))
        # MFI-extreme bypass: a fired washout/euphoria reading surfaces the
        # coin for AI research even below the composite gate (the gate is
        # tuned for momentum bursts, not volume-flow extremes). Gated by
        # mfi_extreme.enabled; mfi_extreme.shadow_mode suppresses the
        # surfacing (the trigger still computes and accrues the [SHADOW] line).
        mfi_bypass = (bool(_mf.get("enabled"))
                      and not bool(_mf.get("shadow_mode"))
                      and _mf_hit is not None and _mf_hit.get("fired"))
        # VWAP-deviation bypass: a fired fade/retest surfaces the coin for
        # AI research even below the composite gate (the gate is tuned for
        # momentum bursts, not cost-basis stretches/retests). Gated by
        # vwap_deviation.enabled; vwap_deviation.shadow_mode suppresses the
        # surfacing (the trigger still computes and accrues the [SHADOW]
        # line).
        vwap_bypass = (bool(_vw.get("enabled"))
                       and (not bool(_vw.get("shadow_mode"))
                            or trigger_mod.vwap_hit_promoted(_vw, _vw_hit))
                       and _vw_hit is not None and _vw_hit.get("fired"))
        if (score < min_score and not burst_fired and not whale_bypass
                and not trend_bypass and not pattern_bypass and not snapback_bypass
                and not daily_mover_bypass and not divergence_bypass
                and not mfi_bypass and not vwap_bypass):
            # Composite-gate accrual (t_b1d64fe2): log-only [scan][gate-shadow]
            # line recording every below-bar candidate, so the gate can be
            # re-tuned on evidence instead of the inherited TS-era selectivity
            # (54 = old-35 x 1.54 from the P230 reweight, never re-derived).
            # This is the population the bar ACTS on — bypass holders never
            # reach it, and below-bar drops were previously invisible at INFO.
            # Gated by .agent-config.json `scan_gate_shadow_log` (hot-read,
            # default OFF). Log-only: no behavior change.
            if bool(config.get("scan_gate_shadow_log")):
                logger.info(
                    f"[scan][gate-shadow] DROPPED {market['coin']} "
                    f"composite {score:.1f} < bar {min_score:g} "
                    f"fired={[h['name'] for h in hits if h.get('fired')]}")
            # Near-miss logging (LEAK #2 observability) — OFF by default. Surfaces
            # coins that scored just below the gate so we can see whether extended
            # movers land just-under (tune threshold) or far-under (need the
            # continuation trigger). Pure logging; no effect on what trades.
            if _mc.get("enabled") and _mc.get("log_near_miss") and score >= min_score * 0.5:
                try:
                    logger.info(
                        f"[near-miss] {market['coin']} composite {score:.1f} "
                        f"(gate {min_score}) fired={[h['name'] for h in hits if h.get('fired')]}"
                    )
                except Exception:
                    pass
            return (True, None)

        whale = (whale_signals or {}).get(market["coin"])
        return (True, {
            "id": f"{market['coin']}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}",
            "coin": market["coin"],
            "type": market["type"],
            "fired_at": int(time.time() * 1000),
            "mid": mid,
            "triggers": hits,
            # Shadow probe for the volume-spike leg (t_c3e7ab77, 2026-11-28):
            # closed-bar-lookback and time-scaled-forming-bar variants of the
            # volumeSpike rule, computed log-only; research() reads this key.
            # NOT in hits on purpose — no consumer of triggers/scores sees it.
            "volspike_probe": trigger_mod.volume_spike_probe(
                candles, thresholds["sigmaThreshold"],
                interval=config["scan"]["candleInterval"]),
            "composite_score": score,
            "daily_move_pct": daily_move_pct,
            "chg3_pct": chg3_pct,
            "whale_signal": whale,  # None unless coin is in oi_funding_anomaly hits
        })
    except Exception as e:
        return (False, str(e))


# ── Main scan entry point ───────────────────────────────────────────────────

# Rotating universe-sweep cursor — persists across scan_once calls in the running
# process so successive cycles walk the FULL universe (see HERMES_UNIVERSE_SWEEP).
_sweep_offset = 0


def scan_once(
    universe: Optional[List[Dict[str, Any]]] = None,
    min_score: float = 20,
    config: Optional[Dict[str, Any]] = None,
    parallel_workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Scan Hyperliquid markets for trigger signals.

    Returns perception dicts sorted by composite score descending. Markets are
    scanned in parallel; the only shared state is the candle cache.

    Args:
        universe: pre-fetched market list. Defaults to get_universe().
        min_score: minimum composite score to include a result.
        config: config dict. Defaults to get_config().
        parallel_workers: max concurrent market scans. Defaults to 32.
    """
    started = time.time()
    _reset_data_gaps()
    _reset_prefilter_drops()
    cfg = config or get_config()
    min_score = cfg["scan"]["minCompositeScore"] if min_score == 20 else min_score
    workers = parallel_workers or cfg["scan"].get("parallelWorkers", 32)

    # Asset-class toggles read fresh per scan so operator flips take effect
    # without restart. `enable_hip3` adds per-dex POSTs (cost) so it's opt-in.
    try:
        from hermes_trader.agents.config_store import read_agent_config
        _cfg = read_agent_config()
        include_crypto = bool(_cfg.get("enable_crypto", True))
        include_hip3 = bool(_cfg.get("enable_hip3", False))
        whale_scan_bypass = bool(_cfg.get("whale_scan_bypass", False))
        trend_surface_enabled = bool(_cfg.get("trend_surface_enabled", False))
    except Exception:
        _cfg = {}
        include_crypto = True
        include_hip3 = False
        whale_scan_bypass = False
        trend_surface_enabled = False

    # `get_config()` owns static trigger weights/thresholds; `.agent-config.json`
    # owns hot strategy toggles. Merge root-level live keys so optional scan
    # features such as momentum_continuation / candlestick_patterns actually
    # follow the live config instead of being dead knobs.
    scan_cfg = {**cfg, **_cfg}

    if not include_crypto and not include_hip3:
        logger.warning("[scan] both enable_crypto and enable_hip3 are False — nothing to scan")
        return []

    # ── Step 1: Fetch mids (HTTP POST, ~150ms; +~8 per-dex POSTs if HIP-3 on) ─
    raw_mids = fetch_all_mids(include_hip3=include_hip3)
    mids: Dict[str, float] = {}
    for coin, val in raw_mids.items():
        if isinstance(val, str):
            try:
                mids[coin] = float(val)
            except ValueError:
                pass
        elif isinstance(val, (int, float)):
            mids[coin] = val

    # ── Step 2: Get universe & pre-filter by volume ─────────────────────
    # HL rate limit: 1200 weight/minute. Candle fetch = 20 weight each.
    # Fetching all 500+ markets would need 10,000+ weight → instant 429.
    # Pre-filter to top-N markets by 24h notional volume to stay under limit.
    if universe is None:
        universe = get_universe(include_hip3=include_hip3)

    # Filter: must have valid mid, exclude spot (@ or type=spot), then apply
    # asset-class gates + budget split.
    # Eligibility falls back to the cached midPx/markPx when the live WS mid is
    # missing — the live feed only covers a subset of HIP-3 coins, and requiring
    # it silently shrank the HIP-3 scan pool to ~3 names against a 25-slot
    # budget (xyz:QNT +9.0% / xyz:NBIS +8.2% / xyz:PURRDAT +10.3% / xyz:ARM
    # +9.3% all absent from perceptions on 2026-06-12 while only CBRS/SKHX/SMSN
    # scanned). _abs_pct_24h already uses this exact fallback for ranking.
    eligible = [m for m in universe
                if (mids.get(m["coin"], 0)
                    or float(m.get("midPx") or m.get("markPx") or 0)) > 0
                and not m["coin"].startswith("@")
                and m.get("type") != "spot"]
    if not include_crypto:
        eligible = [m for m in eligible if m.get("dex")]
    if not include_hip3:
        eligible = [m for m in eligible if not m.get("dex")]
    # HIP-3 dex mute: focus scanning on specific HIP-3 venues without disabling
    # HIP-3 entirely. `hip3_dex_allowlist` (e.g. ["xyz"]) = scan ONLY those dexes;
    # `hip3_dex_blocklist` = scan all but those. Crypto/main-dex markets (no
    # `dex`) are never affected. Stops wasted research on unfunded/uninteresting
    # dexes (km, hyna, cash, ...). Both read fresh each scan (hot-reload).
    if include_hip3:
        allow = {d for d in (_cfg.get("hip3_dex_allowlist") or []) if d}
        block = {d for d in (_cfg.get("hip3_dex_blocklist") or []) if d}
        if allow:
            eligible = [m for m in eligible if not m.get("dex") or m.get("dex") in allow]
        if block:
            eligible = [m for m in eligible if not m.get("dex") or m.get("dex") not in block]
    # Bucketed budget so HIP-3 markets and low-volume big-movers each get
    # candle fetches instead of being crowded out by crypto majors. Crypto
    # gets `max_markets - max_markets_hip3` slots, further split between
    # top-by-volume and top-by-|24h%| (movers); HIP-3 gets a flat
    # top-by-volume slice. Single-class runs hand the entire budget to
    # that class. Total candle fetches stay at `max_markets` to keep
    # the scanner inside HL's 1200 weight/minute rate budget.
    max_markets = int(os.environ.get("HERMES_MAX_MARKETS", "60"))
    max_markets_hip3 = int(os.environ.get("HERMES_MAX_MARKETS_HIP3", "25"))
    max_markets_movers = int(os.environ.get("HERMES_MAX_MARKETS_MOVERS", "10"))
    movers_vol_floor = float(os.environ.get("HERMES_MOVERS_VOL_FLOOR_USD", "300000"))
    # Half the HIP-3 budget goes to top-by-volume (clean liquid markets),
    # half to top-by-|24h%| above a tiny floor (catches xyz:DKNG-style
    # low-volume HIP-3 pumpers that would never make a vol cut). The HIP-3
    # universe is bounded so this doesn't expose us to crypto-microcap noise.
    hip3_movers_floor = float(os.environ.get("HERMES_HIP3_MOVERS_FLOOR_USD", "50000"))
    crypto_sweep_floor = float(_cfg.get("min_market_volume_usd", movers_vol_floor) or movers_vol_floor)
    hip3_sweep_floor = float(_cfg.get("min_hip3_volume_usd", hip3_movers_floor) or hip3_movers_floor)

    def _abs_pct_24h(m):
        prev = float(m.get("prevDayPx") or 0)
        # Current price MUST come from this cycle's fresh mids — the universe
        # dict's midPx is from the (up-to-24h-cached) metaAndAssetCtxs snapshot
        # and freezes at loop-start, so ranking off it selects YESTERDAY's
        # movers and misses a coin ripping right now. Fall back to the cached
        # mid/mark only if the live mid is missing.
        cur = float(mids.get(m["coin"]) or m.get("midPx") or m.get("markPx") or 0)
        if prev <= 0 or cur <= 0:
            return 0.0
        return abs((cur - prev) / prev * 100)

    def _pick_with_movers(pool, vol_budget, movers_budget, mv_floor):
        """Top-N by 24h volume + top-M by |24h%|, deduped, in that priority.

        Movers slot guarantees a budget for sub-top-volume big movers
        regardless of their volume rank; the floor filters out pico-cap
        noise where a $200 trade can print a 50% move.
        """
        by_vol = sorted(pool, key=lambda m: m.get("dayNtlVlm", 0), reverse=True)
        vol_pick = by_vol[:vol_budget]
        chosen = {m["coin"] for m in vol_pick}
        candidates = [m for m in pool
                      if m["coin"] not in chosen
                      and m.get("dayNtlVlm", 0) >= mv_floor]
        by_pct = sorted(candidates, key=_abs_pct_24h, reverse=True)
        movers_pick = [m for m in by_pct if _abs_pct_24h(m) >= 1.0][:movers_budget]
        return vol_pick, movers_pick

    if include_crypto and include_hip3:
        crypto_budget = max(0, max_markets - max_markets_hip3)
        crypto_vol_budget = max(0, crypto_budget - max_markets_movers)
        crypto = [m for m in eligible if not m.get("dex")]
        hip3 = [m for m in eligible if m.get("dex")]
        crypto_top, crypto_movers = _pick_with_movers(crypto, crypto_vol_budget,
                                                     max_markets_movers, movers_vol_floor)
        # Split HIP-3: half by volume, half by |24h%| above the tiny floor.
        hip3_vol_budget = max_markets_hip3 // 2
        hip3_mover_budget = max_markets_hip3 - hip3_vol_budget
        hip3_top, hip3_movers = _pick_with_movers(hip3, hip3_vol_budget,
                                                  hip3_mover_budget, hip3_movers_floor)
        markets = crypto_top + crypto_movers + hip3_top + hip3_movers
        logger.info(
            f"[scan] budget split: {len(crypto_top)} crypto-vol + {len(crypto_movers)} crypto-movers "
            f"+ {len(hip3_top)} HIP-3-vol + {len(hip3_movers)} HIP-3-movers "
            f"(of {len(crypto)} crypto + {len(hip3)} HIP-3 eligible)"
        )
        if crypto_movers:
            sample = ", ".join(f"{m['coin']} {_abs_pct_24h(m):+.1f}%" for m in crypto_movers[:5])
            logger.info(f"[scan] crypto-movers: {sample}")
        if hip3_movers:
            sample = ", ".join(f"{m['coin']} {_abs_pct_24h(m):+.1f}%" for m in hip3_movers[:5])
            logger.info(f"[scan] HIP-3-movers: {sample}")
    else:
        pool = eligible
        vol_budget = max(0, max_markets - max_markets_movers)
        # Use the appropriate floor for the single-class mode.
        floor = hip3_movers_floor if include_hip3 else movers_vol_floor
        chosen, movers = _pick_with_movers(pool, vol_budget, max_markets_movers, floor)
        markets = chosen + movers
        cls = "crypto-only" if include_crypto else "HIP-3-only"
        logger.info(
            f"[scan] {cls} mode: {len(chosen)} by-volume + {len(movers)} by-momentum "
            f"(of {len(eligible)} eligible)"
        )
    # ── Rotating universe sweep ─────────────────────────────────────────
    # Cover the FULL universe over successive cycles, not just top-vol+movers.
    # Each scan adds the next `sweep_n` eligible markets, advancing a persistent
    # offset that wraps around — so every market is seen within
    # ceil(len(eligible)/sweep_n) cycles, while top-vol+movers are ALWAYS scanned
    # (never miss a live ripper). Pacing (HERMES_BATCH_SLEEP) keeps us under HL's
    # ~1200 weight/min budget. HERMES_UNIVERSE_SWEEP=0 disables (default).
    sweep_n = int(os.environ.get("HERMES_UNIVERSE_SWEEP", "0"))
    if sweep_n > 0 and eligible:
        global _sweep_offset
        sweep_pool = [
            m for m in eligible
            if float(m.get("dayNtlVlm") or 0) >= (
                hip3_sweep_floor if m.get("dex") else crypto_sweep_floor
            )
        ]
        ordered = sorted(sweep_pool, key=lambda m: m.get("coin", ""))
        if not ordered:
            logger.info("[scan] universe sweep: no markets above liquidity floor")
            ordered = []
    if sweep_n > 0 and eligible and ordered:
        n = len(ordered)
        off = _sweep_offset % n
        window = ordered[off:off + sweep_n]
        if len(window) < sweep_n:                      # wrap-around
            window += ordered[: sweep_n - len(window)]
        have = {m["coin"] for m in markets}
        added = [m for m in window if m.get("coin") not in have]
        markets = markets + added
        _sweep_offset = (off + sweep_n) % n
        logger.info(f"[scan] universe sweep: +{len(added)} new (offset {off}/{n}, "
                    f"full coverage ~{(n + sweep_n - 1) // sweep_n} cycles)")

    if not markets:
        return []

    # ── Step 3: Parallel scan with rate-limiting ───────────────────────
    # Batch markets into groups of `batch_size` and sleep between batches
    # to stay under the HL rate limit. Within each batch, fan out with
    # `workers` threads.
    batch_size = int(os.environ.get("HERMES_BATCH_SIZE", "20"))
    batch_sleep = float(os.environ.get("HERMES_BATCH_SLEEP", "0.3"))

    # Build per-market scan callables
    callables = []
    for m in markets:
        mid = mids.get(m["coin"], 0)
        if mid <= 0:
            continue
        callables.append((m, mid))

    total = len(callables)
    logger.info(f"[scan] scanning {total} markets in batches of {batch_size} ({workers} workers/batch)...")

    whale_enabled = any([
        whale_scan_bypass,
        bool(_cfg.get("whale_force_execute", False)),
        bool(_cfg.get("whale_regime_bypass", False)),
        float(_cfg.get("whale_size_multiplier", 1.0) or 1.0) != 1.0,
    ])
    # Fetch the whale-accumulation map only when a downstream whale feature can
    # actually use it. Keeping disabled signals out of the research prompt avoids
    # stale "shadow" context nudging verdicts while force/regime/size paths are off.
    if whale_enabled:
        try:
            from hermes_trader.agents.whale_index import whale_accumulation_map
            whale_signals = whale_accumulation_map()
            if whale_signals:
                logger.info(
                    f"[scan] whale accumulation: {len(whale_signals)} coins flagged "
                    f"({', '.join(list(whale_signals.keys())[:5])})"
                )
        except Exception as e:
            logger.warning(f"[scan] whale_accumulation_map failed: {e}")
            whale_signals = {}
    else:
        whale_signals = {}

    # ── OI series accrual (log-only; kanban t_9f660914) ─────────────────────
    # One append-only open-interest snapshot per scan so a future seat-state
    # positioning block can be MEASURED offline (the whale-flow feed reached the
    # gauntlet at 2% coverage and the whale_accumulation_map above is gated on
    # whale *action* knobs that are off). Config-gated (`oi_accrual.enabled`,
    # default off = zero fetches), never raises, and deliberately NOT joined to
    # any verdict path — see hermes_trader/agents/oi_accrual.py.
    try:
        from hermes_trader.agents.oi_accrual import accrual_enabled, snapshot_and_log
        if accrual_enabled(_cfg):
            snapshot_and_log(_cfg)
    except Exception as e:
        logger.debug(f"[oi-accrual] skipped: {e}")

    results: List[Dict[str, Any]] = []
    errors = 0
    completed = 0

    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch = callables[batch_start:batch_end]

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hermes-scan") as pool:
            futures = [pool.submit(_scan_single_market, m, md, scan_cfg, min_score, whale_signals, whale_scan_bypass, trend_surface_enabled) for m, md in batch]
            for i, future in enumerate(futures):
                idx = batch_start + i
                try:
                    success, result = future.result(timeout=60)
                    if success and isinstance(result, dict):
                        results.append(result)
                    elif not success:
                        errors += 1
                        if errors <= 5:
                            logger.warning(f"[scan] market scan #{idx} failed: {result}")
                except Exception as e:
                    errors += 1
                    if errors <= 5:
                        logger.error(
                            f"[scan] market scan #{idx} exception: {type(e).__name__}: {e}",
                            exc_info=True,
                        )

        completed += len(batch)
        if completed % 100 == 0 or completed == total:
            logger.info(f"[scan] progress: {completed}/{total} ({completed/total*100:.0f}%), {len(results)} triggers so far")

        if batch_end < total:
            time.sleep(batch_sleep)

    # ── Step 4: Sort by composite score descending ──────────────────────
    elapsed = (time.time() - started) * 1000
    data_gaps = _get_data_gaps()
    pf_drops = _get_prefilter_drops()
    logger.info(f"[scan] scanned {len(markets)} markets, {len(results)} triggers in {elapsed:.0f}ms "
                f"({errors} errors, {data_gaps} data-gaps"
                + (f", hip3-prefilter saved {pf_drops} research" if pf_drops else "") + ")")
    if data_gaps > 0 and len(markets) > 0 and data_gaps / len(markets) > 0.25:
        # >25% of the universe unreadable this scan = a degraded data feed, not a
        # quiet market. Surface loudly so a silent miss-the-move window is visible.
        logger.warning(
            f"[scan] FEED-FRESHNESS: {data_gaps}/{len(markets)} markets had empty/short "
            f"candles ({data_gaps/len(markets)*100:.0f}%) — possible degraded candle feed; "
            f"signals may be silently missed this scan")
    return sorted(results, key=lambda r: r["composite_score"], reverse=True)
