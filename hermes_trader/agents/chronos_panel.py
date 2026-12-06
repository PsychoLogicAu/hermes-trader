"""Chronos-2 PANEL-feed shadow signal (multivariate basket — shadow-mode, logged only).

WHY THIS EXISTS (2026-12-06, board C.01 / t_ea55b577)
    Scoped off a chronos-3 replay that read the multivariate gain as a
    CALIBRATION win: there, a solo feed's q10-q90 band ran ~34% OVER-wide
    (90.9% coverage against a nominal 80%) and the aligned basket landed
    coverage at nominal with a ~32% NARROWER band (2.68% -> 1.81% mean).

    THAT PREMISE DID NOT TRANSFER TO THE INCUMBENT, and this module was
    re-scoped before it landed. Measured on chronos-2 itself against our own
    candlestore bars (`scripts/analysis/panel_feed_probe.py`, 60 windows, ctx 50,
    horizon 12, 16-coin basket, n=860 scored in BOTH arms):

        metric      solo         panel        delta
        MAE %       1.0153       0.9897       -2.5%
        RMSE %      1.2012       1.1744       -2.2%
        band %      3.0939       3.1754       +2.6%  (WIDER, not narrower)
        coverage %  73.40        75.70        +2.30pp (BOTH under nominal 80)
        ms          119.3/coin   295.7/pass   ~20.2/coin amortized (5.9x)

    So the honest case for accruing this is (a) a small but consistent
    point-accuracy edge and (b) a large per-coin LATENCY amortization — one
    basket pass serves every candidate in the scan. It is NOT a band-calibration
    fix: chronos-2's solo band is already UNDER-wide on our tape (73.4% against
    a nominal 80), the panel nudges it up without reaching nominal, and it makes
    the band wider rather than narrower. The chronos-3 calibration story belongs
    to chronos-3 and must not be carried over as a justification here.

    DIRECTION ACCURACY IS MEASURED — AND IT DOES NOT CLEAR SIGNIFICANCE. The
    probe's first `dir` figure was wrong: it compared the signs of
    price-as-%-of-last, which are always positive, so it read 100.0% in BOTH
    arms. Re-measured off-box on an idle GPU with corrected move-vs-move logic
    (`scripts/analysis/c01_panel_dir/`, chronos-2, 200 windows, n=3200 per arm):
    solo 51.44% vs panel 53.16% — +1.72pp, but z=1.38, p=0.17, 95% CI
    [-0.73pp, +4.17pp]. That is NOT an edge; do not quote a direction gain for
    this feed. The same run reproduces the point-accuracy SHAPE at smaller
    magnitude (MAE -1.2%, band +1.7% WIDER, coverage 72.3 -> 73.5, still under
    nominal 80), so the SIGN of every effect replicates across two independent
    datasets even though the magnitude does not. Its solo arm also lands on the
    earlier `mv_solo.py` chronos-2 baseline (MAE 0.563, dir 51.4, cov 72.3,
    band 1.520), which is the cross-check that the corrected `dir` logic is right.

    Band width is the field to watch, but NOT because it re-sites a live gate.
    Audited 2026-12-06 against the live config and risk_gates.py: the two gates
    this docstring previously named CANNOT be re-sited. `chronos_tail_trigger_gate`
    is enabled=false (off entirely), and `tail_spread_comparator`'s CONTRACT is
    "never blocks — always returns pass=True" (risk_gates.py:2248), which the
    body confirms: zero blocking returns. Neither reads a panel field either —
    `chronos_panel_spread_pct` is written by executor.py and read by NO gate,
    only by log/ledger fields. The one blocking tail gate is
    `tirex_tail_trigger_gate` (enabled=true, shadow_mode=false, x=4.0, k=6) and
    it reads the TIREX adverse path, not this one.

    And the calibration hazard is now MEASURED rather than argued, and it does
    not exist in the direction assumed. `scripts/analysis/c02_tail_gate/` runs
    the gate's actual quantity — min/max of the adverse q10/q90 path over the
    first k=6 steps, in pct-move from the anchor — at n=9600 coin-windows/arm
    (600 windows, chronos-2, cuda fp16):

      gate (x, k)              side   solo      panel     z      p
      tirex_tail (4.0, 6)      long    7/9600    8/9600   0.26   0.80
      tirex_tail (4.0, 6)      short   7/9600    6/9600  -0.28   0.78
      chronos_tail (3.0, 6)    long   35/9600   36/9600   0.12   0.91
      chronos_tail (3.0, 6)    short  43/9600   33/9600  -1.15   0.25

    No difference is significant at any live constant, and the adverse-path
    distributions are near-identical (long mean -0.548 solo vs -0.562 panel;
    short +0.573 vs +0.574). The earlier inference that "+2.6% wider band means
    the gate fires more often" was WRONG: band width is an ENDPOINT spread at
    step 12, while the gate reads the near path over steps 1-6. Widening the far
    tail of the horizon does not widen the near path.

    Two things follow. (1) A panel tail gate would NOT need re-calibration of x
    against a wider band — the constant would carry over, because the quantity
    the gate consumes is unchanged. (2) The tail gate is nearly INERT on
    chronos-2 paths at the live constant: ~7 vetoable samples per 9600
    coin-windows (0.073%). So "is the panel a better tail-gate input than solo
    chronos-2?" now has an answer — it is indistinguishable from it, and neither
    fires often enough at x=4.0 to matter.

    Chronos-2 (the model this bot actually runs) supports the same feed: its
    `predict()` takes a 2-d `(n_variates, history_length)` tensor per element and
    performs multivariate inference across the variates (verified against
    chronos 2.3.2 in the prod image — no new dependency, no GPU, no second
    checkpoint). So the panel feed can be A/B'd against the live `[chronos]`
    accrual lines on the identical 5m context with one variable changed: the
    feed.

WHAT IT DOES
    1. Reads the basket's 5m closes (default source: the candlestore — ZERO HL
       weight; `source: "fetch"` opts into `fetch_hl_candles` for a context
       byte-identical to the live `[chronos]` line at the price of weight).
    2. Aligns every coin onto one 5m slot grid with an explicit gap policy
       (forward-fill, coverage floor, staleness drop — see ALIGNMENT POLICY).
    3. Runs ONE `pipeline.predict()` for the whole variate set and slices each
       coin's row out of the `(n_variates, n_quantiles, horizon)` output.
    4. Logs one `[chronos-panel]` accrual line per real compute and caches the
       row per (slot, coin) so the executor attach is a dict read.

    The pipeline is BORROWED from `chronos_signal._get_pipeline()` — the same
    borrow direction expert_pool uses, and for the same reason: never a second
    copy of a multi-hundred-MB checkpoint. Consequence: this signal is inert
    while `chronos_signal.enabled` is false (it records a sticky error and
    degrades, exactly like the pool's chronos borrow). It rides chronos's init
    preload; there is no separate `preload_model`.

SHADOW-ONLY BY CONTRACT
    Nothing here gates, sizes, enters the verdict prompt, or reaches a
    GateContext. It exists to accrue the panel feed's band/coverage/direction
    against the live solo lines so a future gate twin (or a feed swap) can be
    decided on live data instead of replay estimates. There is deliberately no
    `in_prompt` key — a shadow flag must suppress EVERY prompt surface, and the
    cheapest way to suppress one is to never render it.

ALIGNMENT POLICY (the part that decides whether the feed is honest)
    * anchor      — the median of the per-coin newest bar slots, floored to a
                    5m boundary. The MEDIAN (not the max) so one freshly-listed
                    coin cannot drag the whole basket's anchor forward onto bars
                    the rest do not have.
    * ffill       — a missing bar is carried forward up to `max_gap_slots`. A
                    gap is not a zero: filling with 0 would print a -100% move
                    into the model's context and poison every variate.
    * coverage    — a coin holding less than `min_coverage` of the window after
                    ffill is DROPPED, not padded. Padding a thin coin to full
                    length invents history the model then forecasts from.
    * staleness   — a coin whose newest bar is older than `max_stale_slots` from
                    the anchor is dropped (a 35h-stale store row is not context).
    * head fill   — any residual NaN at the HEAD of the window (before the
                    coin's first real bar) is back-filled from that first value.
                    The model must never see a NaN: one NaN variate propagates
                    through attention and corrupts the whole forward pass,
                    including the rows we did want.
    * min_variates— below this many survivors there is no panel; the coin gets
                    an error signal (never a solo fallback dressed as a panel).
    Every drop is reported on the signal (`dropped`) and in the log's debug
    tail, so coverage is auditable from the accrual rather than assumed.

FIDELITY CAVEAT (read before comparing lines)
    The store holds CONFIRMED bars only; `fetch_hl_candles` includes the still
    forming candle. So at the same wall-clock instant the `source: "store"`
    panel's context is up to one bar older than the live `[chronos]` line's.
    The two are NOT byte-identical contexts and must not be differenced as if
    they were — compare DISTRIBUTIONS (band width, coverage, direction rate)
    over the accrual window, or set `source: "fetch"` for a like-for-like
    context at the cost of `len(basket)` candleSnapshot calls per compute.

Config-driven via `.agent-config.json` under `chronos_panel_signal`:
    chronos_panel_signal:
        enabled: false             # global toggle (default false; flip to accrue)
        debug: false               # extra log detail (drops, source, slot, ms)
        source: "store"            # "store" = candlestore (zero HL weight,
                                   #          confirmed bars only) | "fetch" =
                                   #          fetch_hl_candles (forming bar
                                   #          included, pays weight)
        basket: [...]              # the context coins (default: the 16 that
                                   # inner-joined cleanly on 2026-12-06)
        auto_add_target: true      # append the requested coin when it is not
                                   # already in the basket, so every candidate
                                   # is forecast IN a panel rather than falling
                                   # back to an unverifiable solo read
        context_length: 50         # bars of context (match chronos_signal live)
        forecast_horizon: 12       # steps ahead (5m bars; match chronos live)
        max_gap_slots: 3           # ffill limit per coin
        min_coverage: 0.80         # fraction of the window a coin must hold
        max_stale_slots: 6         # age from the anchor before a coin is dropped
        min_variates: 2            # below this, no panel (error signal)
        min_conf_ratio: 0.25       # confidence floor |median_pct|/spread_pct;
                                   # below it the line reads NEUTRAL. 0 disables.
        cache_ttl_seconds: 300     # TTL for the (slot, coin) cache
        timeout_seconds: 60        # abort deadline per panel compute; 0 = none

Quantiles are checkpoint-fixed (chronos-2's grid is 21 knots, 0.01..0.99) and
resolved BY VALUE, so a checkpoint shipping a coarser grid yields None for the
wide columns rather than mislabelled neighbours — same guard as the rest of the
forecaster family.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hermes_trader.agents.config_store import read_agent_config

logger = logging.getLogger(__name__)

# The 5m grid the basket is aligned on. Every sibling forecaster here forecasts
# the same interval, so the panel's slot arithmetic matches theirs.
INTERVAL = "5m"
SLOT_MS = 300_000

# Default context basket: the 16 coins whose 5m histories inner-joined cleanly
# over the 2026-12-06 measurement window (C.01 / t_ea55b577). Deliberately
# large-caps — the hypothesis under test is that CORRELATED context tightens the
# band, and correlation needs liquidity. Operator-tunable via config.
_DEFAULT_BASKET: Tuple[str, ...] = (
    "BTC", "ETH", "SOL", "DOGE", "XRP", "ADA", "LINK", "AVAX",
    "DOT", "LTC", "BNB", "SUI", "APT", "OP", "ARB", "NEAR",
)


# ── Config (every read guarded: a malformed block must never raise) ───────────
_panel_config_cache: Dict[str, Any] = {}


def _get_panel_config() -> Dict[str, Any]:
    """Read the `chronos_panel_signal` block, tolerating every malformed shape.

    The hot config can hand us a boolean shorthand (`{"block": true}`), a list,
    or a string — the independent audit of the 2026-11-26 accrual line caught an
    unguarded `.get()` doing exactly that and raising AttributeError into a
    bare caller. Extract with isinstance checks and degrade to {} instead.
    """
    global _panel_config_cache
    try:
        cfg = read_agent_config()
        if cfg is not _panel_config_cache:
            _panel_config_cache = cfg
        blk = (_panel_config_cache or {}).get("chronos_panel_signal")
        return blk if isinstance(blk, dict) else {}
    except Exception as e:
        logger.debug(f"[chronos-panel] config read error: {e}")
        return {}


def _num(cfg: Dict[str, Any], key: str, default: float) -> float:
    """A finite float knob. Garbage AND non-finite both fall back to `default`.

    `math.isfinite` is not redundant with the try: JSON `Infinity` parses
    cleanly into a float, and an Infinity bar silently passes every comparison
    downstream (the 2026-11-26 audit's exact trap). OverflowError is caught
    because a huge int raises it on float() where TypeError/ValueError would
    not.
    """
    try:
        v = float(cfg.get(key, default))
    except (TypeError, ValueError, OverflowError):
        return default
    return v if math.isfinite(v) else default


def _int(cfg: Dict[str, Any], key: str, default: int) -> int:
    try:
        v = int(_num(cfg, key, float(default)))
    except (TypeError, ValueError, OverflowError):
        return default
    return v if v > 0 else default


def _flag(cfg: Dict[str, Any], key: str, default: bool) -> bool:
    """Boolean knob, string-tolerant: JSON quoting turns a kill switch into the
    truthy string "false", which must silence rather than enable."""
    v = cfg.get(key, default)
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "0", "off", "no", "")
    return bool(v)


def _basket(cfg: Dict[str, Any]) -> List[str]:
    """The configured basket, de-duplicated and order-stable (order IS the
    variate index — a re-ordered basket would silently relabel every row)."""
    raw = cfg.get("basket")
    if not isinstance(raw, (list, tuple)):
        return list(_DEFAULT_BASKET)
    out: List[str] = []
    for c in raw:
        if isinstance(c, str) and c and c not in out:
            out.append(c)
    return out or list(_DEFAULT_BASKET)


# ── Result structure ──────────────────────────────────────────────────────────
@dataclass
class ChronosPanelSignal:
    """One coin's row out of a panel forward pass.

    The first twelve fields are the FORECASTER FAMILY CONTRACT verbatim
    (chronos/timesfm/tirex/tirex2/timestral) so a future gate twin or a feed
    swap consumes any of them with one code path: paths are % vs
    `context_last`, None on every failure path, scalars path-AVERAGED over the
    horizon. The panel-specific fields below carry defaults, so the family
    shape is preserved for any consumer that only knows the first twelve.
    """
    coin: str
    side: str
    context_last: float        # last close used as context
    median: Optional[float]    # forecast median (path average over horizon)
    q_low: Optional[float]     # p10 path average
    q_high: Optional[float]    # p90 path average
    median_pct: Optional[float]  # (median - context_last) / context_last * 100
    spread_pct: Optional[float]  # (q_high - q_low) / context_last * 100
    horizon: int               # forecast horizon (in candle steps)
    model_id: str
    inference_ms: float
    error: Optional[str] = None
    q10_path_pct: Optional[List[float]] = None
    q90_path_pct: Optional[List[float]] = None
    q05_path_pct: Optional[List[float]] = None
    q95_path_pct: Optional[List[float]] = None
    # ── panel-specific (defaulted: family-shaped consumers ignore these) ──
    n_variates: int = 0            # variates actually fed to predict()
    variates: Tuple[str, ...] = ()  # the fed order (index == row)
    dropped: Tuple[Tuple[str, str], ...] = ()  # (coin, reason) the policy refused
    anchor_ms: int = 0             # the 5m slot grid this row was aligned on
    source: str = ""               # "store" | "fetch"
    filled_slots: int = 0          # how many bars the ffill policy supplied


# ── Pipeline borrow (never a second checkpoint load) ──────────────────────────
_borrow_lock = threading.Lock()
_borrow_error: Optional[str] = None


def _get_pipeline() -> Any:
    """Borrow chronos_signal's loaded pipeline. None when unavailable.

    A sticky error mirrors expert_pool's borrow: once chronos is disabled or
    failed to load we stop re-attempting per call, and the panel degrades to an
    error signal rather than loading its own copy of the weights.
    """
    global _borrow_error
    with _borrow_lock:
        if _borrow_error is not None:
            return None
        try:
            from hermes_trader.agents import chronos_signal
            pipeline = chronos_signal._get_pipeline()
            if pipeline is None:
                _borrow_error = ("chronos_signal pipeline unavailable "
                                 "(disabled or load error)")
                logger.info(f"[chronos-panel] {_borrow_error}")
                return None
            return pipeline
        except Exception as e:
            _borrow_error = f"chronos_signal borrow failed: {e}"
            logger.warning(f"[chronos-panel] {_borrow_error}")
            return None


# ── Cache + in-flight dedup ───────────────────────────────────────────────────
# Keyed by (anchor slot, coin) rather than the family's bare coin: the panel is
# ONE forward pass per slot, so the cache entry is only valid for the grid it
# was aligned on. Serving a stale slot's row as if it were current would report
# a forecast the model never made about this bar.
_cache_lock = threading.Lock()
_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}

_inflight_lock = threading.Lock()
_inflight: Dict[str, threading.Event] = {}

# How many recent 5m slots `_probe_cache` scans back. The anchor is
# data-derived (confirmed bars only), so it can trail the wall clock by a slot
# or two; four covers a stale-store stretch without rescanning history.
_PROBE_SLOTS = 4


def _cache_get(slot: int, coin: str, ttl: float) -> Optional[ChronosPanelSignal]:
    with _cache_lock:
        entry = _cache.get((slot, coin))
        if entry and (time.time() - entry["ts"]) < ttl:
            return entry["signal"]
        return None


def _cache_set(slot: int, coin: str, signal: ChronosPanelSignal) -> None:
    with _cache_lock:
        _cache[(slot, coin)] = {"signal": signal, "ts": time.time()}


def _prune_cache(max_entries: int = 512) -> None:
    """Bound the cache to `max_entries`, keeping the newest.

    Hard-trim rather than an amortized quarter-drop: the claim in the docstring
    is a BOUND, and a quarter-drop off 700 entries with max 512 lands on 525 —
    still over, every time. Trimming to the cap keeps the invariant true and the
    cost is one sort of a few hundred entries, only when oversized.
    """
    with _cache_lock:
        if len(_cache) <= max_entries:
            return
        excess = len(_cache) - max_entries
        ordered = sorted(_cache.items(), key=lambda kv: kv[1]["ts"])
        for k, _ in ordered[:excess]:
            _cache.pop(k, None)


# ── Quantile index helper (family-identical) ──────────────────────────────────
def _find_quantile_index(levels: Sequence[float], target: float) -> int:
    return min(range(len(levels)), key=lambda i: abs(levels[i] - target))


# ── Candle reading ────────────────────────────────────────────────────────────
def _read_candles(coins: Sequence[str], ctx: int, cfg: Dict[str, Any],
                  anchor_guess_ms: int) -> Dict[str, List[Tuple[int, float]]]:
    """Per-coin [(slot_ms, close)] ascending. Bounded read window, never raises.

    The store read is bounded by a t0 derived from the anchor guess so one call
    cannot materialise a 27k-bar history per coin; a coin whose store is stale
    simply returns nothing and the alignment policy drops it.
    """
    source = str(cfg.get("source", "store") or "store").strip().lower()
    max_stale = _int(cfg, "max_stale_slots", 6)
    # Span covers the context plus the staleness allowance plus slack for the
    # clock/store lag between the anchor guess and the real newest bar.
    span_ms = (ctx + max_stale + 12) * SLOT_MS
    t0 = anchor_guess_ms - span_ms
    out: Dict[str, List[Tuple[int, float]]] = {}

    for coin in coins:
        try:
            if source == "fetch":
                from hermes_trader.client.hl_client import fetch_hl_candles
                from hermes_trader.indicators.math import candle_val
                bars = fetch_hl_candles(coin, INTERVAL, ctx) or []
                out[coin] = [(int(b.t), float(candle_val(b, "c"))) for b in bars]
            else:
                from hermes_trader.client import candlestore
                rows = candlestore.series(coin, INTERVAL, t0_ms=t0) or []
                out[coin] = [(int(r["t"]), float(r["c"])) for r in rows]
        except Exception as e:
            # A single unreadable coin must not blank the basket — the policy
            # drops it below and the panel runs on the survivors.
            logger.debug(f"[chronos-panel] read failed for {coin}: {e}")
            out[coin] = []
    return out


def _anchor(newest_per_coin: Dict[str, int]) -> int:
    """Median of the per-coin newest slots, floored to the 5m grid."""
    vals = sorted(v for v in newest_per_coin.values() if v)
    if not vals:
        return 0
    return (vals[len(vals) // 2] // SLOT_MS) * SLOT_MS


def _align(panel: Dict[str, List[Tuple[int, float]]], anchor: int, ctx: int,
           cfg: Dict[str, Any]) -> Tuple[List[str], List[List[float]],
                                         List[Tuple[str, str]], int]:
    """Build the (kept_coins, matrix, dropped, filled_slots) panel at `anchor`.

    Returns kept coins in a STABLE order (the config basket's order, with any
    auto-added target last) because the variate index IS the row index.
    """
    max_gap = _int(cfg, "max_gap_slots", 3)
    min_cov = _num(cfg, "min_coverage", 0.80)
    max_stale = _int(cfg, "max_stale_slots", 6)
    min_cov = min(max(min_cov, 0.0), 1.0)

    slots = [anchor - (ctx - 1 - i) * SLOT_MS for i in range(ctx)]
    kept: List[str] = []
    rows: List[List[float]] = []
    dropped: List[Tuple[str, str]] = []
    filled_total = 0

    for coin, bars in panel.items():
        if not bars:
            dropped.append((coin, "empty"))
            continue
        by_slot = {t: c for t, c in bars}
        newest = max(by_slot)
        if newest < anchor - max_stale * SLOT_MS:
            age = (anchor - newest) // SLOT_MS
            dropped.append((coin, f"stale {age}"))
            continue

        filled: List[Optional[float]] = []
        last: Optional[float] = None
        gap = 0
        n_filled = 0
        for s in slots:
            v = by_slot.get(s)
            if v is not None:
                last, gap = v, 0
                filled.append(v)
            elif last is not None and gap < max_gap:
                gap += 1
                n_filled += 1
                filled.append(last)      # a gap is not a zero
            else:
                filled.append(None)

        have = sum(1 for v in filled if v is not None)
        if have / ctx < min_cov:
            dropped.append((coin, f"cov {have}/{ctx}"))
            continue

        first = next((v for v in filled if v is not None), None)
        if first is None or first <= 0:
            dropped.append((coin, "no positive close"))
            continue
        # Head-fill: the model must never see a NaN (one corrupts the whole
        # forward pass, including the rows we wanted).
        row = [first if v is None else v for v in filled]
        kept.append(coin)
        rows.append([float(v) for v in row])
        filled_total += n_filled

    return kept, rows, dropped, filled_total


# ── The panel forward pass ────────────────────────────────────────────────────
# ── Aligned-panel cache (the read+align unit) ─────────────────────────────────
# Keyed by (basket, ctx, source, slot) so every candidate coin in one scan
# shares ONE basket read and ONE alignment instead of re-reading 16 coins'
# history per candidate. Bounded: one entry per (basket, slot), and a slot
# rolls over every 5m, so this cannot grow without limit.
_aligned_lock = threading.Lock()
_aligned_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_ALIGNED_MAX_ENTRIES = 32


def _aligned_panel(basket: Sequence[str], ctx: int,
                   cfg: Dict[str, Any]) -> Optional[Tuple[List[str], List[List[float]],
                                                          List[Tuple[str, str]],
                                                          int, int]]:
    """(kept, rows, dropped, filled, anchor) for this basket, cached per slot.

    Returns None when the basket has no usable history (negatively cached for
    the slot, so a dead basket costs one read per 5m rather than one per coin).
    """
    source = str(cfg.get("source", "store") or "store")
    slot = (int(time.time() * 1000) // SLOT_MS) * SLOT_MS
    key: Tuple[Any, ...] = (tuple(basket), ctx, source, slot)
    with _aligned_lock:
        hit = _aligned_cache.get(key)
        if hit is not None:
            return hit["val"]

    now_ms = int(time.time() * 1000)
    panel = _read_candles(basket, ctx, cfg, now_ms)
    newest = {c: max((t for t, _ in b), default=0) for c, b in panel.items()}
    anchor = _anchor(newest)
    val: Optional[Tuple[List[str], List[List[float]], List[Tuple[str, str]],
                        int, int]] = None
    if anchor > 0:
        kept, rows, dropped, filled = _align(panel, anchor, ctx, cfg)
        val = (kept, rows, dropped, filled, anchor)

    with _aligned_lock:
        _aligned_cache[key] = {"val": val, "ts": time.time()}
        if len(_aligned_cache) > _ALIGNED_MAX_ENTRIES:
            stale = sorted(_aligned_cache.items(), key=lambda kv: kv[1]["ts"])
            for k, _ in stale[:max(1, len(stale) // 4)]:
                _aligned_cache.pop(k, None)
    return val


# ── Panel-pass cache (the ONE predict() unit) ─────────────────────────────────
# Keyed by (anchor, kept_variates): the forward pass depends only on the aligned
# matrix, so every coin whose variate set matches shares ONE pass. Without this,
# firing N candidates in a scan runs N full-basket passes and uses one row from
# each — N× the torch CPU on a box shared with the LLM seats. Only successes are
# cached; a failed pass re-attempts (bounded to one per slot by the aligned
# cache above).
_pass_lock = threading.Lock()
_pass_cache: Dict[Tuple[int, Tuple[str, ...]], Dict[str, Any]] = {}
_PASS_MAX_ENTRIES = 32


def _panel_rows(kept: List[str], rows: List[List[float]], anchor: int,
                cfg: Dict[str, Any], pipeline: Any
                ) -> Optional[Dict[str, Dict[str, Any]]]:
    """ONE predict() over the aligned basket -> {coin: raw row values}.

    Cached on (anchor, kept). `side` is deliberately NOT part of the pass: it is
    trade metadata that never enters the forecast, so it is stamped at slice time
    and a coin asked about as long in one scan and short in the next still
    shares the pass.
    """
    key = (anchor, tuple(kept))
    with _pass_lock:
        hit = _pass_cache.get(key)
        if hit is not None:
            return hit["val"]

    horizon = _int(cfg, "forecast_horizon", 12)
    try:
        levels = [float(q) for q in pipeline.quantiles]
    except Exception:
        return None
    if not levels:
        return None
    # Quantile knots are checkpoint-fixed; resolve p10/p50/p90 (and the wide
    # 0.05/0.95) BY VALUE so a coarser grid yields None instead of a
    # mislabelled neighbour.
    i_lo = _find_quantile_index(levels, 0.1)
    i_med = _find_quantile_index(levels, 0.5)
    i_hi = _find_quantile_index(levels, 0.9)
    wl, wh = _find_quantile_index(levels, 0.05), _find_quantile_index(levels, 0.95)
    wide_ok = abs(levels[wl] - 0.05) <= 0.005 and abs(levels[wh] - 0.95) <= 0.005

    try:
        import torch
        start = time.time()
        # 2-d input => multivariate inference across the variates (chronos-2
        # docstring: "The model will perform univariate and multivariate
        # inference for 1-d and 2-d elements, respectively"). cross_learning
        # stays at its default: it governs sharing ACROSS batch elements, and we
        # pass exactly one element, so the variate mixing is what we want.
        mat = torch.tensor(rows, dtype=torch.float32)   # (n_variates, ctx)
        forecasts = pipeline.predict([mat], prediction_length=horizon)
        inference_ms = (time.time() - start) * 1000
        f = forecasts[0]
        # (n_variates, n_quantiles, horizon) for a 2-d element.
        # NB `dim` is a METHOD on a torch tensor — `getattr(f, "dim")` yields the
        # bound method, which != 3 always, and would silently reject every
        # forecast. Call it.
        try:
            ndim = f.dim()
        except AttributeError:
            ndim = getattr(f, "ndim", None)
        if ndim != 3 or f.shape[0] != len(kept) \
                or f.shape[1] != len(levels) or f.shape[2] < horizon:
            logger.warning(
                f"[chronos-panel] forecast shape {tuple(getattr(f, 'shape', ()))} "
                f"!= expected ({len(kept)}, {len(levels)}, >= {horizon})")
            return None
        out: Dict[str, Dict[str, Any]] = {}
        for ri, coin in enumerate(kept):
            last = rows[ri][-1]
            if last <= 0:
                continue
            row = f[ri]
            median = float(row[i_med, :].mean().item())
            q_low = float(row[i_lo, :].mean().item())
            q_high = float(row[i_hi, :].mean().item())
            out[coin] = {
                "last": last,
                "median": median,
                "q_low": q_low,
                "q_high": q_high,
                "median_pct": (median - last) / last * 100,
                "spread_pct": (q_high - q_low) / last * 100,
                "q10_path_pct": [float(v) for v in
                                 ((row[i_lo, :] - last) / last * 100).tolist()],
                "q90_path_pct": [float(v) for v in
                                 ((row[i_hi, :] - last) / last * 100).tolist()],
                "q05_path_pct": ([float(v) for v in
                                  ((row[wl, :] - last) / last * 100).tolist()]
                                 if wide_ok else None),
                "q95_path_pct": ([float(v) for v in
                                  ((row[wh, :] - last) / last * 100).tolist()]
                                 if wide_ok else None),
                "inference_ms": inference_ms,
            }
    except Exception as e:
        # Never raise into the caller: the executor attach and the loop fire are
        # both bare, and a shadow signal that kills a decision by crashing is
        # the exact failure mode this family is built to avoid.
        logger.debug(f"[chronos-panel] predict failed at anchor {anchor}: {e}")
        return None

    if not out:
        return None
    with _pass_lock:
        _pass_cache[key] = {"val": out, "ts": time.time()}
        if len(_pass_cache) > _PASS_MAX_ENTRIES:
            stale = sorted(_pass_cache.items(), key=lambda kv: kv[1]["ts"])
            for k, _ in stale[:max(1, len(stale) // 4)]:
                _pass_cache.pop(k, None)
    return out


def _forecast_panel(coin: str, side: str, cfg: Dict[str, Any]) -> ChronosPanelSignal:
    """One aligned basket, ONE predict() shared by every coin in it, this
    coin's row sliced out and stamped with its trade side."""
    source = str(cfg.get("source", "store") or "store")

    def _err(msg: str, last: float = 0.0, slot: int = 0,
             dropped: Optional[List[Tuple[str, str]]] = None) -> ChronosPanelSignal:
        return ChronosPanelSignal(
            coin=coin, side=side, context_last=last,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None,
            horizon=_int(cfg, "forecast_horizon", 12),
            model_id=_model_id(cfg), inference_ms=0, error=msg,
            dropped=tuple(dropped or ()), anchor_ms=slot, source=source,
        )

    pipeline = _get_pipeline()
    if pipeline is None:
        return _err(_borrow_error or "chronos pipeline unavailable")

    ctx = _int(cfg, "context_length", 50)
    basket = _basket(cfg)
    # The requested coin must be IN the panel, or this is a solo read wearing a
    # panel's tag. auto_add_target appends it when the basket does not cover it;
    # with the flag off an out-of-basket coin is an explicit error, never a
    # silent degradation to the thing we are trying to measure against.
    if coin not in basket:
        if not _flag(cfg, "auto_add_target", True):
            return _err(f"{coin} not in basket (auto_add_target off)")
        basket = basket + [coin]

    aligned = _aligned_panel(basket, ctx, cfg)
    if aligned is None:
        return _err("no basket history", dropped=[(c, "empty") for c in basket])
    kept, rows, dropped, filled, anchor = aligned

    min_var = _int(cfg, "min_variates", 2)
    if len(kept) < min_var:
        return _err(f"panel too thin: {len(kept)}<{min_var}",
                    dropped=dropped or [(coin, "dropped by policy")], slot=anchor)
    if coin not in kept:
        return _err(f"{coin} dropped by alignment policy",
                    dropped=dropped or [(coin, "dropped")], slot=anchor)

    raw = _panel_rows(kept, rows, anchor, cfg, pipeline)
    if raw is None:
        return _err("panel forecast unavailable", dropped=dropped, slot=anchor)
    r = raw.get(coin)
    if r is None:
        return _err(f"{coin} row absent from panel pass",
                    dropped=dropped, slot=anchor)

    return ChronosPanelSignal(
        coin=coin, side=side, context_last=r["last"],
        median=r["median"], q_low=r["q_low"], q_high=r["q_high"],
        median_pct=r["median_pct"], spread_pct=r["spread_pct"],
        horizon=_int(cfg, "forecast_horizon", 12),
        model_id=_model_id(cfg), inference_ms=r["inference_ms"],
        q10_path_pct=r["q10_path_pct"], q90_path_pct=r["q90_path_pct"],
        q05_path_pct=r["q05_path_pct"], q95_path_pct=r["q95_path_pct"],
        n_variates=len(kept), variates=tuple(kept), dropped=tuple(dropped),
        anchor_ms=anchor, source=source, filled_slots=filled,
    )


def _model_id(cfg: Dict[str, Any]) -> str:
    """The borrowed checkpoint's id — reported so an accrual line can never be
    mistaken for a different model's output."""
    try:
        from hermes_trader.agents import chronos_signal
        return str((chronos_signal._get_chronos_config() or {}).get(
            "model_id", "amazon/chronos-2"))
    except Exception:
        return "amazon/chronos-2"


# ── Family helpers (identical semantics to the other forecaster modules) ──────
def resolve_min_conf_ratio(cfg: Dict[str, Any]) -> float:
    """|median_pct| / spread_pct floor. Absent/garbage -> 0.25; an explicit 0
    DISABLES it (a falsy 0 must not fall back via `or`); negative clamps to 0.

    A non-finite value falls back to 0.25 rather than reaching `max`: NaN makes
    every comparison False, so `max(0.0, nan)` yields 0.0 — which would SILENTLY
    DISABLE the floor, the most permissive value available, from a malformed
    config number.
    """
    try:
        v = float(cfg.get("min_conf_ratio", 0.25))
    except (TypeError, ValueError, OverflowError):
        return 0.25
    if not math.isfinite(v):
        return 0.25
    return max(0.0, v)


def confidence_ratio(sig: ChronosPanelSignal) -> float:
    """Fail-safe is ZERO confidence: a missing spread or median means no basis
    for a directional claim, so the floor never opens on absent data."""
    if sig.median_pct is None or not sig.spread_pct:
        return 0.0
    return abs(sig.median_pct) / sig.spread_pct


# ── Compute + bounded fetch ───────────────────────────────────────────────────
def _probe_cache(coin: str, ttl: float) -> Optional[ChronosPanelSignal]:
    """Recent-slot cache scan for one coin.

    The compute re-keys on the ANCHOR the alignment resolved, which is
    data-derived and can sit a slot or two behind the wall clock (the store
    holds confirmed bars only). Probing the current slot alone would therefore
    miss on every call inside a minute and recompute each time, so scan back a
    few slots — the same window `peek_chronos_panel` uses.
    """
    prov = (int(time.time() * 1000) // SLOT_MS) * SLOT_MS
    for back in range(0, _PROBE_SLOTS):
        hit = _cache_get(prov - back * SLOT_MS, coin, ttl)
        if hit is not None:
            return hit
    return None


def _stamp_side(sig: ChronosPanelSignal, side: str) -> ChronosPanelSignal:
    """Serve a cached row under the CALLER's side.

    `side` is trade metadata, not a model input — it never enters the forecast,
    the alignment, or the cache key. So a row computed while the book was long
    must not be served back stamped "long" to a caller that is now short: the
    executor reads `signal.side` to render the arrow and the ALIGN/MISMATCH
    verdict, and a stale side would silently invert both. Copy rather than
    mutate — the cached object is shared by every concurrent reader.
    """
    if sig.side == side:
        return sig
    return replace(sig, side=side)


def _fetch_signal(coin: str, side: str) -> ChronosPanelSignal:
    """Cache-first, deduped, deadline-bounded panel read for one coin.

    Mirrors timestral_signal._fetch_signal (the newest sibling: in-flight dedup
    + bounded timeout). The dedup key is the COIN, as in the family: it exists to
    stop the loop fire and the executor attach from both computing and both
    logging the same cold coin within milliseconds.

    NOTE on "one predict() per scan": IN-BASKET candidates share the pass, not
    just the read. `_pass_cache` is keyed on (anchor, tuple(kept)), and an
    in-basket coin leaves `kept` unchanged, so every candidate in the basket
    resolves to the same key and one forward pass serves them all. Only an
    OUT-of-basket target earns its own pass — `auto_add_target` appends it, which
    changes the variate set and therefore the key. Measured cost of one basket
    pass: 295.7ms median on a contended 12-core host for ~14.7 variates, i.e.
    ~20.2ms per coin amortized against 119.3ms for a solo pass (5.9x). It runs
    on daemon threads, never on the exec path.
    """
    cfg = _get_panel_config()
    horizon = _int(cfg, "forecast_horizon", 12)
    model_id = _model_id(cfg)
    source = str(cfg.get("source", "store") or "store")

    def _blank(msg: str) -> ChronosPanelSignal:
        return ChronosPanelSignal(
            coin=coin, side=side, context_last=0.0,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None, horizon=horizon,
            model_id=model_id, inference_ms=0, error=msg, source=source,
        )

    if not _flag(cfg, "enabled", False):
        return _blank("disabled")

    ttl = _num(cfg, "cache_ttl_seconds", 300.0)
    timeout_s = _num(cfg, "timeout_seconds", 60.0)

    cached = _probe_cache(coin, ttl)
    if cached is not None:
        return _stamp_side(cached, side)

    # Late-arriving caller for a compute already in flight: wait for the owner,
    # then serve its cache entry. setdefault loses to a concurrent claimer, which
    # we then simply wait on like a late arrival.
    my_evt = threading.Event()
    with _inflight_lock:
        evt = _inflight.setdefault(coin, my_evt)
    if evt is not my_evt:
        if evt.wait(timeout_s if timeout_s > 0 else None):
            hit = _probe_cache(coin, ttl)
            if hit is not None:
                return _stamp_side(hit, side)
        # Owner failed/timed out or left nothing cacheable — fall through and
        # compute ourselves (worst case mirrors the pre-dedup behaviour).

    result: Dict[str, Any] = {}
    done = threading.Event()

    def _run() -> None:
        try:
            result["signal"] = _forecast_panel(coin, side, cfg)
        except Exception as e:  # surfaced as an error signal, never raised
            result["signal"] = _blank(str(e))
        finally:
            done.set()

    threading.Thread(target=_run, name=f"chronos-panel-{coin}",
                     daemon=True).start()
    try:
        if not done.wait(timeout_s if timeout_s > 0 else None):
            signal = _blank(f"timeout after {timeout_s:.0f}s")
            logger.info(_format_signal_log(signal, _flag(cfg, "debug", False),
                                           resolve_min_conf_ratio(cfg)))
            return signal

        signal: ChronosPanelSignal = result["signal"]
        if not signal.error:
            # Key on the REAL anchor the alignment resolved, so a later call in
            # the same 5m grid hits the cache instead of recomputing.
            _cache_set(signal.anchor_ms, coin, signal)
            _prune_cache()
        # Log once per actual compute (cache miss). Cache hits return above
        # without logging, so each line reflects a real forecast rather than a
        # wrapper re-reading a warm entry.
        logger.info(_format_signal_log(signal, _flag(cfg, "debug", False),
                                       resolve_min_conf_ratio(cfg)))
        return signal
    finally:
        # Release waiters only AFTER the cache is written (or the failure is
        # final), so a woken late caller always sees the settled result.
        with _inflight_lock:
            if _inflight.get(coin) is my_evt:
                _inflight.pop(coin, None)
        my_evt.set()


# ── Log formatting ────────────────────────────────────────────────────────────
def _wide_tail_suffix(signal: ChronosPanelSignal, k: int = 6) -> str:
    """Compact wide-knot suffix, identical shape to the family's: min of the
    first K q05-path steps / max of the first K q95-path steps, so these numbers
    drop straight into comparison with the chronos/tirex/timestral
    WOULD-HAVE-BLOCKED reasons. Empty when the grid has no wide knots."""
    lo, hi = signal.q05_path_pct, signal.q95_path_pct
    if not lo or not hi or len(lo) < k or len(hi) < k:
        return ""
    return f" | wide_tail6(q05/q95)={min(lo[:k]):+.2f}%/{max(hi[:k]):+.2f}%"


def _format_signal_log(signal: ChronosPanelSignal, debug: bool,
                       min_conf_ratio: float = 0.25) -> str:
    """One accrual line, shaped so a grep of [chronos] and [chronos-panel] side
    by side reads identically (family contract).

    The ALIGN/MISMATCH flag only counts when the median is confident
    (|median_pct| >= min_conf_ratio x the p10-p90 spread); below the floor the
    median sits inside its own uncertainty band and the line reads NEUTRAL
    rather than MISMATCHing on a round-zero call.
    """
    if signal.error:
        drop = ""
        if signal.dropped:
            drop = " dropped=" + ",".join(f"{c}:{r}" for c, r in signal.dropped[:4])
        return f"[chronos-panel] {signal.coin} error: {signal.error}{drop}"

    median_pct_str = (f"{signal.median_pct:+.2f}%"
                      if signal.median_pct is not None else "?")
    spread_str = f"{signal.spread_pct:.2f}%" if signal.spread_pct is not None else "?"
    ratio = confidence_ratio(signal)
    if signal.median_pct is None:
        direction, alignment = "→", "NEUTRAL (no median)"
    elif ratio < min_conf_ratio:
        direction = "→"
        alignment = f"NEUTRAL (ratio {ratio:.2f} < {min_conf_ratio:.2f})"
    else:
        direction = "↑" if signal.median_pct > 0 else "↓"
        alignment = ("ALIGN" if signal.median_pct
                     * (1 if signal.side == "long" else -1) > 0 else "MISMATCH")
    base = (
        f"[chronos-panel] {signal.coin} ({signal.side}) "
        f"median={signal.median:.4f} ({median_pct_str}) "
        f"spread={spread_str} horizon={signal.horizon} "
        f"{direction} {alignment}"
    )
    base += _wide_tail_suffix(signal)
    if debug:
        base += (
            f" | v={signal.n_variates} src={signal.source} "
            f"slot={signal.anchor_ms} filled={signal.filled_slots} "
            f"inference={signal.inference_ms:.0f}ms model={signal.model_id}"
        )
        if signal.dropped:
            base += " dropped=" + ",".join(f"{c}:{r}" for c, r in signal.dropped)
    return base


# ── Entry points ──────────────────────────────────────────────────────────────
def get_chronos_panel_signal_async(coin: str, side: str) -> None:
    """Fire-and-forget panel forecast on a daemon thread. NEVER blocks.

    The daemon thread checks enabled, borrows the pipeline, reads + aligns the
    basket, runs ONE predict(), logs and caches. Disabled config or any failure
    is a no-op (the worker self-guards), so this is safe to call unconditionally
    from the loop fire.
    """
    cfg = _get_panel_config()

    def _worker() -> None:
        try:
            if not _flag(cfg, "enabled", False):
                logger.debug(f"[chronos-panel] {coin}: signal disabled")
                return
            # _fetch_signal logs on a fresh compute; cache hits are silent.
            _fetch_signal(coin, side)
        except Exception as e:
            logger.debug(f"[chronos-panel] {coin} worker failed: {e}")

    threading.Thread(target=_worker, name=f"chronos-panel-async-{coin}",
                     daemon=True).start()


def peek_chronos_panel(coin: str) -> Optional[ChronosPanelSignal]:
    """Cached panel row if fresh, else None. NEVER computes, never blocks —
    same never-computes contract as peek_chronos/peek_timesfm/peek_tirex."""
    try:
        cfg = _get_panel_config()
        if not _flag(cfg, "enabled", False):
            return None
        return _probe_cache(coin, _num(cfg, "cache_ttl_seconds", 300.0))
    except Exception as e:
        logger.debug(f"[chronos-panel] peek failed for {coin}: {e}")
        return None


def get_chronos_panel_signal_sync(coin: str, side: str) -> ChronosPanelSignal:
    """Return the panel signal synchronously (cache-first, deadline-bounded).

    USE FOR THE ATTACH PATH AND TESTS. The loop fires the async form so the
    attach is normally a dict read; logging happens once per real compute inside
    `_fetch_signal`, so this wrapper never logs a second time.
    """
    return _fetch_signal(coin, side)
