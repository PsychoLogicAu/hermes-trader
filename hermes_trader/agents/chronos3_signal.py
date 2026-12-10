"""Chronos-3 shadow signal module (shadow-mode, logged only).

Pulls in Chronos-3 zero-shot forecasting as a supplementary signal. The
shadow worker runs ASYNC on a daemon thread and logs every forecast (forward
validation); when `in_prompt: true`, the LLM prompt path additionally calls
`get_chronos3_signal_sync()` so the line is deterministic per call. The model
is preloaded at app init (`preload_model`) and the per-coin cache (300s TTL)
bounds steady-state cost to ~400ms per coin (mostly the HL candle fetch plus the 3.x inference).

Config-driven via `.agent-config.json` under `chronos3_signal`:
    chronos3_signal:
        enabled: true|false          # global toggle (default: false)
        debug: true|false            # extra log detail; off = summary only
        model_id: "amazon/chronos-3-base" # or another compatible Chronos-3 checkpoint
        device: "cpu"               # no GPU in our stack
        context_length: 100         # candles fed as context (live: 50 — HEMI
                                    # replay, 2026-08-30: shorter context halves
                                    # the regime-dilution window; directionality
                                    # tied at 4/8)
        forecast_horizon: 48        # steps ahead to predict (in candle interval)
        min_conf_ratio: 0.25        # confidence floor: |median_pct| /
                                    # spread_pct. Below it the median sits
                                    # inside the model's own p10-p90 band, so
                                    # the prompt note says "no confident
                                    # direction" (not FADE/continuation) and
                                    # the log flag reads NEUTRAL (not
                                    # ALIGN/MISMATCH). 0 disables the floor.
                                    # HEMI replay: all 8 hourly forecasts at
                                    # the live config were under 0.26.
        cache_ttl_seconds: 300      # TTL for per-coin cache
        timeout_seconds: 30         # abort deadline per forecast; 0 = no deadline

Chronos3Pipeline.predict() returns tensors of shape (n_variates, n_quantiles, horizon).
Quantiles are fixed by the model (model.quantiles), not configurable per call.
We match our interest quantiles to the closest model-provided ones.

timeout_seconds is enforced at the caller level: the forecast runs on a
dedicated single worker and the CALLER abandons it (error signal, never
cached) once the deadline passes. torch predict can't be interrupted
mid-inference, so an overrun leaves the worker busy until it finishes —
subsequent forecasts queue behind it and hit their own deadline (logged)
until the stuck inference completes. The point is the CALLER never blocks
past the deadline, whichever path (sync/async) reached _fetch_chronos3_signal.
"""

from __future__ import annotations

import logging
import threading
import time
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from hermes_trader.agents.config_store import read_agent_config
from hermes_trader.client.hl_client import fetch_hl_candles
from hermes_trader.indicators.math import candle_val
from hermes_trader.models.types import Candle

logger = logging.getLogger(__name__)


# ── Singleton pipeline + config cache ──────────────────────────────────────────
_chronos3_lock = threading.Lock()
_chronos3_pipeline: Optional[Any] = None
_chronos3_loaded_at: float = 0
_chronos3_config_cache: Dict[str, Any] = {}
_chronos3_model_init_error: Optional[str] = None


def _as_enabled(raw: Any, default: bool = False) -> bool:
    """Strict config toggle: explicit false/true parsed; malformed -> disabled."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        m = raw.strip().lower()
        if m in ("true", "1", "yes", "on"):
            return True
        if m in ("false", "0", "no", "off"):
            return False
        return default
    if isinstance(raw, (int, float)):
        return raw != 0
    return default


def _cfg_int(raw: Any, default: int, minimum: int = 1) -> int:
    """Strict config integer: malformed or too small falls back to default."""
    try:
        v = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return v if v >= minimum else default


def _get_chronos3_config() -> Dict[str, Any]:
    """Read chronos config from `.agent-config.json` with sensible defaults."""
    global _chronos3_config_cache
    try:
        cfg = read_agent_config()
        if cfg is not _chronos3_config_cache:
            _chronos3_config_cache = cfg
            return cfg.get("chronos3_signal", {})
        return _chronos3_config_cache.get("chronos3_signal", {})
    except Exception as e:
        logger.debug(f"[chronos-3] config read error: {e}")
        return {}


def _get_chronos3_pipeline() -> Any:
    """Lazy-load Chronos3Pipeline singleton (thread-safe). Returns None if
    disabled or if loading fails."""
    global _chronos3_pipeline, _chronos3_loaded_at, _chronos3_model_init_error
    cfg = _get_chronos3_config()
    if not _as_enabled(cfg.get("enabled", False)):
        return None

    with _chronos3_lock:
        if _chronos3_pipeline is not None:
            return _chronos3_pipeline
        if _chronos3_model_init_error is not None:
            return None

        model_id = cfg.get("model_id", "amazon/chronos-3-base")
        device = cfg.get("device", "cpu")
        try:
            logger.info(f"[chronos-3] loading model {model_id} on {device}")
            _load_start = time.time()
            from chronos import Chronos3Pipeline
            pipeline = Chronos3Pipeline.from_pretrained(model_id, device_map=device)
            _chronos3_pipeline = pipeline
            _chronos3_loaded_at = time.time()
            logger.info(
                f"[chronos-3] model loaded in {time.time() - _load_start:.1f}s "
                f"(quantiles: {pipeline.quantiles})"
            )
            return pipeline
        except ImportError as e:
            logger.warning(f"[chronos-3] import failed (missing dependency?): {e}")
            _chronos3_model_init_error = str(e)
            return None
        except Exception as e:
            logger.warning(f"[chronos-3] model load failed: {e}")
            _chronos3_model_init_error = str(e)
            return None


def preload_model(timeout_s: float = 60.0) -> bool:
    """Preload the Chronos pipeline on a bounded background thread at app init.

    Pays the one-time model-load cost (~2-4s) OFF the first-scan critical path
    so the prompt-path sync call never eats it. Bounded (join with timeout) so
    a hung load can't stall startup; on timeout/exception it falls back to
    lazy load on first use. Returns True if the model is ready when the join
    completes.
    """
    state = {"done": False, "pipeline": None, "error": None}

    def _run() -> None:
        try:
            state["pipeline"] = _get_chronos3_pipeline()
        except Exception as e:
            state["error"] = e
        finally:
            state["done"] = True

    t = threading.Thread(target=_run, name="chronos3-preload", daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        logger.warning(
            f"[chronos-3] model preload exceeded {timeout_s:.0f}s — continuing; "
            "it will finish in the background or load lazily on first use")
    elif state["error"] is not None:
        logger.warning(f"[chronos-3] model preload failed (lazy fallback): {state['error']}")
    elif state["pipeline"] is None:
        logger.debug("[chronos-3] model not loaded (disabled or error cached); lazy fallback")
    else:
        logger.info("[chronos-3] model preloaded at init")
    return state["pipeline"] is not None


# ── Result structure ──────────────────────────────────────────────────────────
@dataclass
class Chronos3Signal:
    coin: str
    side: str
    context_last: float        # last close used as context
    median: Optional[float]    # forecast median
    q_low: Optional[float]     # e.g. 0.1 quantile
    q_high: Optional[float]    # e.g. 0.9 quantile
    median_pct: Optional[float]  # (median - context_last) / context_last * 100
    spread_pct: Optional[float]  # (q_high - q_low) / context_last * 100
    horizon: int               # forecast horizon (in candle steps)
    model_id: str
    inference_ms: float
    error: Optional[str] = None
    # Per-step quantile paths, % vs context_last, across the full horizon.
    # Replay finding (2026-08-28): the forecast's SHAPE — specifically the
    # adverse quantile's early path — carries more veto information than the
    # path-mean scalars above. Kept on the signal so the
    # chronos_tail_trigger gate (and future shape-based gates) can consume
    # it; None on every failure path (old caches, errors, disabled).
    q10_path_pct: Optional[List[float]] = None
    q90_path_pct: Optional[List[float]] = None
    # Wider-knot paths (2026-10-21 accrual): Chronos-3's native grid carries
    # 103 knots (0.001..0.999), far denser than Chronos-2's 21; the tail gate has
    # only ever tripped on 0.10/0.90. Expose 0.05/0.95 (same %-vs-context_last
    # contract) so the accrual lines can price a wider-knot re-site without a model
    # change. None on every failure path and for grids with no knot at ~0.05/0.95.
    q05_path_pct: Optional[List[float]] = None
    q95_path_pct: Optional[List[float]] = None


# ── Per-coin cache (TTL-based) ────────────────────────────────────────────────
_cache_lock = threading.Lock()
_cache: Dict[str, Dict[str, Any]] = {}


def _cache_get(coin: str, ttl: float) -> Optional[Chronos3Signal]:
    with _cache_lock:
        entry = _cache.get(coin)
        if entry and (time.time() - entry["ts"]) < ttl:
            return entry["signal"]
        return None


def _cache_set(coin: str, signal: Chronos3Signal, ttl: float) -> None:
    with _cache_lock:
        _cache[coin] = {"signal": signal, "ts": time.time()}


# ── Quantile index helper ─────────────────────────────────────────────────────
def _find_quantile_index(quantile_levels: List[float], target: float) -> int:
    """Find the index of the model's quantile closest to `target`."""
    return min(range(len(quantile_levels)), key=lambda i: abs(quantile_levels[i] - target))


# ── Forecast from candles ─────────────────────────────────────────────────────
def _forecast_from_candles(
    coin: str,
    side: str,
    candles: List[Candle],
    cfg: Dict[str, Any],
) -> Chronos3Signal:
    pipeline = _get_chronos3_pipeline()
    if pipeline is None:
        return Chronos3Signal(
            coin=coin, side=side, context_last=0.0,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None,
            horizon=cfg.get("forecast_horizon", 48),
            model_id=cfg.get("model_id", "amazon/chronos-3-base"),
            inference_ms=0, error="chronos disabled or failed to load"
        )

    if not candles:
        return Chronos3Signal(
            coin=coin, side=side, context_last=0.0,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None,
            horizon=cfg.get("forecast_horizon", 48),
            model_id=cfg.get("model_id", "amazon/chronos-3-base"),
            inference_ms=0, error="no candles"
        )

    context_length = _cfg_int(cfg.get("context_length", 100), 100)
    horizon = _cfg_int(cfg.get("forecast_horizon", 48), 48)

    # Use only as many candles as context_length allows
    context = candles[-context_length:] if len(candles) > context_length else candles
    closes = [float(candle_val(c, "c")) for c in context]
    last_close = closes[-1] if closes else 0.0
    if last_close <= 0:
        return Chronos3Signal(
            coin=coin, side=side, context_last=last_close,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None,
            horizon=horizon,
            model_id=cfg.get("model_id", "amazon/chronos-3-base"),
            inference_ms=0, error="no positive last close",
        )

    # Chronos-3 quantiles are model-fixed, not configurable per call.
    # Default target quantiles we care about; we'll match to model's.
    model_quantiles = pipeline.quantiles
    q_target_low = 0.1
    q_target_med = 0.5
    q_target_high = 0.9
    idx_low = _find_quantile_index(model_quantiles, q_target_low)
    idx_med = _find_quantile_index(model_quantiles, q_target_med)
    idx_high = _find_quantile_index(model_quantiles, q_target_high)
    # Wide-knot columns only if the grid genuinely reports ~0.05/0.95
    # (value guard; Chronos-3's dense 103-knot grid does, but a checkpoint
    # swap to a coarser grid must not silently mislabel neighbouring columns).
    _wl = _find_quantile_index(model_quantiles, 0.05)
    _wh = _find_quantile_index(model_quantiles, 0.95)
    _wide_ok = (abs(float(model_quantiles[_wl]) - 0.05) <= 0.005
                and abs(float(model_quantiles[_wh]) - 0.95) <= 0.005)

    try:
        start = time.time()
        # predict() returns list of torch.Tensor, each of shape
        # (n_variates, n_quantiles, prediction_length)
        forecasts = pipeline.predict(
            [torch.tensor(closes, dtype=torch.float32)],
            prediction_length=horizon,
        )
        inference_ms = (time.time() - start) * 1000

        # forecasts[0]: shape (1, n_quantiles, horizon) for univariate input
        f = forecasts[0]
        # Average over horizon to get a single forecast value per quantile
        # f[q, :] is the forecast at quantile q across all horizon steps
        median = float(f[0, idx_med, :].mean().item())
        q_low = float(f[0, idx_low, :].mean().item())
        q_high = float(f[0, idx_high, :].mean().item())
        # Per-step quantile paths, % vs the context's last close. The model
        # does NOT force the path to be linear (replay-verified 2026-08-28:
        # the median path mean-reverts within the horizon, while the adverse
        # quantile's early steps keep their shape). Stored so the
        # chronos_tail_trigger gate can consume the tail directly.
        q10_path_pct = [float(v) for v in
                        ((f[0, idx_low, :] - last_close) / last_close * 100).tolist()]
        q90_path_pct = [float(v) for v in
                        ((f[0, idx_high, :] - last_close) / last_close * 100).tolist()]
        q05_path_pct = ([float(v) for v in
                         ((f[0, _wl, :] - last_close) / last_close * 100).tolist()]
                        if _wide_ok else None)
        q95_path_pct = ([float(v) for v in
                         ((f[0, _wh, :] - last_close) / last_close * 100).tolist()]
                        if _wide_ok else None)
        if not all(math.isfinite(v) for v in
                [median, q_low, q_high] + q10_path_pct + q90_path_pct
                + (q05_path_pct or []) + (q95_path_pct or [])):
            return Chronos3Signal(
                coin=coin, side=side, context_last=last_close,
                median=None, q_low=None, q_high=None,
                median_pct=None, spread_pct=None,
                horizon=horizon,
                model_id=cfg.get("model_id", "amazon/chronos-3-base"),
                inference_ms=inference_ms, error="non-finite forecast",
            )
    except torch.cuda.OutOfMemoryError as e:
        return Chronos3Signal(
            coin=coin, side=side, context_last=last_close,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None,
            horizon=horizon,
            model_id=cfg.get("model_id", "amazon/chronos-3-base"),
            inference_ms=0, error=f"OOM: {e}"
        )
    except Exception as e:
        return Chronos3Signal(
            coin=coin, side=side, context_last=last_close,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None,
            horizon=horizon,
            model_id=cfg.get("model_id", "amazon/chronos-3-base"),
            inference_ms=0, error=str(e)
        )

    median_pct = ((median - last_close) / last_close * 100) if last_close > 0 else None
    spread_pct = ((q_high - q_low) / last_close * 100) if last_close > 0 else None

    return Chronos3Signal(
        coin=coin,
        side=side,
        context_last=last_close,
        median=median,
        q_low=q_low,
        q_high=q_high,
        median_pct=median_pct,
        spread_pct=spread_pct,
        horizon=horizon,
        model_id=cfg.get("model_id", "amazon/chronos-3-base"),
        inference_ms=inference_ms,
        q10_path_pct=q10_path_pct,
        q90_path_pct=q90_path_pct,
        q05_path_pct=q05_path_pct,
        q95_path_pct=q95_path_pct,
    )


# ── Signal fetch (sync, cache-aware, still potentially slow) ──────────────────
def _compute_chronos3_signal(coin: str, side: str, cfg: Dict[str, Any]) -> Chronos3Signal:
    """Candle fetch + forecast for one coin. Runs on a dedicated thread (see
    _fetch_chronos3_signal); errors are captured there, not raised to the caller."""
    context_length = _cfg_int(cfg.get("context_length", 100), 100)
    # Fetch on the interval used by perception scan (5m by default).
    # Chronos works best with enough bars; we pull context_length candles.
    candles = fetch_hl_candles(coin, "5m", context_length)
    return _forecast_from_candles(coin, side, candles or [], cfg)


def _fetch_chronos3_signal(coin: str, side: str) -> Chronos3Signal:
    cfg = _get_chronos3_config()
    if not _as_enabled(cfg.get("enabled", False)):
        return Chronos3Signal(
            coin=coin, side=side, context_last=0.0,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None,
            horizon=cfg.get("forecast_horizon", 48),
            model_id=cfg.get("model_id", "amazon/chronos-3-base"),
            inference_ms=0, error="disabled"
        )

    try:
        ttl = float(cfg.get("cache_ttl_seconds", 300))
    except (TypeError, ValueError):
        ttl = 300.0
    cached = _cache_get(coin, ttl)
    if cached is not None:
        return cached

    # Run the forecast on a dedicated daemon thread and wait at most
    # timeout_seconds (0/unset = no deadline). A torch predict cannot be
    # interrupted, so on timeout we abandon the thread and return an error
    # signal (never cached) — the CALLER (sync prompt/gate path or the
    # fire-and-forget shadow worker) is bounded either way. Each forecast
    # gets its own thread so a hung inference can't delay other coins;
    # abandoned threads die with the process.
    try:
        timeout_s = float(cfg.get("timeout_seconds", 0) or 0)
    except (TypeError, ValueError):
        timeout_s = 0.0
    result: Dict[str, Any] = {}
    done = threading.Event()

    def _run():
        try:
            result["signal"] = _compute_chronos3_signal(coin, side, cfg)
        except Exception as e:  # surfaced as an error signal, mirrors below
            result["signal"] = Chronos3Signal(
                coin=coin, side=side, context_last=0.0,
                median=None, q_low=None, q_high=None,
                median_pct=None, spread_pct=None,
                horizon=cfg.get("forecast_horizon", 48),
                model_id=cfg.get("model_id", "amazon/chronos-3-base"),
                inference_ms=0, error=str(e),
            )
        finally:
            done.set()

    threading.Thread(target=_run, name=f"chronos3-compute-{coin}", daemon=True).start()
    if not done.wait(timeout_s if timeout_s > 0 else None):
        signal = Chronos3Signal(
            coin=coin, side=side, context_last=0.0,
            median=None, q_low=None, q_high=None,
            median_pct=None, spread_pct=None,
            horizon=cfg.get("forecast_horizon", 48),
            model_id=cfg.get("model_id", "amazon/chronos-3-base"),
            inference_ms=0, error=f"timeout after {timeout_s:.0f}s",
        )
        logger.info(
            _format_chronos3_signal_log(
                signal, bool(cfg.get("debug", False)),
                resolve_min_conf_ratio(cfg),
            )
        )
        return signal

    signal = result["signal"]
    if not signal.error:
        _cache_set(coin, signal, ttl)
    # Log once per actual compute (cache miss). Cache hits return above
    # without logging, so each line reflects a real forecast rather than a
    # wrapper re-reading a warm entry (which made it look like N runs/coin).
    logger.info(
        _format_chronos3_signal_log(
            signal, bool(cfg.get("debug", False)),
            resolve_min_conf_ratio(cfg),
        )
    )
    return signal


def resolve_min_conf_ratio(cfg: Dict[str, Any]) -> float:
    """The confidence-floor knob, read once per use site.

    Absent/garbage -> 0.25 (default); an explicit 0 DISABLES the floor, as
    the config header promises ("0 disables the floor") — so a falsy 0 must
    NOT fall back to the default via `or`. Negative clamps to 0 (= disabled).
    """
    try:
        v = float(cfg.get("min_conf_ratio", 0.25))
    except (TypeError, ValueError):
        return 0.25
    return max(0.0, v)


def confidence_ratio(sig: Chronos3Signal) -> float:
    """|median_pct| / spread_pct — the median's size vs the model's own
    p10-p90 uncertainty band (the 2026-08-30 HEMI replay gate: a median that
    sits inside its own band is noise, not a fade/continuation call).

    Fail-safe is ZERO confidence, not full: a missing spread or missing
    median means we have no basis for a directional claim, so the floor
    never opens on data we don't have.
    """
    if sig.median_pct is None or not sig.spread_pct:
        return 0.0
    return abs(sig.median_pct) / sig.spread_pct


# ── Async daemon wrapper (the entry point) ────────────────────────────────────
def _wide_tail_suffix(signal: Chronos3Signal, k: int = 6) -> str:
    """Gate-parity + wide-knot accrual suffix: min/max of the first K path
    steps for the GATE's knots (q10/q90 — what chronos_tail_trigger actually
    judges, so these are directly comparable with the WOULD-HAVE-BLOCKED
    reason and the tirex line) AND, on the 21-knot grid only, the wider knots
    (q05/q95 — the 2026-10-21 re-site accrual). The q10/q90 half was missing
    until 2026-12-07: the suffix logged only q05/q95 while claiming to render
    "exactly how the tail gates judge tails", but 0.05/0.95 is a WIDER band
    than the gate's 0.10/0.90 by construction, so the logged tail could not be
    compared against the gate's own quantity or the tirex line (the
    tail-calibration gap). Log-only: nothing consumes it yet."""
    parts = []
    glo, ghi = signal.q10_path_pct, signal.q90_path_pct
    if glo and ghi and len(glo) >= k and len(ghi) >= k:
        parts.append(f"wide_tail6(q10/q90)={min(glo[:k]):+.2f}%/{max(ghi[:k]):+.2f}%")
    wlo, whi = signal.q05_path_pct, signal.q95_path_pct
    if wlo and whi and len(wlo) >= k and len(whi) >= k:
        parts.append(f"wide_tail6(q05/q95)={min(wlo[:k]):+.2f}%/{max(whi[:k]):+.2f}%")
    return (" | " + " ".join(parts)) if parts else ""


def _format_chronos3_signal_log(
    signal: Chronos3Signal, debug: bool, min_conf_ratio: float = 0.25
) -> str:
    """Human-readable one-line log for the signal.

    The ALIGN/MISMATCH flag only counts when the median is confident
    (|median_pct| >= min_conf_ratio x the p10-p90 spread); below the floor
    the median is inside its own uncertainty band and the line reads
    NEUTRAL instead of MISMATCHing on a round-zero call (the 2026-08-30
    HEMI replay: -0.08% logged as MISMATCH against a 4.98% band).
    """
    if signal.error:
        return f"[chronos-3] {signal.coin} error: {signal.error}"

    median_pct_str = f"{signal.median_pct:+.2f}%" if signal.median_pct is not None else "?"
    spread_str = f"{signal.spread_pct:.2f}%" if signal.spread_pct is not None else "?"
    ratio = confidence_ratio(signal)
    if signal.median_pct is None:
        direction = "→"
        alignment = "NEUTRAL (no median)"
    elif ratio < min_conf_ratio:
        direction = "→"
        alignment = f"NEUTRAL (ratio {ratio:.2f} < {min_conf_ratio:.2f})"
    else:
        direction = "↑" if signal.median_pct > 0 else "↓"
        alignment = "ALIGN" if signal.median_pct * (1 if signal.side == "long" else -1) > 0 else "MISMATCH"
    base = (
        f"[chronos-3] {signal.coin} ({signal.side}) "
        f"median={signal.median:.4f} ({median_pct_str}) "
        f"spread={spread_str} horizon={signal.horizon} "
        f"{direction} {alignment}"
    )
    base += _wide_tail_suffix(signal)
    if debug:
        base += (
            f" | q_low={signal.q_low:.4f} q_high={signal.q_high:.4f} "
            f"last={signal.context_last:.4f} "
            f"inference={signal.inference_ms:.0f}ms model={signal.model_id}"
        )
    return base


def get_chronos3_signal_async(coin: str, side: str) -> None:
    """Fire-and-forget Chronos-3 forecast on a daemon thread.

    NEVER blocks the caller. The daemon thread:
      1. Checks if enabled (config)
      2. Loads the pipeline (singleton, lazy)
      3. Fetches candles, runs forecast
      4. Logs the result (summary or debug)
      5. Caches with TTL

    Call this from `research.py` after collecting the AI verdict — same pattern
    as `run_shadow_async()` for the free signal suite.
    """
    cfg = _get_chronos3_config()

    def _worker():
        try:
            if not _as_enabled(cfg.get("enabled", False)):
                logger.debug(f"[chronos-3] {coin}: signal disabled")
                return

            # _fetch_chronos3_signal logs on a fresh compute; cache hits are silent.
            _fetch_chronos3_signal(coin, side)
        except Exception as e:
            logger.debug(f"[chronos-3] {coin} worker failed: {e}")

    threading.Thread(target=_worker, name=f"chronos3-{coin}", daemon=True).start()


def peek_chronos3(coin: str) -> Optional[Chronos3Signal]:
    """Return the cached forecast if fresh, else None. NEVER computes, never
    blocks. The LLM-prompt path uses this: it must not pay model-load or
    forecast cost — if the shadow worker has not produced a fresh forecast yet,
    the prompt simply omits the block."""
    try:
        cfg = _get_chronos3_config()
        if not _as_enabled(cfg.get("enabled", False)):
            return None
        return _cache_get(coin, float(cfg.get("cache_ttl_seconds", 300)))
    except Exception as e:
        logger.debug(f"[chronos-3] peek failed for {coin}: {e}")
        return None


# ── Synchronous wrapper (for testing / explicit use only) ─────────────────────
def get_chronos3_signal_sync(coin: str, side: str) -> Chronos3Signal:
    """Return the version-tagged Chronos-3 signal synchronously.

    Cache-aware read used by executor attach/gate-side (and by explicit
    tests); a warm 300s cache hit returns without a model call. On a cache
    miss it runs the forecast on a bounded worker and logs once. The
    fire-and-forget `get_chronos3_signal_async()` wrapper exists separately
    for forward accrual when a caller needs a non-blocking fire.
    """
    return _fetch_chronos3_signal(coin, side)
