"""Auto-executor: validates through risk gates, sizes the trade, executes LIVE.

Integrates the DSL exit engine for two-phase trailing stops
(loss protection -> profit locking).
"""

from __future__ import annotations

import functools
import logging
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from hermes_trader.agents.config_store import (
    ATR_MULT_MAX,
    apply_seat_gate_bars,
    effective_conf_floor,
    read_agent_config,
    read_model_profile_for_model,
    resolve_atr_mult,
    seat_gate_cfg,
    strict_finite_float,
    validate_tp_scale_fraction,
)
from hermes_trader.agents.config_store import (
    _SEAT_SIDE_BAR_KEYS as SEAT_SIDE_BAR_KEYS,
)
from hermes_trader.agents.duel_store import effective_primary_model
from hermes_trader.agents.chronos_signal import (
    get_chronos_signal_sync,
    resolve_min_conf_ratio as _chronos_resolve_min_conf_ratio,
)
from hermes_trader.agents.chronos3_signal import (
    get_chronos3_signal_sync,
    _as_enabled,
    _cfg_int,
)
from hermes_trader.agents.dsl_exit import (
    DslConfigError,
    ExitPolicy,
    RetraceTier,
    active_position_coins,
    check_all_positions,
    deregister_position,
    effective_max_loss_from_config,
    effective_max_loss_spot_pct,
    normalize_dsl_config,
    register_position,
)
from hermes_trader.agents.memory import memory
from hermes_trader.ledger import record_open, record_close
from hermes_trader.agents.risk_gates import GateContext, eval_all_gates, state_admission, inject_state_quality, lane_mode, tape_state_arms, tape_state_stamp, clause_slot_budget_check, _shadow_finite_float, coin_tape_age_read, TAPE_AGE_MIN_DEFAULT, TAPE_AGE_MAX_H
from hermes_trader.agents.risk_gates import (
    _BAD_CFG, _COUNTER_REGIME_SHADOW_FUNDINGS, _COUNTER_REGIME_SHADOW_REGIMES,
    _counter_regime_shadow_bar, _counter_regime_shadow_complete_result_map,
    _counter_regime_shadow_float, counter_regime_shadow_admission,
)
from hermes_trader.agents.chase_shadow import log_chase_shadow, decision_coin_cache
from hermes_trader.client.exchange import (
    HL_LEVERAGE,
    cancel_open_orders_for_coin,
    entry_size_for_notional,
    get_hl_atr,
    get_hl_price,
    get_coin_index,
    get_max_leverage,
    min_entry_notional_usd,
    place_hl_order,
    place_hl_trigger_order,
    _trigger_order_confirmed,
    set_leverage,
)
from hermes_trader.client.hl_client import (fetch_account_state,
                                            fetch_hl_candles, resolve_user_address)

logger = logging.getLogger(__name__)

# Serializes all trade execution (gate eval → sizing → order placement → DSL
# registration → memory/ledger writes) so the parallel research phase can't
# double-spend capital. With research_max_workers > 1 each worker runs
# maybe_execute() concurrently; two of them evaluating max_concurrent / capital
# rotation against the SAME pre-trade account state would both pass and both
# fire, overshooting the position cap. Holding this across the WHOLE function —
# including the rotation retry, which re-enters maybe_execute() and
# close_position_market() on the SAME thread — is why it's an RLock, not a Lock
# (a plain Lock would deadlock on that self-retry). Research (the slow LLM part)
# happens OUTSIDE this lock; only the fast execution tail is serialized.
_exec_lock = threading.RLock()


def _serialized(fn):
    """Run `fn` under _exec_lock so concurrent executions never interleave."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _exec_lock:
            return fn(*args, **kwargs)
    return wrapper


def _with_decision_coin_cache(fn):
    """Scope shared coin features to one maybe_execute admission."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with decision_coin_cache():
            return fn(*args, **kwargs)
    return wrapper


def _shadow_log_text(value: Any, default: str) -> str:
    """Keep free-form fields on one physical log line."""
    text = str(default if value is None else value)
    return text.replace("\r", " ").replace("\n", " ").strip() or default


def _log_counter_regime_shadow_admissions(
        analysis: Dict[str, Any], trade_side: str,
        gate_output: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
        primary_model: str = "") -> None:
    """Emit gate-computed rescue markers without changing the verdict.

    The marker key is attached by eval_all_gates only after the full gate
    stack has run.  Keep the accrual line self-contained for offline replay:
    coin/side, analysis id and decision ts, raw confidence, actual and candidate
    bars, regime/funding, and the explicit shadow-only qualifier.
    """
    try:
        if not isinstance(analysis, dict) or not isinstance(gate_output, dict):
            return
        if not isinstance(config, dict):
            return
        if gate_output.get("blocked") is not True:
            return
        results = gate_output.get("results")
        if (not isinstance(results, dict)
                or not _counter_regime_shadow_complete_result_map(results)):
            return
        # Do not claim other_gates=pass from a partial or inconsistent map.
        # Every producer result must carry a real boolean pass value, and
        # market_regime must be the only blocking result.
        for value in results.values():
            if (not isinstance(value, dict) or "pass" not in value
                    or not isinstance(value["pass"], bool)):
                return
        failed = [
            key for key, value in results.items() if value["pass"] is False
        ]
        if failed != ["market_regime"]:
            return
        market = results.get("market_regime")
        if not isinstance(market, dict) or market.get("pass") is not False:
            return
        if market.get("via") not in ("blocked", "blocked_bypass"):
            return
        if market.get("counter_trend") is not True:
            return
        # eval_all_gates builds this list from the sole failing result.  A
        # missing, malformed, or contradictory list cannot support other_gates=pass.
        reason = market.get("reason")
        if not isinstance(reason, str) or not reason:
            return
        if gate_output.get("block_reasons") != [reason]:
            return
        if any(key not in market for key in (
                "regime", "funding", "against_funding", "counter_trend")):
            return
        against_funding = market.get("against_funding")
        if not isinstance(against_funding, bool):
            return
        regime = market.get("regime")
        funding = market.get("funding")
        if (not isinstance(regime, str)
                or regime not in _COUNTER_REGIME_SHADOW_REGIMES):
            return
        if (not isinstance(funding, str)
                or funding not in _COUNTER_REGIME_SHADOW_FUNDINGS):
            return
        # Match the producer's exact side contract; do not normalize a forged
        # uppercase value into a valid rescue row.
        if trade_side != "short":
            return
        side = "short"
        # Re-derive the direction predicates at the consumer too.  A marker
        # that disagrees with the market result is not trustworthy telemetry.
        aligned = ((regime == "up" and side == "long")
                   or (regime == "down" and side == "short"))
        with_crowd = ((funding == "SHORT_CROWDED" and side == "short")
                      or (funding == "LONG_CROWDED" and side == "long"))
        expected_against = ((funding == "SHORT_CROWDED" and side == "long")
                            or (funding == "LONG_CROWDED" and side == "short"))
        if (aligned or with_crowd
                or against_funding is not expected_against):
            return
        markers = market.get("shadow_would_admit")
        if not isinstance(markers, list):
            return

        # research.py normalizes confidence to a float.  Do not accept a
        # string/bool/Unicode/underflow analysis value as a substitute for the
        # marker's confidence: malformed context must stay inert.
        _analysis_raw_conf = analysis.get("confidence")
        if (isinstance(_analysis_raw_conf, bool)
                or not isinstance(_analysis_raw_conf, (int, float))):
            return
        _analysis_conf = _counter_regime_shadow_bar(_analysis_raw_conf)
        if _analysis_conf is _BAD_CFG:
            return

        _coin = _shadow_log_text(analysis.get("coin"), "unknown")
        _analysis_id = _shadow_log_text(analysis.get("id"), "na")
        _side = _shadow_log_text(trade_side, "unknown").upper()
        # research.py supplies created_at (milliseconds); ts is used only
        # when created_at is ABSENT.  A present null/malformed value is inert,
        # never a reason to invent or fall through to another replay key.
        if "created_at" in analysis:
            _raw_ts: Any = analysis["created_at"]
        else:
            _raw_ts = analysis.get("ts")
        try:
            if isinstance(_raw_ts, bool) or not isinstance(_raw_ts, int):
                return
            # research.py emits integer milliseconds.  Reject numeric strings,
            # fractions, negative values, and nonsensical huge replay keys.
            if not 0 <= _raw_ts <= 10**13:
                return
            _ts = _raw_ts
        except (TypeError, ValueError, OverflowError):
            return

        if not markers:
            return
        # Recompute the expected markers from the same effective config and
        # semantic producer used by eval_all_gates.  The context is reconstructed
        # from the analysis with the executor's own flag derivation; no fetch or
        # decision write occurs here.
        effective_config = apply_seat_gate_bars(config, str(primary_model or ""))
        composite_score = _counter_regime_shadow_float(
            analysis.get("composite_score", 0))
        if composite_score is None:
            return
        shadow_ctx = GateContext(
            confidence=_analysis_conf, current_positions=[],
            trade_notional_usd=0.0, daily_pnl=0.0,
            market_volume_24h_usd=0.0, coin=_coin, trade_side=side,
            has_binary_news_risk=False, equity=0.0, total_open_notional=0.0,
            composite_score=composite_score,
            momentum_burst_fired=bool(
                analysis.get("momentum_burst_fired", False)),
            slow_burn_fired=bool(analysis.get("slow_burn_fired", False)),
            whale_signal_fired=(bool(analysis.get("whale_signal"))
                                and bool(config.get("whale_regime_bypass", False))),
        )
        expected_markers = counter_regime_shadow_admission(
            shadow_ctx, effective_config, results)
        expected_by_lane = {m["lane"]: m for m in expected_markers}
        if not expected_by_lane:
            return
        seen_lanes = set()

        for _marker in markers:
            if not isinstance(_marker, dict):
                continue
            try:
                _lane = _marker.get("lane")
                expected = expected_by_lane.get(_lane)
                if expected is None or _lane in seen_lanes:
                    continue
                # The operator is explicit marker data, never a default.
                _op = _marker.get("candidate_op")
                if _op != expected["candidate_op"]:
                    continue
                if (_marker.get("trade_side") != side
                        or _marker.get("regime") != regime
                        or _marker.get("funding") != funding):
                    continue
                _conf = _counter_regime_shadow_bar(_marker.get("confidence"))
                _actual = _counter_regime_shadow_bar(_marker.get("actual_bar"))
                _candidate = _counter_regime_shadow_bar(
                    _marker.get("candidate_bar"))
                if any(v is _BAD_CFG for v in (_conf, _actual, _candidate)):
                    continue
                # Compare against the config-derived producer values, not
                # merely against internally plausible marker numbers.
                if (_conf != expected["confidence"]
                        or _actual != expected["actual_bar"]
                        or _candidate != expected["candidate_bar"]):
                    continue
                if not _conf < _actual:
                    continue
                if _lane == "neutral_lowconf":
                    if funding != "NEUTRAL" or not _conf < _candidate:
                        continue
                elif _conf < _candidate:
                    continue
                seen_lanes.add(_lane)
                logger.warning(
                    f"[gate][COUNTER-REGIME-SHADOW][SHADOW] WOULD ADMIT "
                    f"{_coin} {_side} lane={_lane} "
                    f"analysis_id={_analysis_id} ts={_ts} "
                    f"conf={_conf:.4f} actual_bar={_actual:.4f} "
                    f"candidate_op={_op} candidate_bar={_candidate:.4f} "
                    f"regime={regime} funding={funding} "
                    f"other_gates=pass — NOT admitting (shadow-only)")
            except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
                # One malformed marker must not suppress a valid sibling lane.
                continue
    except Exception as _e:
        logger.debug(f"[executor] counter-regime shadow accrual failed: {_e}")


# Backup server-side stop multiplier. RETUNED 2026-06-02 (microscope audit): was
# 3.5 -> ~5.5% spot on median names, far too wide to catch anything. The data showed
# 54% of max_loss exits GAP PAST the 1.2% DSL cap (median realized -1.56%, worst -3.6%)
# because the DSL loop only checks every 60s. A tighter server-side backup fires
# INSTANTLY at the exchange between our scans, catching the gap cluster. 1.5x ATR sits
# ~2.4% on median names (above the 1.2% DSL so DSL still fires first on normal exits,
# but tight enough to cap the gap-throughs that were the asymmetry killer). Config-tunable.
_DEFAULT_SL_ATR_MULT = 1.5
# TP scale-out distance, in ATR(4h,14) multiples. This is the DEFAULT only: the
# effective value is config key `tp_atr_mult` (mirroring `sl_atr_mult`), resolved per
# entry by `_tp_atr_mult()` below. Board t_c7f30f96 (2026-12-08): at 1.0x the resting
# TP is a median 2.94% spot move from entry, so it fires inside the first minutes of
# essentially every winner — measured on live's own cohort it cost ~$19/2 months on the
# unchanged policy and turned a trend-ride-style loosening from +$45.7 into -$22.
# Absent/malformed/non-finite/non-positive/over-ceiling config value => this constant,
# with one WARNING (independent audit deleg_0f8031a2: JSON accepts arbitrary-precision
# int literals, so `10**400` arrives as an int and float() raises OverflowError — a
# (TypeError, ValueError) catch let it escape AFTER the entry order was spent, measured
# as `order placed True, opens 0, triggers []`. Hence the guard lives in
# `_atr_mult_setting` and the value is resolved at the TOP of maybe_execute.)
# ONE caveat now that these are single knobs: BOTH bracket knobs drive TWO bracket
# shapes — here a 50% PARTIAL scale-out plus the exchange backup SL, and the operator
# endpoint POST /place_order reads the SAME `tp_atr_mult` and `sl_atr_mult` keys to
# rest a FULL-size TP and its own SL. Both paths now share config_store's ATR
# validator: the executor falls back with a WARNING, while config writes and the
# operator endpoint reject unsafe values BEFORE spending an entry. Same meaning
# (ATR multiple), different size, so raising a key moves both; any config commit
# must say so, and stay inside (0, _MAX_ATR_MULT].
TP_ATR_MULT = 1.0
# Headroom on the maintenance-aware liquidation distance for the server-side
# backup SL. A stop placed OUTSIDE liq can never fire — the position liquidates
# first — so the SL must clear `liq_safety_frac * (1/lev - maint)`. 0.85 keeps
# the SL reachable while holding live books at their running leverage (a 1.5x
# ATR SL is well inside liq on normal names; only high-ATR / low-maxLeverage
# coins ever trip the bound). CODE default, hot-read, reversible: set
# liq_safety_frac=0 to disable the bound. T2.1/T2.2 port (maintenance-aware liq
# bound + cap leverage to honor the stop, don't shrink it).
_DEFAULT_LIQ_SAFETY_FRAC = 0.85

# Static fallback 24h volumes, used ONLY when the live universe lookup fails.
# WIRING FIX 2026-06-11: these constants used to be the ONLY volume source for
# the liquidity gates — every non-major coin read $10M, so min_short_volume_usd
# (50M) blocked ALL non-major shorts (including the measured short winners) and
# min_market_volume_usd never blocked anything. Real dayNtlVlm now feeds the
# gates; this map is the degraded-read fallback.
_MAJOR_VOLUMES = {
    "BTC": 1e8, "ETH": 1e8, "SOL": 1e8, "BNB": 1e8,
    "XRP": 1e8, "DOGE": 1e8, "ADA": 1e8, "AVAX": 1e8,
}


def _get_market_volume_24h(coin: str) -> float:
    """Real 24h notional volume from the (disk-cached) universe; static fallback."""
    try:
        from hermes_trader.client.universe import get_universe
        for m in get_universe(include_hip3=(":" in coin)):
            if m.get("coin") == coin:
                vol = float(m.get("dayNtlVlm", 0) or 0)
                if vol > 0:
                    return vol
                break
    except Exception as e:
        logger.warning(f"[executor] live volume lookup failed for {coin}: {e} — using static fallback")
    return _MAJOR_VOLUMES.get(coin, 1e7)


def kelly_size(
    confidence: float,
    equity: float,
    reward_risk_ratio: float,
    max_trade_notional: float,
) -> float:
    """Calculate trade size using the half-Kelly criterion."""
    p = confidence
    q = 1 - p
    b = reward_risk_ratio
    f_star = max(0, (p * b - q) / b) if b != 0 else 0
    half_kelly = f_star / 2
    notional = half_kelly * equity
    return min(notional, max_trade_notional)


def liq_safe_leverage(leverage: int, stop_frac: float, coin_max_leverage: int,
                      liq_safety_frac: float = _DEFAULT_LIQ_SAFETY_FRAC) -> int:
    """Highest leverage <= `leverage` whose maintenance-aware liquidation
    distance still clears a server-side stop of width `stop_frac` (fraction of
    entry price). CA-12 (t_fd8e13ed) changed what that stop IS: the resting SL is
    now the DSL effective stop (min(spot cap, ROE cap / leverage)) rather than
    `sl_atr_mult x ATR`, and the caller passes max(ATR frac, DSL frac) so the bound
    clears whichever level placement could actually rest.

    `1/lev` OVERSTATES the isolated liq distance: maintenance margin eats into
    it, so the real liq move is `1/lev - maint`, `maint = 1/(2 * coin_max_lev)`.
    On a high-maxLeverage coin maint is negligible (a maxLev-20 coin at 5x
    liquidates at 17.5% vs the naive 20%); on a low-maxLeverage coin it
    dominates (a maxLev-3 coin at 3x liquidates at 16.7%, not the naive 33%).
    A stop placed BEYOND that distance can never fire — the position is
    liquidated first — so on a violent gap the backup SL would be useless in
    the exact regime it exists to catch.

    We therefore CAP LEVERAGE to keep the stop reachable rather than shrink the
    stop to fit leverage: the stop width (sl_atr_mult x ATR) is the validated
    parameter. The narrower DSL floor (max_loss spot) is the binding NORMAL exit
    and is inside liq by construction (worst live class: maxLev-5 → liq 10%,
    floor 5%), so only the wider backup SL needs this bound.

    `liq_safety_frac` (0.85) is the headroom on the liq bound; 0 disables it.
    Returns `leverage` unchanged when no stop / headroom is requested or it
    already fits; never returns below 1.
    """
    stop = float(stop_frac or 0.0)
    lev = int(leverage)
    safety = float(liq_safety_frac or 0.0)
    if stop <= 0 or safety <= 0 or lev <= 1:
        return max(1, lev)
    max_lev = int(coin_max_leverage or 0)
    maint = (1.0 / (2.0 * max_lev)) if max_lev > 0 else 0.0
    # Both liq distance and the bound are monotonic decreasing in leverage
    # (higher lev → tighter liq), so walk down from the request until the stop
    # fits. +1e-9 absorbs binary-float dust on exact fits.
    while lev > 1:
        liq = 1.0 / lev - maint
        if liq > 0 and stop <= safety * liq + 1e-9:
            return lev
        lev -= 1
    return 1


# Conviction sizing: scale the per-trade equity fraction by AI confidence so
# high-conviction setups bet bigger. The tiers are configurable via the
# `conviction_tiers` config key; these are the defaults if it's unset.
_DEFAULT_CONVICTION_TIERS = [(0.80, 1.5), (0.65, 1.0), (0.0, 0.7)]


def _parse_conviction_tiers(raw: Any) -> List[tuple]:
    """Parse `conviction_tiers` config into descending (threshold, mult) pairs.

    Accepts a list of [min_confidence, size_multiplier] pairs. Falls back to the
    defaults on any malformed input — this runs in the live trade path and must
    never raise. Drops non-positive multipliers; sorts highest-threshold-first
    so the multiplier lookup picks the best tier the confidence clears."""
    if not raw:
        return _DEFAULT_CONVICTION_TIERS
    try:
        tiers = [(float(t[0]), float(t[1])) for t in raw if float(t[1]) > 0]
    except (TypeError, ValueError, IndexError):
        return _DEFAULT_CONVICTION_TIERS
    if not tiers:
        return _DEFAULT_CONVICTION_TIERS
    tiers.sort(key=lambda t: t[0], reverse=True)
    return tiers


def _conviction_multiplier(confidence: float, tiers: List[tuple]) -> float:
    """First tier (descending) whose threshold `confidence` meets wins. Below
    every threshold → the lowest tier's multiplier."""
    for threshold, mult in tiers:
        if confidence >= threshold:
            return mult
    return tiers[-1][1]


# Sanity ceiling on an ATR-multiple bracket distance (both knobs). The arms that
# motivated `tp_atr_mult` topped out at 3.0x (board t_c7f30f96); 10x ATR(4h) is already
# far outside any bracket anyone would arm. Without a ceiling an absurd-but-finite typo
# (1e18) binds SILENTLY and effectively deletes the protective level — the audit of
# t_c7f30f96 (deleg_0f8031a2, 2026-12-09) measured exactly that.
_MAX_ATR_MULT = ATR_MULT_MAX


def _atr_mult_setting(config: Dict[str, Any], key: str, default: float) -> float:
    """Resolve an ATR-multiple bracket knob (`sl_atr_mult` / `tp_atr_mult`) to a usable
    multiplier, or the documented default. ONE resolver for both knobs so the guard
    cannot drift between them.

    Fail-safe by construction: an ABSENT key means the default silently. Anything else
    that is non-numeric, non-finite, <= 0 or > _MAX_ATR_MULT means the default WITH a
    warning: a zero/negative multiplier would rest the level AT or THROUGH the entry
    price (instant fill) and an absurd one removes the protection entirely — never
    honoured silently (same posture as the `liq_safety_frac` guard).

    The shared `config_store.validate_atr_mult` covers float()'s whole raise family:
    JSON accepts an arbitrary-precision integer literal, so `tp_atr_mult: 10**400`
    raises **OverflowError**, and booleans are rejected instead of becoming 1.0.
    An uncaught raise here used to land between the entry fill and the stop/ledger
    writes (measured: `order placed: True, opens: 0, triggers: []` — a live position
    with no ledger row and no bracket), which is why the resolution also moved BEFORE
    the entry order in maybe_execute.
    """
    return resolve_atr_mult(config, key, default, source="executor")


def _tp_atr_mult(config: Dict[str, Any]) -> float:
    """Effective TP scale-out distance in ATR(4h,14) multiples (config `tp_atr_mult`)."""
    return _atr_mult_setting(config, "tp_atr_mult", TP_ATR_MULT)


def _sl_atr_mult(config: Dict[str, Any]) -> float:
    """Effective backup-stop distance in ATR(4h,14) multiples (config `sl_atr_mult`)."""
    return _atr_mult_setting(config, "sl_atr_mult", _DEFAULT_SL_ATR_MULT)


def _tp_scale_fraction_setting(config: Dict[str, Any]) -> float:
    """Validate TP scale-out fraction before any entry side effect."""
    return validate_tp_scale_fraction(config.get("tp_scale_fraction", 0.5))


def _finite_float(value: Any) -> float | None:
    """Strict numeric coercion shared with the server execution paths."""
    return strict_finite_float(value)


def _position_entry_px_valid(position: Any) -> bool:
    """Reject malformed entryPx when a position supplies that field.

    Some legacy fixtures omit entryPx entirely; absence is not coerced. A
    present boolean, non-finite, overflow, underflow, zero, or negative value is
    unconfirmed and must never authorize flat confirmation or cleanup.
    """
    if not isinstance(position, dict):
        return False
    if "entryPx" not in position:
        return True
    value = _finite_float(position.get("entryPx"))
    return value is not None and value > 0


_CONFIRMED_CLOSE_NOOPS = frozenset({
    "already_flat",
    "already_flat_settle_pending",
    "zero_szi",
    "zero_szi_settle_pending",
    "no_fill_position_already_flat",
    "duplicate_close_recent",
    "confirmed_flat",
})


def _close_result_unconfirmed(result: Any) -> bool:
    """Classify every close result; unknown noops are never confirmed flat."""
    if not isinstance(result, dict) or not result.get("ok"):
        return True
    noop = result.get("noop")
    if not noop:
        return False
    return noop not in _CONFIRMED_CLOSE_NOOPS


def _same_fill_size(filled: float | None, requested: float | None) -> bool:
    """Reconcile a fill to the requested size, allowing only float rounding."""
    return (filled is not None and requested is not None
            and math.isclose(filled, requested, rel_tol=1e-9, abs_tol=1e-12))


def bracket_price(entry_px: float, atr: float, mult: float, is_buy: bool, kind: str) -> float:
    """Return a strictly usable ATR bracket price or raise ValueError.

    Tiny positive multipliers can round `entry ± atr * mult` back onto the entry.
    Reject that geometry instead of resting an immediate-fill SL/TP.
    """
    try:
        entry_px = float(entry_px)
        atr = float(atr)
        mult = float(mult)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"non-numeric bracket inputs: {exc}") from exc
    if not math.isfinite(entry_px) or entry_px <= 0 or not math.isfinite(atr) or atr <= 0:
        raise ValueError(f"invalid bracket inputs entry={entry_px!r}, atr={atr!r}")
    if kind == "sl":
        px = entry_px - atr * mult if is_buy else entry_px + atr * mult
        correct_side = px < entry_px if is_buy else px > entry_px
    elif kind == "tp":
        px = entry_px + atr * mult if is_buy else entry_px - atr * mult
        correct_side = px > entry_px if is_buy else px < entry_px
    else:
        raise ValueError(f"unknown bracket kind {kind!r}")
    if not math.isfinite(px) or px <= 0 or px == entry_px or not correct_side:
        raise ValueError(
            f"{kind} bracket {px!r} is not strictly on the correct side of entry {entry_px!r}"
        )
    return px


def validate_bracket_geometry(entry_px: float, atr: float, sl_mult: float, tp_mult: float, is_buy: bool) -> None:
    """Validate both ATR brackets before an exchange side effect."""
    bracket_price(entry_px, atr, sl_mult, is_buy, "sl")
    bracket_price(entry_px, atr, tp_mult, is_buy, "tp")


def select_exit_params(dsl_config: Dict[str, Any], regime: str,
                       entry_class: Optional[str] = None,
                       side: Optional[str] = None) -> tuple:
    """Regime-aware exit selection. The base dsl_config is the SCALP config
    (bank fast — +EV in chop/down per the controlled backtest: scalp +$1536/63%
    vs trend-ride -$757/47%). When regime_aware is enabled, LOOSEN to trend-ride
    params so we RIDE the rippers (trend-ride is +EV in trends — that's where it
    was originally validated).

    `regime_aware.scope` narrows WHICH trades get trend_ride
    (B.27 scope knob, 2026-09-21):
      absent / "" / "all" : every **regime-up** trade (original behavior)
      "late_chase"        : ONLY regime-up entries that entered via the late-chase
                            bypass (`entry_class == "late_chase"`, tagged at open by
                            _runner_entry_block_reason)
      "aligned"           : DIRECTION-matched riding, regardless of which way the
                            regime points — ride a SHORT in a DOWN regime and a LONG
                            in an UP regime, stay scalp otherwise. Board t_c7f30f96
                            (2026-12-09 recount of every `exit policy = ...` line in
                            trader-logs/trader.log*, 32 files 2026-10-02..12-08):
                            506 entries, regime **down 287 / neutral 170 / up 49**, and
                            **all 506 logged label=scalp — trend_ride has never fired in
                            production**. December alone: 107 entries, up=2. So the
                            shipped up-only gate is near-inert on short-dominated tape
                            and "enable regime_aware" changes nothing on the cohort that
                            motivated it. An unrecognised scope value fails SAFE to
                            scalp.
      `side` (only read by "aligned") is the trade direction; a caller that never
      passes it keeps the old behaviour (scalp) rather than guessing.
    `enabled` remains the master switch: off ⇒ scalp for everyone, scope irrelevant.
    Returns (protect_pct, retrace_threshold, phase2_tiers_raw, label)."""
    # Keep direct callers fail-closed too; maybe_execute has already normalized
    # the same block, and this second pass is idempotent.
    dsl_config = normalize_dsl_config(dsl_config)
    base = (dsl_config.get("protect_pct", 1.5),
            dsl_config.get("retrace_threshold", 0.30),
            dsl_config.get("phase2_tiers"), "scalp")
    ra = dsl_config.get("regime_aware") or {}
    if not ra.get("enabled", False):
        return base

    def _ride(label: str) -> tuple:
        tr = ra.get("trend_ride") or {}
        return (float(tr.get("protect_pct", 3.0)),
                float(tr.get("retrace_threshold", 0.55)),
                tr.get("phase2_tiers", base[2]), label)

    scope = str(ra.get("scope", "") or "all").strip().lower()
    if scope == "aligned":
        _side = str(side or "").strip().lower()
        if (regime == "down" and _side == "short") or \
           (regime == "up" and _side == "long"):
            return _ride(f"trend_ride(aligned,{regime})")
        return base
    if regime != "up":
        return base
    if scope == "late_chase":
        if entry_class != "late_chase":
            return base
        return _ride("trend_ride(up-regime,late_chase)")
    if scope not in ("", "all"):
        logger.warning(f"[executor] regime_aware.scope={scope!r} unrecognised "
                       f"— failing safe to scalp")
        return base
    return _ride("trend_ride(up-regime)")


@dataclass(frozen=True)
class MomentumReentryDecision:
    """Outcome of the momentum-continuation re-entry decision.

    Carries the decision AND its three-state meaning:
    ``allowed=True`` (bypass), ``suppressed=True`` (the condition FIRED but
    ``momentum_reentry.shadow_mode`` kept it log-only — the cooldown still
    binds), or neither (no opinion). The decision is pure — no logging — so
    the call sites (which hold the coin name) emit the accrual line via
    :meth:`shadow_accrual_line`, giving that format exactly one owner while
    keeping I/O out of the decision. (The coin must not enter the decision
    API: it is a logging need, not a decision input — the earlier
    ``coin: str = ""`` kwarg was that smuggling, corrected 2026-09-09.)"""
    allowed: bool
    reason: str
    suppressed: bool

    def is_allowed(self) -> bool:
        return self.allowed

    def shadow_accrual_line(self, coin: str) -> str:
        """The counterfactual accrual record for a shadow-suppressed bypass.
        THE single owner of this line's format — both call sites log exactly
        this string, nothing else."""
        return (f"[gate][SHADOW] momentum_reentry WOULD BYPASS cooldown for "
                f"{coin} ({self.reason}) — shadow_mode ON, NOT applying "
                f"(cooldown still binds)")


def momentum_reentry_allowed(last_exit_px, last_side, current_mid, composite,
                             cfg: Dict[str, Any]) -> MomentumReentryDecision:
    """Should we BYPASS the loss-cooldown because a stopped name has RESUMED its
    uptrend? (The autopsy leak: SPCX was force-entered, noise-stopped, then the
    180m loss-cooldown locked us out of its +29% run.) The cooldown is
    anti-revenge — correct for a FALLING name; but a name that breaks back
    ABOVE where it stopped us, with strong composite, is a momentum-continuation
    re-entry, not revenge.

    Conservative + whipsaw-guarded: requires price to reclaim `reclaim_pct`%
    ABOVE the prior stop-out price AND composite >= min_composite. LONG-only.
    Each re-entry that loses re-arms the cooldown at a NEW (higher) stop, so
    repeated whipsaw must clear an ever-rising bar.

    PURE — no coin, no logging: returns a :class:`MomentumReentryDecision`.
    ``momentum_reentry.shadow_mode`` (code default false) does not change the
    decision to ``allowed``; it sets ``suppressed`` when the condition fires
    so the call sites log the counterfactual accrual line while the cooldown
    still binds (no-op merge: shadow absent -> ``allowed`` exactly as today)."""
    mr = cfg.get("momentum_reentry") or {}
    if not mr.get("enabled", False):
        return MomentumReentryDecision(False, "", False)
    shadow = bool(mr.get("shadow_mode", False))
    try:
        last_exit_px = float(last_exit_px or 0)
        current_mid = float(current_mid or 0)
    except (TypeError, ValueError):
        return MomentumReentryDecision(False, "", False)
    if (last_side or "").lower() != "long" or last_exit_px <= 0 or current_mid <= 0:
        return MomentumReentryDecision(False, "", False)
    reclaim = float(mr.get("reclaim_pct", 1.0)) / 100.0
    min_comp = float(mr.get("min_composite", 30))
    if current_mid >= last_exit_px * (1 + reclaim) and float(composite or 0) >= min_comp:
        gain = (current_mid / last_exit_px - 1) * 100
        reason = (f"reclaimed +{gain:.1f}% above stop {last_exit_px:g}, "
                  f"composite {float(composite or 0):.0f}")
        if shadow:
            # The condition HOLDS but the bypass must not apply: mark it
            # shadow-suppressed so BOTH call sites log the same accrual line
            # and the cooldown still binds. No log here — the decision stays
            # pure; the call sites (which know the coin) emit it.
            return MomentumReentryDecision(False, reason, True)
        return MomentumReentryDecision(True, reason, False)
    return MomentumReentryDecision(False, "", False)


def _attach_chronos_to_result(result: Dict[str, Any], coin: str, side: str) -> None:
    """Attach compact Chronos fields to a trade result dict.

    Wrapped in try/except so it never breaks the trade path.
    Output shape:
      chronos_median_pct: float | null
      chronos_aligned: bool | null (True if median move agrees with side)
      chronos_error: str | null
    """
    try:
        sig = get_chronos_signal_sync(coin, side)
        result["chronos_median_pct"] = round(sig.median_pct * 10) / 10 if sig.median_pct is not None else None
        if sig.median_pct is not None:
            result["chronos_aligned"] = (
                (side == "long" and sig.median_pct > 0) or (side == "short" and sig.median_pct < 0)
            )
        else:
            result["chronos_aligned"] = None
        # Tail value for the chronos_tail_trigger_gate shadow log: adverse
        # quantile extreme over the first `window_steps` steps of the path
        # (min q10 for longs, max q90 for shorts). Same warm cache, no
        # recompute. None when the signal predates per-step path storage.
        _tcfg = None
        try:
            from hermes_trader.agents.config import get_config as _get_cfg
            _tcfg = (_get_cfg().get("chronos_tail_trigger_gate") or {})
        except Exception:
            _tcfg = {}
        _k = int((_tcfg or {}).get("window_steps", 6) or 6)
        _tpath = (sig.q10_path_pct if side == "long" else sig.q90_path_pct) or None
        if _tpath and len(_tpath) >= _k:
            _tw = _tpath[:_k]
            _tail = min(_tw) if side == "long" else max(_tw)
            result["chronos_tail_pct"] = round(_tail * 10) / 10
        else:
            result["chronos_tail_pct"] = None
        result["chronos_error"] = sig.error
    except Exception as e:
        result["chronos_median_pct"] = None
        result["chronos_aligned"] = None
        result["chronos_error"] = str(e)


def _attach_chronos3_to_result(result: Dict[str, Any], coin: str, side: str,
                             config: Optional[Dict[str, Any]] = None) -> None:
    """Attach compact Chronos-3 shadow fields to a trade result dict.

    Version-tagged alongside the Chronos-2 fields so directional performance
    and the tail mirror are comparable on the same logged entry. Never gates,
    never sizes; wrapped in try/except so it never breaks the trade path.
    Output shape:
      chronos3_median_pct: float | null
      chronos3_aligned: bool | null (median agrees with side)
      chronos3_aligned_if_long / chronos3_aligned_if_short: bool | null
      chronos3_tail_pct: float | null (adverse q-path tail over window_steps)
      chronos3_error: str | null
    """
    try:
        sig = get_chronos3_signal_sync(coin, side)
        result["chronos3_median_pct"] = (
            round(sig.median_pct * 10) / 10 if sig.median_pct is not None else None
        )
        if sig.median_pct is not None:
            result["chronos3_aligned"] = (
                (side == "long" and sig.median_pct > 0)
                or (side == "short" and sig.median_pct < 0)
            )
            result["chronos3_aligned_if_long"] = sig.median_pct > 0
            result["chronos3_aligned_if_short"] = sig.median_pct < 0
        else:
            result["chronos3_aligned"] = None
            result["chronos3_aligned_if_long"] = None
            result["chronos3_aligned_if_short"] = None
        if config is not None:
            _tcfg = config.get("chronos3_tail_trigger_gate") or {}
        else:
            try:
                from hermes_trader.agents.config import get_config as _get_cfg
                _tcfg = (_get_cfg().get("chronos3_tail_trigger_gate") or {})
            except Exception:
                _tcfg = {}
        _k = _cfg_int((_tcfg or {}).get("window_steps", 6), 6)
        _tpath = (sig.q10_path_pct if side == "long" else sig.q90_path_pct) or None
        if _tpath and len(_tpath) >= _k:
            _tw = _tpath[:_k]
            _tail = min(_tw) if side == "long" else max(_tw)
            result["chronos3_tail_pct"] = round(_tail * 10) / 10
        else:
            result["chronos3_tail_pct"] = None
        result["chronos3_error"] = sig.error
    except Exception as e:
        result["chronos3_median_pct"] = None
        result["chronos3_aligned"] = None
        result["chronos3_aligned_if_long"] = None
        result["chronos3_aligned_if_short"] = None
        result["chronos3_tail_pct"] = None
        result["chronos3_error"] = str(e)


def _attach_timesfm_to_result(result: Dict[str, Any], coin: str, side: str) -> None:
    """Attach compact TimesFM-3 shadow fields to a trade result dict.

    SHADOW ONLY (Google TimesFM-3, Aug 2026): logged next to the Chronos
    fields so the two forecasters are directly comparable on the identical
    5m context (same candle cache, same horizon default). Never gates, never
    sizes. Config-gated off by default — and note the weights are under the
    non-commercial license, so enabling against the live book is a conscious
    operator decision. Wrapped in try/except so it never breaks the trade
    path. Output shape:
      timesfm_median_pct: float | null
      timesfm_aligned: bool | null (True if median move agrees with side)
      timesfm_error: str | null
    """
    try:
        from hermes_trader.agents.timesfm_signal import get_timesfm_signal_sync
        sig = get_timesfm_signal_sync(coin, side)
        result["timesfm_median_pct"] = round(sig.median_pct * 10) / 10 if sig.median_pct is not None else None
        if sig.median_pct is not None:
            result["timesfm_aligned"] = (
                (side == "long" and sig.median_pct > 0) or (side == "short" and sig.median_pct < 0)
            )
        else:
            result["timesfm_aligned"] = None
        result["timesfm_error"] = sig.error
    except Exception as e:
        result["timesfm_median_pct"] = None
        result["timesfm_aligned"] = None
        result["timesfm_error"] = str(e)


def _attach_tirex_to_result(result: Dict[str, Any], coin: str, side: str) -> None:
    """Attach compact TiRex 1.1 shadow fields to a trade result dict.

    SHADOW ONLY (NX-AI TiRex 1.1, Sep 2026): logged next to the Chronos and
    TimesFM fields so all three forecasters are directly comparable on the
    identical 5m context. Never gates, never sizes. Chosen for shadow because
    it was the best single in the 2026-09-16 MOE evaluation (median-MAE +
    tail-AUC both axes; scratch/eval/moirai_eval/RESULTS.md) — candidate for
    a drop-in chronos replacement. Cache-first sync read (the loop fire
    warms it); config-gated off by default. Wrapped in try/except so it never
    breaks the trade path. Output shape:
      tirex_median_pct: float | null
      tirex_aligned: bool | null (True if median move agrees with side)
      tirex_error: str | null
    """
    try:
        from hermes_trader.agents.tirex_signal import get_tirex_signal_sync
        sig = get_tirex_signal_sync(coin, side)
        result["tirex_median_pct"] = round(sig.median_pct * 10) / 10 if sig.median_pct is not None else None
        if sig.median_pct is not None:
            result["tirex_aligned"] = (
                (side == "long" and sig.median_pct > 0) or (side == "short" and sig.median_pct < 0)
            )
        else:
            result["tirex_aligned"] = None
        result["tirex_error"] = sig.error
    except Exception as e:
        result["tirex_median_pct"] = None
        result["tirex_aligned"] = None
        result["tirex_error"] = str(e)


def _attach_tirex2_to_result(result: Dict[str, Any], coin: str, side: str) -> None:
    """Attach compact TiRex-2 shadow fields to a trade result dict.

    SHADOW ONLY (NX-AI TiRex-2, Oct 2026): logged next to the chronos /
    timesfm / tirex / timestral fields so the whole forecaster family is
    directly comparable on the identical 5m context. Never gates, never
    sizes. Chosen for shadow because the 2026-10-21 offline sweep
    (scratch/eval/tirex2_sweep/, n=47,400 matched live anchors) shows it
    strictly dominates chronos on MAE AND dir-acc and ties-or-beats OG
    TiRex — the accrual here prices it as the swap TARGET before the open
    chronos->tirex decision (board C.11) is ruled. Cache-first sync read
    (the loop fire warms it); config-gated off by default. Wrapped in
    try/except so it never breaks the trade path. Output shape:
      tirex2_median_pct: float | null
      tirex2_aligned: bool | null (True if median move agrees with side)
      tirex2_error: str | null
    """
    try:
        from hermes_trader.agents.tirex2_signal import get_tirex2_signal_sync
        sig = get_tirex2_signal_sync(coin, side)
        result["tirex2_median_pct"] = round(sig.median_pct * 10) / 10 if sig.median_pct is not None else None
        if sig.median_pct is not None:
            result["tirex2_aligned"] = (
                (side == "long" and sig.median_pct > 0) or (side == "short" and sig.median_pct < 0)
            )
        else:
            result["tirex2_aligned"] = None
        result["tirex2_error"] = sig.error
    except Exception as e:
        result["tirex2_median_pct"] = None
        result["tirex2_aligned"] = None
        result["tirex2_error"] = str(e)


def _attach_timestral_to_result(result: Dict[str, Any], coin: str, side: str) -> None:
    """Attach compact Timestral shadow fields to a trade result dict.

    SHADOW ONLY (Mistral Timestral-209M, Oct 2026): logged next to the
    Chronos, TimesFM and TiRex fields so all four forecasters are directly
    comparable on the identical 5m context. Never gates, never sizes.
    Chosen for shadow because the model card tops GIFT-Eval / TIME /
    fev-bench among zero-shot forecasters — candidate for the accrual's
    next head-to-head against chronos (card numbers use clampsym TAA; our
    shadow read is single-pass, so measure before quoting them). Cache-first
    sync read (the loop fire warms it); config-gated off by default.
    Wrapped in try/except so it never breaks the trade path. Output shape:
      timestral_median_pct: float | null
      timestral_aligned: bool | null (True if median move agrees with side)
      timestral_error: str | null
    """
    try:
        from hermes_trader.agents.timestral_signal import get_timestral_signal_sync
        sig = get_timestral_signal_sync(coin, side)
        result["timestral_median_pct"] = round(sig.median_pct * 10) / 10 if sig.median_pct is not None else None
        if sig.median_pct is not None:
            result["timestral_aligned"] = (
                (side == "long" and sig.median_pct > 0) or (side == "short" and sig.median_pct < 0)
            )
        else:
            result["timestral_aligned"] = None
        result["timestral_error"] = sig.error
    except Exception as e:
        result["timestral_median_pct"] = None
        result["timestral_aligned"] = None
        result["timestral_error"] = str(e)


def _attach_expert_select_to_result(result: Dict[str, Any], coin: str, side: str) -> None:
    """Attach compact MoiraiAgent expert-selection shadow fields to a trade
    result dict.

    SHADOW ONLY (Salesforce MoiraiAgent expert-selection, ported 2026-09): a
    pool of candidate forecasters (chronos/timesfm/tirex/moirai2) is
    cross-validated on the history tail and an LLM picks the winner (or a
    re-centered mixture); the final re-centered-mixture median is logged next
    to the single-model forecasts so model SELECTION quality is measurable on
    the identical 5m context. Never gates, never sizes, never enters the
    verdict prompt. Cache-first — the sync attach reads the per-coin cache
    only (never blocks the exec loop); a cold/absent entry yields the
    disabled-equivalent None fields. Config-gated off by default
    (expert_select.enabled: false). Wrapped in try/except so it never breaks
    the trade path. Output shape:
      expert_median_pct: float | null
      expert_aligned: bool | null (True if median move agrees with side)
      expert_selected_model: str | null (chronos/timesfm/tirex/moirai2/mixture)
      expert_error: str | null
    """
    try:
        from hermes_trader.agents.expert_select import peek_expert_select
        sig = peek_expert_select(coin)
        if sig is None or sig.median_pct is None:
            result["expert_median_pct"] = None
            result["expert_aligned"] = None
            result["expert_selected_model"] = sig.selected_model if sig else None
            result["expert_error"] = (sig.error if sig else "no cached selection")
            return
        result["expert_median_pct"] = round(sig.median_pct * 10) / 10
        result["expert_aligned"] = (
            (side == "long" and sig.median_pct > 0) or (side == "short" and sig.median_pct < 0)
        )
        result["expert_selected_model"] = sig.selected_model
        result["expert_error"] = sig.error
    except Exception as e:
        result["expert_median_pct"] = None
        result["expert_aligned"] = None
        result["expert_selected_model"] = None
        result["expert_error"] = str(e)


def _attach_llm_context_to_result(result: Dict[str, Any], analysis: Dict[str, Any]) -> None:
    """Attach the LLM's own context to a trade result dict.

    The `Trade result:` line is the one that answers "why did the executor
    block/execute this?", but the blocked results were flat: reason +
    forecast attachments only. Everything below is already computed on
    `analysis` earlier in the cycle — carrying it onto the result means
    blocked-trade forensics (counterfactual P/L sweeps) don't parse English
    out of `reason` or join to the `Verdict:` / `Researching` lines by
    timestamp. Applied at every trade-result path (execute blocked,
    executed, no-action PASS/VETO). Output shape:
      llm_confidence: float | null — model conviction (null = no real verdict,
                                     e.g. a failure-PASS). On structural
                                     PASS->LONG override rows this is the seat's
                                     RAW verdict (pre-floor upgrade): maybe_execute
                                     mutates only its local analysis copy, so the
                                     OPEN ledger snapshot separately carries the
                                     effective gate value plus seat_confidence.
      llm_model: str | null        — the LLM that produced it (model-switch
                                     forensics without triangulating logs)
      ai_down: bool                — research call failed (402/timeout): the
                                     verdict is an error code, not an opinion
      composite_score: float | null— the number the runner/whale/duelist gates
                                     key off (null = not computed this cycle)
      volume_spike_fired / breakout_fired / momentum_burst_fired /
      daily_mover_fired / slow_burn_count / whale_fired — the raw TA inputs
                                     behind the fresh_impulse/structured logic
                                     encoded in `reason`
    """
    try:
        # A failure-PASS arrives as confidence 0.0 + ai_down=True — the model
        # never spoke, so record null conviction (not a fake 0.0 "maximally
        # uncertain" verdict): null + ai_down is unambiguous.
        _c = None if analysis.get("ai_down") else analysis.get("confidence")
        result["llm_confidence"] = round(float(_c), 2) if _c is not None else None
        # The model that ANSWERED this call (carried on the analysis by
        # research.research) — mirrors the trading_loop's `Verdict:` line.
        # The env/helper fallback only covers analyses built before this key
        # existed.
        result["llm_model"] = analysis.get("primary_model") or effective_primary_model()
        result["ai_down"] = bool(analysis.get("ai_down"))
        _cs = analysis.get("composite_score")
        result["composite_score"] = round(float(_cs), 1) if _cs is not None else None
        result["volume_spike_fired"] = bool(analysis.get("volume_spike_fired"))
        result["breakout_fired"] = bool(analysis.get("breakout_fired"))
        result["momentum_burst_fired"] = bool(analysis.get("momentum_burst_fired"))
        result["daily_mover_fired"] = bool(analysis.get("daily_mover_fired"))
        result["slow_burn_count"] = int(analysis.get("slow_burn_count", 0) or 0)
        result["whale_fired"] = bool(analysis.get("whale_signal"))
    except Exception:
        # Fail closed: never raise into the trade path, never fake a value.
        result["llm_confidence"] = None
        result["llm_model"] = None
        result["ai_down"] = False
        result["composite_score"] = None
        result["volume_spike_fired"] = False
        result["breakout_fired"] = False
        result["momentum_burst_fired"] = False
        result["daily_mover_fired"] = False
        result["slow_burn_count"] = 0
        result["whale_fired"] = False


def build_open_config_snapshot(regime: str, exit_policy_label: str,
                               sl_atr_mult: float, tp_atr_mult: float,
                               lane: str | None = None,
                               path: Dict[str, str] | None = None,
                               sl_basis: str | None = None,
                               sl_stop_pct: float | None = None,
                               llm_confidence: float | None = None,
                               seat_confidence: float | None = None,
                               tp_scale_fraction: float | None = None,
                               tp_placed: bool | None = None) -> Dict[str, Any]:
    """Build the OPEN-row config snapshot for the append-only ledger.

    Cooldown windows are read FRESH from .agent-config.json (not a cached
    module-level copy) because the file hot-reloads every cycle, and the
    snapshot's whole job is to let a future incident be reconstructed
    without guessing what was in effect at entry time.

    `lane` is written ONLY when set (absent key = byte-identical snapshot for
    every seat-driven entry). It is how a mechanical lane entry — e.g. the
    aligned-short experiment on board t_2e23804b — is identifiable in the
    ledger years later, and it is what ledger.count_open_with_lane() reads to
    prove a lane's live slot occupancy after a container recreate.

    `sl_basis`/`sl_stop_pct` (board t_fd8e13ed, CA-12) follow the same
    only-when-set convention: which knob priced the resting exchange stop
    ("dsl_stop" | "atr") and how wide that stop is in SPOT %. The 2026-11 exit
    study had to reconstruct the trigger level from `sl_atr_mult` and the
    candle ATR after the fact; from now on the row states it. `sl_atr_mult`
    stays as-is for back-compat with every existing reader.

    `llm_confidence`/`seat_confidence` (board t_6ebe591f) follow the same
    only-when-set convention and are what the Telegram OPENED line renders
    (`hermes-trade-notify` reads the ledger row, nothing else). `llm_confidence`
    is the value the gates read (4dp, prompt-log precision); `seat_confidence`
    is written only when the structural PASS->LONG override raised the gate
    value to its floor — a floor is NOT the seat's opinion, so both are kept
    and the message can state the seat's own number. Non-finite or
    non-castable values are dropped rather than raised on, so a malformed
    verdict can never lose the OPEN row; the snapshot then keeps the
    only-when-set shape.
    """
    _live = read_agent_config()
    snap = {
        "regime": regime,
        "exit_policy_label": exit_policy_label,
        "sl_atr_mult": sl_atr_mult,
        "tp_atr_mult": tp_atr_mult,
        "cooldown_min": _live.get("cooldown_min"),
        "loss_cooldown_min": _live.get("loss_cooldown_min"),
    }
    if tp_scale_fraction is not None:
        snap["tp_scale_fraction"] = float(tp_scale_fraction)
    if tp_placed is not None:
        snap["tp_placed"] = bool(tp_placed)
    if lane:
        snap["lane"] = str(lane)
    if path:
        snap["path"] = dict(path)
    if sl_basis:
        snap["sl_basis"] = str(sl_basis)
    if sl_stop_pct is not None:
        snap["sl_stop_pct"] = round(float(sl_stop_pct), 4)
    # Non-finite / non-castable values are DROPPED, never raised on: the OPEN
    # row is written by record_open inside the same try, and a raise here would
    # silently lose the whole row while the trade is already on the book.
    # math.isfinite (not v == v) also catches +/-inf, which json would serialize
    # as the non-standard Infinity/-Infinity literals.
    if llm_confidence is not None:
        try:
            _gate = round(float(llm_confidence), 4)
        except (TypeError, ValueError, OverflowError):
            logger.warning(
                "open snapshot: unusable llm_confidence %r (%s) — confidence "
                "keys omitted", llm_confidence, type(llm_confidence).__name__)
            _gate = None
        if _gate is not None and math.isfinite(_gate):
            snap["llm_confidence"] = _gate
            if seat_confidence is not None:
                try:
                    _seat = round(float(seat_confidence), 4)
                except (TypeError, ValueError, OverflowError):
                    logger.warning(
                        "open snapshot: unusable seat_confidence %r (%s) — "
                        "seat value omitted", seat_confidence,
                        type(seat_confidence).__name__)
                    _seat = None
                if _seat is not None and math.isfinite(_seat) and _seat != _gate:
                    snap["seat_confidence"] = _seat
    return snap


def open_path_markers(analysis: Dict[str, Any]) -> Dict[str, str] | None:
    """Which machinery opened this trade — the entry PATH for the OPEN row.

    Written ONLY when at least one marker is set: an absent key keeps the
    snapshot byte-identical to every pre-existing row (same convention as
    `lane`, see build_open_config_snapshot). Model is the decision source
    (seat model name, or "mechanical" for lane-built analyses); cohort is
    the cohort_admissions key that cleared the conf floors, if any;
    entry_class is the executor's own entry taxonomy. This is what makes a
    Telegram/ledger "who opened it" claim verifiable instead of inferred
    from log-line archaeology.
    """
    p: Dict[str, str] = {}
    m = str(analysis.get("primary_model") or "").strip()
    if m:
        p["model"] = m
    c = str(analysis.get("cohort_tag") or "").strip()
    if c:
        p["cohort"] = c
    e = str(analysis.get("_entry_class") or "").strip()
    if e:
        p["entry_class"] = e
    return p or None


def _override_conf_floor(config: Dict[str, Any], primary_model: str) -> Tuple[float, str]:
    """Confidence floor for the structural/whale PASS override (LONG upgrade).

    It is the SAME floor the classic ``confidence_gate`` will apply to this seat's
    LONG side, resolved through ``effective_conf_floor`` (precedence ruling
    2026-11-24: seat profile side bar > config side bar > general bar), so the
    override can never be built to clear a bar the gate then refuses. Default
    stays 0.70 for an unprofiled seat with no general bar configured.
    """
    floor, src = effective_conf_floor(
        config, "long", primary_model,
        general_key="min_ai_confidence", default_general=0.70)
    return floor, src


def sl_basis_norm(raw: Any) -> str:
    """Single normalisation of the CA-12 rollback knob (t_fd8e13ed).

    'atr' (any case/padding) = the legacy 1.5 x ATR placement; anything else —
    missing, empty, garbage — = the new 'dsl_stop' default, the fail-safe direction
    (knob fail-open lesson, t_34a98182). Placement, ledger snapshot and liquidation
    bound all normalise through here so they cannot disagree (review F3).
    """
    b = str(raw if raw is not None else "dsl_stop").strip().lower()
    return "atr" if b == "atr" else "dsl_stop"


def backup_sl_level(basis: Any, dsl_pct: float, atr: float, sl_atr_mult: float,
                    entry_px: float) -> Tuple[str, float]:
    """(basis_used, distance_as_fraction_of_entry) for the resting trigger.

    ONE decision shared by the placement, the ledger snapshot and the pre-sizing
    liquidation bound, so no consumer can describe a level the others didn't use
    (review F3/m7). The legacy mult x ATR level is used when the knob says 'atr'
    (deliberate rollback) or when the DSL pct is unusable but an ATR exists
    ('atr_fallback' — flags a config/exposure disagreement, not an operator choice).
    """
    if sl_basis_norm(basis) != "atr" and math.isfinite(dsl_pct) and dsl_pct > 0 \
            and entry_px > 0:
        return "dsl_stop", dsl_pct / 100.0
    if atr > 0 and entry_px > 0:
        return ("atr" if sl_basis_norm(basis) == "atr" else "atr_fallback"), \
            (atr * sl_atr_mult) / entry_px
    return "", 0.0


def backup_sl_planned_pct(config: Dict[str, Any], policy: ExitPolicy, leverage: int,
                          atr: float, entry_px: float,
                          sl_atr_mult: float) -> Tuple[str, float]:
    """(basis_used, stop_pct) that `place_backup_stop` WILL rest for this order.

    Review F3/m7: the OPEN snapshot used to carry the DSL pct even when the knob said
    'atr' (a row labelled basis 'atr' holding the WRONG width — 5.0 recorded against
    the 3.0 actually rested) and echoed a malformed knob string while the placement
    used dsl_stop. This calls the SAME decision function the placement calls, reading
    the SAME ExitPolicy, so the row cannot describe a level that was never rested.
    """
    dsl_pct = float(effective_max_loss_spot_pct(policy, leverage,
                                                (atr / entry_px * 100.0) if entry_px > 0 else 0.0)
                    or 0.0)
    basis_used, frac = backup_sl_level(config.get("backup_sl_basis"), dsl_pct,
                                       atr, sl_atr_mult, entry_px)
    return basis_used, round(frac * 100.0, 4)


def backup_sl_liq_bound(config: Dict[str, Any], leverage: int, atr_frac: float,
                        entry_atr_pct: float) -> float:
    """Fraction of entry that the resting SL will actually cover AT THIS LEVERAGE.

    CA-12 changed what the stop IS, so the pre-sizing liquidation bound follows the
    knob: 'atr' = the legacy ATR fraction exactly; otherwise the DSL effective stop,
    max()'d with the ATR fraction so the guarantee also covers the placement's
    atr_fallback path (mutation m6: dropping that max() silently loosens the bound
    for the ~43% of entries whose ATR bracket was tighter than the DSL stop).
    """
    if sl_basis_norm(config.get("backup_sl_basis")) == "atr":
        return float(atr_frac or 0.0)
    dsl = float(effective_max_loss_from_config(
        config.get("dsl_exit", {}), leverage, entry_atr_pct) or 0.0)
    return max(float(atr_frac or 0.0), dsl / 100.0)


def _liq_bound_leverage(config: Dict[str, Any], leverage: int, atr_frac: float,
                        entry_atr_pct: float, max_lev: int,
                        safety: float) -> Tuple[int, float]:
    """Leverage cap + the stop width guaranteed at it, iterated to a fixed point.

    Review F5: the ROE term of the stop is `max_loss_roe_pct / leverage`, so capping
    leverage DOWN makes the level that gets rested WIDER, which in turn raises the
    liquidation distance it must clear. Deriving the bound only at the requested
    leverage can leave the actual level outside the guarantee (the live 5.0% / 5x
    config is not affected today; the shape was still wrong). Monotone downward, so
    it terminates.
    """
    lev = int(leverage)
    bound = 0.0
    for _ in range(24):
        bound = backup_sl_liq_bound(config, lev, atr_frac, entry_atr_pct)
        nxt = liq_safe_leverage(lev, bound, max_lev, safety)
        if nxt >= lev:
            break
        lev = nxt
    return lev, bound


def place_backup_stop(*, coin: str, is_buy: bool, size_in_coin: float, entry_px: float,
                      atr: float, sl_atr_mult: float, policy: ExitPolicy, leverage: int,
                      entry_atr_pct: float, basis: str | None = "dsl_stop",
                      close_fn=None, before_fail_closed=None) -> Dict[str, Any]:
    """Place the ONLY exchange-side stop for a fresh entry — fail CLOSED on failure.

    Two board cards land in this one function (t_fd8e13ed CA-12, t_a2fe0a02 CA-02).

    1. LEVEL. The resting trigger used to sit at `sl_atr_mult x 4h ATR` — a level the
       DSL itself never enforces, and it leaked in BOTH directions. Measured on our
       own ledger (trader-logs/trades.jsonl, 2026-11-01..12-01, 221 closes, net
       -$51.49): 21 of 22 `exchange_close` fills fired INSIDE the configured 5% DSL
       stop (spot -3.59% .. -4.71%) for **-$59.92** — the ATR bracket stopped out
       trades the DSL would have let ride — while 8 of 10 `max_loss` closes OVERSHOT
       -5.1% (worst -5.7035%) because between the 15s polls nothing enforced the DSL
       level. The trigger is now priced from the SAME policy object the DSL tracker
       is registered with moments later:
       `dsl_exit.effective_max_loss_spot_pct(policy, leverage, entry_atr_pct)` =
       min(spot cap, max_loss_roe_pct / leverage), ATR-scaled only when
       dsl_exit.atr_stop is on. One number, two enforcement layers; the dsl_exit
       helper is pinned against the level the tracker actually fires at.
    2. FAIL CLOSED. A trigger that failed twice used to log an error and book the
       entry anyway (grep of the old 'HAS NO SERVER-SIDE STOP' error across
       trader-logs* = 0 hits — a latent hole, never a measured loss). Now: one retry,
       then a reduce-only flatten through `close_position_market`, which books the
       ledger CLOSE so the OPEN row can't become a reconcile ghost (t_4157c152 /
       t_686b176d class). If even the flatten fails it stays CRITICAL: position live
       with loop-only protection. `sl_missing` remains on the result either way.

    `basis` (config key `backup_sl_basis`) is the hot-config rollback lever:
    "dsl_stop" (default) or "atr" restores the legacy 1.5x-ATR placement without an
    image rollback. Any other/missing value keeps the NEW default — a malformed knob
    value must never arm the legacy bracket by accident (knob fail-open lesson,
    t_34a98182).

    Placement is not gated on `atr > 0` here: the DSL level needs no ATR, so the
    level resolution never depends on candle history surviving to this line. (An
    ATR-less entry is already refused further upstream at the `no_atr_no_stop` check
    before the entry order is placed — pinned in tests/test_backup_sl_dsl_level.py.)
    The legacy ATR price is used only as an explicit fallback when the DSL level is
    unusable (<=0 / non-finite) and an ATR exists.

    Returns {"ok", "sl_px", "sl_pct", "sl_basis", "sl_missing", "auto_closed",
    "position_still_open", "flatten_attempted", "error", "close_result"} — never raises.
    """
    out: Dict[str, Any] = {"ok": False, "sl_px": 0.0, "sl_pct": 0.0,
                           "sl_basis": sl_basis_norm(basis), "sl_missing": False,
                           "auto_closed": False, "position_still_open": False,
                           "flatten_attempted": False}
    dsl_pct = 0.0
    try:
        dsl_pct = float(effective_max_loss_spot_pct(policy, leverage, entry_atr_pct))
    except Exception as _se:
        logger.warning(f"[executor] backup SL: effective stop unresolved for {coin}: {_se}")
    if not math.isfinite(dsl_pct) or dsl_pct <= 0:
        dsl_pct = 0.0

    def _fail_closed(reason: str) -> Dict[str, Any]:
        """CA-02 core, shared by BOTH ways this path can end with no resting stop
        (a rejected placement, and review F1's unresolvable level): flatten, cancel,
        and report truthfully whether the book is provably clear."""
        out["sl_missing"] = True
        out["error"] = reason
        out["flatten_attempted"] = True
        if before_fail_closed is not None:
            try:
                before_fail_closed()
            except Exception as exc:
                logger.error(f"[executor] {coin}: OPEN-row write before fail-closed "
                             f"flatten failed: {exc}")
        flatten = close_fn or close_position_market
        close_res = flatten(coin, exit_reason="backup_sl_unplaced_fail_closed") or {}
        if not close_res.get("ok"):
            time.sleep(2)
            close_res = flatten(coin, exit_reason="backup_sl_unplaced_fail_closed") or {}
        out["close_result"] = close_res
        # Review F2: close_position_market returns ok:True WITH a noop when its
        # reduce-only close matched nothing and the position is still open
        # ('no_fill_position_still_open', 'no_fill_postread_failed' — executor
        # ~4900, where it deliberately keeps tracker + bracket and books nothing).
        # ok alone therefore does NOT prove the book is clear. The other noop family
        # (already_flat*, zero_szi, duplicate_close_recent) does mean flat.
        # A bare ok is not enough: every still-open/unconfirmed noop family
        # (including invalid fill price and unknown post-read state) keeps the
        # tracker/bracket and must not be treated as auto_closed.
        still_open = _close_result_unconfirmed(close_res)
        noop = str(close_res.get("noop") or "")
        out["position_still_open"] = bool(still_open)
        out["auto_closed"] = not still_open
        if out["auto_closed"]:
            try:
                cancel_open_orders_for_coin(coin)  # strand nothing behind us
            except Exception as _ce:
                logger.warning(f"[executor] {coin}: cancel-after-fail-closed failed: {_ce}")
        if out["auto_closed"]:
            logger.critical(f"[executor] {coin}: entry FLATTENED because no server-side "
                            f"stop could be placed ({reason})")
        else:
            logger.critical(f"[executor] {coin}: POSITION HAS NO SERVER-SIDE STOP and the "
                            f"emergency flatten did NOT confirm the book is clear "
                            f"(noop={noop or 'none'}, close error={close_res.get('error')})")
        return out

    basis_used, sl_frac = backup_sl_level(basis, dsl_pct, atr, sl_atr_mult, entry_px)
    out["sl_basis"] = basis_used
    if not basis_used or sl_frac <= 0 or not math.isfinite(sl_frac):
        # No level at all (no ATR AND no usable DSL pct). Review F1: this used to
        # return with the CALLER still booking the entry — executed True, no exchange
        # stop, and a DSL floor that is itself broken (max_loss_pct<=0). Fail closed
        # like a placement failure instead.
        logger.critical(f"[executor] {coin}: NO stop level resolvable — check "
                        f"dsl_exit.max_loss_pct / max_loss_roe_pct "
                        f"(backup_sl_basis={sl_basis_norm(basis)!r}); failing closed")
        return _fail_closed("no_stop_level")

    px = entry_px * (1.0 - sl_frac) if is_buy else entry_px * (1.0 + sl_frac)
    if (not math.isfinite(px) or px <= 0 or px == entry_px
            or (is_buy and px >= entry_px) or (not is_buy and px <= entry_px)):
        logger.critical(f"[executor] {coin}: resolved stop level {px} is unusable "
                        f"(entry {entry_px}, frac {sl_frac:.4f}); failing closed")
        return _fail_closed("unusable_stop_price")

    out["sl_px"] = px
    out["sl_pct"] = sl_frac * 100.0

    res = place_hl_trigger_order(is_buy, size_in_coin, px, "sl", coin)
    if not _trigger_order_confirmed(res, size_in_coin):
        time.sleep(2)
        res = place_hl_trigger_order(is_buy, size_in_coin, px, "sl", coin)
    if _trigger_order_confirmed(res, size_in_coin):
        out["ok"] = True
        return out

    # CA-02 (t_a2fe0a02): fail CLOSED — a fresh position with no exchange-side stop
    # is exactly the risk this executor exists to bound. Flatten it, same thread.
    error_detail = res.get("error") if isinstance(res, dict) else res
    out["error"] = str(error_detail or "trigger_failed")
    return _fail_closed(out["error"])


def _confirmed_positive_equity(state: Dict[str, Any]) -> bool:
    """True only when the account read contains finite, positive equity."""
    equity = _finite_float(state.get("equity"))
    return equity is not None and equity > 0


def flatten_exchange_position(coin: str) -> Dict[str, Any]:
    """Best-effort reduce-only flatten with exchange confirmation.

    This helper deliberately does NOT write ledger rows or deregister DSL trackers.
    Callers use it before booking an OPEN row, or for a manual operator order.
    Two attempts are made; a flat book is confirmed with a fresh account read before
    open orders are cancelled. A failed/unconfirmed read is never treated as flat.
    """
    user = resolve_user_address()
    if not user:
        return {"ok": False, "coin": coin, "error": "no_user_address"}

    last_error = "flatten_not_confirmed"
    for attempt in range(2):
        try:
            state = fetch_account_state(user, include_hip3=True) or {}
            pos = next(
                (p for p in state.get("asset_positions", [])
                 if p.get("position", {}).get("coin") == coin),
                None,
            )
            if not pos:
                if _confirmed_positive_equity(state):
                    cancel_open_orders_for_coin(coin)
                    return {"ok": True, "coin": coin, "noop": "already_flat"}
                last_error = "account_read_unconfirmed"
                continue

            szi = _finite_float(pos["position"].get("szi"))
            if szi is None:
                return {"ok": False, "coin": coin, "error": "bad_szi"}
            if not _position_entry_px_valid(pos["position"]):
                return {"ok": False, "coin": coin, "error": "bad_entry_px"}
            if szi == 0:
                if not _confirmed_positive_equity(state):
                    last_error = "account_read_unconfirmed"
                    continue
                cancel_open_orders_for_coin(coin)
                return {"ok": True, "coin": coin, "noop": "already_flat"}

            mid_price = _finite_float(get_hl_price(coin))
            if mid_price is None or mid_price <= 0:
                return {"ok": False, "coin": coin,
                        "error": f"invalid_price_for_{coin}"}
            res = place_hl_order(
                is_buy=szi < 0, size=abs(szi), mid_price=mid_price,
                coin=coin, reduce_only=True,
            )
            last_error = str(res.get("error") or "flatten_not_confirmed")

            post = fetch_account_state(user, include_hip3=True) or {}
            post_pos = next(
                (p for p in post.get("asset_positions", [])
                 if p.get("position", {}).get("coin") == coin),
                None,
            )
            if not post_pos:
                if _confirmed_positive_equity(post):
                    cancel_open_orders_for_coin(coin)
                    return {"ok": True, "coin": coin, "noop": "confirmed_flat"}
                last_error = "post_close_account_read_unconfirmed"
                continue
            post_szi = _finite_float(post_pos["position"].get("szi"))
            if post_szi is None:
                last_error = "bad_post_close_szi"
                continue
            if not _position_entry_px_valid(post_pos["position"]):
                last_error = "bad_post_close_entry_px"
                continue
            if post_szi == 0:
                if not _confirmed_positive_equity(post):
                    last_error = "post_close_account_read_unconfirmed"
                    continue
                cancel_open_orders_for_coin(coin)
                return {"ok": True, "coin": coin, "noop": "confirmed_flat"}
            last_error = "position_still_open"
        except Exception as exc:
            last_error = str(exc)
        if attempt == 0:
            time.sleep(2)

    return {"ok": False, "coin": coin, "error": last_error,
            "position_still_open": True}


@_serialized
@_with_decision_coin_cache
def maybe_execute(analysis: Dict[str, Any], _rotation_retry: bool = False) -> Dict[str, Any]:
    """Execute an analysis through risk gates and into the market.

    `_rotation_retry` is set on the single self-retry after capital rotation
    closed a weak position to free room — it blocks a second rotation so we can
    never loop.
    """
    config = read_agent_config()
    if not isinstance(config, dict):
        config = {}
    mode = str(config.get("mode", "OFF")).upper()

    if mode == "OFF":
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"], "reason": "mode_off",
        }
    shadow_mode = mode == "SHADOW"

    # Fail closed on a malformed dsl_exit block BEFORE any order can be placed
    # (independent review deleg_7b772f90): bool("false")-style truthiness used to
    # turn a hand edit into a wider ATR stop, and a non-dict dsl_exit used to
    # open the order and then crash in select_exit_params before the backup SL
    # or the DSL tracker was registered.
    try:
        config = dict(config)
        config["dsl_exit"] = normalize_dsl_config(config.get("dsl_exit"))
    except (DslConfigError, OverflowError) as _dsl_cfg_e:
        logger.warning(
            f"[executor] {analysis.get('coin')}: refusing entry — invalid "
            f"dsl_exit config: {_dsl_cfg_e}")
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": f"dsl_config_invalid ({analysis.get('coin')}: {_dsl_cfg_e})",
        }

    # AI active rejection: a VETO verdict is produced ONLY by the systemone
    # decision seat (decision_voice.py: verdict_from_answers none+trap
    # synthesis, and the seat trap-veto downgrade of its own LONG/SHORT).
    # The chat path no longer has a VETO token (retired 2026-10-19). Refuse
    # VETO here BEFORE the structural-override section: a trap veto must
    # never be upgraded to LONG by whale/composite/breakout force paths.
    # This guard also closes the direct-call hole (server.py /execute and
    # the MCP server call maybe_execute with any remembered analysis):
    # every downstream PASS guard is an equality check, so an unhandled
    # VETO would fall through to `trade_side = side or "long"` and blind-LONG.
    if str(analysis.get("verdict") or "").upper() == "VETO":
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": f"ai_veto (active rejection: {str(analysis.get('reasoning') or '')[:160]})",
        }

    # Asset-class gate. Mirrors the perception-time filter so a stale
    # perception (e.g. one re-evaluated from memory after the operator
    # flips the flag) can't sneak through to a real trade. Crypto =
    # native HL coin (no colon); HIP-3 = colon-namespaced (`xyz:MU`).
    is_hip3 = ":" in (analysis.get("coin") or "")
    if is_hip3 and not bool(config.get("enable_hip3", False)):
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": "hip3_disabled (set enable_hip3=true to trade tokenized-equity perps)",
        }
    if (not is_hip3) and not bool(config.get("enable_crypto", True)):
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": "crypto_disabled (set enable_crypto=true to trade native HL perps)",
        }

    # Shadow-signals (free-signal suite): log what GEX / FINRA short-vol / whale /
    # news WOULD say about this candidate, to validate them forward before any is
    # allowed to gate entries. Fire-and-forget on a daemon thread so it can NEVER
    # add latency or amplify the execute hot path. Gated + hot-read reversible.
    _shadow_cfg = config.get("shadow_signals") or {}
    if bool(_shadow_cfg.get("enabled", False)):
        try:
            from hermes_trader.agents.shadow_signals import run_shadow_async
            run_shadow_async(analysis["coin"], analysis.get("side", "long"), _shadow_cfg)
        except Exception as _sh_e:
            logger.debug(f"[shadow-signals] dispatch failed (non-fatal): {_sh_e}")

    # Structural-override: don't let a hedging AI PASS leave an objectively
    # strong accumulation setup on the table. Upgrade to LONG conf 0.70 and
    # let the gates do the real risk check. Two independent triggers, both
    # LONG-biased (we never force a SHORT):
    #   (a) composite >= 40 AND 2+ slow-burn 1h triggers fired, OR
    #   (b) a whale-accumulation signal fired (oi_funding_anomaly) —
    #       whale signals get their own override because smart-money loading
    #       (negative funding, flat price, high OI) is a high-conviction
    #       contrarian-to-retail setup we want to capitalize on even when the
    #       AI hedges and even against trend.
    # Live signal enforcement (Veto + Boost, 2026-06-16): consult our free signals
    # (GEX / FINRA short-vol / aggTrades whale / news) to gate the FORCED-OVERRIDE
    # path. CACHE-ONLY (never fetches here — the async shadow advisor above warms
    # the caches; cold cache => fail-open). BOOST lowers the override bar for a name
    # with a strong catalyst (breaking news / whale buying / crowded-short squeeze)
    # so we catch more rippers; VETO (applied below) blocks chop-traps / whales
    # dumping. Bounded: never bypasses the risk/regime/counter-trend/kill gates.
    _enf = None
    _base_override_composite = float(config.get("force_execute_composite", 40))
    override_composite = _base_override_composite
    try:
        from hermes_trader.agents.shadow_signals import enforce_signals
        _enf = enforce_signals(analysis["coin"], "long", config)
        if _enf and _enf.boost:
            _delta = float((config.get("signal_enforcement") or {}).get("boost_bar_delta", 4))
            override_composite = max(0.0, _base_override_composite - _delta)
            logger.info(f"[executor] signal BOOST on {analysis['coin']}: "
                        f"override bar {_base_override_composite:.0f}→{override_composite:.0f} "
                        f"({_enf.boost_reason})")
    except Exception as _enf_e:
        logger.debug(f"[executor] signal enforcement failed (non-fatal): {_enf_e}")
    override_min_slow_burn = int(config.get("force_execute_slow_burn_count", 2))
    # whale_force_execute gates whether a whale signal alone can upgrade a PASS.
    whale_fired = bool(analysis.get("whale_signal")) and bool(config.get("whale_force_execute", False))
    slow_burn_strong = (
        bool(config.get("composite_force_execute", False))
        and
        float(analysis.get("composite_score", 0) or 0) >= override_composite
        and int(analysis.get("slow_burn_count", 0) or 0) >= override_min_slow_burn
    )
    # Breakout force-execute (O'Neil rule, added 2026-06-12): a 20-period-high
    # break WITH a volume spike and composite >= bar is an objectively strong
    # setup — the AI hedged these to PASS 21x on XPL while it ran +32% (38
    # researches, zero LONG verdicts, no gate ever blocked it). LONG path only:
    # forced shorts are the audit's worst bucket (AI shorts 0/8).
    # RETUNED same-day (forensic on own rule): XPL's composite never exceeded
    # 4.6 — the >=40 bar was DEAD for volume-surge setups (normalized composite
    # barely moves on 1-2 fired triggers), and `breakout` never co-fired at scan
    # times. XPL's actual signature: volumeSpike + uptrendMomentum + >=1 slow-burn
    # (volumeBuildup1h/higherLows1h). Qualify on that, with composite>=bar kept
    # as an alternative for true high-composite breaks.
    breakout_strong = (
        bool(config.get("breakout_force_execute", False))
        and bool(analysis.get("volume_spike_fired"))
        and (bool(analysis.get("breakout_fired"))
             or bool(analysis.get("uptrend_momentum_fired")))
        and (int(analysis.get("slow_burn_count", 0) or 0) >= 1
             or float(analysis.get("composite_score", 0) or 0) >= override_composite)
    )
    # Composite force-execute (validated 2026-06-15): a TA-CONFIRMED signal whose
    # composite clears the bar enters even on an AI PASS, REGARDLESS of the
    # breakout/whale pattern. Root cause it fixes: the AI lagged/vetoed real movers
    # the funnel had already confirmed (GRASS confirmed at the base → AI PASS 8h;
    # xyz equities WDC/BIRD at composite 34 → PASS, never entered). Replay across
    # the 64 PASS'd composite-30 names was net +121.8% spot / 64% win, duds capped
    # at the ROE stop (−1.85% @10x); xyz subset +17.4%. LONG-only; the market_regime
    # gate STILL blocks counter-trend longs (override conf < counter_regime bar), so
    # downtrend duds are filtered. Gated `composite_force_execute` (hot-read → revert
    # instantly to 40/off if a down regime floods duds).
    composite_strong = (
        bool(config.get("composite_force_execute", False))
        and float(analysis.get("composite_score", 0) or 0) >= override_composite
    )
    ta_sidestep_strong = (
        bool(config.get("ta_sidestep_force_execute", False))
        and (
            float(analysis.get("composite_score", 0) or 0) >= override_composite
            or bool(analysis.get("momentum_burst_fired"))
            or int(analysis.get("slow_burn_count", 0) or 0) >=
            int(config.get("ta_sidestep_min_slow_burn_count", 1) or 1)
        )
    )
    override_strong = (
        slow_burn_strong or whale_fired or breakout_strong
        or composite_strong or ta_sidestep_strong
    )
    # A PASS produced by a FAILED LLM call (402/timeout → ai_down) is an error
    # code, not a hedged opinion — upgrading it trades blind with no AI judgment
    # behind the entry AND no working AI close behind the exit. Refuse the
    # structural/whale upgrade on those unless the operator explicitly opts out
    # via override_requires_ai=false (reversible).
    _ai_down_block = bool(analysis.get("ai_down")) and \
        bool(config.get("override_requires_ai", True))
    if analysis.get("verdict") == "PASS" \
            and override_strong \
            and _ai_down_block:
        logger.info(
            f"[executor] Structural override SKIPPED on {analysis['coin']}: "
            f"AI research is DOWN (failure-PASS, not an opinion) — no blind upgrade"
        )
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": "override_blocked_ai_down (research failed; PASS is an error, not a verdict)",
        }
    # Signal VETO (Veto+Boost live, 2026-06-16): block a FORCED override LONG when
    # our free signals say it's a trap — xyz pinned in long-gamma against the call
    # wall (GEX pin-trap), or crypto with whales aggressively DUMPING (aggTrades).
    # CACHE-ONLY (computed above in `_enf`, no network here). The broader HIP-3
    # GEX entry veto for normal LONGs lives in _runner_entry_block_reason below.
    # Fully reversible via signal_enforcement.enabled / .veto (hot-read).
    # gex_signal.shadow_mode (if set) still downgrades the GEX veto to log-only.
    if analysis.get("verdict") == "PASS" \
            and override_strong \
            and _enf is not None and _enf.veto:
        _gex_shadow = ":" in analysis["coin"] and \
            bool((config.get("gex_signal") or {}).get("shadow_mode", False))
        if _gex_shadow:
            logger.info(f"[executor] signal VETO [GEX SHADOW — not blocked] on "
                        f"{analysis['coin']}: {_enf.veto_reason}")
            analysis = dict(analysis)
            analysis["signal_veto"] = _enf.veto_reason
        else:
            logger.info(f"[executor] signal VETO — forced override SKIPPED on "
                        f"{analysis['coin']}: {_enf.veto_reason}")
            return {
                "executed": False, "mode": mode,
                "analysis_id": analysis["id"],
                "reason": f"signal_veto ({_enf.veto_reason})",
            }

    # Falling-knife guard (port of upstream 51bc23b): the composite triggers
    # the sidestep qualifies on (pctMoveSpike/volumeSpike/shockDay/momentumBurst)
    # are MAGNITUDE-based, so a violent SELLOFF fires them like a breakout and
    # the PASS->LONG upgrade would buy the open of a red breakdown bar (the
    # xyz:SMSN case). Skip the upgrade when the direction is bearish (downtrend
    # momentum or a clearly-negative 24h move, no uptrend). Sidestep path ONLY —
    # the whale/breakout/composite override branches keep their own gates.
    if analysis.get("verdict") == "PASS" and ta_sidestep_strong:
        _bear_block = _sidestep_bearish_block_reason(analysis, config)
        if _bear_block:
            logger.info(f"[executor] TA sidestep SKIPPED on {analysis['coin']}: {_bear_block}")
            return {
                "executed": False, "mode": mode,
                "analysis_id": analysis["id"],
                "reason": _bear_block,
            }

    if analysis.get("verdict") == "PASS" and override_strong:
        trigger = ("whale-accumulation" if whale_fired
                   else f"composite={analysis.get('composite_score'):.0f}+{analysis.get('slow_burn_count')} slow-burn"
                   if slow_burn_strong
                   else "breakout+volume (O'Neil)" if breakout_strong
                   else "TA sidestep" if ta_sidestep_strong
                   else f"composite={analysis.get('composite_score'):.0f}>={override_composite:.0f} (momentum force)")
        # Upgrade to the configured confidence floor (not a hardcoded 0.70) so a
        # structural/whale override still clears the confidence_gate after the bar
        # is raised. Otherwise raising min_ai_confidence would silently kill the
        # whale overrides — empirically the one flat-positive bucket.
        # Precedence ruling (2026-11-24, t_40bcf04d): this must be the SAME floor
        # the classic gate will apply to this seat's LONG side — seat profile side
        # bar first, config side bar next, general bar last. Reading only the
        # general bar (the third `min_ai_confidence` consumer) would upgrade the
        # override to e.g. 0.60 while the gate blocks at the profile's
        # entry_min_confidence 0.65 — silently killing the bucket this protects.
        _conf_floor, _conf_floor_src = _override_conf_floor(
            config, str(analysis.get("primary_model") or ""))
        logger.info(
            f"[executor] Structural override on {analysis['coin']}: "
            f"AI PASS but {trigger} → upgrading to LONG conf {_conf_floor:.2f} "
            f"(floor source: {_conf_floor_src})"
        )
        analysis = dict(analysis)
        analysis["verdict"] = "LONG"
        analysis["side"] = "long"
        # Raw seat confidence BEFORE the floor upgrade (board t_6ebe591f): the
        # upgraded value is what the gates read, not what the seat said, so
        # keep the seat's own number for the OPEN ledger row / Telegram line.
        analysis["_seat_confidence"] = float(analysis.get("confidence", 0) or 0)
        analysis["confidence"] = max(_conf_floor, analysis["_seat_confidence"])
        if ta_sidestep_strong:
            analysis["sidestep_override"] = True
        analysis["reasoning"] = (
            "[structural override] " + (analysis.get("reasoning", "") or "")
        )[:500]

    # Safety guard: a PASS that did NOT qualify for the structural override must
    # never reach order placement (trade_side defaults to "long" downstream, so
    # an un-upgraded PASS would otherwise silently fire a long). route_verdict
    # only sends a PASS here when an override HINT applies — this is the real
    # check that no-ops cleanly when the override doesn't actually hold.
    if analysis.get("verdict") == "PASS":
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"], "reason": "pass_no_override",
        }

    # Loss cooldown: refuse re-entry on a coin whose last close was a LOSS and
    # whose extended block hasn't expired (armed in close_position_market).
    # Checked BEFORE the runner entry gate: the runner gate is an entry-quality
    # filter (fresh impulse only) while the cooldown is an anti-revenge RULE —
    # when both would block, the trade result should say WHY the rule fired,
    # not the quality filter that happened to run first (2026-08-26 ZEC: the
    # 180min cooldown was armed but the log read runner_gate_blocked, which
    # looked like the cooldown "wasn't working" — it was, just masked).
    _lc_remaining = memory.loss_cooldown_remaining_min(analysis["coin"])
    if _lc_remaining > 0:
        # Momentum-continuation re-entry: if the name has reclaimed above where it
        # stopped us (resumed uptrend, strong composite), bypass the anti-revenge
        # cooldown — that's a run we got shaken out of, not a falling knife.
        _last = memory.last_close_for(analysis["coin"]) or {}
        _mr = momentum_reentry_allowed(
            _last.get("exit_px"), _last.get("side"),
            analysis.get("mid"), analysis.get("composite_score"), config)
        if _mr.suppressed:
            # The re-entry condition FIRED but shadow_mode keeps it log-only —
            # the counterfactual accrual record. The cooldown still binds
            # below (the block branch is reached: is_allowed() is False).
            logger.warning(_mr.shadow_accrual_line(analysis["coin"]))
        if _mr.is_allowed():
            logger.info(f"[executor] momentum re-entry on {analysis['coin']}: "
                        f"{_mr.reason} — bypassing {_lc_remaining:.0f}min loss cooldown")
        else:
            return {
                "executed": False, "mode": mode,
                "analysis_id": analysis["id"],
                "reason": (f"loss_cooldown ({analysis['coin']} closed at a loss recently — "
                           f"{_lc_remaining:.0f}min remaining)"),
            }

    _runner_cfg = config.get("runner_entry_gate") or {}
    # One tape-age observation per decision, shared by runner and classic.
    # Keep the handoff on the decision dict so existing two-argument runner
    # gate mocks/callers remain compatible.
    _tape_age_cache: Dict[str, Any] = {}
    analysis["_tape_age_cache"] = _tape_age_cache
    _sidestep_bypasses_runner = (
        bool(analysis.get("sidestep_override"))
        and bool(_runner_cfg.get("bypass_sidestep_overrides", False))
    )
    if not _sidestep_bypasses_runner:
        try:
            runner_block = _runner_entry_block_reason(analysis, config)
        finally:
            analysis.pop("_tape_age_cache", None)
        if runner_block:
            coin = analysis.get("coin") or "unknown"
            side = analysis.get("side", "long") or "long"
            result = {
                "executed": False, "mode": mode,
                "analysis_id": analysis["id"], "reason": runner_block,
            }
            _attach_chronos_to_result(result, coin, side)
            _attach_chronos3_to_result(result, coin, side, config)
            _attach_timesfm_to_result(result, coin, side)
            _attach_tirex_to_result(result, coin, side)
            _attach_tirex2_to_result(result, coin, side)
            _attach_timestral_to_result(result, coin, side)
            _attach_expert_select_to_result(result, coin, side)
            return result

    # Sidestep bypasses the runner; either way the temporary handoff key is
    # gone before any later early return or ledger snapshot.
    analysis.pop("_tape_age_cache", None)

    # Decision-voice entry trap-veto (clef-gate scope Change 2) — same site
    # and same forensics path as the runner gate; shadow_mode logs the
    # would-be-block and lets the trade through (decision_voice.py observer
    # must be armed for this to ever see a trap scalar; fail-open without it).
    dv_block = _dv_trap_veto_reason(analysis, config)
    if dv_block:
        coin = analysis.get("coin") or "unknown"
        side = analysis.get("side", "long") or "long"
        result = {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"], "reason": dv_block,
        }
        _attach_chronos_to_result(result, coin, side)
        _attach_chronos3_to_result(result, coin, side, config)
        _attach_timesfm_to_result(result, coin, side)
        _attach_tirex_to_result(result, coin, side)
        _attach_tirex2_to_result(result, coin, side)
        _attach_timestral_to_result(result, coin, side)
        _attach_expert_select_to_result(result, coin, side)
        return result

    # Idempotency: don't double-execute
    already = next(
        (t for t in memory.get_recent_trades(100)
         if t.get("analysis_id") == analysis["id"] and t.get("size_usd", 0) > 0),
        None,
    )
    if already:
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"], "reason": "already_executed",
            "order_id": already.get("order_id"),
        }

    user = resolve_user_address()

    # HIP-3 dex-balance preflight: dexes are separate clearinghouses, so
    # refuse cleanly when the target dex truly has no funds. Distinguishes
    # "API returned $0" from "API call failed / returned no marginSummary" —
    # the latter is a transient lookup failure (the per-dex endpoint flakes
    # intermittently) and shouldn't be reported as "underfunded" when funds
    # are sitting on the dex. One retry, then back off rather than block
    # falsely with a wire-USDC-to-dex error.
    coin_for_dex_check = analysis["coin"]
    if ":" in coin_for_dex_check:
        dex_name = coin_for_dex_check.split(":", 1)[0]
        from hermes_trader.client.hl_client import _http_post

        def _read_dex_value() -> tuple[bool, float]:
            try:
                state_resp = _http_post("/info", {
                    "type": "clearinghouseState", "user": user, "dex": dex_name,
                })
            except Exception as e:
                logger.warning(f"[executor] HIP-3 dex query raised for {dex_name}: {e}")
                return (False, 0.0)
            ms = (state_resp or {}).get("marginSummary")
            if not ms:
                return (False, 0.0)  # No marginSummary → response missing/malformed
            return (True, float(ms.get("accountValue", 0) or 0))

        ok, dex_value = _read_dex_value()
        if not ok:
            import time as _time
            _time.sleep(0.3)
            ok, dex_value = _read_dex_value()

        if not ok:
            logger.warning(f"[executor] HIP-3 dex-balance lookup failed twice for {dex_name}; letting HL adjudicate")
            # Fall through and let HL reject if it has to — better than
            # falsely claiming the dex is empty when we couldn't verify.
        elif dex_value < 1.0:
            return {
                "executed": False, "mode": mode,
                "analysis_id": analysis["id"],
                "reason": (
                    f"hip3_dex_underfunded ({dex_name}: ${dex_value:.2f}). "
                    f"Transfer USDC to '{dex_name}' via the HL frontend."
                ),
            }

    # include_hip3=True so the concurrency + exposure gates COUNT every open
    # position, including tokenized-equity (xyz:) HIP-3 perps. The old main-only
    # fetch returned 0 positions / $0 notional whenever the book was all HIP-3,
    # so max_concurrent and equity_risk never capped it — the book ballooned
    # past max_concurrent (to ~22) and to ~17x notional. Sizing still uses the
    # MAIN-dex clearinghouse ("") equity/available below, so per-trade size is
    # unchanged; only the gate inputs are corrected to the aggregated book.
    # The per-dex clearinghouse endpoint flakes under burst load (several
    # executes in one cycle), returning $0 for the MAIN dex even when funds are
    # there — which used to spuriously block real trades with "equity_unavailable
    # (live account state returned 0)" while the account was healthy. Read once,
    # and on a $0 main-equity read retry up to twice before believing it. A
    # genuine $0 still refuses (never size an unsized order); a transient blip
    # recovers.
    # PER-DEX FIX 2026-06-12: each dex is a separate clearinghouse, so a HIP-3
    # trade must be sized and margin-checked against ITS OWN dex's equity and
    # available margin — not the main dex's. Before this, xyz:DRAM was blocked
    # with "available $0.00 / equity $39.90" (main dex) while the xyz dex held
    # $59.04 free: HIP-3 entries starved whenever main margin was committed,
    # and vice versa. Main-dex (crypto) trades behave exactly as before.
    _target_dex = analysis["coin"].split(":", 1)[0] if ":" in analysis["coin"] else ""

    def _read_state() -> tuple[dict, float, float]:
        st = fetch_account_state(user, include_hip3=True) or {}
        logger.info(f"[executor] raw account state: equity={st.get('equity')!r} main_equity={st.get('main_equity')!r} available={st.get('available')!r} spot_usdc={st.get('spot_usdc')!r}")
        deq = st.get("dex_equity") or {}
        dav = st.get("dex_available") or {}
        if _target_dex:
            eq = float(deq.get(_target_dex, 0) or 0)
            av = float(dav.get(_target_dex, 0) or 0)
        else:
            # Unified-margin fix (2026-10-15): prefer the client-computed
            # main-dex FUNDING equity. dex_equity[""] is the raw main
            # clearinghouse accountValue, which in a unified account is only
            # the COMMITTED margin once any position is open — sizing on it
            # collapsed new entries to $0.29 notional (below the HL floor)
            # while a position was held. Fall back to the old read for
            # stubbed/degraded states without the field.
            eq = float(st.get("main_equity") or deq.get("", st.get("equity")) or 0)
            av = float(dav.get("", st.get("available")) or 0)

        # For unified accounts: spot USDC is shared margin for perps.
        # If perp equity is 0 but we have spot USDC, treat it as available.
        spot_usdc = float(st.get("spot_usdc", 0) or 0)
        if eq == 0.0 and spot_usdc > 0:
            logger.info(f"[executor] Unified account detected — using spot_usdc={spot_usdc:.2f} as equity")
            eq = spot_usdc
            av = max(av, spot_usdc)

        logger.info(f"[executor] resolved equity={eq:.2f} available={av:.2f} target_dex={_target_dex or 'main'}")
        return st, eq, av

    state, equity, available = _read_state()
    for _attempt in range(2):
        if equity > 0:
            break
        import time as _t
        _t.sleep(0.4)
        state, equity, available = _read_state()
    agg_equity = float(state.get("equity") or equity)                # aggregated → exposure gate
    total_open_notional = float(state.get("total_ntl") or 0)         # aggregated → notional gate
    # Per-account sizing equity: a trade is FUNDED by one account (main for crypto,
    # the specific HIP-3 dex for colon coins), so the per-trade RISK budget must be
    # based on THAT account's equity, not the aggregate. Sizing on aggregate over-sizes
    # vs the balance that actually funds the trade -> the funding account saturates and
    # every other mover is margin-blocked. `equity` above is already the per-`_target_dex`
    # resolution; fall back to aggregate only on a degraded/missing breakdown (equity<=0).
    # (Upstream 729be391cac3.) `agg_equity` stays for the aggregate exposure/gross caps.
    size_equity = float(equity) if (equity or 0) > 0 else agg_equity
    if equity <= 0 and shadow_mode:
        # Shadow stack (t_0070017c; audit deleg_32900028 finding 1): the
        # throwaway account reads equity/available == 0 BY DESIGN (that's the
        # never-funded fence). Returning equity_unavailable HERE — before gate
        # evaluation and the mode:SHADOW short-circuit (~:2059) — would drop
        # exactly the gate-verdict rows the shadow stack exists to accrue.
        # Substitute a NOMINAL flat account so every sizing/cap arithmetic
        # stays alive; size_usd is nominal and repriced offline (established
        # counterfactual doctrine). Equity-dependent verdicts here reflect
        # the nominal account, NOT live's real equity at the same moment —
        # live's own are in live's logs. Knob: shadow_nominal_equity_usd
        # (0 = keep the old refusal even in SHADOW). LIVE/OFF paths cannot
        # enter this branch: byte-identical.
        _nom = float(config.get("shadow_nominal_equity_usd", 10000.0) or 0.0)
        if _nom > 0:
            logger.info(f"[shadow] equity=0 (throwaway acct): nominal ${_nom:.0f} "
                        f"account used for accrual only — no key, no order")
            equity = available = _nom
            agg_equity = max(agg_equity, _nom)
            # size_equity resolved above BEFORE this branch (was the equity<=0
            # fallback = aggregate = 0): re-resolve against the nominal account.
            size_equity = float(state.get("dex_equity", {}).get(_target_dex or "", 0.0)
                                or _nom)
    if equity <= 0:
        # Persisted across retries — refuse rather than send an unsized order.
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": "equity_unavailable (live account state returned 0 after retries)",
        }

    # Free-margin floor: leave headroom for maintenance + slippage so HL
    # doesn't reject mid-pipeline with "Insufficient margin".
    min_avail_pct = float(config.get("min_available_margin_pct", 0.10))
    if equity > 0 and (available / equity) < min_avail_pct:
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": (f"insufficient_free_margin on dex '{_target_dex or 'main'}' "
                       f"(available ${available:.2f} / equity ${equity:.2f} = "
                       f"{100*available/equity:.1f}%, floor {100*min_avail_pct:.0f}%)"),
        }

    # Track daily PnL off the AGGREGATE equity (main + HIP-3), not main-dex-only
    # `equity` (which is kept main-only for margin sizing). Using main-only here
    # poisoned daily_pnl/peak vs the heartbeat's aggregate — it read ~$30 low and
    # spuriously fired the daily give-back breaker (saw day $24 vs true $54).
    memory.track_daily_pnl(agg_equity)
    daily_pnl = memory.get_daily_pnl()

    # Daily-halt timer policy (pairs with daily_loss_kill_switch): arm when
    # the day breaches the equity-relative kill threshold; clear early when
    # the day has recovered above the release band (a real regime change
    # back), so entries resume before the timer would expire. Early-release
    # only counts on the day the halt was ARMED — after a UTC roll the fresh
    # day's ~0 PnL proves nothing, and the halt runs to its own expiry.
    from hermes_trader.agents.risk_gates import effective_daily_kill_usd
    from datetime import datetime as _dt_halt, timezone as _tz_halt
    _kill_thr = effective_daily_kill_usd(config, agg_equity)
    if _kill_thr > 0:
        _halt_cfg = config.get("daily_loss_halt") or {}
        _halt_min = float(_halt_cfg.get("halt_min", 360) or 360)
        _rel_band = float(_halt_cfg.get("release_band_pct", 0.5) or 0.5)
        _today_utc = _dt_halt.now(_tz_halt.utc).strftime("%Y-%m-%d")
        if daily_pnl <= -_kill_thr:
            if memory.daily_halt_remaining_min() <= 0:
                memory.arm_daily_halt(_halt_min, utc_day=_today_utc)
                logger.warning(
                    f"[executor] DAILY LOSS HALT armed: day PnL ${daily_pnl:.2f} "
                    f"<= -${_kill_thr:.2f} (equity ${agg_equity:.2f}) — no new "
                    f"entries for {_halt_min:.0f}min unless day recovers")
        elif (memory.daily_halt_remaining_min() > 0
                and memory.daily_halt_armed_day() == _today_utc
                and daily_pnl > -_kill_thr * _rel_band):
            memory.clear_daily_halt()
            logger.info(f"[executor] daily loss halt CLEARED early: day PnL recovered "
                        f"to ${daily_pnl:.2f} (release band -${_kill_thr * _rel_band:.2f})")

    positions = [
        {
            "coin": p["position"]["coin"],
            "side": "long" if float(p["position"]["szi"]) > 0 else "short",
            "size_usd": abs(float(p["position"]["szi"])) * (analysis.get("entry_px") or 0),
        }
        for p in state["asset_positions"]
    ]

    # Restart-safe re-entry backstop: a flaky/empty live account read can drop a
    # held position from asset_positions, letting opposite_direction_guard fail
    # open and STACK the position (observed: xyz:SP500 pyramided to ~8x during a
    # restart's rehydration window). The DSL registry rehydrates from disk, so
    # merge any tracked coin the live read missed — a held position then blocks
    # re-entry even when the API momentarily forgets it. (Skipping a trade costs
    # $0; a silent pyramid does not.)
    _live_coins = {p["coin"] for p in positions}
    for _coin, _side in active_position_coins().items():
        if _coin not in _live_coins:
            logger.warning(
                f"[executor] {_coin} tracked by DSL but absent from live account "
                f"read — treating as held (re-entry backstop)")
            positions.append({"coin": _coin, "side": _side, "size_usd": 0})

    # `tp_px` / `stop_px` are fallbacks for bracket calculation when ATR
    # is unavailable; the executor uses a fresh live mid as entry.
    tp_px = analysis.get("tp_px")
    stop_px = analysis.get("stop_px")

    try:
        _max_lev = get_max_leverage(analysis["coin"])
    except Exception as _mle:
        # Refuse rather than guess. get_max_leverage raises when the meta is
        # unusable (e.g. a partial cache entry missing maxLeverage); defaulting
        # to 1x here would open a position at a third of the intended leverage,
        # silently, with no error anywhere.
        return {
            "executed": False, "mode": mode, "analysis_id": analysis["id"],
            "reason": f"leverage_unresolved ({analysis['coin']}: {_mle})",
        }
    leverage = min(int(config.get("leverage", HL_LEVERAGE)), _max_lev)
    _notional_cap = float(config.get("max_trade_notional_usd", 0) or 0)
    _atr_sizing = config.get("atr_risk_sizing", {}) or {}
    _atr_sizing_enabled = bool(_atr_sizing.get("enabled", False))
    mid_price = 0.0
    atr = 0.0
    size_in_coin = 0.0

    # ONE resolution of the two bracket distances, taken BEFORE sizing and before the
    # entry is spent (t_c7f30f96 + audit deleg_0f8031a2, 2026-12-09). Two reasons:
    #  1. Drift. `sl_atr_mult` used to be re-read at four separate sites (liq clamp,
    #     atr-equal-risk sizing, ledger snapshot, backup-SL placement) with slightly
    #     different fallbacks (`1.5` vs `_DEFAULT_SL_ATR_MULT`), so the OPEN row could
    #     record a width that was not the one rested. Same failure class the CA-12/F3
    #     fix closed for the SL *basis*.
    #  2. Raise-after-spend. A hostile value (JSON int 10**400 => float() raises
    #     OverflowError) inside the `try:` that wraps `record_open` produced the measured
    #     orphan: `order placed: True, opens: 0, triggers: []` — a live position with no
    #     ledger row and no bracket. A malformed knob now degrades to the documented
    #     default here, once, and nothing on this path can raise on it again.
    _sl_mult_plan = _sl_atr_mult(config)
    _tp_mult = _tp_atr_mult(config)

    # Maintenance-aware liquidation bound on the server-side backup SL (T2.1/T2.2
    # port). The backup SL (sl_atr_mult x ATR) is the WIDEST exchange-side stop and
    # is placed later with no liq clamp. On a high-ATR / low-maxLeverage coin it can
    # sit OUTSIDE the maintenance-aware liq distance (1/lev - maint), so on a
    # violent gap the position liquidates BEFORE the SL fires — useless in the exact
    # regime it exists to catch. We cap leverage to keep the SL reachable (don't
    # shrink the SL, the validated param). The narrower DSL floor (max_loss spot) is
    # the binding normal exit and is inside liq by construction, so only the wider
    # backup SL needs this bound. Runs BEFORE sizing so notional/margin are computed
    # at the (possibly capped) leverage; a lower lev is strictly safer for liq.
    # Gated: liq_safety_frac=0 disables. A lookup hiccup never kills a trade — the
    # DSL floor still protects normal exits.
    _liq_safety = float(config.get("liq_safety_frac", _DEFAULT_LIQ_SAFETY_FRAC) or 0)
    # Which basis the resting SL will be priced from (CA-12, t_fd8e13ed). Resolved ONCE,
    # here, because BOTH the pre-sizing liq bound below and the placement/ledger snapshot
    # much later must agree — sl_basis_norm keeps the new dsl_stop default for anything
    # but an explicit "atr", so a typo'd knob can never arm the legacy bracket.
    _sl_basis_eff = sl_basis_norm(config.get("backup_sl_basis"))
    if _liq_safety > 0:
        try:
            _sl_mult = _sl_mult_plan   # resolved once above (t_c7f30f96)
            if mid_price <= 0:
                mid_price = get_hl_price(analysis["coin"])
            if atr <= 0:
                atr = get_hl_atr("4h", 14, analysis["coin"])
            if mid_price > 0:
                _atr_frac = (_sl_mult * atr / mid_price) if atr > 0 else 0.0
                # CA-12 (t_fd8e13ed) + review F5 (deleg_fcd078ec): the resting SL is
                # no longer necessarily the ATR bracket — it is the DSL effective stop
                # (see place_backup_stop). Two consequences for this pre-sizing clamp:
                #  * the bound must clear whichever level could ACTUALLY be rested
                #    (the DSL pct, max'd with the ATR fallback so that path stays
                #    covered — dropping that max() silently loosened the guarantee), and
                #  * the DSL pct depends on leverage through max_loss_roe_pct/leverage,
                #    and capping leverage DOWN widens it, so the cap is solved to a
                #    fixed point rather than once at the requested leverage.
                # Leverage is only ever capped HARDER than before, never loosened;
                # basis "atr" (the hot-config rollback lever) keeps the legacy bound.
                _lev_liq, _bound_frac = _liq_bound_leverage(
                    config, leverage, _atr_frac,
                    (atr / mid_price * 100.0) if mid_price > 0 else 0.0,
                    _max_lev, _liq_safety)
                if _lev_liq < leverage:
                    logger.warning(
                        f"[executor] {analysis['coin']}: backup SL at "
                        f"{_bound_frac*100:.1f}% spot (basis={_sl_basis_eff}) sits outside "
                        f"liq at {leverage}x (maxLev {_max_lev}) — capping leverage to "
                        f"{_lev_liq}x so the server-side stop stays inside liquidation "
                        f"(book={analysis.get('strategy_book') or 'main'})")
                    leverage = _lev_liq
        except Exception as _liq_e:
            logger.debug(f"[executor] liq-bound lookup failed for {analysis['coin']}: {_liq_e}")

    if _atr_sizing_enabled:
        coin = analysis["coin"]
        mid_price = get_hl_price(coin)
        if mid_price <= 0:
            return {"executed": False, "mode": mode, "analysis_id": analysis["id"],
                    "reason": f"invalid_price_for_{coin}"}
        atr = get_hl_atr("4h", 14, coin)
        if atr <= 0:
            atr = get_hl_atr("4h", 14, coin)
        if atr <= 0:
            return {
                "executed": False, "mode": mode, "analysis_id": analysis["id"],
                "reason": f"no_atr_no_stop ({coin}: insufficient candle history to size a stop)",
            }

        from hermes_trader.agents.sizing import atr_equal_risk_notional
        _max_total_pct = float(config.get("max_total_notional_pct", 0) or 0)
        _room = (_max_total_pct * agg_equity - total_open_notional) if _max_total_pct > 0 else 0.0
        _cap = _notional_cap
        if _room > 0:
            _cap = min(_cap, _room) if _cap > 0 else _room
        _risk_pct = float(_atr_sizing.get("risk_per_trade_pct", 0.0075))
        _sizing_basis = str(_atr_sizing.get("sizing_basis", "atr_stop") or "atr_stop").lower()
        if _sizing_basis in ("primary_stop", "dsl_stop"):
            _dsl = config.get("dsl_exit", {}) or {}
            # Entry validation above already passed, so this cannot raise.
            _norm_dsl = normalize_dsl_config(_dsl)
            if _norm_dsl["max_loss_pct"] == 0.0:
                # An explicit 0 cap means "no loss allowed": fail closed even
                # with atr_stop on, otherwise the ATR stop silently supersedes
                # the zero and the entry executes at the ATR stop instead.
                return {
                    "executed": False, "mode": mode, "analysis_id": analysis["id"],
                    "reason": f"primary_stop_sizing_zero ({coin}: max_loss_pct is 0)",
                }
            _lev = max(1, leverage)
            # CA-33 (t_143922d4): sizing used to re-derive the stop with its OWN
            # defaults (2.0 / 40.0) and ignored dsl_exit.atr_stop, so the funded
            # risk could disagree with the stop that actually rests. ATR is
            # guaranteed > 0 at this site (the no_atr_no_stop refusal above) and
            # mid_price > 0, so the ATR-scaled stop is computable HERE. Use the
            # SAME helper that feeds the DSL loop and the backup placement — one
            # formula, one set of ExitPolicy defaults. Consequence to pin:
            # max_loss_pct: 0 now fails closed through the _stop_frac <= 0 guard
            # instead of silently becoming 2.0 via the old `or 2.0` fallback.
            _entry_atr_pct = (atr / mid_price * 100.0) if mid_price > 0 else 0.0
            _stop_frac = (effective_max_loss_from_config(_norm_dsl, _lev, _entry_atr_pct)
                          or 0.0) / 100.0
            # The log-only B shadow below keeps its own max_loss_pct, but its ROE
            # cap reads the same normalized value (ExitPolicy default when the
            # key is absent/null) instead of a second literal + `or` fallback.
            _max_roe = _norm_dsl["max_loss_roe_pct"]
            if size_equity <= 0 or _risk_pct <= 0 or _stop_frac <= 0:
                return {
                    "executed": False, "mode": mode, "analysis_id": analysis["id"],
                    "reason": f"primary_stop_sizing_zero ({coin}: invalid inputs)",
                }
            trade_notional = (_risk_pct * size_equity) / _stop_frac
            # `leverage` here is the FINAL value: min(config, exchange max) THEN
            # the liq-bound cap above. Clamp notional to it so a liq-capped lev
            # can't be out-sized (notional > lev*equity → margin shortfall on HL).
            _lev_cap = leverage
            _max_by_lev = max(1, _lev_cap) * size_equity
            _clamped = []
            if trade_notional > _max_by_lev:
                trade_notional = _max_by_lev
                _clamped.append("max_leverage")
            if _cap > 0 and trade_notional > _cap:
                trade_notional = _cap
                _clamped.append("notional_cap")
            logger.info(
                f"[executor] primary-stop equal-risk sizing {coin}: notional ${trade_notional:.0f} "
                f"(risk ${trade_notional*_stop_frac:.2f} @ {_stop_frac*100:.2f}% stop"
                f"{', clamped:'+','.join(_clamped) if _clamped else ''})")
            # ── B shadow sizing (paired max_loss_pct 2.0 + risk_per_trade_pct 0.0021)
            # Log-only: never touches trade_notional. Config block
            # `paired_stop_sizing_shadow` {enabled, max_loss_pct, risk_per_trade_pct}.
            try:
                _ps_shadow = config.get("paired_stop_sizing_shadow", {}) or {}
                if isinstance(_ps_shadow, dict) and _ps_shadow.get("enabled") is True:
                    _shadow_risk_pct = _shadow_finite_float(_ps_shadow.get("risk_per_trade_pct"))
                    _shadow_max_loss = _shadow_finite_float(_ps_shadow.get("max_loss_pct"))
                    if _shadow_risk_pct is not None and _shadow_risk_pct > 0 \
                            and _shadow_max_loss is not None and _shadow_max_loss > 0:
                        _shadow_stop_frac = min(_shadow_max_loss, _max_roe / _lev) / 100.0
                        if math.isfinite(_shadow_stop_frac) and _shadow_stop_frac > 0:
                            _shadow_notional = (_shadow_risk_pct * size_equity) / _shadow_stop_frac
                            _shadow_clamped = []
                            if _shadow_notional > _max_by_lev:
                                _shadow_notional = _max_by_lev
                                _shadow_clamped.append("max_leverage")
                            if _cap > 0 and _shadow_notional > _cap:
                                _shadow_notional = _cap
                                _shadow_clamped.append("notional_cap")
                            logger.warning(
                                f"[gate][SHADOW] paired_stop_sizing WOULD HAVE SIZED {coin} "
                                f"notional ${_shadow_notional:.0f} (risk "
                                f"${_shadow_notional*_shadow_stop_frac:.2f} @ "
                                f"{_shadow_stop_frac*100:.2f}% shadow stop; shadow "
                                f"max_loss_pct {_shadow_max_loss:.2f}%, shadow "
                                f"risk_per_trade_pct {_shadow_risk_pct:.4f}; live "
                                f"notional ${trade_notional:.0f}, live risk_per_trade_pct "
                                f"{_risk_pct:.4f}, live stop {_stop_frac*100:.2f}%, "
                                f"leverage {_lev_cap}x, analysis_id {analysis['id']}"
                                f"{', clamped:'+','.join(_shadow_clamped) if _shadow_clamped else ''}) "
                                f"— NOT resizing (shadow accrual, B)")
            except Exception as e:  # noqa: BLE001 — accrual must never break the loop
                logger.debug(f"[executor] paired_stop_sizing shadow accrual skipped: {e}")
        else:
            _sz = atr_equal_risk_notional(
                equity=size_equity,
                risk_per_trade_pct=_risk_pct,
                atr_abs=atr,
                entry_px=mid_price,
                sl_atr_mult=_sl_mult_plan,   # resolved once above (t_c7f30f96)
                max_trade_notional_usd=_cap,
                coin_max_leverage=get_max_leverage(coin),
                # FINAL leverage (config ∩ exchange max ∩ liq-bound cap) so the
                # sized notional can't exceed the leverage actually set on HL.
                config_max_leverage=leverage,
            )
            if _sz.notional_usd <= 0:
                return {
                    "executed": False, "mode": mode, "analysis_id": analysis["id"],
                    "reason": f"atr_sizing_zero ({coin}: {_sz.clamped_by or 'invalid inputs'})",
                }
            trade_notional = _sz.notional_usd
            logger.info(
                f"[executor] ATR equal-risk sizing {coin}: notional ${trade_notional:.0f} "
                f"(impl_lev {_sz.implied_leverage:.1f}x, risk ${_sz.risk_usd:.2f} @ "
                f"{_sz.stop_distance_frac*100:.2f}% stop"
                f"{', clamped:'+_sz.clamped_by if _sz.clamped_by else ''})")
    else:
        # Legacy fallback when ATR equal-risk sizing is explicitly disabled:
        # equity × fraction × leverage × optional conviction multiplier.
        base_fraction = float(config.get("equity_fraction_per_trade", 0.01))
        if bool(config.get("conviction_sizing", True)):
            conf = float(analysis.get("confidence", 0) or 0)
            tiers = _parse_conviction_tiers(config.get("conviction_tiers"))
            conviction_mult = _conviction_multiplier(conf, tiers)
            # Whale-signal boost: when smart-money accumulation is flagged on this
            # coin, bet bigger. Clamps so a whale + high-conf trade can't exceed 2× base.
            if analysis.get("whale_signal"):
                whale_mult = float(config.get("whale_size_multiplier", 1.3))
                conviction_mult = min(conviction_mult * whale_mult, 2.0)
        else:
            conviction_mult = 1.0
        equity_fraction = base_fraction * conviction_mult
        trade_notional = equity * equity_fraction * leverage
        # Clamp to the per-trade notional ceiling so an oversized conviction bet is
        # SIZED DOWN to the cap rather than REJECTED by the notional gate.
        if _notional_cap > 0 and trade_notional > _notional_cap:
            logger.info(f"[executor] notional ${trade_notional:.0f} > cap "
                        f"${_notional_cap:.0f} — clamping to cap")
            trade_notional = _notional_cap

    # Normalize to the exact HL-valid entry size BEFORE risk gates. The order
    # layer enforces a $10.50 minimum and coin-size precision; if we wait until
    # place_hl_order() to apply that, the gates, DSL tracker, memory, and SL/TP
    # brackets all believe a smaller position exists than the one actually sent.
    coin = analysis["coin"]
    if mid_price <= 0:
        mid_price = get_hl_price(coin)
        if mid_price <= 0:
            return {"executed": False, "mode": mode, "analysis_id": analysis["id"],
                    "reason": f"invalid_price_for_{coin}"}
    try:
        min_notional = min_entry_notional_usd(coin, mid_price)
        if min_notional > 0 and trade_notional < min_notional:
            # Entries dropped at this floor are forfeited EV, not saved risk —
            # when the intent merely falls SHORT of the floor, round UP to it;
            # added risk is bounded by the floor itself. Below the bump ceiling
            # the intent is genuinely too small to express and still skips.
            bump_max = float(config.get("min_order_bump_max_mult", 2.0) or 0.0)
            if bump_max > 0 and trade_notional * bump_max >= min_notional:
                logger.info(
                    f"[executor] {coin}: sized ${trade_notional:.2f} < HL floor "
                    f"${min_notional:.2f} — rounding UP to the floor "
                    f"(within {bump_max:g}x bump ceiling)")
                trade_notional = min_notional
            else:
                return {
                    "executed": False, "mode": mode,
                    "analysis_id": analysis["id"],
                    "reason": (f"below_min_order_notional ({coin}: sized "
                               f"${trade_notional:.2f}, HL minimum after precision "
                               f"${min_notional:.2f})"),
                }
        size_in_coin = entry_size_for_notional(coin, trade_notional, mid_price)
    except Exception as e:
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": f"entry_size_unavailable ({coin}: {e})",
        }
    if size_in_coin <= 0:
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": f"entry_size_zero ({coin})",
        }
    normalized_notional = size_in_coin * mid_price
    if abs(normalized_notional - trade_notional) >= 0.01:
        logger.info(
            f"[executor] normalized entry size {coin}: target ${trade_notional:.2f} "
            f"→ {size_in_coin:g} coin (${normalized_notional:.2f})")
    trade_notional = normalized_notional

    # Cooldown must measure against the NEWEST trade on this coin: the ledger is
    # chronological, so `next()` over recent_trades would pick the OLDEST —
    # letting a second entry through 30min after the first while the coin was
    # re-traded minutes ago (observed: ACE leg 2 at 32min after leg 1, leg 3 at
    # 59min, all into one position). 2026-09-02: close-armed — the map floors
    # at the newest close too, so exiting a long hold no longer leaves a
    # zero-breathing-room re-entry window (open fills still count, ACE legs
    # behave unchanged).
    last_trade_time = memory.cooldown_floor_ts_by_coin().get(analysis["coin"])

    # News blackout: stand down only on GENUINELY adverse news. The AI judges
    # the recent (last 48h) headlines and emits news_risk; only "negative"
    # blocks. This replaced a dumb keyword blocklist that fired on the mere
    # mention of "earnings"/"SEC" etc. — an earnings BEAT is bullish and must
    # not block. Sentiment also makes the old equity-perp exemption unnecessary:
    # the AI won't flag a beat as negative, but WILL flag a miss/fraud.
    news_text = analysis.get("news_context") or ""
    news_risk = str(analysis.get("news_risk") or "none").lower()
    has_binary_news = news_risk == "negative"
    binary_news_match = ""
    if has_binary_news and news_text:
        # Surface a representative adverse headline so the log says what tripped it.
        m = re.search(
            r"\b(hack|exploit|lawsuit|halt|delist|miss|crash|plunge|fraud)\w*"
            r"|\bfomc\b|\bcpi\b|\bsec\b|\bfed(eral)?\b",
            news_text, re.IGNORECASE,
        )
        if m:
            term = m.group(0)
            headline = next(
                (h.strip() for h in news_text.split("|") if term.lower() in h.lower()),
                news_text[:140],
            )
            binary_news_match = f"'{term}' in: {headline}"
        else:
            binary_news_match = news_text[:140]

    trade_side = analysis.get("side", "long") or "long"
    # Sync Chronos read for the mismatch / tail-trigger gates:
    # get_chronos_signal_sync returns the warm cache entry when fresh and
    # computes once on a cold/expired cache (one 5m candleSnapshot POST +
    # ~40ms CPU inference, bounded by the 90s shared candle cache). The
    # cache-only peek raced the attach compute — the attach's fresh signal
    # landed ~5s AFTER the gate read an expired cache, so the shadow gates
    # systematically missed would-blocks on fresh-compute trades (2026-08-28
    # ENA: tail −3.9% attached, gate passed on a 375s-old entry). An error
    # signal (disabled / no candles / inference failure) carries no usable
    # values → the gates then simply have no opinion.
    try:
        _csig = get_chronos_signal_sync(analysis["coin"], trade_side)
        _chronos_med = _csig.median_pct if _csig else None
        # p10-p90 spread, % vs last close — same sync read. Fed to the
        # tail_spread_comparator (log-only, plan D4). The ratio-aware deadband
        # counterfactual that also consumed this was removed 2026-09-18 (§C.1
        # die ruling); the field itself stays for the comparator.
        _chronos_spread = _csig.spread_pct if _csig else None
        # Per-step quantile paths for the tail-trigger gate; absent on error
        # signals or pre-change signals — the gate then passes.
        _chronos_q10p = _csig.q10_path_pct if _csig else None
        _chronos_q90p = _csig.q90_path_pct if _csig else None
    except Exception as _pe:
        logger.debug(f"[executor] chronos sync read failed for {analysis['coin']}: {_pe}")
        _chronos_med = None
        _chronos_spread = None
        _chronos_q10p = _chronos_q90p = None
    # Gate-side TimesFM-3 read for forecast_agreement_veto_gate: same warm
    # sync pattern as chronos above (the trade-result attach shares the 300s
    # per-coin cache, so steady state is a dict read). Paths only — the
    # agreement gate needs the per-step tails, not the scalar. Error/disabled
    # → None → the gate has no opinion and passes. Guarded on the passed
    # config's timesfm_signal.enabled (fail-closed: a config without the key
    # never pays the fetch, and tests can't reach the wire through here).
    _timesfm_q10p = _timesfm_q90p = _timesfm_med = None
    if (config.get("timesfm_signal") or {}).get("enabled", False):
        try:
            from hermes_trader.agents.timesfm_signal import get_timesfm_signal_sync as _ts
            _tsig = _ts(analysis["coin"], trade_side)
            _timesfm_q10p = _tsig.q10_path_pct if _tsig else None
            _timesfm_q90p = _tsig.q90_path_pct if _tsig else None
            # TimesFM median for the timesfm_mismatch mirror gate — same warm
            # 300s per-coin cache read (no new API cost). None on error
            # signals → the gate has no opinion and passes.
            _timesfm_med = _tsig.median_pct if _tsig else None
        except Exception as _te:
            logger.debug(f"[executor] timesfm gate-side read failed for {analysis['coin']}: {_te}")
    # Gate-side TiRex 1.1 read for tirex_tail_trigger_gate: same warm sync
    # pattern as chronos/timesfm above (shares the 300s per-coin cache with
    # the loop fire + trade-result attach, so steady state is a dict read).
    # Paths only — the tail gate needs the per-step adverse quantiles.
    # Error/disabled -> None -> the gate has no opinion and passes.
    _tirex_q10p = _tirex_q90p = None
    if (config.get("tirex_signal") or {}).get("enabled", False):
        try:
            from hermes_trader.agents.tirex_signal import get_tirex_signal_sync as _txs
            _txsig = _txs(analysis["coin"], trade_side)
            _tirex_q10p = _txsig.q10_path_pct if _txsig else None
            _tirex_q90p = _txsig.q90_path_pct if _txsig else None
        except Exception as _xe:
            logger.debug(f"[executor] tirex gate-side read failed for {analysis['coin']}: {_xe}")
    # Gate-side Timestral-209M read for timestral_tail_trigger_gate: same
    # warm sync pattern (shares the 300s per-coin cache with the loop fire +
    # trade-result attach, so steady state is a dict read). Paths only.
    # Error/disabled -> None -> the gate has no opinion and passes.
    _tms_q10p = _tms_q90p = None
    if (config.get("timestral_signal") or {}).get("enabled", False):
        try:
            from hermes_trader.agents.timestral_signal import get_timestral_signal_sync as _tms
            _tmssig = _tms(analysis["coin"], trade_side)
            _tms_q10p = _tmssig.q10_path_pct if _tmssig else None
            _tms_q90p = _tmssig.q90_path_pct if _tmssig else None
        except Exception as _tme:
            logger.debug(f"[executor] timestral gate-side read failed for {analysis['coin']}: {_tme}")
    # Gate-side Chronos-3 read for chronos3_tail_trigger_gate: same warm sync
    # pattern (shares the 300s per-coin cache with the loop fire + trade-result
    # attach, so steady state is a dict read). Version-tagged paths only; error/
    # disabled -> None -> the gate has no opinion and passes. Guarded on the
    # passed config's chronos3_signal.enabled (fail-closed: a config without the
    # key never pays the fetch).
    _chronos3_med = _chronos3_spread = _chronos3_q10p = _chronos3_q90p = None
    if _as_enabled((config.get("chronos3_signal") or {}).get("enabled", False)):
        try:
            _c3sig = get_chronos3_signal_sync(analysis["coin"], trade_side)
            _chronos3_med = _c3sig.median_pct if _c3sig else None
            _chronos3_spread = _c3sig.spread_pct if _c3sig else None
            _chronos3_q10p = _c3sig.q10_path_pct if _c3sig else None
            _chronos3_q90p = _c3sig.q90_path_pct if _c3sig else None
        except Exception as _c3e:
            logger.debug(f"[executor] chronos3 gate-side read failed for {analysis['coin']}: {_c3e}")
    # A/B duelist verdict at entry (research.py's `duelist_at_entry` snapshot):
    # LONG / SHORT / PASS, or None when the duelist is disabled /
    # failed. Fed to duelist_veto_gate — the opposite-side
    # veto shape (re-keyed 2026-09-03: a neutral PASS no longer vetoes). A
    # data gap (None) can never block a trade: the gate passes with no opinion.
    _duelist_at = analysis.get("duelist_at_entry") or {}
    _duelist_verdict = _duelist_at.get("verdict") or None
    # The voice's OWN confidence — the key of abstention_veto_gate (the
    # opposite-side gate above never sees this seat: 0/72 OPPOSITE calls in
    # both measurement passes). None when the duel row predates the field
    # or the seat produced no conf → the gate fails open.
    _duelist_conf = _duelist_at.get("confidence")
    ctx = GateContext(
        confidence=analysis["confidence"],
        current_positions=positions,
        trade_notional_usd=trade_notional,
        daily_pnl=daily_pnl,
        market_volume_24h_usd=_get_market_volume_24h(analysis["coin"]),
        coin=analysis["coin"],
        trade_side=trade_side,
        has_binary_news_risk=has_binary_news,
        binary_news_match=binary_news_match,
        equity=agg_equity,
        total_open_notional=total_open_notional,
        composite_score=float(analysis.get("composite_score", 0) or 0),
        # Keep the live gate's legacy coercion unchanged, but suppress telemetry
        # when the raw analysis value was not a strict finite JSON number.
        counter_regime_shadow_composite_valid=(
            _counter_regime_shadow_float(
                analysis.get("composite_score", 0)) is not None),
        momentum_burst_fired=bool(analysis.get("momentum_burst_fired", False)),
        # Fresh-impulse twins for the tail gates' impulse-class escape denial
        # (_tail_composite_escape_allowed). Same analysis flags the trade-
        # result line reports as volume_spike_fired / breakout_fired.
        volume_spike_fired=bool(analysis.get("volume_spike_fired", False)),
        breakout_fired=bool(analysis.get("breakout_fired", False)),
        # Break DIRECTION + context for the breakout-direction gate
        # (t_1999904f). None when no breakout fired / pre-split hit.
        breakout_side=analysis.get("breakout_side"),
        breakout_width_pct=analysis.get("breakout_width_pct"),
        breakout_range_pos_pct=analysis.get("breakout_range_pos_pct"),
        breakout_bars_beyond=analysis.get("breakout_bars_beyond"),
        slow_burn_fired=bool(analysis.get("slow_burn_fired", False)),
        # whale_regime_bypass gates whether a whale signal can bypass the
        # counter-regime gate. Missing config fails closed.
        whale_signal_fired=bool(analysis.get("whale_signal")) and bool(config.get("whale_regime_bypass", False)),
        peak_daily_pnl=memory.peak_daily_pnl(),
        chronos_median_pct=_chronos_med,
        chronos_spread_pct=_chronos_spread,
        chronos_q10_path_pct=_chronos_q10p,
        chronos_q90_path_pct=_chronos_q90p,
        timesfm_q10_path_pct=_timesfm_q10p,
        timesfm_q90_path_pct=_timesfm_q90p,
        timesfm_median_pct=_timesfm_med,
        tirex_q10_path_pct=_tirex_q10p,
        tirex_q90_path_pct=_tirex_q90p,
        timestral_q10_path_pct=_tms_q10p,
        timestral_q90_path_pct=_tms_q90p,
        chronos3_median_pct=_chronos3_med,
        chronos3_spread_pct=_chronos3_spread,
        chronos3_q10_path_pct=_chronos3_q10p,
        chronos3_q90_path_pct=_chronos3_q90p,
        duelist_verdict=_duelist_verdict,
        duelist_confidence=_duelist_conf,
        # Which SEAT answered — `duelist_at_entry.model`, i.e. the model in the
        # duel row, which under a seat-backup (`llm.duelist.fallback`) is not
        # necessarily the seat `llm.duelist` names. abstention_veto_gate's
        # ceiling is the second voice's OWN conf, so by the t_623a4dcf
        # bar-ownership rule it is looked up in this seat's model profile
        # (risk_gates.eval_all_gates). None = no duel row → gate fails open.
        duelist_model=_duelist_at.get("model"),
        cohort_tag=analysis.get("cohort_tag"),
        primary_model=analysis.get("primary_model"),
        # State-admission clause (t_1999904f): the classic confidence gate
        # re-checks the same floor the runner gate just exempted — it needs
        # the 24h-move state or it re-blocks every clause admit.
        daily_move_pct=analysis.get("daily_move_pct"),
        daily_mover_fired=bool(analysis.get("daily_mover_fired")),
        # Late-chase bypass lane tag: the runner gate tagged the analysis dict
        # when THIS entry got in via the LIVE late-chase bypass — consumed by
        # timesfm_tail_trigger_gate's lane-scoped block (B.49, 2026-10-27).
        entry_class=analysis.get("_entry_class"),
    )
    ctx.tape_age_h = _tape_age_cache.get("value")
    ctx.tape_age_h_loaded = bool(_tape_age_cache.get("loaded", False))

    # CHASE-SHADOW accrual (t_c95ea397): ONE log-only line per SHORT entry
    # evaluation — the chase-crash discriminator (dd24h <= -8% under the 24h
    # high was the only OOS-protective entry feature in the 105d backtest).
    # Reads the persistent candlestore (zero API weight), fail-open, and the
    # return value is discarded BY CONTRACT: nothing here blocks, tags, or
    # feeds a decision. Promotion decision belongs to the board card.
    log_chase_shadow(analysis["coin"], trade_side, config)

    gate_output = eval_all_gates(ctx, config, last_trade_time)

    # Clause-cohort ledger tag (t_38fa6d3a): when the dedicated clause slot
    # budget is ARMED for the clause that admitted this entry at the CLASSIC
    # gate, tag the OPEN row so ledger.count_open_with_lane() can prove the
    # clause's own occupancy (the runner-gate admit tags the analysis itself).
    # Absent budget key = no marker = byte-identical snapshot.
    try:
        _cgres = (gate_output.get("results") or {}).get("confidence") or {}
        _cl_tag = _cgres.get("clause_lane_tag")
        if _cl_tag and not analysis.get("_lane_tag"):
            analysis["_lane_tag"] = str(_cl_tag)
    except Exception:
        pass

    # The mismatch gate runs shadow by default: it passes, but carries a
    # shadow_would_block marker when a counter-forecast entry would have been
    # vetoed at the live bar. Log it loudly so we can count false-positives
    # before ever flipping shadow_mode off.
    _cm = gate_output["results"].get("chronos_mismatch") or {}
    if _cm.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] chronos_mismatch WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_cm.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Tail-trigger shadow: same would-block pattern, keys off the adverse
    # quantile PATH (validated K=6/X=3.0 in the 2026-08-28 60-flag replay —
    # saved ~$3.21 vs ~$0.96 for the path-mean reduction).
    _ct = gate_output["results"].get("chronos_tail_trigger") or {}
    if _ct.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] chronos_tail_trigger WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_ct.get('reason')} — "
            f"NOT blocking (shadow mode)")
    # Chronos-3 tail-trigger shadow accrual: version-tagged mirror on the 3.x
    # adverse q-path. Same would-block pattern; logs loudly so the 3.x model's
    # tail calls accrue against the chronos-2 and tirex lines on the SAME entries
    # (grep "chronos3_tail_trigger"). Shadow while shadow_mode is true; can block
    # only if the operator flips it.
    _ct3 = gate_output["results"].get("chronos3_tail_trigger") or {}
    if _ct3.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] [chronos-3] chronos3_tail_trigger WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_ct3.get('reason')} — "
            f"NOT blocking (shadow mode)")
    # Chronos-3 version-tagged MISMATCH shadow accrual: mirror of the chronos-2
    # mismatch line on the 3.x MEDIAN. Until this gate existed the only mismatch
    # gate priced chronos-2 (verified 2026-12-14: 14/14 of the last 14 live
    # mismatch lines matched the chronos-2 median, 0 matched chronos-3). Version tag on BOTH
    # the line and the gate key; the anchored string below is the counterfactual
    # join key. Shadow while shadow_mode is true; armed live via
    # shadow_mode:false in config (the block branch ships with the NEXT image
    # rebuild — the running image predates this gate, so the knob is inert here).
    _cm3 = gate_output["results"].get("chronos3_mismatch") or {}
    if _cm3.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] [chronos-3] chronos3_mismatch WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_cm3.get('reason')} — "
            f"NOT blocking (shadow-only)")
    # TiRex tail-trigger mirror accrual (2026-09-17): same would-block line on
    # the tirex adverse q-path so the chronos-vs-tirex either/or settles on
    # live executed-cohort P/L (offline: tirex wins AUC, ties capture at
    # X=2.5). Shadow while shadow_mode is true; can block if flipped.
    _xt = gate_output["results"].get("tirex_tail_trigger") or {}
    if _xt.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] tirex_tail_trigger WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_xt.get('reason')} — "
            f"NOT blocking (shadow mode)")
    # Timestral tail-trigger mirror accrual (2026-10-21): same would-block
    # line on the timestral adverse q-path; accrues against the chronos/tirex
    # lines on the SAME entries until the shadow_mode flip decision.
    _tm = gate_output["results"].get("timestral_tail_trigger") or {}
    if _tm.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] timestral_tail_trigger WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_tm.get('reason')} — "
            f"NOT blocking (shadow mode)")
    # Log-only comparator accrual (plan D4, 2026-09-15): per evaluated entry,
    # what the PATH-tail veto vs the band-WIDTH veto would each have done. The
    # 2026-09 sweep found near-equal stop-out AUC — accrue divergence counts
    # (grep "[gate][CMP] tail_vs_spread") and settle path-vs-width with real
    # outcomes before touching the armed gate. Never affects execution.
    _tsc = gate_output["results"].get("tail_spread_cmp") or {}
    if _tsc.get("cmp"):
        _c = _tsc["cmp"]
        logger.info(
            f"[gate][CMP] tail_vs_spread {analysis['coin']} {trade_side.upper()}: "
            f"tail_trip={_c['tail_trip']} (tail {_c['tail_pct'] if _c['tail_pct'] is not None else float('nan'):+.2f}%), "
            f"spread_trip={_c['spread_trip']} (spread {(_c['spread_pct'] if _c['spread_pct'] is not None else float('nan')):.2f}%)")

    # Band counter-trend breach shadow gate: same would-block pattern. Fires
    # on the GRASS shape — a counter-trend bounce/dip entry extended beyond
    # the opposite edge of a drifting MA band. Logs loudly while shadow_mode
    # is on so we can count false positives before it can block anything.
    _bc = gate_output["results"].get("band_counter_breach") or {}
    if _bc.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] band_counter_breach WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_bc.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Breakout-direction veto (t_1999904f): would-block accrual line while
    # mode=shadow; at mode=live the pipeline blocks and this never fires.
    _bd = gate_output["results"].get("breakout_direction") or {}
    if _bd.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] breakout_direction WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_bd.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Crowded-mover long veto (t_1999904f): same would-block accrual pattern.
    # REQUIRED for this gate, not cosmetic: cohort-admitted longs early-return
    # from the runner gate before its twin check, so the classic marker is
    # their ONLY shadow surface. At mode=live the pipeline blocks and this
    # never fires (the block_reasons line carries the same reason string).
    _cmv = gate_output["results"].get("crowded_mover") or {}
    if _cmv.get("shadow_would_block"):
        logger.warning(
            f"[gate][CROWDED-MOVER][SHADOW] WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_cmv.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Mild-down-tape LONG veto (B.53, t_5384f2ce): same would-block accrual
    # pattern, same necessity: cohort/state-admitted longs early-return from
    # the runner gate before its twin check, so the classic marker is their
    # ONLY shadow surface. At mode=live the pipeline blocks and this never
    # fires (the block_reasons line carries the same reason string).
    _mtlv = gate_output["results"].get("mild_tape_long") or {}
    if _mtlv.get("shadow_would_block"):
        logger.warning(
            f"[gate][MILD-TAPE-LONG][SHADOW] WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_mtlv.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Tape-age SHORT quality bar (owner ruling 2026-12-17/18, t_d6f67b77):
    # classic-pipeline shadow accrual marker. Sidestep-bypass entries skip the
    # runner gate, so this is their only shadow surface; runner-gate admits
    # also log a WOULD SKIP marker above. At mode=live the pipeline blocks and
    # this never fires (the block_reasons line carries the same reason string).
    # Format aligned to the classic convention `[gate][SHADOW] <gate> WOULD
    # HAVE BLOCKED` so generic shadow parsers bucket the gate name correctly
    # (reviewer finding 2026-12-18; sibling tag-before-SHADOW lines were
    # already mis-bucketed by the generic parser).
    _taage = gate_output["results"].get("tape_age") or {}
    if _taage.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] tape_age WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_taage.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Short-side majors concurrency cap (t_145c382f, CA-18): the correlation
    # cap used to be longs-only, so nothing bounded 7-10 concurrent major
    # SHORTS — one leveraged position squeezed together. SHADOW accrual line so
    # the blocked cohort is countable from day one (grep this tag); the reason
    # carries the same-side majors occupancy (held/cap), so the offline
    # counterfactual needs no re-run of the gate. At
    # `max_crypto_short_correlated_shadow: false` the gate blocks instead and
    # the same reason string appears in the block_reasons line, never here.
    _scc = gate_output["results"].get("correlation") or {}
    if _scc.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHORT-CORRELATION][SHADOW] WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_scc.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Signed over-extension accrual (t_f0c07370, 2026-11-20): the entry is
    # already >=10% along in trade direction and the primary's own conviction
    # is above the bar — the mirror's most negative cell (-37.03 BN2, 51 stops)
    # and the one place the seat is provably over-confident (conf rises with
    # extension). SHADOW ONLY: the cohort is regime-split (-50 / +30..+45 by
    # half) and the live book has 0 stop-outs since the seat flip, so the
    # executed-cohort P/L decides the flip, not one window. The reason string
    # carries the signed move and the crowdedness flag so the join separates
    # this from crowded_mover_gate's contrary evidence (>10% THIN movers are
    # its best cell) without re-running the gate.
    _ox = gate_output["results"].get("overextension") or {}
    if _ox.get("shadow_would_block"):
        logger.warning(
            f"[gate][OVEREXTENSION][SHADOW] WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_ox.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Second-voice ABSTENTION veto (t_848eb1c4): the duelist declined to
    # endorse the entry and was unsure of its own shrug. Same would-block
    # accrual pattern; the duelist's own conf — the key of this gate, absent
    # from every other log line — rides the reason string, and the marker in
    # gate_results joins to the duel JSONL by ts/coin.
    _av = gate_output["results"].get("abstention_veto") or {}
    if _av.get("shadow_would_block"):
        logger.warning(
            f"[gate][ABSTENTION-VETO][SHADOW] WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_av.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Quiet broad-tape gate (2026-09-10, WATCHLIST §B.17): a quiet
    # broad tape — trail24h vol/|drift| pair below the sweep thresholds —
    # says the tape is inactive; on the 09-05/06/07 bleed the whole book
    # bled into exactly this regime. MULTI-VARIANT (2026-09-11): the `btc`
    # variant is the original proxy; the `alt` variant reads the alt-basket
    # index (the tape actually traded). Same would-block pattern;
    # `shadow_reasons` carries the per-variant join keys (`quiet_tape[alt]
    # (…)` / `quiet_tape[btc] (…)`).
    _qt = gate_output["results"].get("quiet_tape") or {}
    if _qt.get("shadow_would_block"):
        _qt_reasons = _qt.get("shadow_reasons") or [_qt.get("reason")]
        if _qt.get("pass"):
            _qt_suffix = "NOT blocking (shadow mode)"
        else:
            _qt_suffix = ("shadow variant(s) would ALSO block — the entry is "
                          "already blocked by a live variant (see gate reasons)")
        logger.warning(
            f"[gate][SHADOW] quiet_tape WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): "
            f"{'; '.join(str(x) for x in _qt_reasons)} — "
            f"{_qt_suffix}")
    # OR-vs-AND merge accrual (2026-09-11): the entry is NOT blocked by
    # quiet_tape (merge="and") while ≥1 LIVE variant would have blocked
    # alone — the OR merge would have vetoed this entry. Logged on every
    # such decision (executed or blocked-by-other-gate) so the released
    # cohort accrues against the ledger: join by coin/side/ts + the
    # quiet_tape[btc] / quiet_tape[alt] join keys in `released_reasons`.
    # The raw per-variant reads ride in gate_results (Trade result JSON)
    # for every decision, quiet or loud.
    if _qt.get("released_by_merge"):
        _rel = _qt.get("released_reasons") or []
        _rel_txt = "; ".join(str(x) for x in _rel) if _rel else "(no reason)"
        logger.warning(
            f"[gate][ACC] quiet_tape[{_qt.get('merge', 'and')}] RELEASED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): "
            f"{_rel_txt} — an OR merge would have BLOCKED")

    # Quiet-tape MOMENTUM-RELEASE accrual (2026-10-06, WATCHLIST §B.17):
    # the broad tape read quiet (block) but the COIN's own trail24h read is
    # loud in the called direction. Shadow mode logs the counterfactual so
    # released-vs-saved prices out-of-sample against the same 24h-forward
    # join the daily report already runs; live mode releases the entry and
    # logs the release. Join key: `quiet_tape_momentum` in gate_results.
    _mom = _qt.get("momentum") or {}
    if _mom.get("fires"):
        _mr = _mom.get("reads") or {}
        _mt = _mom.get("thresholds") or {}
        _mom_txt = (f"coin trail24h aligned drift {_mr.get('aligned_drift', 0):+.2f}% "
                    f"vs bar {_mt.get('aligned_drift_pct', 0):.2f}% OR vol "
                    f"{_mr.get('vol', 0):.2f}% vs bar {_mt.get('coin_vol_pct', 0):.2f}%")
        if _mom.get("live"):
            logger.warning(
                f"[gate][ACC] quiet_tape_momentum RELEASED "
                f"{analysis['coin']} {trade_side.upper()} "
                f"(conf {analysis['confidence']:.2f}, composite "
                f"{analysis.get('composite_score', 0):.1f}): {_mom_txt} — "
                f"quiet_tape block overridden by the momentum-release clause")
        else:
            logger.warning(
                f"[gate][SHADOW] quiet_tape_momentum WOULD HAVE RELEASED "
                f"{analysis['coin']} {trade_side.upper()} "
                f"(conf {analysis['confidence']:.2f}, composite "
                f"{analysis.get('composite_score', 0):.1f}): {_mom_txt} — "
                f"NOT releasing (shadow-only); the entry stays blocked by "
                f"quiet_tape")

    # TimesFM mirror-leg shadow accruals: the timesfm-alone per-forecaster
    # counterfactuals (the AND leg is the forecast_agreement_veto line
    # below). mismatch is shadow-CAPABLE since the 2026-12-13 scan #13 owner
    # ruling. tail_trigger is shadow-CAPABLE (C.9 promotion 2026-09-17). While
    # a leg's config keeps shadow_mode true (or absent) these accrual lines are
    # the counterfactual; once armed live it blocks via gate_results instead
    # and this line goes quiet for it. The anchored strings below
    # ('timesfm_mismatch WOULD HAVE BLOCKED' / 'timesfm_tail_trigger WOULD HAVE
    # BLOCKED') are the counterfactual join keys.
    _cm2 = gate_output["results"].get("timesfm_mismatch") or {}
    if _cm2.get("shadow_would_block"):
        logger.warning(f"[gate][SHADOW] timesfm_mismatch WOULD HAVE BLOCKED {analysis['coin']} {trade_side.upper()} (conf {analysis['confidence']:.2f}, composite {analysis.get('composite_score', 0):.1f}): {_cm2.get('reason')} — NOT blocking (shadow-only)")
    _ct2 = gate_output["results"].get("timesfm_tail_trigger") or {}
    if _ct2.get("shadow_would_block"):
        logger.warning(f"[gate][SHADOW] timesfm_tail_trigger WOULD HAVE BLOCKED {analysis['coin']} {trade_side.upper()} (conf {analysis['confidence']:.2f}, composite {analysis.get('composite_score', 0):.1f}): {_ct2.get('reason')} — NOT blocking (shadow-only)")

    # Duelist veto shadow: the A/B duelist EXPLICITLY vetoed (or took the
    # opposite side on) this directional entry. The gate structurally passes;
    # this is the would-block marker (the marker also rides along in
    # gate_results → the Trade result line → ledger joinable).
    _dv = gate_output["results"].get("duelist_veto") or {}
    if _dv.get("shadow_would_block"):
        _dl_model = ((analysis.get("duelist_at_entry") or {}).get("model") or "?")
        logger.warning(
            f"[gate][SHADOW] duelist_veto WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(duelist {_dl_model} said "
            f"{((analysis.get('duelist_at_entry') or {}).get('verdict') or '?').upper()}"
            f"; conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_dv.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Forecast-agreement veto shadow: BOTH zero-shot forecasters (chronos AND
    # timesfm) show an adverse quantile tail past their own thresholds. The
    # 2026-09-02 two-model sweep picked this AND shape over either model
    # alone (most split-half-robust cell, vetoes fewer entries than the
    # chronos-alone X2.5 rule for equal savings). Shadow marker only until
    # shadow_mode is flipped.
    _fav = gate_output["results"].get("forecast_agreement_veto") or {}
    if _fav.get("shadow_would_block"):
        logger.warning(
            f"[gate][SHADOW] forecast_agreement_veto WOULD HAVE BLOCKED "
            f"{analysis['coin']} {trade_side.upper()} "
            f"(conf {analysis['confidence']:.2f}, composite "
            f"{analysis.get('composite_score', 0):.1f}): {_fav.get('reason')} — "
            f"NOT blocking (shadow mode)")

    # Divergent-sizing shadow accrual (WATCHLIST §C.16 follow-up, owner go
    # 2026-10-07): the divergence flag's surviving value is as a RISK marker,
    # not a gate — divergent-executed entries showed mean early adverse
    # excursion -2.91% vs -1.17% non-divergent (n=3 vs 40, accrual-only).
    # The gate-lever cohort died (blocked cohort net-negative); a sizing
    # haircut has the opposite asymmetry (shrinks the knife, never forfeits
    # a winner). This logs the would-be haircut WITHOUT applying it: the
    # executed trade keeps its full size. Re-judge bar: at n>=15
    # divergent-executed, re-run scratch/_c16_pullweight.py; the haircut
    # becomes decision-ready only if the mean-adverse split holds >=1.5x.
    # Config `divergent_sizing_shadow.enabled` (default False) — accrual
    # line only, never touches trade_notional.
    try:
        _dss = config.get("divergent_sizing_shadow", {}) or {}
        if bool(_dss.get("enabled", False)):
            _mr_res = gate_output["results"].get("market_regime") or {}
            _dv = _mr_res.get("divergence") or {}
            if _dv.get("coin_vs_btc_diverged"):
                _half = float(_dss.get("haircut", 0.5))
                _tn = float(trade_notional or 0.0)
                if _tn > 0:
                    logger.warning(
                        f"[gate][SHADOW] divergent_sizing WOULD HAVE HALVED "
                        f"{analysis['coin']} {trade_side.upper()} "
                        f"(btc={_dv.get('btc_regime')} coin={_dv.get('coin_regime')} "
                        f"conf {analysis['confidence']:.2f}): notional "
                        f"${_tn:.2f} -> ${_tn * _half:.2f} — NOT applying "
                        f"(shadow-only)")
    except Exception as _dss_e:  # accrual must never break the execution path
        logger.debug(f"[executor] divergent_sizing shadow accrual failed: {_dss_e}")

    # Favorable-tail shadow accrual (WATCHLIST §C.21, owner go 2026-10-08):
    # the size-up counterpart of the divergent haircut. The 2026-10-07 week
    # survey (scratch/eval/expert_week/score_upsize.py, n=580 side-matched
    # anchors) found the PER-MODEL favorable tail marks opportunity: top
    # decile of max q90[:6] (long) / -min q10[:6] (short) realized +0.6..1.2pp
    # mean end-return and 52-66% win vs +0.10pp / 46% baseline — chronos and
    # timesfm strongest, the re-centered mixture DILUTES the tilt. Caveat:
    # one chop week, n=58/decile, rank-corr only ~0.05 (a threshold signal,
    # not a dial). This logs the per-model fav-score on every executed entry
    # WITHOUT touching size; re-judge bar in the watchlist (n>=40 entries,
    # across both chop and trend regimes, tilt must survive before any
    # 1.5x nudge is proposed — never 2x on this evidence class).
    # Config `fav_tail_shadow.enabled` (default False).
    try:
        _fts = config.get("fav_tail_shadow", {}) or {}
        if bool(_fts.get("enabled", False)):
            from hermes_trader.agents.expert_select import peek_expert_select
            _esig = peek_expert_select(analysis["coin"])
            if _esig is not None:
                _K = 6
                _long = str(trade_side).lower() == "long"
                _src = (_esig.candidate_q90_pct if _long
                        else _esig.candidate_q10_pct)
                _parts = []
                _hot = []
                for _m, _path in sorted(_src.items()):
                    if not _path:
                        continue
                    _w = _path[:_K]
                    _fav = max(_w) if _long else -min(_w)
                    _parts.append(f"{_m}={_fav:+.2f}")
                    if _fav >= float(_fts.get("threshold_pp", 4.0)):
                        _hot.append(_m)
                if _parts:
                    logger.warning(
                        f"[gate][ACC] fav_tail {analysis['coin']} "
                        f"{trade_side.upper()} fav6pp[{','.join(_parts)}] "
                        f"conf {analysis['confidence']:.2f} "
                        f"hot={','.join(_hot) if _hot else '-'} "
                        f"(accrual-only, size NOT changed)")
    except Exception as _fts_e:  # accrual must never break the execution path
        logger.debug(f"[executor] fav_tail shadow accrual failed: {_fts_e}")

    # Counter-regime rescue accrual: the marker was computed after every gate
    # and the lane policy, so other_gates=pass is true by construction.  This
    # logging helper is read-only and cannot turn the live block into an admit.
    _log_counter_regime_shadow_admissions(
        analysis, trade_side, gate_output, config,
        str(getattr(ctx, "primary_model", "") or ""))

    if gate_output["blocked"]:
        # ── Capital-rotation (Phase-1 lever) — SHADOW by default ─────────────
        # Phase-1 finding: 94% of missed movers die at the 300% cap / max_concurrent
        # (book full), not at the signal. When a strong fresh candidate is blocked
        # PURELY by capital, evaluate whether it should displace the weakest stale
        # non-winner. shadow_mode logs the decision WITHOUT acting so we validate
        # the ranking on live data before it ever moves real money. Fully wrapped:
        # a rotation bug can never break the (already-blocked) execution path.
        try:
            _rot = config.get("capital_rotation", {}) or {}
            if bool(_rot.get("enabled", False)):
                from hermes_trader.agents.rotation import decide_rotation
                _now_ms = time.time() * 1000
                _trade_ts = memory.latest_trade_ts_by_coin(50)
                _opos = []
                for _p in (state.get("asset_positions") or []):
                    _pp = _p.get("position", {}) or {}
                    _c = _pp.get("coin")
                    if not _c:
                        continue
                    _opos.append({
                        "coin": _c,
                        "roe_pct": float(_pp.get("returnOnEquity", 0) or 0) * 100,
                        "age_minutes": (_now_ms - _trade_ts.get(_c, _now_ms)) / 60000.0,
                    })
                _d = decide_rotation(
                    candidate_coin=analysis["coin"],
                    candidate_composite=float(analysis.get("composite_score", 0) or 0),
                    blocked_reasons=gate_output["block_reasons"],
                    open_positions=_opos,
                    min_candidate_composite=float(_rot.get("min_candidate_composite", 40.0)),
                    min_hold_minutes=float(_rot.get("min_hold_minutes", 30.0)),
                    protect_winner_roe_pct=float(_rot.get("protect_winner_roe_pct", 3.0)),
                )
                if _d.should_rotate and not _rotation_retry:
                    if bool(_rot.get("shadow_mode", True)):
                        logger.warning(f"[rotation][SHADOW] {_d.reason} "
                                       f"(would execute if rotation goes live)")
                    else:
                        # LIVE: close the weakest non-winner to free capital, then
                        # retry THIS candidate once. The retry re-reads account state
                        # (sees the freed margin/slot) and goes through every risk
                        # gate again — rotation only relieves the capital constraint,
                        # it never bypasses a real veto. _rotation_retry=True blocks a
                        # second rotation so this can't loop.
                        logger.warning(f"[rotation][LIVE] {_d.reason} — closing {_d.evict_coin}")
                        _cr = close_position_market(_d.evict_coin, "rotation_evict")
                        if not _close_result_unconfirmed(_cr):
                            logger.warning(f"[rotation][LIVE] evicted {_d.evict_coin} "
                                           f"(rl {_cr.get('realized_pnl_pct')}%) → retrying {analysis['coin']}")
                            return maybe_execute(analysis, _rotation_retry=True)
                        logger.warning(f"[rotation][LIVE] evict {_d.evict_coin} failed/unconfirmed "
                                       f"({_cr.get('error') or _cr.get('noop')}) — no rotation")
        except Exception as _e:
            logger.warning(f"[rotation] eval failed (non-fatal): {_e}")

        # Don't write blocked attempts to memory._trades — the cooldown gate
        # keys off the most recent trade-by-coin and would self-perpetuate.
        # Visibility comes from the `execute` event in the session log.
        coin = analysis.get("coin") or "unknown"
        side = analysis.get("side", "long") or "long"
        result = {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "blocked_by": gate_output["block_reasons"],
            "gate_results": gate_output["results"],
        }
        _attach_chronos_to_result(result, coin, side)
        _attach_chronos3_to_result(result, coin, side, config)
        _attach_timesfm_to_result(result, coin, side)
        _attach_tirex_to_result(result, coin, side)
        _attach_tirex2_to_result(result, coin, side)
        _attach_timestral_to_result(result, coin, side)
        _attach_expert_select_to_result(result, coin, side)
        return result

    if shadow_mode:
        _side = analysis.get("side", "long") or "long"
        _res = {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": "shadow_mode_would_execute",
            "gate_results": gate_output["results"],
            "size_usd": trade_notional,
        }
        _attach_chronos_to_result(_res, coin, _side)
        _attach_chronos3_to_result(_res, coin, _side, config)
        _attach_timesfm_to_result(_res, coin, _side)
        _attach_tirex_to_result(_res, coin, _side)
        _attach_tirex2_to_result(_res, coin, _side)
        _attach_timestral_to_result(_res, coin, _side)
        _attach_expert_select_to_result(_res, coin, _side)
        return _res

    if not os.environ.get("HYPERLIQUID_PRIVATE_KEY"):
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": "private_key_missing",
        }

    is_buy = trade_side == "long"

    # Fetch live mid if legacy sizing did not already need it for ATR sizing.
    mid_price = _finite_float(mid_price)
    if mid_price is None or mid_price <= 0:
        mid_price = _finite_float(get_hl_price(coin))
        if mid_price is None or mid_price <= 0:
            return {"executed": False, "mode": mode, "analysis_id": analysis["id"],
                    "reason": f"invalid_price_for_{coin}"}

    position_notional = trade_notional

    atr = _finite_float(atr)
    if atr is None or atr <= 0:
        try:
            atr = _finite_float(get_hl_atr("4h", 14, coin))
        except Exception:
            atr = None
        if atr is None or atr <= 0:
            try:
                atr = _finite_float(get_hl_atr("4h", 14, coin))
            except Exception:
                atr = None
        if atr is None or atr <= 0:
            return {
                "executed": False, "mode": mode, "analysis_id": analysis["id"],
                "reason": f"no_atr_no_stop ({coin}: insufficient candle history to size a stop)",
            }

    # Bracket multipliers for THIS entry are resolved once, above (pre-sizing), and are
    # the only values used by the liq bound, the sizing, the ledger snapshot, the backup
    # SL and the TP scale-out below.

    # Reject bracket geometry that would collapse onto the entry before any
    # exchange side effect. The backup SL uses the DSL basis in some regimes;
    # only validate its ATR price when that basis is actually selected.
    try:
        _tp_scale_fraction = _tp_scale_fraction_setting(config)
    except ValueError as exc:
        logger.warning(f"[executor] {coin}: refusing entry — {exc}")
        return {
            "executed": False, "mode": mode,
            "analysis_id": analysis["id"],
            "reason": f"invalid_tp_scale_fraction ({exc})",
        }

    if atr > 0:
        try:
            if _sl_basis_eff == "atr":
                bracket_price(mid_price, atr, _sl_mult_plan, is_buy, "sl")
            if 0.0 < _tp_scale_fraction <= 1.0:
                bracket_price(mid_price, atr, _tp_mult, is_buy, "tp")
        except (TypeError, ValueError) as exc:
            logger.warning(f"[executor] {coin}: refusing entry — "
                           f"invalid bracket geometry: {exc}")
            return {
                "executed": False, "mode": mode,
                "analysis_id": analysis["id"],
                "reason": f"invalid_bracket_geometry ({exc})",
            }

    requested_size = size_in_coin
    set_leverage(coin, leverage)
    order_res = place_hl_order(is_buy, size_in_coin, mid_price, coin)

    if not order_res.get("ok"):
        return {
            "executed": False, "mode": mode, "analysis_id": analysis["id"],
            "reason": f"order_failed: {order_res.get('error', 'unknown')}",
            "gate_results": gate_output["results"],
        }

    arrival_mid = _finite_float(mid_price) or 0.0
    filled_px = _finite_float(order_res.get("avg_px"))
    filled_size = _finite_float(order_res.get("total_sz"))
    size_mismatch = (filled_size is not None
                     and not _same_fill_size(filled_size, requested_size))
    if (filled_px is None or filled_size is None
            or filled_px <= 0 or filled_size <= 0 or size_mismatch):
        # Every incomplete/zero fill shape is ambiguous: the exchange may have
        # filled, so reconcile through the confirmed reduce-only flatten helper.
        # A bare ok-without-details is never booked as a successful entry.
        no_detail = order_res.get("avg_px") is None and order_res.get("total_sz") is None
        reason = ("fill_size_mismatch" if size_mismatch
                  else "no_fill" if no_detail else "invalid_fill")
        try:
            flatten = flatten_exchange_position(coin)
        except Exception as exc:
            flatten = {"ok": False, "error": str(exc)}
        logger.critical(f"[executor] {coin}: {reason} fill details "
                        f"(avg_px={order_res.get('avg_px')!r}, "
                        f"total_sz={order_res.get('total_sz')!r}); flatten ok={flatten.get('ok')}")
        return {
            "executed": False, "mode": mode, "analysis_id": analysis["id"],
            "reason": f"{reason} (incomplete fill details); flatten ok={flatten.get('ok')}",
            "gate_results": gate_output["results"],
            "flatten": flatten,
            "position_still_open": not flatten.get("ok"),
        }
    entry_px = filled_px
    size_in_coin = filled_size
    position_notional = abs(size_in_coin) * entry_px

    # Register the position with the DSL tracker; it re-evaluates the exit
    # floor on every scan tick (loss protection -> profit locking).
    # None/absent -> {} (the entry gate above refuses every other non-dict, so
    # select_exit_params always gets a mapping — no post-order AttributeError).
    dsl_config = config.get("dsl_exit", {}) or {}
    # Regime-aware exits: scalp (base) in chop/down to bank fast; trend-ride params
    # when regime=='up' to ride rippers. detect_regime is cached (TTL) and already
    # computed by the market_regime gate in this same execute flow — no extra fetch.
    _regime = "neutral"
    try:
        from hermes_trader.agents.market_regime import detect_regime
        _regime = detect_regime(analysis["coin"])
    except Exception as _re_e:
        logger.debug(f"[executor] regime lookup failed (non-fatal): {_re_e}")
    _ex_protect, _ex_retrace, _tiers_raw, _ex_label = select_exit_params(
        dsl_config, _regime, entry_class=analysis.get("_entry_class"),
        # t_c7f30f96: `side` is only read by scope="aligned" (direction-matched
        # riding). Passing it here is what makes that gate reachable at all — the
        # helper default (None) deliberately fails safe to scalp.
        side=trade_side)
    # phase2_tiers is optional in config; when present it OVERRIDES the class
    # default ladder so profit-locking tightness is tunable without code edits.
    _tiers = [RetraceTier(**t) for t in _tiers_raw] if _tiers_raw else None
    _atr_cfg = dsl_config.get("atr_stop", {}) or {}
    _noise_cfg = dsl_config.get("noise_band", {}) or {}
    logger.info(f"[executor] exit policy = {_ex_label} (regime={_regime}) "
                f"protect={_ex_protect} retrace={_ex_retrace}")
    try:
        _stale_min_pos = int(dsl_config.get("stale_flat_min_positions", 3) or 0)
    except (TypeError, ValueError, OverflowError):
        # Fail open to the dataclass default (matches _policy_from_config's
        # malformed-config fallback); must never raise after the order is placed.
        _stale_min_pos = ExitPolicy.stale_flat_min_positions
    policy = ExitPolicy(
        max_loss_pct=dsl_config.get("max_loss_pct", 2.5),
        max_loss_roe_pct=dsl_config.get("max_loss_roe_pct", 50.0),
        protect_pct=_ex_protect,
        retrace_threshold=_ex_retrace,
        hard_timeout_minutes=dsl_config.get("hard_timeout_minutes", 180.0),
        breakeven_trigger_pct=dsl_config.get("breakeven_trigger_pct", 0.0),
        breakeven_lock_pct=dsl_config.get("breakeven_lock_pct", 0.0),
        atr_stop_enabled=bool(_atr_cfg.get("enabled", False)),
        atr_stop_mult=float(_atr_cfg.get("atr_mult", 1.5)),
        atr_stop_floor_pct=float(_atr_cfg.get("floor_pct", 1.0)),
        atr_stop_ceiling_pct=float(_atr_cfg.get("ceiling_pct", 4.0)),
        stale_flat_timeout_minutes=float(dsl_config.get("stale_flat_timeout_minutes", 0.0) or 0.0),
        stale_flat_min_positions=_stale_min_pos,
        stale_flat_deep_release=dict(dsl_config.get("stale_flat_deep_release", {}) or {}),
        consecutive_breaches_required=int(dsl_config.get("consecutive_breaches_required", 1) or 1),
        noise_band_enabled=bool(_noise_cfg.get("enabled", False)),
        noise_band_atr_mult=float(_noise_cfg.get("atr_mult", 1.0)),
        floor_exit_grace_sec=float(dsl_config.get("floor_exit_grace_sec", 0.0) or 0.0),
        phase2_tiers=_tiers if _tiers else ExitPolicy().phase2_tiers,
    )
    # ATR as % of entry — captured once here so the DSL stop width is stable
    # for the life of the trade (the atr_stop feature scales off this).
    entry_atr_pct = (atr / entry_px * 100) if entry_px > 0 else 0.0

    # Planned stop for the ledger snapshot (CA-12, t_fd8e13ed). Resolved through the
    # SAME decision function the placement uses further down (review F3/m7), so the
    # OPEN row can never record a basis/width that was not actually rested — the first
    # cut recorded the DSL pct even when the knob said 'atr'.
    # `_sl_mult_plan` / `_tp_mult` were resolved up at the pre-spend block (one place,
    # before the order is sent) — the ledger snapshot, the backup SL and the TP
    # scale-out below all consume those values, so the OPEN row can never record a
    # multiplier that was not actually priced at the exchange (t_c7f30f96, F3/m7).
    try:
        _sl_basis_plan, _sl_pct_plan = backup_sl_planned_pct(
            config, policy, leverage, atr, entry_px, _sl_mult_plan)
    except Exception as _pe:
        logger.warning(f"[executor] planned SL pct unresolved (ledger field only): {_pe}")
        _sl_basis_plan, _sl_pct_plan = _sl_basis_eff, None

    _entry_ts = int(time.time() * 1000)
    memory.record_trade({
        "id": str(uuid.uuid4()),
        "analysis_id": analysis["id"],
        "coin": coin,
        "side": trade_side,
        "entry_px": entry_px,
        "size_usd": position_notional,
        "order_id": order_res.get("order_id"),
        "executed_at": _entry_ts,
    })

    # Defer the OPEN-row write until TP is placed. On the backup-SL fail-closed
    # path, `before_fail_closed` calls this with tp_placed=False so the CLOSE
    # booking still has its OPEN row; normal entries record the ACTUAL TP result.
    open_recorded = {"value": False}

    def _write_open(tp_placed_value):
        if open_recorded["value"]:
            return
        try:
            _sl_mult = _sl_mult_plan   # resolved once above; never raises here
            record_open(
                coin=coin,
                side=trade_side,
                entry_px=entry_px,
                notional_usd=round(position_notional, 4),
                order_id=order_res.get("order_id"),
                leverage=leverage,
                analysis_id=analysis.get("id"),
                perception_id=analysis.get("perception_id"),
                config_snapshot=build_open_config_snapshot(
                    _regime, _ex_label, _sl_mult, _tp_mult,
                    lane=str(analysis.get("_lane_tag") or "") or None,
                    path=open_path_markers(analysis),
                    llm_confidence=analysis.get("confidence"),
                    seat_confidence=analysis.get("_seat_confidence"),
                    sl_basis=_sl_basis_plan,
                    sl_stop_pct=_sl_pct_plan,
                    tp_scale_fraction=_tp_scale_fraction,
                    tp_placed=tp_placed_value),
            )
        except Exception as _le:
            logger.debug(f"[executor] ledger record_open failed (non-fatal): {_le}")
        open_recorded["value"] = True

    # Entry-context snapshot for the forward signal backtest: record WHEN we opened
    # and WHAT the free signals said at entry (cache-only — no network on the hot
    # path) plus the enforcement decision. The matching close pulls this so each
    # outcome row carries (entry_time, signals_at_entry) — the join the backtest
    # needs and that the outcome store previously lacked.
    try:
        from hermes_trader.agents.shadow_signals import gather_shadow_signals
        _entry_sig = gather_shadow_signals(coin, trade_side,
                                           config.get("shadow_signals") or {}, allow_fetch=False)
        # Execution-quality capture: arrival mid vs actual fill = real entry
        # slippage (the # the backtests don't model). Signed as adverse cost bps
        # (long paying above mid / short selling below = positive cost).
        _arr_mid = arrival_mid
        _fill = filled_px
        _slip_bps = None
        if _arr_mid > 0 and _fill > 0:
            raw = (_fill - _arr_mid) / _arr_mid * 1e4
            _slip_bps = round(raw if trade_side == "long" else -raw, 1)
        # Funding carry: capture the latest hourly funding rate at entry (one call;
        # entries are rare so this isn't the rate-sensitive scan path). Realized
        # funding cost is estimated at close from rate × hold_hrs × notional × side.
        _funding_hr = None
        try:
            from hermes_trader.client.hl_client import fetch_funding_history
            _fh = fetch_funding_history(coin, int(time.time() * 1000) - 86_400_000)
            if _fh:
                _r = float(_fh[-1].get("fundingRate", 0) or 0)
                _funding_hr = _r if _r == _r else None  # NaN guard
        except Exception:
            _funding_hr = None
        memory.record_entry_context(coin, trade_side, {
            "entry_time": _entry_ts,
            "arrival_mid": _arr_mid,
            "entry_fill": _fill,
            "entry_slip_bps": _slip_bps,
            "funding_rate_hr": _funding_hr,
            "regime": _regime,          # market_regime at entry (already computed above)
            "signals": _entry_sig,
            "enforcement": ({"veto": _enf.veto, "veto_reason": _enf.veto_reason,
                             "boost": _enf.boost, "boost_reason": _enf.boost_reason}
                            if _enf is not None else {}),
            "override_bar": override_composite,
            "forced_override": analysis.get("verdict") == "LONG"
                               and "[structural override]" in (analysis.get("reasoning") or ""),
            # A/B duelist: the second model's verdict on the SAME prompt, so the
            # close row can score it on this exact trade. None when disabled.
            "duelist": analysis.get("duelist_at_entry"),
            # Decision voice (Clef-family): its verdict + trap/close_now scalars
            # at entry, so the close row can price the dv counterfactuals on
            # this exact trade (clef-gate scope Change 1 — the whitelist must
            # carry trap/close_now or they never reach here).
            "decision_voice": analysis.get("decision_voice_at_entry"),
            # Join key back to the perception (+ the duel log row that holds
            # both models' full reasoning for this trade).
            "perception_id": analysis.get("perception_id"),
        })
    except Exception as _ec_e:
        logger.debug(f"[executor] entry-context capture failed (non-fatal): {_ec_e}")

    # Backup exchange stop-loss bracket — fires server-side (instantly, between our
    # 60s DSL checks) to cap the gap-throughs the DSL loop misses. DSL is still the
    # primary/normal exit; this is the fast safety net.
    # CA-12 (t_fd8e13ed): the LEVEL is now the DSL's own effective stop, not 1.5x ATR,
    # so the exchange and the loop enforce ONE number instead of two. The ATR bracket
    # sat inside the configured 5% stop and fired first: 21 of 22 Nov exchange_close
    # fills were at spot -3.59%..-4.71% (-$59.92) on trades the DSL would have kept.
    # CA-02 (t_a2fe0a02): two placement failures now FLATTEN the entry (fail closed)
    # instead of logging and proceeding with loop-only protection.
    # Placement no longer needs `atr > 0` — the DSL level is ATR-free, so a candle
    # gap can no longer leave a fresh position with no server-side stop.
    sl_atr_mult = _sl_mult_plan   # same value the snapshot recorded (t_c7f30f96)
    sl_missing = False
    sl_info: Dict[str, Any] = {"sl_px": 0.0, "sl_pct": 0.0, "sl_basis": "none"}
    if size_in_coin > 0:
        sl_info = place_backup_stop(
            coin=coin, is_buy=is_buy, size_in_coin=size_in_coin, entry_px=entry_px,
            atr=atr, sl_atr_mult=sl_atr_mult, policy=policy, leverage=leverage,
            entry_atr_pct=entry_atr_pct, basis=_sl_basis_eff,
            before_fail_closed=lambda: _write_open(False))
        if sl_info.get("ok"):
            logger.info(f"[executor] Placed backup SL at {sl_info['sl_px']} "
                        f"({sl_info['sl_basis']} {float(sl_info['sl_pct']):.2f}% spot, {leverage}x)")
        elif sl_info.get("auto_closed"):
            # Fail-closed path, CONFIRMED. The flatten booked the ledger CLOSE and the
            # book is clear, so there is nothing left for a TP bracket or the DSL loop
            # to inherit. The CRITICAL (with the reason) is logged once, inside
            # place_backup_stop.
            return {
                "executed": False, "mode": mode,
                "analysis_id": analysis["id"],
                "order_id": order_res.get("order_id"),
                "reason": (f"auto_closed_no_server_stop ({coin}: backup SL failed twice; "
                           f"position flattened)"),
                "gate_results": gate_output["results"],
                "size_usd": position_notional,
                "entry_px": entry_px,
                "sl_missing": True,
                "auto_closed": True,
                "position_still_open": False,
                "sl_basis": sl_info.get("sl_basis"),
                "sl_stop_pct": round(float(sl_info.get("sl_pct") or 0.0), 4),
            }
        else:
            # Review F1/F2: the book is NOT provably clear — the flatten was rejected
            # twice, or returned ok:True with a still-open noop
            # ('no_fill_position_still_open'), or no stop level was resolvable at all.
            # Treat the position as LIVE: mark it un-stopped (the CRITICAL is logged
            # once, inside place_backup_stop) and FALL THROUGH, so the TP bracket and
            # above all the DSL loop registration still happen. The early return that
            # used to live here skipped both, i.e. it disarmed the only remaining
            # protection while telling the operator the entry had been flattened.
            sl_missing = True

    # Take-profit scale-out — after backup SL, so a confirmed fail-closed flatten
    # returns before any TP is placed. The OPEN row is written afterward with the
    # ACTUAL TP result (or False when TP is disabled/skipped/unconfirmed).
    tp_scale_fraction = _tp_scale_fraction
    tp_placed = False
    if (not sl_info.get("position_still_open")
            and atr > 0 and size_in_coin > 0
            and 0 < tp_scale_fraction <= 1.0):
        try:
            tp_px_trig = bracket_price(entry_px, atr, _tp_mult, is_buy, "tp")
        except ValueError as exc:
            logger.critical(f"[executor] {coin}: TP bracket unusable at fill "
                            f"{entry_px} ({exc}); skipping TP, SL/DSL remain armed")
        else:
            tp_size = size_in_coin * tp_scale_fraction
            try:
                tp_res = place_hl_trigger_order(is_buy, tp_size, tp_px_trig, "tp", coin)
            except Exception as exc:
                logger.critical(f"[executor] {coin}: TP scale-out raised: {exc}; not placed")
            else:
                # The producer reconciles filled size to the requested size;
                # this consumer must still require an explicit valid outcome.
                # The producer sends and validates the coin-precision size.
                # Recompute that same requested size for a filled consumer
                # result instead of comparing against an unrounded fraction.
                requested_size = tp_size
                if isinstance(tp_res, dict) and "total_sz" in tp_res:
                    try:
                        _, sz_dec, _ = get_coin_index(coin)
                        requested_size = f"{tp_size:.{sz_dec}f}"
                    except Exception:
                        # A failed precision lookup must not turn into an
                        # unconfirmed success: retain the raw size and let the
                        # strict confirmation predicate fail closed.
                        requested_size = tp_size
                tp_placed = _trigger_order_confirmed(tp_res, requested_size)
                if tp_placed:
                    logger.info(f"[executor] Placed TP scale-out {tp_scale_fraction:.0%} "
                                f"at {tp_px_trig} ({_tp_mult}x ATR)")
                else:
                    error_detail = (tp_res.get("error") if isinstance(tp_res, dict)
                                    else tp_res)
                    logger.error(f"[executor] TP scale-out FAILED for {coin}: "
                                 f"{error_detail}")
    _write_open(tp_placed)

    # Ledger/memory stop level = what we ACTUALLY rested on the exchange (CA-12), so
    # the ledger can be audited against the real trigger. If nothing was rested (the
    # fail-closed flatten could not confirm a clear book, or no level was resolvable)
    # record the loop-side DSL stop — never a price that does not exist on the
    # exchange, which is what the old 1.5x-ATR fallback wrote (review C8/mislabel).
    final_sl = float(sl_info.get("sl_px") or 0.0)
    if final_sl <= 0:
        final_sl = stop_px

    # Register DSL tracking AFTER we know the server-side levels.
    register_position(coin, trade_side, entry_px, policy=policy, leverage=leverage,
                      entry_atr_pct=entry_atr_pct)
    logger.info(f"[executor] Registered DSL exit for {coin} {trade_side} @ {entry_px} ({leverage}x)")

    result = {
        "executed": True, "mode": mode,
        "analysis_id": analysis["id"],
        "order_id": order_res.get("order_id"),
        "gate_results": gate_output["results"],
        "size_usd": position_notional,
        "entry_px": entry_px,
        "stop_px": final_sl,
        "tp_px": tp_px,
        "dsl_registered": True,
        "sl_missing": sl_missing,
        # Review F2: True when a stop could not be rested AND the emergency flatten did
        # not confirm the book is clear — the entry is live with loop-only protection.
        # `auto_closed` rides both result shapes so callers never have to guess which
        # key set they are holding.
        "position_still_open": bool(sl_info.get("position_still_open")),
        "auto_closed": False,
        # CA-12 (t_fd8e13ed): what basis priced the resting exchange stop, and how wide
        # that stop is in spot % — the audit trail the 2026-11 exit study was missing
        # (it had to infer the trigger level from the ATR knob).
        "sl_basis": sl_info.get("sl_basis"),
        "sl_stop_pct": round(float(sl_info.get("sl_pct") or 0.0), 4),
    }
    _attach_chronos_to_result(result, coin, trade_side)
    _attach_chronos3_to_result(result, coin, trade_side, config)
    _attach_timesfm_to_result(result, coin, trade_side)
    _attach_tirex_to_result(result, coin, trade_side)
    _attach_tirex2_to_result(result, coin, trade_side)
    _attach_timestral_to_result(result, coin, trade_side)
    _attach_expert_select_to_result(result, coin, trade_side)
    return result


def monitor_exits(mids: Dict[str, float]) -> List[Dict[str, Any]]:
    """Check all DSL-tracked positions and return those that should be closed.

    `side` is the long/short of the actual position; `phase` is the DSL phase
    (phase1/phase2/timeout). `leveraged_pct` ≈ spot move × leverage and matches
    what Hyperliquid's UI shows on the user's margin.
    """
    exits = check_all_positions(mids)
    return [
        {
            "coin": v.coin,
            "side": v.position_side,
            "phase": v.phase,
            "leverage": v.leverage,
            "reason": v.reason,
            "unrealized_pct": v.unrealized_pct,
            "leveraged_pct": v.unrealized_pct * v.leverage,
        }
        for v in exits
    ]


def fast_exit_pass(
    candle_interval: str = "1m",
    candle_count: int = 3,
) -> List[Dict[str, Any]]:
    """Lighter-cadence DSL exit check for the (few) HELD positions only.

    The main-loop monitor pass samples once per full scan cycle (~3min+ under
    load), so an intrabar spike that round-trips inside one candle can be
    missed entirely by the mid-only peak (GRASS 2026-08-26: spiked +1.37%,
    sampled peak +0.73%, phase-2 never armed, timed out at a loss). This pass
    is run from a dedicated ~15s daemon thread while a position is open:

      1. Ratchet each held tracker's PEAK from a fresh 1m candle's high/low
         (not just the sampled mid) — a wick can no longer be missed.
      2. Run the full DSL floor check on a fresh mid.

    Returns verdicts shaped exactly like `monitor_exits`, so the caller
    (trading_loop) closes via the SAME idempotent `close_position_market` path.
    Only active (held) trackers are touched, so the steady-state cost is
    `#open_positions` fresh 1m-candle + mid fetches per interval — negligible.
    Never raises: a transient fetch failure just skips that coin this tick.
    """
    from hermes_trader.agents import dsl_exit
    trackers = list(dsl_exit._active_positions.values())
    if not trackers:
        return []

    mids: Dict[str, float] = {}
    highs: Dict[str, List[float]] = {t.coin: [] for t in trackers}
    lows: Dict[str, List[float]] = {t.coin: [] for t in trackers}

    for tr in trackers:
        try:
            # Fresh mid for the floor check + also a candidate peak extreme.
            # The mid is the live current print — always post-entry — so it is
            # unconditionally ratchetable.
            mid = get_hl_price(tr.coin)
            if mid > 0:
                mids[tr.coin] = mid
                highs[tr.coin].append(mid)
                lows[tr.coin].append(mid)
            # Fresh 1m candle extremes for the peak ratchet. fresh=True
            # bypasses the read-side TTL so the still-forming candle is seen
            # every tick (the point of the tighter cadence).
            #
            # CRITICAL (two-part): only ratchet from a candle if it opened AT
            # OR AFTER the fill. A candle that opened *before* the fill —
            # including the entry candle still forming around the fill — has a
            # high/low that mixes the PRE-FILL spike (the very move the order
            # was chasing) with post-fill action. Ratcheting the peak off it
            # arms the breakeven / phase-2 floor on a wick the position never
            # owned, and a pull back to entry closes the trade in <60s.
            #
            #   * 2026-09-03 JUP/ARB fix: dropped candles that CLOSED before
            #     entry (`c.t + interval_ms <= entry_ms`). Correct, but the
            #     ENTRY CANDLE itself (opened a few seconds pre-fill, still
            #     forming) survived that filter — its high was the pre-fill
            #     spike. SOPH 09-07 18:08 (held 12s) and 09-08 03:51 (held
            #     24s) both died to exactly that: the first daemon tick
            #     ratcheted peak to the entry candle's high, the 0.7% breakeven
            #     lock armed, mark < floor -> floor_breach at ~entry while price
            #     then ran +3.7–11.5% spot.
            #   * 2026-09-08 peak-seed fix: exclude ANY candle whose OPEN is
            #     pre-fill (`c.t < entry_ms`). On the entry candle the only
            #     clean post-entry peak candidate is the live MID (appended
            #     above); the candle's own high/low is withheld until a
            #     post-entry candle (opened >= entry) exists to ratchet from.
            #     `c.t < entry_ms` is strictly stricter than the old
            #     `c.t + interval_ms <= entry_ms`, so it subsumes the JUP/ARB
            #     pre-entry filter and additionally drops the contaminated
            #     entry candle.
            candles = fetch_hl_candles(tr.coin, candle_interval, candle_count, fresh=True)
            entry_ms = tr.entry_time * 1000
            for c in candles:
                if c.t < entry_ms:
                    # Opened before the fill — pre-fill price action (the
                    # chased spike) the position can't give back. The live mid
                    # is the clean seed for the peak on this candle.
                    continue
                highs[tr.coin].append(float(c.h))
                lows[tr.coin].append(float(c.l))
        except Exception as e:
            logger.warning(f"[dsl-fast] {tr.coin}: peak/mid fetch failed ({e}); skipping this tick")

    if not mids:
        return []

    for coin, h_list in highs.items():
        lo_list = lows.get(coin) or []
        hi = max(h_list) if h_list else None
        lo = min(lo_list) if lo_list else None
        tr = dsl_exit._active_positions.get(f"{coin}_long") or dsl_exit._active_positions.get(f"{coin}_short")
        if tr is not None:
            tr.ratchet_peak(hi, lo)

    exits = check_all_positions(mids)
    return [
        {
            "coin": v.coin,
            "side": v.position_side,
            "phase": v.phase,
            "leverage": v.leverage,
            "reason": v.reason,
            "unrealized_pct": v.unrealized_pct,
            "leveraged_pct": v.unrealized_pct * v.leverage,
        }
        for v in exits
    ]


def _ai_close_slot_defer_check(coin: str) -> Optional[Dict[str, Any]]:
    """Decide whether an LLM CLOSE verdict for `coin` falls OUTSIDE the LLM's
    slot-pressure jurisdiction. Returns None when the close should proceed
    untouched (guard off, no tracker, position armed, or book contended).

    Mirrors the code-level stale-flat timeout's own contention condition
    (dsl_exit.stale_flat_min_positions): the timeout deliberately does NOT cut
    never-armed drifters when the book is below the contention floor, because
    the "free the slot" rationale is false there. The LLM gets the same limit.
    Config lives in .agent-config.json under `ai_close_slot_defer`:
      enabled (default True), shadow_mode (default True = log only).
    Fail-safe: any read failure or missing tracker -> None (close proceeds).
    """
    try:
        cfg = read_agent_config().get("ai_close_slot_defer") or {}
    except Exception:
        return None
    if not bool(cfg.get("enabled", True)):
        return None
    try:
        from hermes_trader.agents import dsl_exit
        with dsl_exit._registry_lock:
            trackers = [t for t in dsl_exit._active_positions.values()
                        if t.coin == coin]
            used = len(dsl_exit._active_positions)
        if not trackers:
            return None  # no tracker (flat / not booked) — close no-ops anyway
        cap = int(read_agent_config().get("max_concurrent", 5) or 5)
        dsl_cfg = read_agent_config().get("dsl_exit") or {}
        raw_floor = dsl_cfg.get("stale_flat_min_positions", None)
        if raw_floor is None:
            # Scaled contention floor (owner call 2026-10-18): the shipped
            # default 3 was calibrated when max_concurrent was 5 — i.e. 60%
            # of slots in use = a contended book. The ratio, not the number,
            # is the load-bearing choice: cap 5 -> 3 (byte-identical to the
            # old default), cap 8 -> 5. An EXPLICIT stale_flat_min_positions
            # still overrides verbatim (it also pins the deterministic
            # stale-flat timeout's floor — that side is untouched by this
            # scaling, which only applies to the guard's default).
            floor = max(1, int(round(cap * 0.6)))
        else:
            floor = int(raw_floor or 0)
        if used >= floor:
            return None  # contended book — LLM close is legitimate
        # NEVER-ARMED test: peak profit below protect_pct for every tracker
        # on this coin. Uses mark_peak_px (best SAMPLED mark), not peak_px:
        # peak_px is wick-ratcheted from candle extremes, but the phase-2
        # floor only ever arms in check() on a sampled mark. CHIP 2026-10-06:
        # a wick ratcheted peak_px to exactly protect (1.0%) while the best
        # mark was +0.77% — the floor had never armed, yet the old peak_px
        # test read "armed" and let an LLM stale-close through.
        worst: Optional[Dict[str, Any]] = None
        for t in trackers:
            pol = t.policy
            mark_peak = getattr(t, "mark_peak_px", t.peak_px)
            if t.is_long():
                peak_pct = (mark_peak - t.entry_px) / t.entry_px * 100
            else:
                peak_pct = (t.entry_px - mark_peak) / t.entry_px * 100
            if peak_pct >= pol.protect_pct:
                return None  # armed at least once — LLM jurisdiction stands
            if worst is None or peak_pct < worst["peak_pct"]:
                worst = {"peak_pct": peak_pct, "protect_pct": pol.protect_pct}
        assert worst is not None
        # ── Trend-release escape (B.37-A, 2026-10-07) ─────────────────
        # "Never armed" tests PEAK profit, not direction of travel: a flat
        # drifter and a steady bleeder read identically. ADA 2026-10-06 hit
        # the guard's registered die-trigger — 97 DEFERRED lines while the
        # LLM insisted CLOSE at -0.9% -> -4.0%, and the only deterministic
        # exit left was the -5% exchange stop (-$1.36 vs ~-$0.30 early cut).
        # n=36 replay (scratch/_b37_cf_replay_1007.py): releasing LLM
        # jurisdiction once the mark is deeply negative beats pure defer at
        # every depth -1.5..-3.0 (net -12.0..-14.1 vs -15.1); -2.0 chosen
        # as plateau midpoint. Config: ai_close_slot_defer.trend_release
        # {enabled, depth_pct}; depth_pct<=0 or missing = clause inert
        # (byte-identical to pre-change guard).
        rel_cfg = cfg.get("trend_release") or {}
        if bool(rel_cfg.get("enabled", False)):
            _depth = float(rel_cfg.get("depth_pct", 0.0) or 0.0)
            if _depth > 0:
                for t in trackers:
                    _mark = getattr(t, "last_mark_px", None)
                    if _mark is None:
                        continue  # no fresh mark — fail-safe: guard stands
                    _upct = t._unrealized_pct(_mark)
                    if _upct <= -_depth:
                        logger.info(
                            f"[route_verdict] {coin}: ai_close TREND-RELEASED "
                            f"(never armed but unrealized {_upct:+.2f}% <= "
                            f"-{_depth:.2f}% spot) — deep bleeder, LLM "
                            f"jurisdiction restored."
                        )
                        return None
        return {
            "shadow": bool(cfg.get("shadow_mode", True)),
            "used": used, "cap": cap, "floor": floor,
            "peak_pct": worst["peak_pct"], "protect_pct": worst["protect_pct"],
            "verb": ("closing anyway (shadow)" if cfg.get("shadow_mode", True)
                     else "deferring to"),
            "reason": (f"ai_close_slot_defer: slots {used}/{cap} < floor {floor}, "
                       f"never armed (mark peak {worst['peak_pct']:+.2f}% < "
                       f"protect {worst['protect_pct']:.2f}%)"),
        }
    except Exception as exc:  # fail-safe: never block a close on guard bugs
        logger.warning(f"[route_verdict] ai_close slot-defer check failed "
                       f"for {coin}: {exc} — closing")
        return None


def route_verdict(analysis: Dict[str, Any], *, execute_fn=None, close_fn=None) -> Dict[str, Any]:
    """Route an analysis to the right action based on its verdict.

    Pure routing logic with the side-effecting functions injected, so EVERY
    verdict path is unit-testable. This exists because the dropped-CLOSE bug
    hid inside the trading loop's inline `if verdict in (...)` — orchestration
    that couldn't be tested. Now the loop calls this and just logs the result.

    Returns {"action": <str>, "verdict": <str>, "result": <dict|None>}:
      - LONG / SHORT  → action="execute", result = execute_fn(analysis)
      - CLOSE         → action="close",   result = close_fn(coin)
      - PASS          → action="none" (structural-override hints may still route it)
      - VETO          → action="none" (systemone seat trap-rejection — override hints NEVER apply)
      - anything else → action="unknown" (logged loudly; never silently dropped)
    """
    execute_fn = execute_fn or maybe_execute
    close_fn = close_fn or close_position_market
    verdict = (analysis.get("verdict") or "").upper()
    coin = analysis.get("coin")

    # ── Decision-voice close voice (B.50, t_af6dfa45) ──────────────────
    # The DV observer answers close_now on every scan of a HELD coin; when
    # the seat's model profile close_veto block arms mode "live" and the accrual
    # conditions pass (held, close_now >= threshold, grace elapsed, dsl
    # tracker verified), research attaches a dv_close_fire spec here. It
    # executes as a synthetic CLOSE through the SAME AI-CLOSE path, tagged
    # close_source "dv" — the ledger exit type is "dv_close" (_exit_type
    # splits the reason prefix).
    # The slot-pressure jurisdiction guard APPLIES to dv closes as well as
    # primary ai_close (owner call 2026-10-18). Oct-17 pricing: of the five
    # dv first-fires, four happened on books of 5-6 positions — contention
    # passes, they close unimpeded; only a thin-book never-armed veto is
    # deferred, and trend_release restores jurisdiction once the mark is
    # <= -depth_pct (the deferred population is shallow noise on an
    # uncontended book, exactly the B.35 pathology the guard exists for).
    # First-fire semantics survive: deferral is re-checked every scan, so
    # the dv voice fires at its first *permitted* veto, not the last.
    _dvf = analysis.get("dv_close_fire")
    if isinstance(_dvf, dict) and _dvf and coin and verdict != "CLOSE":
        _reason = (
            f"dv_close: close_now {float(_dvf.get('close_now', 0)):.2f} >= "
            f"{float(_dvf.get('threshold', 0)):.2f}, age {_dvf.get('age', 'n/a')}, "
            f"spot {_dvf.get('spot', 'n/a')}, peak {_dvf.get('peak', 'n/a')}, "
            f"entry {_dvf.get('entry', 'n/a')}, mark {_dvf.get('mark', 'n/a')} "
            f"(model {_dvf.get('model', '?')})"
        )
        _dv_defer = _ai_close_slot_defer_check(str(coin))
        if _dv_defer is not None:
            _mode = "WOULD-HAVE-DEFERRED" if _dv_defer["shadow"] else "DEFERRED"
            logger.warning(
                f"[route_verdict] {coin}: dv_close {_mode} "
                f"(slots {_dv_defer['used']}/{_dv_defer['cap']} in use < floor "
                f"{_dv_defer['floor']}, never armed: mark peak "
                f"{_dv_defer['peak_pct']:+.2f}% < protect "
                f"{_dv_defer['protect_pct']:.2f}%) — deterministic exits keep "
                f"ownership. DV: {_reason[:160]}"
            )
            if not _dv_defer["shadow"]:
                return {"action": "none", "verdict": "CLOSE", "result": None,
                        "close_source": "dv",
                        "deferred_reason": _dv_defer["reason"]}
        logger.warning(
            f"[route_verdict] {coin}: dv_close FIRE — decision-voice close "
            f"voice overrides '{verdict or '?'}' verdict: {_reason}")
        return {"action": "close", "verdict": "CLOSE", "close_source": "dv",
                "result": close_fn(str(coin), _reason)}

    if verdict in ("LONG", "SHORT"):
        _res = execute_fn(analysis)
        if isinstance(_res, dict):
            _attach_llm_context_to_result(_res, analysis)
        return {"action": "execute", "verdict": verdict, "result": _res}
    if verdict == "CLOSE":
        _reason = f"ai_close: {str(analysis.get('reasoning') or '')[:200]}"
        # ── Slot-pressure jurisdiction guard (2026-10-05, scan #5) ──────
        # The LLM's ai_close cohort cost ~$3.06 vs letting the deterministic
        # stale-flat clock run (n=15 replay, WATCHLIST §B.35 follow-up): every
        # dead-bag cut in the window fired at 1-of-5 slots where the "free the
        # capital" rationale is provably false, and 0/625 prompt-log responses
        # engaged with the book-slots fact the prompt already carries. The
        # code-level stale-flat timeout ALREADY defers below its contention
        # floor (stale_flat_min_positions, 2026-07-11); this gives the LLM the
        # same jurisdiction limit: a CLOSE for a NEVER-ARMED position (peak
        # profit < protect_pct — the same test the timeout uses) on an
        # UNCONTENDED book is deferred to the deterministic machinery
        # (max_loss / floor / hard_timeout). Armed positions and contended
        # books close exactly as before.
        # SHADOW MODE (default, house convention): log WOULD-HAVE-DEFERRED
        # loudly and close anyway — accrues the counterfactual until the
        # operator flips shadow_mode to false in .agent-config.json.
        _defer = _ai_close_slot_defer_check(coin) if coin else None
        if _defer is not None:
            _mode = "WOULD-HAVE-DEFERRED" if _defer["shadow"] else "DEFERRED"
            logger.warning(
                f"[route_verdict] {coin}: ai_close {_mode} "
                f"(slots {_defer['used']}/{_defer['cap']} in use < contention "
                f"floor {_defer['floor']}, never armed: mark peak "
                f"{_defer['peak_pct']:+.2f}% < protect {_defer['protect_pct']:.2f}%)"
                f" — {_defer['verb']} deterministic exits keep ownership. "
                f"LLM reasoning: {_reason[:160]}"
            )
            if not _defer["shadow"]:
                return {"action": "none", "verdict": verdict, "result": None,
                        "deferred_reason": _defer["reason"]}
        return {"action": "close", "verdict": verdict, "result": close_fn(coin, _reason)}
    if verdict in ("PASS", "VETO"):
        # PASS = neutral abstention; VETO = active trap-rejection from the
        # systemone seat (decision_voice.py — the chat path has no VETO
        # token, retired 2026-10-19). Both are no-action here, but the
        # structural-override HINT routing below applies to PASS ONLY — a
        # whale/composite/breakout force-execute can never upgrade a VETO.
        # maybe_execute carries its own guard for direct callers (server
        # /execute, MCP).
        # A hedging AI PASS can still carry a structural-override HINT: a whale
        # accumulation signal, or a strong slow-burn composite. maybe_execute
        # owns the real override decision and all gates, but it's only ever
        # reached via this router — so route only PASS verdicts whose force path
        # is actually enabled. A disabled force path should be a true no-op, not
        # an executor round-trip that looks like a missed trade in the logs.
        _rv_cfg = read_agent_config()
        _bar = float(_rv_cfg.get("force_execute_composite", 40))
        has_whale = (
            bool(analysis.get("whale_signal"))
            and bool(_rv_cfg.get("whale_force_execute", False))
        )
        slow_burn_hint = (
            bool(_rv_cfg.get("composite_force_execute", False))
            and float(analysis.get("composite_score", 0) or 0) >= _bar
            and int(analysis.get("slow_burn_count", 0) or 0)
            >= int(_rv_cfg.get("force_execute_slow_burn_count", 2))
        )
        breakout_hint = (
            bool(_rv_cfg.get("breakout_force_execute", False))
            and
            bool(analysis.get("volume_spike_fired"))
            and (bool(analysis.get("breakout_fired"))
                 or bool(analysis.get("uptrend_momentum_fired")))
            and (int(analysis.get("slow_burn_count", 0) or 0) >= 1
                 or float(analysis.get("composite_score", 0) or 0) >= _bar)
        )
        # Composite hint: route a TA-confirmed composite>=bar PASS to maybe_execute
        # so its (gated) composite_force_execute path can upgrade it. No-ops cleanly
        # in maybe_execute when the flag is off, so this is safe either way.
        composite_hint = (
            bool(_rv_cfg.get("composite_force_execute", False))
            and float(analysis.get("composite_score", 0) or 0) >= _bar
        )
        sidestep_hint = (
            bool(_rv_cfg.get("ta_sidestep_force_execute", False))
            and (
                float(analysis.get("composite_score", 0) or 0) >= _bar
                or bool(analysis.get("momentum_burst_fired"))
                or int(analysis.get("slow_burn_count", 0) or 0) >=
                int(_rv_cfg.get("ta_sidestep_min_slow_burn_count", 1) or 1)
            )
        )
        if verdict == "PASS" and (has_whale or slow_burn_hint or breakout_hint
                                  or composite_hint or sidestep_hint):
            _res = execute_fn(analysis)
            if isinstance(_res, dict):
                _attach_llm_context_to_result(_res, analysis)
            return {"action": "execute", "verdict": "PASS", "result": _res}
        # PASS/VETO have no implied direction; show median forecast with
        # alignment for both sides.
        try:
            from hermes_trader.agents.chronos_signal import get_chronos_signal_sync
            c = coin or "unknown"
            sig = get_chronos_signal_sync(c, "long")
            m = sig.median_pct if sig.median_pct is not None else None
            _res = {
                "action": "none", "verdict": verdict, "result": None,
                "chronos_median_pct": round(m * 10) / 10 if m is not None else None,
                "chronos_aligned_if_long": bool(m is not None and m > 0),
                "chronos_aligned_if_short": bool(m is not None and m < 0),
            }
            if sig.error:
                _res["chronos_error"] = sig.error
        except Exception as e:
            _res = {
                "action": "none", "verdict": verdict, "result": None,
                "chronos_median_pct": None,
                "chronos_aligned_if_long": None,
                "chronos_aligned_if_short": None,
                "chronos_error": str(e),
            }
        # Chronos-3 shadow read, same PASS shape (version-tagged 3.x signal).
        # Separate attach so a chronos-3 outage can never blank the chronos-2
        # fields above. Disabled => error field only.
        _attach_chronos3_to_result(_res, coin or "unknown", "long")
        # TimesFM-3 shadow read, same PASS shape (direction-agnostic: one
        # median + both-side alignment flags — two calls would return
        # identical medians). Separate try/except so a timesfm outage can
        # never blank the chronos fields above. Disabled => error field only.
        try:
            from hermes_trader.agents.timesfm_signal import get_timesfm_signal_sync
            tsig = get_timesfm_signal_sync(coin or "unknown", "long")
            tm = tsig.median_pct if tsig.median_pct is not None else None
            _res["timesfm_median_pct"] = round(tm * 10) / 10 if tm is not None else None
            _res["timesfm_aligned_if_long"] = bool(tm is not None and tm > 0)
            _res["timesfm_aligned_if_short"] = bool(tm is not None and tm < 0)
            if tsig.error:
                _res["timesfm_error"] = tsig.error
        except Exception as e:
            _res["timesfm_median_pct"] = None
            _res["timesfm_aligned_if_long"] = None
            _res["timesfm_aligned_if_short"] = None
            _res["timesfm_error"] = str(e)
        # TiRex 1.1 shadow read, same PASS shape (direction-agnostic: one
        # median + both-side alignment flags). Separate try/except so a tirex
        # outage can never blank the chronos/timesfm fields above. Disabled
        # => error field only.
        try:
            from hermes_trader.agents.tirex_signal import get_tirex_signal_sync
            x_sig = get_tirex_signal_sync(coin or "unknown", "long")
            xm = x_sig.median_pct if x_sig.median_pct is not None else None
            _res["tirex_median_pct"] = round(xm * 10) / 10 if xm is not None else None
            _res["tirex_aligned_if_long"] = bool(xm is not None and xm > 0)
            _res["tirex_aligned_if_short"] = bool(xm is not None and xm < 0)
            if x_sig.error:
                _res["tirex_error"] = x_sig.error
        except Exception as e:
            _res["tirex_median_pct"] = None
            _res["tirex_aligned_if_long"] = None
            _res["tirex_aligned_if_short"] = None
            _res["tirex_error"] = str(e)
        # TiRex-2 shadow read, same PASS shape (direction-agnostic: one
        # median + both-side alignment flags). Separate try/except so a
        # tirex2 outage can never blank the chronos/timesfm/tirex fields
        # above. Disabled => error field only.
        try:
            from hermes_trader.agents.tirex2_signal import get_tirex2_signal_sync
            _x2sig = get_tirex2_signal_sync(coin or "unknown", "long")
            _x2m = _x2sig.median_pct if _x2sig.median_pct is not None else None
            _res["tirex2_median_pct"] = round(_x2m * 10) / 10 if _x2m is not None else None
            _res["tirex2_aligned_if_long"] = bool(_x2m is not None and _x2m > 0)
            _res["tirex2_aligned_if_short"] = bool(_x2m is not None and _x2m < 0)
            if _x2sig.error:
                _res["tirex2_error"] = _x2sig.error
        except Exception as e:
            _res["tirex2_median_pct"] = None
            _res["tirex2_aligned_if_long"] = None
            _res["tirex2_aligned_if_short"] = None
            _res["tirex2_error"] = str(e)
        # Timestral shadow read, same PASS shape (direction-agnostic: one
        # median + both-side alignment flags). Separate try/except so a
        # timestral outage can never blank the chronos/timesfm/tirex fields
        # above. Disabled => error field only.
        try:
            from hermes_trader.agents.timestral_signal import get_timestral_signal_sync
            _msig = get_timestral_signal_sync(coin or "unknown", "long")
            mm = _msig.median_pct if _msig.median_pct is not None else None
            _res["timestral_median_pct"] = round(mm * 10) / 10 if mm is not None else None
            _res["timestral_aligned_if_long"] = bool(mm is not None and mm > 0)
            _res["timestral_aligned_if_short"] = bool(mm is not None and mm < 0)
            if _msig.error:
                _res["timestral_error"] = _msig.error
        except Exception as e:
            _res["timestral_median_pct"] = None
            _res["timestral_aligned_if_long"] = None
            _res["timestral_aligned_if_short"] = None
            _res["timestral_error"] = str(e)
        # MoiraiAgent expert-selection shadow, same PASS shape as chronos/
        # timesfm (direction-agnostic: one re-centered-mixture median + both-
        # side alignment flags — the selection is side-independent, so one
        # cached read, never two). Cache-only; a cold entry is a no-op None
        # field set. Separate try/except so a selection outage can never
        # blank the chronos/timesfm fields above.
        try:
            from hermes_trader.agents.expert_select import peek_expert_select
            esig = peek_expert_select(coin or "unknown")
            em = esig.median_pct if (esig and esig.median_pct is not None) else None
            _res["expert_median_pct"] = round(em * 10) / 10 if em is not None else None
            _res["expert_aligned_if_long"] = bool(em is not None and em > 0)
            _res["expert_aligned_if_short"] = bool(em is not None and em < 0)
            _res["expert_selected_model"] = esig.selected_model if esig else None
            if esig and esig.error:
                _res["expert_error"] = esig.error
        except Exception as e:
            _res["expert_median_pct"] = None
            _res["expert_aligned_if_long"] = None
            _res["expert_aligned_if_short"] = None
            _res["expert_selected_model"] = None
            _res["expert_error"] = str(e)
        # The LLM's own conviction next to the forecast, so a no-action
        # PASS/VETO line shows what the model believed (not just why the
        # router abstained). Same field as the execute paths attach.
        _attach_llm_context_to_result(_res, analysis)
        return _res
    # Should be unreachable (parse_verdict normalizes to one of the above),
    # but never silently drop — surface it so a new verdict can't go unhandled.
    logger.warning(f"[router] unhandled verdict {verdict!r} for {coin} — treating as no-op")
    return {"action": "unknown", "verdict": verdict, "result": None}


def _late_chase_corroboration(analysis: Dict[str, Any], config: Dict[str, Any],
                              side: str) -> Tuple[Optional[int], tuple, tuple]:
    """Count independent signals corroborating a late-trend-chase entry.

    Returns (n, names, shadow_names): n is the count of ALIGNED independent
    signals that COUNT toward the bar in [0, 3] (clamped to the available
    signals), or None when the dynamic-bar feature is disabled
    (`late_chase_dynamic_per_signal_drop` <= 0) — the gate
    then behaves exactly as before (fixed bar, and no signal fetches at all).

    Signals (independent pipelines, NOT the LLM's own confidence):
      chronos_aligned — get_chronos_signal_sync median sign agrees with side
                        (300s cache: a silent hit in steady state) AND clears
                        the model's own confidence floor (deadband below).
      timesfm_aligned — get_timesfm_signal_sync median sign agrees with side
                        (300s cache), same deadband requirement. COUNTED only when
                        `late_chase_timesfm_vote` is true; while the flag is
                        off an aligned read instead logs a
                        [COUNTERFACTUAL] line so the additive vote accrues a
                        sample before it can move the live bar (the
                        2026-09-02 two-model sweep backed the additive vote,
                        but the marginal release cohort was +10.24 with a
                        weak second split-half — shadow first). When counted,
                        it lowers the bar by its OWN knob
                        `late_chase_timesfm_drop` (a separate, weaker value —
                        default 0.0 = inert), NOT the shared
                        `late_chase_dynamic_per_signal_drop`. The 2026-09-04
                        grid replay found tf 0.03 releases only the
                        both-aligned conf-0.78 rung (+$3.18) while the shared
                        0.10 over-releases (falls to +$1.68); the weaker
                        separate knob is what makes the AND shape binding.

    Deadband (2026-09-14, REZ −$20.08 max_loss): a vote additionally requires
    |median_pct| >= min_conf_ratio x spread_pct — the SAME confidence floor the
    signal module uses to render its log flag. Before this, the gate tested raw
    median sign while the log read `NEUTRAL (ratio 0.17 < 0.25)`: a forecast the
    system itself declares "no opinion" (median inside its own p10-p90 band)
    still dropped the bar 0.90 → 0.81 and admitted a composite-0 entry. A
    NEUTRAL read now casts NO vote (fail-closed, like missing/counter-direction).
    Floor is hot-read from chronos_signal.min_conf_ratio / timesfm_signal.min_conf_ratio
    (default 0.25; explicit 0 disables the deadband = old sign-only behavior).

    A signal only votes when it is exactly True; missing/None/error/
    counter-direction counts as 0. Failures never raise (fail-closed: fewer
    votes, never a false allow).
    """
    gate = config.get("runner_entry_gate") or {}
    drop = float(gate.get("late_chase_dynamic_per_signal_drop", 0.0))
    if drop <= 0:
        return (None, (), ())

    def _clears_deadband(sig, cfg: Dict[str, Any], label: str) -> bool:
        """True when the signal's median is OUTSIDE its own uncertainty band.

        Mirrors chronos_signal/timesfm_signal `_format_signal_log`: below the
        floor that module logs NEUTRAL, so a vote here must not contradict it.
        Fail-closed: missing median/spread or a garbage floor config means no
        vote (except explicit 0 = deadband disabled, per resolve_min_conf_ratio).
        """
        try:
            floor = _chronos_resolve_min_conf_ratio(cfg)
            med = getattr(sig, "median_pct", None)
            spread = getattr(sig, "spread_pct", None)
            if med is None or not spread:
                return False
            ratio = abs(med) / spread
            if ratio < floor:
                logger.info(
                    f"[executor] late-chase corroboration: {label} vote "
                    f"suppressed — NEUTRAL (ratio {ratio:.2f} < {floor:.2f}); "
                    "no-opinion read must not lower the bar")
                return False
            return True
        except Exception as e:  # never let the deadband check raise
            logger.debug(f"[executor] late-chase corroboration: {label} "
                         f"deadband check failed (treating as no vote): {e}")
            return False

    names: list = []
    # Chronos alignment — median sign vs side AND outside its own band; None
    # median, error, or a NEUTRAL (in-the-band) read = no vote.
    try:
        sig = get_chronos_signal_sync(analysis.get("coin") or "unknown", side)
        m = sig.median_pct if sig.median_pct is not None else None
        if not sig.error and m is not None:
            aligned = (m > 0) if side == "long" else (m < 0)
            if aligned and _clears_deadband(
                    sig, config.get("chronos_signal") or {}, "chronos"):
                names.append("chronos_aligned")
    except Exception as e:
        logger.debug(f"[executor] late-chase corroboration: chronos read failed "
                     f"(non-fatal): {e}")
    # TimesFM-3 alignment — median sign vs side AND outside its own band.
    # Counted into the bar only when `late_chase_timesfm_vote` is true; while
    # the flag is off an aligned read lands in shadow_names so the caller can
    # log the would-rescue counterfactual (sample accrual; the live bar is
    # byte-identical either way). The deadband applies to BOTH paths — a
    # NEUTRAL tf read neither votes nor accrues a rescue sample.
    shadow_names: list = []
    vote_target = names if bool(gate.get("late_chase_timesfm_vote", False)) else shadow_names
    if (config.get("timesfm_signal") or {}).get("enabled", False):
        try:
            from hermes_trader.agents.timesfm_signal import get_timesfm_signal_sync
            tsig = get_timesfm_signal_sync(analysis.get("coin") or "unknown", side)
            tm = tsig.median_pct if tsig.median_pct is not None else None
            if not tsig.error and tm is not None:
                aligned = (tm > 0) if side == "long" else (tm < 0)
                if aligned and _clears_deadband(
                        tsig, config.get("timesfm_signal") or {}, "timesfm"):
                    vote_target.append("timesfm_aligned")
        except Exception as e:
            logger.debug(f"[executor] late-chase corroboration: timesfm read failed "
                         f"(non-fatal): {e}")
    return (len(names), tuple(names), tuple(shadow_names))


def _sidestep_bearish_block_reason(analysis: Dict[str, Any], config: Dict[str, Any]) -> str:
    """Block a PASS->LONG sidestep that is actually a BEARISH impulse.

    The sidestep upgrades an AI PASS to LONG when the composite/burst setup
    clears, but the composite triggers (pctMoveSpike, volumeSpike, shockDay,
    momentumBurst) are MAGNITUDE-based (`abs(move)`), so a violent SELLOFF — a
    big red candle on huge volume — fires them just as hard as a breakout and
    produces a high composite. With no direction check the sidestep buys the
    falling knife (upstream 51bc23b, xyz:SMSN 2026-06-29: bought the open of a
    big red breakdown bar, -9.3% ROE). The short runner gate already requires
    `downtrend`; this restores the symmetric requirement for the long sidestep.

    Bearish impulse = downtrend momentum fired AND uptrend did not, OR the 24h
    move is clearly negative (<= sidestep_bearish_move_pct) with no uptrend.
    Explicit uptrend momentum always wins (a real upside setup). Reads
    `daily_move_pct` off the analysis dict (perception attaches it); a missing
    value degrades the 24h-move clause to a no-op, leaving the downtrend clause
    as the guaranteed protection. Flag-gated (sidestep_require_bullish,
    default true), hot-read, reversible. Returns a reason to block, or "" to
    allow. Analysis-only — no network in the execute hot path.
    """
    gate = config.get("runner_entry_gate") or {}
    if not bool(gate.get("sidestep_require_bullish", True)):
        return ""
    if bool(analysis.get("uptrend_momentum_fired")):
        return ""  # explicit bullish momentum — a real upside setup, allow
    downtrend = bool(analysis.get("downtrend_momentum_fired"))
    move_pct = analysis.get("daily_move_pct")
    try:
        move_pct = None if move_pct is None else float(move_pct)
    except (TypeError, ValueError):
        move_pct = None
    try:
        min_neg = float(gate.get("sidestep_bearish_move_pct", -3.0))
    except (TypeError, ValueError):
        min_neg = -3.0
    bearish_move = move_pct is not None and move_pct <= min_neg
    if downtrend or bearish_move:
        why = ("downtrend momentum fired" if downtrend
               else f"24h move {move_pct:+.1f}% <= {min_neg:.1f}%")
        return (f"sidestep_bearish_blocked ({analysis.get('coin')}: {why}, "
                f"no uptrend — would buy a selloff, not a breakout)")
    return ""


def _late_chase_tape_read():
    """BTC trail24h tape read for the late-chase bypass tape sub-gate.

    Module-level indirection over market_regime.btc_tape_activity (the SAME
    cached 5m-candle read the quiet_tape gate consumes, 300s TTL) so tests
    can monkeypatch it exactly like get_chronos_signal_sync. Returns
    {"vol": %, "drift": %, "net6h": %|None, "btc1h": %|None,
    "drift_min12": %|None, "low4h_age_min": min|None} or None on a data gap.
    """
    from hermes_trader.agents.market_regime import btc_tape_activity
    try:
        return btc_tape_activity()
    except Exception:
        return None


def _tape_history_read():
    """Module-level indirection over market_regime.btc_tape_history (1h BTC
    close series for the state_admission tape-state stamp; 300s TTL cached).
    Tests monkeypatch it like _late_chase_tape_read. None on a data gap ->
    the stamp degrades to no-history (log-only, never a verdict)."""
    from hermes_trader.agents.market_regime import btc_tape_history
    try:
        return btc_tape_history()
    except Exception:
        return None


def _coin_tape_age_read(coin: str) -> Optional[float]:
    """Module-level indirection for the tape-age SHORT quality bar.

    Calls risk_gates.coin_tape_age_read (zero-weight marketd candles_range +
    chase_shadow.coin_features) so tests monkeypatch it like the tape reads.
    None on data gap / thin history / non-finite; never raises into the gate.
    """
    try:
        return coin_tape_age_read(coin)
    except Exception:
        return None


def _sd_finite(raw: Any) -> Optional[float]:
    """Config/tape scalar -> float, NON-FINITE values rejected as unusable.

    `float("inf")` and `"Infinity"`/`"1e999"` parse without error, every
    comparison against NaN/Infinity is False (or always true for `<=`), a
    huge int raises **OverflowError** which a bare `(TypeError, ValueError)`
    handler misses, and `json.loads` accepts bare NaN/Infinity tokens in a
    hand-edited config — so an unguarded cast either mis-arms a live veto or
    raises out of the runner gate (no per-gate try upstream). Same guard as
    `risk_gates._as_count`; one helper instead of a fourth recurrence.
    """
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val):
        return None
    return val


# The documented cell, identical to the shipped `short_tape_stale_depth_gate`.
# A PRESENT-BUT-MALFORMED config leg falls back HERE, not to inert: a typo in
# a live restrictive knob must never silently disable the veto (the arm it
# guards already fails closed on malformed config).
_SD_DEEP_PCT_DEFAULT = -8.0
_SD_NET6H_MAX_DEFAULT = -4.0
_SD_AGE_MIN_DEFAULT = 30.0


def _stale_depth_squeeze(tape: Any, block: Any) -> Optional[Tuple[float, float, float]]:
    """Is this tape-armed short admit already too late to be follow-through?

    Returns (drift, net6h, low_age_min) when all three legs of the cell hold
    — BTC trail-24h drift at or below `btc24_deep_pct` (deep), the 6h leg at
    or below `net6h_max_pct` (already realized), and the local 4h low at
    least `low_age_min_min` minutes old (the decline's front passed) — else
    None, which means no opinion and never a veto. The cell reads the FRONT
    of a decline, not the bounce: an aged local low plus a realized 6h leg
    says the tape has no fresh supply left to harvest, so what the arm would
    feed is the squeeze.

    Fail directions are asymmetric on purpose. A missing/non-finite TAPE
    scalar is a data gap: no opinion, never a veto and never an admit
    (mirrors the arm's own pinned fail-safe). A missing/malformed CONFIG leg
    is a typo in a restrictive knob: the documented cell above is used and a
    WARNING names it, so the veto cannot be silently disarmed. Nothing here
    can raise into the scan loop.

    Evidence (2026-11-21 cohort accounting, -63.3% WR): the nine 05:13-06:14
    knife entries sat at drift -8.4/-9.9, 6h leg -4.7/-5.5 and local-low age
    60-120 min; the seven profitable pre-dawn entries sat at age 0-10 min.
    Out of sample the same cell fires 4 times in 81 days and those trades
    netted -$1.08 (so it is cheap), and it spares both profitable deep-tape
    cohorts entirely (11-14: deep at fresh lows; 11-20: stale but never
    deeper than -7.1 drift). n=4 — unproven, so tri-state and log-heavy.
    """
    if not isinstance(tape, dict):
        return None
    if not isinstance(block, dict):
        block = {}
    deep = _sd_finite(block.get("btc24_deep_pct"))
    leg_max = _sd_finite(block.get("net6h_max_pct"))
    age_min = _sd_finite(block.get("low_age_min_min"))
    if deep is None or leg_max is None or age_min is None:
        logger.warning(
            "[gate][SHORT-TAPE-STRUCTURE][STALE-DEPTH] "
            "`short_tape_stale_depth_gate` is absent or malformed "
            f"(deep={block.get('btc24_deep_pct')!r} "
            f"leg={block.get('net6h_max_pct')!r} "
            f"age={block.get('low_age_min_min')!r}) — falling back to the "
            f"documented cell ({_SD_DEEP_PCT_DEFAULT:+.1f}% / "
            f"{_SD_NET6H_MAX_DEFAULT:+.1f}% / {_SD_AGE_MIN_DEFAULT:.0f} min); "
            "a bad value must not silently disarm a live veto")
        if deep is None:
            deep = _SD_DEEP_PCT_DEFAULT
        if leg_max is None:
            leg_max = _SD_NET6H_MAX_DEFAULT
        if age_min is None:
            age_min = _SD_AGE_MIN_DEFAULT
    drift = _sd_finite(tape.get("drift"))
    leg = _sd_finite(tape.get("net6h"))
    age = _sd_finite(tape.get("low4h_age_min"))
    if drift is None or leg is None or age is None:
        return None  # a data gap is no opinion: it may never veto
    if drift <= deep and leg <= leg_max and age >= age_min:
        return (drift, leg, age)
    return None


def _late_chase_tape_gate(gate: Dict[str, Any], coin: str, side: str,
                          conf: float, bar: float,
                          suppresses: bool) -> Tuple[bool, str]:
    """BTC-loudness meta-gate on the late-chase BYPASS (2026-09-13).

    Evidence (.hermes/specs/late-chase-btc-tape-gate.md): the shadow bypass
    cohort's P/L tracks BTC's tape — entries taken while BTC trail24h vol
    < 1.5% netted +$109 (n=81) while vol >= 1.5% netted −$80 (n=70), and the
    entire 09-10/09-11 drawdown (−$114, 12 max_loss stops) sat in the loud
    bucket; signed drift < −1% was −$25 vs +$30 above +1%. So the bypass is
    ALLOWED only when BTC is calm-or-not-falling:

        allow = vol < late_chase_tape_vol_max_pct AND drift > late_chase_tape_drift_min_pct

    (Opposite polarity to quiet_tape, which BLOCKS entries on a quiet tape —
    this gate consumes the raw read, not that verdict.)

    Only consulted when conf >= bar (a bypass candidate): with the master
    flag off it is never called and behavior is byte-identical. Deny
    suppresses the bypass even when `bypass_late_trend_chase: true` — the
    late-chase block reason then stands, exactly as a sub-bar conf. A data
    gap FAILS SAFE TO DENY for a live bypass (the extra evidence is missing;
    unlike quiet_tape's gap-passes rule, here absence of evidence is not a
    reason to release). Shadow mode never changes the outcome — it appends
    `TAPE=allow|deny|gap(...)` to the caller's log line so the accrual
    carries the verdict + raw reads for offline replay.

    Returns (allowed, tape_note) — tape_note is "" when the gate is off.
    """
    if not bool(gate.get("late_chase_tape_gate", False)):
        return True, ""
    vol_max = float(gate.get("late_chase_tape_vol_max_pct", 1.5))
    drift_min = float(gate.get("late_chase_tape_drift_min_pct", -1.0))
    tape = _late_chase_tape_read()
    if tape is None or tape.get("vol") is None or tape.get("drift") is None:
        note = f" TAPE=gap(fail-safe deny, allow-band vol<{vol_max:.2f}, drift>{drift_min:.2f})"
        if suppresses:
            logger.warning(
                f"[gate][TAPE] late_chase_bypass DENIED for {coin} "
                f"{side.upper()}: conf {conf:.2f} >= bar {bar:.2f} but no "
                f"BTC tape read — fail-safe deny (allow-band vol<{vol_max:.2f}, "
                f"drift>{drift_min:.2f})")
        return False, note
    vol, drift = float(tape["vol"]), float(tape["drift"])
    allow = vol < vol_max and drift > drift_min
    reads = f"vol {vol:.2f}%, drift {drift:+.2f}%"
    if allow:
        return True, f" TAPE=allow({reads})"
    note = (f" TAPE=deny({reads}, allow-band vol<{vol_max:.2f}, "
            f"drift>{drift_min:.2f})")
    if suppresses:
        logger.warning(
            f"[gate][TAPE] late_chase_bypass DENIED for {coin} "
            f"{side.upper()}: conf {conf:.2f} >= bar {bar:.2f} but BTC tape "
            f"{reads} outside allow-band (vol<{vol_max:.2f}, "
            f"drift>{drift_min:.2f}) — blocked")
    return False, note


def _late_chase_composite_gate(gate: Dict[str, Any], coin: str, side: str,
                               conf: float, bar: float, score: float,
                               suppresses: bool) -> Tuple[bool, str]:
    """Composite-score floor on the late-chase bypass (2026-09-14).

    Counterfactual evidence (scratch/_late_chase_composite_cf.py, shadow cohort
    09-05→09-13, n=582 scans / 148 executable): bypass admits with composite
    score == 0 netted −$77.97 (n=15, 5 max_loss stops) and were negative on
    EVERY day they traded, while composite > 0 netted +$74.74 (n=133). A
    zero-composite late-chase admit means NO trigger fired at all — no
    breakout, burst, mover, volume spike, slow burn: a bare LLM verdict
    against a bar lowered by one forecast vote (REZ 09-13 22:46, −$20.08).

    Semantics mirror `_late_chase_tape_gate`: consulted ONLY at bypass
    candidates (conf >= bar); floor <= 0 or absent ⇒ (True, "") with no
    behavior change (byte-identical to pre-feature). A deny suppresses even a
    LIVE bypass (the standard late-chase block reason then stands, byte-
    identical for parsers) and logs a loud [gate][COMPOSITE] DENIED line.
    Shadow accrual lines carry COMPOSITE=allow|deny so the cohort keeps its
    counterfactual record. Fail-safe: score is already `or 0` normalized by
    the caller; a missing composite reads as 0 = deny side when the floor is
    on (deliberate — the floor asks for positive evidence of setup).

    Returns (allowed, comp_note); comp_note is "" when the floor is off.
    """
    floor = float(gate.get("late_chase_bypass_min_composite", 0.0) or 0.0)
    if floor <= 0:
        return True, ""
    if score >= floor:
        return True, f" COMPOSITE=allow(score {score:.1f})"
    note = (f" COMPOSITE=deny(score {score:.1f} < floor {floor:.1f})")
    if suppresses:
        logger.warning(
            f"[gate][COMPOSITE] late_chase_bypass DENIED for {coin} "
            f"{side.upper()}: conf {conf:.2f} >= bar {bar:.2f} but composite "
            f"score {score:.1f} < floor {floor:.1f} — blocked")
    return False, note


def _late_chase_trigger_gate(gate: Dict[str, Any], coin: str, side: str,
                             conf: float, bar: float,
                             analysis: Dict[str, Any],
                             suppresses: bool) -> Tuple[bool, str]:
    """Fired-trigger evidence floor on the late-chase bypass (2026-10-27).

    B.49 ruling evidence (bypass-cohort survey, t_54d26fee, 2026-09-18→10-26,
    n=85 net −$13.49): the cohort splits cleanly on trigger evidence — the 31
    admits with ≥1 fired entry trigger (volume_spike / breakout /
    momentum_burst / daily_mover / whale) net −$0.23, the 54 with NONE fired
    net −$13.26 (the entire cohort loss; BABY 10-26 15:34 −$2.26 max_loss was
    a zero-trigger bypass admit). `bypass_late_chase_require_trigger: true`
    therefore denies the bypass to candidates with zero fired triggers; the
    standard late-chase block reason then stands (byte-identical for parsers).

    Semantics mirror `_late_chase_composite_gate`: consulted ONLY at bypass
    candidates (conf >= bar); knob off/absent ⇒ (True, "") with no behavior
    change (byte-identical to pre-feature). A deny suppresses even a LIVE
    bypass and logs a loud [gate][TRIGGER] DENIED line. Shadow accrual lines
    carry TRIGGER=allow|deny so the cohort keeps its counterfactual record.
    Fail-safe: a missing flag reads as not fired (deliberate — the floor asks
    for positive trigger evidence, same posture as the composite floor).
    Slow-burn does NOT count: it is structure, not a fired trigger (the
    survey's triggered/untriggered split keys on the five fire flags).
    """
    if not bool(gate.get("bypass_late_chase_require_trigger", False)):
        return True, ""
    fired = []
    if bool(analysis.get("volume_spike_fired")):
        fired.append("volspk")
    if bool(analysis.get("breakout_fired")):
        fired.append("breakout")
    if bool(analysis.get("momentum_burst_fired")):
        fired.append("burst")
    if bool(analysis.get("daily_mover_fired")):
        fired.append("mover")
    if bool(analysis.get("whale_signal")):
        fired.append("whale")
    if fired:
        return True, f" TRIGGER=allow({'+'.join(fired)})"
    note = " TRIGGER=deny(none fired)"
    if suppresses:
        logger.warning(
            f"[gate][TRIGGER] late_chase_bypass DENIED for {coin} "
            f"{side.upper()}: conf {conf:.2f} >= bar {bar:.2f} but NO trigger "
            f"fired (volspk/breakout/burst/mover/whale) — blocked")
    return False, note


def _late_chase_fuel_gate(gate: Dict[str, Any], coin: str, side: str,
                          conf: float, bar: float,
                          analysis: Dict[str, Any],
                          suppresses: bool) -> Tuple[bool, str]:
    """Sustained-fuel requirement on the late-chase bypass (2026-10-29).

    B.23 cohort discrimination rerun (t_54d26fee, 2026-10-29, owner ruling
    "this class of trade should be shut off" after the SPX 10-29 knife): the
    admit cohort (n=94, 09-18→10-29, net −$12.27) splits on ENTRY FUEL, not
    on trigger presence — admits with `daily_mover_fired` behind them net
    +$5.51 (n=30, 10% knife-rate) while every other admit nets −$17.78
    (n=64, 22% knife-rate) and carries the ENTIRE October bleed (−$18.27).
    The split survives confound controls: inside the mom24h 10-20% band
    (same coin momentum for both groups) mover-backed nets +$3.05 (n=22,
    3 knives) vs −$13.89 (n=30, 9 knives) without it. The 2026-10-27
    require-trigger floor (B.49) does NOT catch this class: the three
    breakout-only admits all PASSED it — GRASS 10-05 +0.29 (and it carried
    band_counter_breach + timesfm_tail_trigger shadow_would_block markers),
    INJ 10-21 −2.46 max_loss, SPX 10-29 −1.97 exchange_close (2 knives / 3).
    A fresh blip inside an already-late trend is exactly the naked chase this
    lane keeps admitting; a day-long mover is continuation fuel.

    So: `bypass_late_chase_require_fuel: true` denies the bypass unless at
    least one trigger in `bypass_late_chase_fuel_triggers` (default
    ["mover"] = daily_mover_fired; accepted names volspk/breakout/burst/
    mover/whale) is fired. Deny suppresses even a LIVE bypass (the standard
    late-chase block reason then stands, byte-identical for parsers) and
    logs a loud [gate][FUEL] DENIED line. Semantics mirror
    `_late_chase_trigger_gate`: consulted ONLY at bypass candidates
    (conf >= bar); knob off/absent ⇒ (True, "") with no behavior change
    (byte-identical to pre-feature). Shadow accruals carry FUEL=allow|deny
    so the cohort keeps its counterfactual record. Fail-safe: a missing
    flag reads as not fired (positive evidence of fuel required). When both
    this and the trigger floor are on, this gate runs after and is strictly
    the tighter of the two on the default fuel set.

    Returns (allowed, fuel_note); fuel_note is "" when the knob is off.
    """
    if not bool(gate.get("bypass_late_chase_require_fuel", False)):
        return True, ""
    fuel_names = gate.get("bypass_late_chase_fuel_triggers") or ["mover"]
    fuel_names = {str(n).strip().lower() for n in fuel_names}
    fired = {}
    if bool(analysis.get("volume_spike_fired")):
        fired["volspk"] = True
    if bool(analysis.get("breakout_fired")):
        fired["breakout"] = True
    if bool(analysis.get("momentum_burst_fired")):
        fired["burst"] = True
    if bool(analysis.get("daily_mover_fired")):
        fired["mover"] = True
    if bool(analysis.get("whale_signal")):
        fired["whale"] = True
    hit = sorted(n for n in fired if n in fuel_names)
    if hit:
        return True, f" FUEL=allow({'+'.join(hit)})"
    note = (f" FUEL=deny(fired={'+'.join(sorted(fired)) or 'none'}, "
            f"fuel-required={'+'.join(sorted(fuel_names))})")
    if suppresses:
        logger.warning(
            f"[gate][FUEL] late_chase_bypass DENIED for {coin} "
            f"{side.upper()}: conf {conf:.2f} >= bar {bar:.2f} but no FUEL "
            f"trigger fired (need one of: {'/'.join(sorted(fuel_names))}; "
            f"fired={'+'.join(sorted(fired)) or 'none'}) — blocked")
    return False, note


# B.27 shadow accrual (2026-09-21): per-coin throttle for the volume-accumulation
# probe so a repeatedly-blocked coin can't spend candleSnapshot weight every scan.
_LC_VA_LAST: Dict[str, float] = {}
_LC_VA_LOCK = threading.Lock()


def _late_chase_volume_accrual(gate: Dict[str, Any], coin: str, side: str,
                               conf: float, bar: float) -> None:
    """Log-only volume-accumulation accrual on late-chase BLOCKS (B.27 shadow).

    Replay finding (.hermes/WATCHLIST.md §B.27): the late-chase blocked cohort's
    runway is NOT entry-limited — at volume-accumulation release points a median
    +5–6% 24h run typically remains — but the scalp exit forfeits it, and only
    ~18% of strict-threshold releases chase an exhausted move. The candidate
    admission rule (never live here): vol_last / mean(prior 96 finalized 5m
    volumes) >= `late_chase_va_ratio_min` counts as fresh-impulse-equivalent,
    PAIRED with the dormant dsl_exit trend_ride policy as the exit.

    This function NEVER changes the block/pass decision — it is called only on
    the block path and logs one `[gate][SHADOW] late_chase_volume_accumulation
    WOULD RELEASE ...` line when the ratio clears the floor, so the admit cohort
    accrues forward data for the promote/die call (offline mirror joins scalp-
    vs-trend_ride deltas from candles; nothing is simulated live). Flag off /
    key absent => no fetch, byte-identical behavior. Throttled per coin
    (`late_chase_va_per_coin_cooldown_min`, default 30) — the scan re-researches
    the same blocked coin every few minutes and candleSnapshot weight is shared
    with the live scanner. Any error fails closed: no line, block unchanged.
    """
    if not bool(gate.get("late_chase_volume_shadow", False)):
        return
    ratio_min = float(gate.get("late_chase_va_ratio_min", 5.0) or 0.0)
    if ratio_min <= 0:
        return
    cooldown_s = float(gate.get("late_chase_va_per_coin_cooldown_min", 30) or 30) * 60.0
    now = time.time()
    with _LC_VA_LOCK:
        if now - _LC_VA_LAST.get(coin, 0.0) < cooldown_s:
            return
        # Reserve before the fetch (single-flight; on error the throttle still
        # applies — a coin whose candles fail shouldn't retry every scan).
        _LC_VA_LAST[coin] = now
    try:
        # 98 bars => >=97 finalized after dropping the still-forming candle.
        candles = fetch_hl_candles(coin, "5m", 98)
        if not candles or len(candles) < 97:
            return
        vols = [float(c["v"]) for c in candles[:-1]]  # finalized only
        if len(vols) < 97:
            return
        window, cur = vols[-97:-1], vols[-1]
        mean = sum(window) / len(window)
        if mean <= 0:
            return
        ratio = cur / mean
        if ratio < ratio_min:
            return
        logger.warning(
            f"[gate][SHADOW] late_chase_volume_accumulation WOULD RELEASE "
            f"{coin} {side.upper()}: vol_ratio {ratio:.1f}x >= {ratio_min:.1f}x "
            f"(96-bar accumulation floor) conf {conf:.2f} < bar {bar:.2f} — "
            f"NOT releasing (shadow accrual, B.27); live rule stands")
    except Exception as e:  # never let the accrual raise into the gate path
        logger.debug(f"[executor] late-chase volume-accumulation accrual "
                     f"failed for {coin}: {e}")


def _runner_entry_block_reason(analysis: Dict[str, Any], config: Dict[str, Any]) -> str:
    """Block entries that are not fresh runner setups.

    The live ledger's repeated loss mode is not "no runners exist"; it is broad
    admission of late trend-only names and whale-only PASS upgrades. This gate
    keeps execution focused on fresh impulse setups: volume plus breakout/burst,
    backed by either 1h structure or a strong composite score.

    Daily movers are NOT exempt from the late-chase check: the
    `structured_daily_mover` admission only satisfies the final structure
    requirement below. Movers that are uptrend-only (no fresh impulse) hit the
    same conf-vs-bar dynamic test as any other uptrend candidate (2026-09-12,
    VVV −$18.81 max_loss; the old exemption let the 28-trade mover cohort
    (−$77.97, −$2.78/trade) in with zero gate coverage).
    """
    # Seat-profile gate_bars (t_623a4dcf) set this seat's EFFECTIVE runner
    # bars (min_confidence / min_short_confidence / mover_min_confidence /
    # bypass_* conf keys merge in at sub-key level; non-conf siblings like
    # cohort_admissions and allow_shorts survive). Unprofiled seat = the
    # config block byte-identical. Distinct from the entry_min_* seat bars
    # below (sub-floor admission), which stay keyed to the ANSWERING model.
    gate = seat_gate_cfg(config, "runner_entry_gate",
                         str(analysis.get("primary_model") or ""), {}) or {}
    if not bool(gate.get("enabled", False)):
        return ""

    coin = analysis.get("coin") or ""
    is_hip3 = ":" in coin
    side = (analysis.get("side") or "").lower()
    conf = float(analysis.get("confidence", 0) or 0)
    score = float(analysis.get("composite_score", 0) or 0)
    min_conf = float(gate.get("min_confidence", 0.70))
    min_score = float(gate.get("min_composite", 30.0))
    min_hip3_score = float(gate.get("min_hip3_composite", 50.0))

    # Per-seat conf bars (model profile): the conf floor is a property of the
    # ANSWERING seat's conf scale, not of the market. A seat whose profile
    # sets entry_min_confidence / entry_min_short_confidence overrides the
    # general bars for its own entries, so the bar travels with the seat on a
    # flip instead of being re-derived by hand (the 0.65-on-d2 mis-scale,
    # 2026-10-16 — same failure the nano seat got fixed for on 2026-10-13).
    # Absent key / unreadable profile / seat with no profile = general bar
    # (fail-open, same contract as cohort_admissions below). Only the general
    # conf floors are overridable; late-chase/mover bars are separate knobs.
    # The profile lookup is LAZY: the file is only read once a candidate
    # actually reaches a conf-floor decision (the at/above-floor path stays
    # profile-free) and a nameless seat never reads one at all. Resolution is
    # by ANSWERING model key — the profile FILE name may differ (e.g.
    # pplx-decider-27b.json holds "model": "pplx-decider").
    seat_prof: Optional[Dict[str, Any]] = None

    def _seat_bar(key: str) -> Optional[float]:
        nonlocal seat_prof
        if seat_prof is None:
            _spm = str(analysis.get("primary_model") or "").strip()
            seat_prof = read_model_profile_for_model(_spm) if _spm else {}
        raw = seat_prof.get(key)
        try:
            return float(raw) if raw is not None else None
        except (TypeError, ValueError):
            return None  # malformed -> general bar (fail-open)

    volume = bool(analysis.get("volume_spike_fired"))
    breakout = bool(analysis.get("breakout_fired"))
    burst = bool(analysis.get("momentum_burst_fired"))
    daily_mover = bool(analysis.get("daily_mover_fired"))
    uptrend = bool(analysis.get("uptrend_momentum_fired"))
    downtrend = bool(analysis.get("downtrend_momentum_fired"))
    slow_count = int(analysis.get("slow_burn_count", 0) or 0)
    whale = bool(analysis.get("whale_signal"))
    forced = "[structural override]" in (analysis.get("reasoning") or "")

    fresh_impulse = (volume and (breakout or burst)) or (burst and score >= min_score)

    # Cohort admission (B.46): model+cohort-scoped entry path for promoted
    # signal cohorts whose edge demonstrably lives OUTSIDE the general
    # population's requirements — the fade-short archive read (326 eps):
    # conf p50 0.42 / max 0.58 (0/34 reach the 0.65 floor; the low-conf
    # band is where the 92% WR lives) and 1/60 pass structured_short (fade
    # setups have no fresh impulse BY CONSTRUCTION). Key is
    # "<answering model>/<cohort tag>" so the exemption is welded to the
    # gauntleted model: another model in the seat (or a tagless analysis or
    # an absent key) = byte-identical general path. The cohort floor is a
    # SANITY floor, not selectivity; below it the entry falls through to
    # the normal checks and logs the standard block reason. Shorts remain
    # subject to the global allow_shorts kill-switch. Every OTHER gate
    # (quiet-tape, band-counter-breach, late-chase sub-gates, cooldowns,
    # slots) still applies — this exempts the runner gate only.
    # Mild-down-tape LONG veto (B.53, t_5384f2ce): twin of
    # risk_gates.mild_tape_long_veto_gate, one shared config block
    # `mild_tape_long_veto_gate` (mode off/shadow/live, tape keys
    # btc24_min_pct/btc24_max_pct). Same placement law as the mover veto,
    # enforced (2026-10-31 review fix — it sat BELOW the conf/state-admission
    # block, so a clause-admitted long never reached it): MUST precede EVERY
    # early-return admission in this gate — cohort_admissions, the seat-bar
    # ADMIT, the sub-floor state-admission clause, the structured_daily_mover
    # bypass — or it is a no-op for exactly the longs it exists to stop.
    # Tape read via _late_chase_tape_read (the same cached 300s BTC read;
    # gap = inert, never fires).
    _mtl_cfg = config.get("mild_tape_long_veto_gate") or {}
    _mtl_mode = str(_mtl_cfg.get("mode", "off")).strip().lower()
    _mtl_mn, _mtl_mx = _mtl_cfg.get("btc24_min_pct"), _mtl_cfg.get("btc24_max_pct")
    # side guard on the OUTSIDE (not just at the band check): the pre-hoist
    # short path returned before this section, so shorts must still make
    # ZERO tape fetches and log nothing here (pinned by
    # test_runner_short_path_never_reaches_veto).
    if (side == "long" and _mtl_mode in ("shadow", "live")
            and _mtl_mn is not None and _mtl_mx is not None):
        try:
            _mtl_mn, _mtl_mx = float(_mtl_mn), float(_mtl_mx)
            _mtl_tt = _late_chase_tape_read()
            _mtl_drift = _mtl_tt.get("drift") if isinstance(_mtl_tt, dict) else None
        except (TypeError, ValueError):
            _mtl_drift = None  # malformed keys -> inert (fail-open)
        if _mtl_drift is not None and _mtl_mn <= float(_mtl_drift) < _mtl_mx:
            _mtl_detail = (f"{coin} LONG on BTC trail-24h drift "
                           f"{float(_mtl_drift):+.2f}% in [{_mtl_mn:+.1f}, "
                           f"{_mtl_mx:+.1f})% at conf {conf:.2f}, score "
                           f"{score:.0f} (mild-down tape, flat-long class)")
            if _mtl_mode == "shadow":
                logger.warning(
                    f"[gate][MILD-TAPE-LONG][SHADOW] WOULD VETO {_mtl_detail} — "
                    f"NOT vetoing (shadow mode; kill-switch lever)")
            else:
                logger.warning(f"[gate][MILD-TAPE-LONG] VETO {_mtl_detail}")
                return "runner_gate_blocked (mild-down tape long veto)"

    # Tape-recovery SHORT veto (t_860f95f8, 2026-11-14): the mirror-family
    # refusal for the OTHER side. Evidence: the two live facepalms XMR/SOL
    # 11-13 05:32/06:02Z (core-lane shorts at conf 0.65/0.67 exactly on the
    # bar, stamped btc_regime=down while the tape was already recovering) are
    # the same crash-aftermath residue the state_admission arm-gate refuses in
    # shadow — the conf>=0.65 population simply has no tape-drift check.
    # Rule: side is SHORT, drift sits in the veto band [min,max), AND the
    # crossing clock shows NO active arm — no fresh venture through the band
    # floor within its clock (deep -3/48h, shallow -2/12h by default, knobs
    # under tape_state, identical semantics to the state_admission arm-gate:
    # disarm persistence + hard kill honored). No active arm means the band
    # reading is decay/LHS-slide/recovery residue, not crash evidence.
    # Placement law: same as the LONG veto directly above — MUST precede EVERY
    # early-return admission (cohort ADMIT, seat-bar ADMIT, sub-floor
    # state-clause, mover bypass). Fail-safe asymmetry: drift gap / history
    # gap / malformed keys = INERT. A data gap may fail a *gate* closed but
    # may never fire a protective veto (opposite of the arm-gate contract
    # on purpose). Absent key = zero tape/history fetches (byte-identical).
    # KNOB ALIGNMENT: btc24_min_pct (veto floor) is an INDEPENDENT knob from
    # tape_state.shallow_arm_pct (default -2.0); a misaligned pair (band
    # floor above the shallow-arm level) silently widens the veto window.
    # The intended shape keeps them equal (deploy block: both -2.0).
    _trs_cfg = config.get("tape_recovery_short_veto_gate") or {}
    _trs_mode = str(_trs_cfg.get("mode", "off")).strip().lower()
    _trs_mn, _trs_mx = _trs_cfg.get("btc24_min_pct"), _trs_cfg.get("btc24_max_pct")
    if (side == "short" and _trs_mode in ("shadow", "live")
            and _trs_mn is not None and _trs_mx is not None):
        try:
            _trs_mn, _trs_mx = float(_trs_mn), float(_trs_mx)
            _trs_tt = _late_chase_tape_read()
            _trs_drift = _trs_tt.get("drift") if isinstance(_trs_tt, dict) else None
            if _trs_drift is not None:
                _trs_drift = float(_trs_drift)  # reviewer pass 2026-11-14:
                # coerce INSIDE the try — a non-numeric sensor value must
                # degrade to inert, never raise out of the runner gate.
        except (TypeError, ValueError):
            _trs_drift = None  # malformed keys -> inert (fail-open)
        if _trs_drift is not None and _trs_mn <= _trs_drift < _trs_mx:
            _trs_hist = _tape_history_read()
            _trs_tapecfg = _trs_cfg.get("tape_state")
            if not isinstance(_trs_tapecfg, dict):
                _trs_tapecfg = {}
            _trs_arms = tape_state_arms(_trs_hist, _trs_tapecfg, band_max=_trs_mx)
            if isinstance(_trs_arms, dict) and not any(
                    isinstance(a, dict) and a.get("active")
                    for a in _trs_arms.values()):
                _trs_detail = (f"{coin} SHORT on BTC trail-24h drift "
                               f"{float(_trs_drift):+.2f}% in [{_trs_mn:+.1f}, "
                               f"{_trs_mx:+.1f})% at conf {conf:.2f} — no armed "
                               f"crossing (recovery/LHS residue) tape "
                               f"[{tape_state_stamp(_trs_hist, _trs_tapecfg, band_max=_trs_mx)}]")
                if _trs_mode == "shadow":
                    logger.warning(
                        f"[gate][TAPE-RECOVERY-SHORT][SHADOW] WOULD VETO "
                        f"{_trs_detail} — NOT vetoing (shadow mode; kill-switch lever)")
                else:
                    logger.warning(f"[gate][TAPE-RECOVERY-SHORT] VETO {_trs_detail}")
                    return "runner_gate_blocked (tape-recovery short veto)"

    # t_c3e7ab77 (2026-11-28, owner GO 'shadow log'): strength-entry SHORT
    # throttle — the POSITIVE-drift twin of the tape-recovery veto above.
    # Evidence (board t_c3e7ab77 #14): on the s8 set the deployed 0.46 book
    # prices BTC24 >= +1% entries NEGATIVE (-$21.8/13d BN2, alpha -3.1,
    # h2 -44.2) while dip/band entries carry the whole increment; strength
    # entries are ~10% of admits. SHADOW-FIRST per owner directive: accrue
    # the counterfactual, do not cut live flow on one era of data.
    # Rule: SHORT + BTC trail-24h drift >= btc24_min_pct -> throttle.
    # NO arm condition: positive drift IS the trigger; the knob is a floor,
    # not a band. btc24_min_pct MUST be > 0 (<=0 would throttle the whole
    # short book — a misconfig, refused loudly, gate INERT).
    # Same placement law (above every early-return admission) and the same
    # fail-safe asymmetry as the tape-recovery twin: drift gap / malformed
    # keys = INERT. Absent block = ZERO tape fetches, byte-identical.
    # Hardening per independent audit (deleg_f9116435, 2026-11-28): the
    # top-level value gets an isinstance(dict) guard BEFORE any .get (a
    # truthy non-dict hot-config typo must not raise AttributeError out of
    # the runner gate — no per-gate try upstream; the loop watchdog would
    # abort the whole scan cycle); casts go through _sd_finite (huge-int
    # OverflowError + NaN/Inf polarity — the documented fourth-recurrence
    # class); bool floors are refused explicitly (S1 precedent); an armed
    # mode with no floor warns instead of silently no-opping.
    _sth_cfg = config.get("strength_short_throttle_gate")
    _sth_mode = "off"
    _sth_min_raw = None
    if _sth_cfg is None or _sth_cfg is False:
        pass  # absent / explicit False = off, silent (master-off shorthand)
    elif not isinstance(_sth_cfg, dict):
        logger.warning("[gate][STRENGTH-THROTTLE] strength_short_throttle_gate "
                       f"malformed ({_sth_cfg!r}) — expected an object — INERT")
    else:
        _sth_mode = str(_sth_cfg.get("mode", "off")).strip().lower()
        _sth_min_raw = _sth_cfg.get("btc24_min_pct")
    if side == "short" and _sth_mode in ("shadow", "live"):
        _sth_drift = None
        _sth_min = None
        if _sth_min_raw is None:
            logger.warning("[gate][STRENGTH-THROTTLE] mode "
                           f"{_sth_mode!r} armed but btc24_min_pct absent "
                           "— gate INERT")
        elif isinstance(_sth_min_raw, bool):
            logger.warning("[gate][STRENGTH-THROTTLE] btc24_min_pct "
                           f"{_sth_min_raw!r} is a boolean, not a floor "
                           "(bool shorthand refused per t_fb899217 S1 "
                           "precedent) — gate INERT")
        else:
            _sth_min = _sd_finite(_sth_min_raw)
            if _sth_min is None:
                logger.warning("[gate][STRENGTH-THROTTLE] btc24_min_pct "
                               f"{_sth_min_raw!r} not a finite number — "
                               "gate INERT")
            elif _sth_min <= 0:
                logger.warning("[gate][STRENGTH-THROTTLE] btc24_min_pct "
                               f"{_sth_min_raw!r} must be > 0 (0 or below "
                               "throttles the entire short book) — gate INERT")
                _sth_min = None
            else:
                try:
                    _sth_tt = _late_chase_tape_read()
                except Exception:
                    _sth_tt = None  # sensor raise -> inert (never escapes gate)
                if isinstance(_sth_tt, dict):
                    _sth_drift = _sd_finite(_sth_tt.get("drift"))
                    # None (gap/malformed/non-finite incl. huge int or +inf)
                    # -> inert; _sd_finite also ends the OverflowError escape.
        if _sth_min is not None and _sth_drift is not None and _sth_drift >= _sth_min:
            _sth_detail = (f"{coin} SHORT on BTC trail-24h drift "
                           f"{_sth_drift:+.2f}% >= {_sth_min:+.1f}% at conf "
                           f"{conf:.2f}")
            if _sth_mode == "shadow":
                logger.warning(
                    f"[gate][STRENGTH-THROTTLE][SHADOW] WOULD SKIP {_sth_detail}"
                    " — NOT skipping (shadow mode; kill-switch: mode off)")
            else:
                logger.warning(f"[gate][STRENGTH-THROTTLE] SKIP {_sth_detail}")
                return "runner_gate_blocked (strength short throttle)"

    # Tape-age SHORT quality bar (owner ruling 2026-12-17/18, t_d6f67b77):
    # the recovery-short class's fresh-24h-low poison. Rule: SHORT entry whose
    # coin's 24h-low CLOSE bar is younger than min_tape_age_h hours ->
    # runner_gate_blocked. Evidence (last-week ledger, 137 deduped closes,
    # FULL_NET -34.96): recovery-short n=92 net -20.31; tape_age_h >= 2 kept
    # 61 (48/13, WR 78.7%, kept_net +3.32, delta +23.63); full ledger kept 87
    # (72/15, WR 82.8%, kept_net +10.67, delta +45.63). QUALITY BAR (entry
    # filter), not a time lock (D.12 precedent); SHORT-only, LONG untouched.
    # Placement law: MUST precede EVERY early-return admission in this gate
    # (cohort_admissions, seat-bar ADMIT, sub-floor state-admission clause,
    # structured_daily_mover bypass) — same as the protective vetoes above.
    # Absent block / mode off = ZERO fetches, byte-identical. Shadow = admit +
    # WOULD SKIP marker. Live = block. Data gap / thin history / non-finite =
    # no opinion (fail-open; a quality bar must not block off a gap).
    # Malformed-present threshold: live fails CLOSED at the documented default
    # 2.0h + WARNING; shadow stays INERT + WARNING (observation posture).
    # Bool threshold refused; values above the 24h producer window are also
    # malformed (live default 2.0h, shadow inert) rather than a universal veto.
    # Top-level isinstance(dict) guard BEFORE any .get
    # (truthy non-dict typo must not raise AttributeError out of the gate).
    _taage_cfg = config.get("tape_age_gate")
    _taage_mode = "off"
    _taage_min_raw = None
    if _taage_cfg is None or _taage_cfg is False:
        pass  # absent / explicit False = off, silent (master-off shorthand)
    elif not isinstance(_taage_cfg, dict):
        logger.warning("[gate][TAPE-AGE] tape_age_gate malformed (%r) — "
                       "expected an object — INERT" % (_taage_cfg,))
    else:
        _taage_mode = str(_taage_cfg.get("mode", "off")).strip().lower()
        _taage_min_raw = _taage_cfg.get("min_tape_age_h")
    if side == "short" and _taage_mode in ("shadow", "live"):
        _taage_min = None
        if _taage_min_raw is None:
            logger.warning("[gate][TAPE-AGE] mode %r armed but min_tape_age_h "
                           "absent — gate INERT" % _taage_mode)
        elif isinstance(_taage_min_raw, bool):
            logger.warning("[gate][TAPE-AGE] min_tape_age_h %r is a boolean, "
                           "not a threshold — refused" % _taage_min_raw)
            if _taage_mode == "live":
                _taage_min = TAPE_AGE_MIN_DEFAULT
                logger.warning("[gate][TAPE-AGE] live mode malformed threshold "
                               "— fail-closed at default %.1fh" % _taage_min)
        else:
            _taage_min = _sd_finite(_taage_min_raw)
            if _taage_min is None:
                logger.warning("[gate][TAPE-AGE] min_tape_age_h %r not a finite "
                               "number" % _taage_min_raw)
                if _taage_mode == "live":
                    _taage_min = TAPE_AGE_MIN_DEFAULT
                    logger.warning("[gate][TAPE-AGE] live mode malformed "
                                   "threshold — fail-closed at default %.1fh"
                                   % _taage_min)
            elif _taage_min <= 0:
                logger.warning("[gate][TAPE-AGE] min_tape_age_h %r must be > 0 "
                               "(0 or below would disable the bar)"
                               % _taage_min_raw)
                if _taage_mode == "live":
                    _taage_min = TAPE_AGE_MIN_DEFAULT
                    logger.warning("[gate][TAPE-AGE] live mode non-positive "
                                   "threshold — fail-closed at default %.1fh"
                                   % _taage_min)
                else:
                    # Shadow observation posture: malformed/non-positive
                    # threshold stays INERT with ZERO fetches (reviewer
                    # finding 2026-12-18; previously fetched age once).
                    _taage_min = None
            elif _taage_min > TAPE_AGE_MAX_H:
                logger.warning("[gate][TAPE-AGE] min_tape_age_h %r exceeds the "
                               "24h producer window — malformed"
                               % _taage_min_raw)
                if _taage_mode == "live":
                    _taage_min = TAPE_AGE_MIN_DEFAULT
                    logger.warning("[gate][TAPE-AGE] live mode malformed "
                                   "threshold — fail-closed at default %.1fh"
                                   % _taage_min)
                else:
                    _taage_min = None
        if _taage_min is not None:
            _taage_age = _coin_tape_age_read(coin)
            _cache = analysis.get("_tape_age_cache")
            if isinstance(_cache, dict):
                # Hand the exact decision result (including None) to the
                # classic GateContext; this is one read per admission attempt.
                _cache["loaded"] = True
                _cache["value"] = _taage_age
            if _taage_age is None:
                pass  # data gap -> no opinion (fail-open)
            elif _taage_age < _taage_min:
                _taage_detail = (f"{coin} SHORT tape_age_h {_taage_age:.2f}h < "
                                 f"{_taage_min:.2f}h (fresh 24h low; conf "
                                 f"{conf:.2f})")
                if _taage_mode == "shadow":
                    logger.warning(
                        f"[gate][TAPE-AGE][SHADOW] WOULD SKIP {_taage_detail} "
                        "— NOT skipping (shadow mode; kill-switch: mode off)")
                else:
                    logger.warning(f"[gate][TAPE-AGE] SKIP {_taage_detail}")
                    return "runner_gate_blocked (tape-age short gate)"

    cohort_tag = str(analysis.get("cohort_tag") or "").strip().lower()
    if cohort_tag:
        adm = gate.get("cohort_admissions") or {}
        adm_key = f"{str(analysis.get('primary_model') or '').strip().lower()}/{cohort_tag}"
        if adm_key in adm and (side != "short" or bool(gate.get("allow_shorts", False))):
            try:
                cohort_floor = float(adm[adm_key])
            except (TypeError, ValueError):
                cohort_floor = None  # malformed -> general path (fail-open)
            if cohort_floor is not None and conf >= cohort_floor:
                logger.info(
                    f"[gate][COHORT] ADMIT {coin} {side.upper()}: {adm_key} "
                    f"conf {conf:.2f} >= cohort floor {cohort_floor:.2f} — "
                    f"runner-gate shape checks exempted (other gates still apply)"
                )
                return ""

    if conf < min_conf:
        # Side-aware seat bar: a short is judged against the seat's SHORT bar
        # when it has one (that is the point of side-awareness — it must be
        # able to LOWER the short floor, which the gate's
        # min_short_confidence alone can never do since the general bar is
        # checked first). The seat bar resolves the EFFECTIVE floor before
        # the state-admission clause below: between seat bar and general bar
        # the seat admits (SEAT-BAR log, other runner checks still apply);
        # below the seat bar the clause still gets its sub-floor rescue.
        seat_bar = _seat_bar(SEAT_SIDE_BAR_KEYS["short"]) if side == "short" else None
        _bar_key = SEAT_SIDE_BAR_KEYS["short"]
        if seat_bar is None:
            seat_bar = _seat_bar(SEAT_SIDE_BAR_KEYS["long"])
            _bar_key = SEAT_SIDE_BAR_KEYS["long"]
        _bar_src = "profile"
        if seat_bar is None and side in ("short", "long"):
            # Tier 2 of the conf-floor precedence ruling (2026-11-24,
            # t_5cc67821): a config-level SIDE-specific bar overrides the
            # general bar. Without this hop a seat with no profile bars is
            # refused here at the general floor and never reaches the side
            # floor (short: `min_short_confidence` below at the allow_shorts
            # branch; long: no side floor at all), so the side-specific config
            # key would be inert — the exact ambiguity the ruling removes.
            _raw = gate.get("min_short_confidence" if side == "short"
                            else "min_long_confidence")
            try:
                if _raw is not None:
                    seat_bar, _bar_src = float(_raw), "config"
            except (TypeError, ValueError):
                seat_bar = None  # malformed -> general bar (fail-open)
        if seat_bar is not None and conf >= seat_bar:
            if _bar_src == "profile":
                logger.info(
                    f"[gate][SEAT-BAR] ADMIT {coin} {side.upper()}: profile "
                    f"'{str(analysis.get('primary_model') or '').strip().lower()}' "
                    f"{_bar_key} {seat_bar:.2f} — conf {conf:.2f} "
                    f"below general bar {min_conf:.2f} (other runner checks apply)"
                )
            else:
                logger.info(
                    f"[gate][SIDE-BAR] ADMIT {coin} {side.upper()}: config "
                    f"{'min_short_confidence' if side == 'short' else 'min_long_confidence'} "
                    f"{seat_bar:.2f} — conf {conf:.2f} below general bar "
                    f"{min_conf:.2f} (other runner checks apply)"
                )
            min_conf = seat_bar
        else:
            # Report the EFFECTIVE bar (the seat bar filtered it, not the
            # general one, when the seat has one) — block-line forensics
            # parse this number.
            eff = seat_bar if seat_bar is not None else min_conf
            block = f"runner_gate_blocked (confidence {conf:.2f} < {eff:.2f})"
            # State-admission clause (kanban t_1999904f): sub-floor rescue read
            # from the ANSWERING model's profile (hot, fail-open) — the weld is
            # structural: a seat model without the block in its profile never
            # reaches the clause. Admit = FULL runner-gate pass (early return):
            # the clause population is trend-only by construction, so falling
            # through would re-block 100% at the structure checks below.
            # CONTRACT (review 2026-10-31, recorded deliberately): the pass
            # exempts the conf floor AND the in-gate shape checks (structure,
            # late-chase sub-gates, HIP-3 composite floor); it exempts NOTHING
            # downstream (cooldowns, slots, daily-kill, sizing all still apply
            # — eval_all_gates runs after this gate) and NOTHING upstream of
            # it (mild-tape and crowded-mover vetoes now precede it).
            _pm = str(analysis.get("primary_model") or "").strip()
            if _pm:
                _clause = (read_model_profile_for_model(_pm) or {}).get("state_admission")
                if analysis.get("_lane_tag") == "state_admission":
                    # Re-decide the clause tag on EVERY attempt: a rotation
                    # retry / manual re-run reuses this analysis dict, and a
                    # stale tag from a previous attempt would over-count the
                    # clause book (skews the pricing cohort even though the
                    # direction is safe). Only OUR tag is cleared — another
                    # lane's tag (e.g. aligned_short_lane) is never touched.
                    analysis.pop("_lane_tag", None)
                # Tape keys need the BTC trail-24h read (same TTL-cached sensor
                # the quiet_tape gate consumes; cold path only, so the read is
                # cheap here). Callers inject; missing read = inert clause.
                _ca = dict(analysis)
                if _ca.get("btc_drift_24h") is None:
                    _tt = _late_chase_tape_read()
                    if _tt and _tt.get("drift") is not None:
                        _ca["btc_drift_24h"] = float(_tt["drift"])
                    if _tt and _tt.get("net6h") is not None:
                        # Recovery-ceiling input (t_4a4ccea1): same cached
                        # read, zero extra fetch. Non-finite -> key stays
                        # absent -> ceiling inert.
                        _n6 = _sd_finite(_tt["net6h"])
                        if _n6 is not None:
                            _ca["btc_net_6h"] = _n6
                elif _ca.get("btc_net_6h") is None:
                    # Review F2 (2026-12-01): if an upstream producer ever
                    # pre-stamps the drift read, the ceiling must NOT go
                    # silently inert here while the classic gate (which
                    # fetches its own tape read) stays live — the two conf
                    # gates would disagree. Reader is TTL-cached; branch
                    # never taken by production today (no producer
                    # pre-stamps btc_drift_24h).
                    _tt = _late_chase_tape_read()
                    if _tt and _tt.get("net6h") is not None:
                        _n6 = _sd_finite(_tt["net6h"])
                        if _n6 is not None:
                            _ca["btc_net_6h"] = _n6
                if isinstance(_clause, dict) and isinstance(
                        _clause.get("short"), dict) and isinstance(
                        _clause["short"].get("quality"), dict):
                    # Short-side quality gate (t_860f95f8): cache-first sync
                    # reads (same wrappers the post-gate attach uses, so the
                    # compute is not extra cost — see inject_state_quality).
                    _ca = inject_state_quality(_ca, str(coin or ""), str(side))
                if isinstance(_clause, dict) and isinstance(
                        _clause.get("short"), dict) and isinstance(
                        _clause["short"].get("tape_state"), dict):
                    # Tape-state stamp (t_860f95f8): LOG-ONLY phase label;
                    # fetch ONLY when the block exists (new 1h candle window,
                    # flat-weight, TTL-cached — see btc_tape_history).
                    _th = _tape_history_read()
                    if _th:
                        _ca["btc_history_1h"] = _th
                _admit, _why, _shadow = state_admission(
                    _ca, _clause, bool(gate.get("allow_shorts", False)))
                if _admit:
                    _detail = (f"{coin} {side.upper()}: {_why} — general floor "
                               f"{min_conf:.2f} rescued by profile clause; every "
                               f"other gate still applies")
                    if _shadow:
                        logger.warning(
                            f"[gate][STATE-ADMIT][SHADOW] WOULD ADMIT {_detail} — "
                            f"NOT admitting (shadow mode; kill-switch lever)")
                    else:
                        # Dedicated clause slot budget (t_38fa6d3a, generic
                        # clause_slot_budget helper): absent key = zero ledger
                        # reads, byte-identical path. shadow (default true) =
                        # log-only accrual; only an explicit false binds. A
                        # configured cap under the contention floor is clamped
                        # UP (supervision goes blind below it).
                        _budget = clause_slot_budget_check(_clause, side, config)
                        if (_budget is not None
                                and _budget.get("shadow_would_skip")):
                            logger.warning(
                                f"[gate][CLAUSE-SLOTS][SHADOW] WOULD SKIP "
                                f"{coin} {side.upper()}: {_budget['reason']} — "
                                f"NOT skipping (shadow mode; log-only accrual)")
                        elif (_budget is not None
                              and not _budget.get("allow")):
                            logger.warning(
                                f"[gate][CLAUSE-SLOTS] SKIP {coin} "
                                f"{side.upper()}: {_budget['reason']} — clause "
                                f"admit refused (dedicated slot budget)")
                            return (f"runner_gate_blocked (clause slot budget "
                                    f"{_budget['used']}/{_budget['limit']})")
                        logger.warning(f"[gate][STATE-ADMIT] ADMIT {_detail}")
                        if _budget is not None:
                            # Tag the ledger OPEN row so the clause cohort is
                            # separable AND countable — ledger.count_open_with_
                            # lane() reads this as the budget's occupancy input.
                            # NEVER clobber a tag another lane already owns
                            # (reviewer, 2026-11-21: a clause admit inside an
                            # aligned-lane analysis would retag that row and
                            # the lane's own max_lane_slots occupancy would
                            # under-count -> THAT lane over-admits, a live
                            # gate). Our budget loses precision in that overlap;
                            # the lane's enforcement keeps its truth.
                            if not analysis.get("_lane_tag"):
                                analysis["_lane_tag"] = "state_admission"
                        return ""
                elif isinstance(_clause, dict):
                    # Clause active but declined this candidate: log the reason
                    # (tape / mover / floor / inert) so the excluded population
                    # accrues in the same greppable family as the admits.
                    logger.info(f"[gate][STATE-ADMIT][SKIP] {coin} {side.upper()}: {_why}")
            return block

    if side == "short":
        if not bool(gate.get("allow_shorts", False)):
            return "runner_gate_blocked (shorts disabled)"
        short_min_score = float(gate.get("min_short_composite", min_score))
        # Short-side seat bar: profile entry_min_short_confidence overrides
        # the gate's min_short_confidence for this seat (independent of the
        # long bar — side-aware by design; the d2 read shows shorts thinning
        # out above 0.45 anyway).
        short_min_conf = _seat_bar("entry_min_short_confidence")
        if short_min_conf is None:
            short_min_conf = float(gate.get("min_short_confidence", min_conf))
        if conf < short_min_conf:
            return f"runner_gate_blocked (short confidence {conf:.2f} < {short_min_conf:.2f})"
        structured_short = (
            downtrend
            or (score >= short_min_score and (slow_count >= 1 or fresh_impulse))
            or (fresh_impulse and score >= min_score)
        )
        # Which seat disjunct carried this admit (log + scope control below).
        _seat_door = ("downtrend_momentum" if downtrend else
                      "score+impulse/slow-burn"
                      if (score >= short_min_score
                          and (slow_count >= 1 or fresh_impulse)) else
                      "impulse+score" if (fresh_impulse and score >= min_score)
                      else "")
        _ss_refused = False
        if structured_short:
            # STALE-DEPTH veto on the SEAT structure doors (2026-11-22 owner
            # GO, t_93a37ec6): the 2026-11-21 flood's damage rode these doors
            # (11 fills / -$14.97 through `downtrend_momentum`, 4 more through
            # score+impulse/slow-burn), not the tape arm the same cell was
            # first wired to. Same three legs, same params block
            # (`short_tape_stale_depth_gate`) so the two vetoes can never
            # disagree about the tape. Counterfactual on that cohort: this
            # scope refuses 9 of 19 (8 losers, -$21.31) and keeps 10 at +$5.85;
            # across 133 closed shorts Sep 1 - Nov 20 the cell fires ZERO
            # times, so there is no recorded false positive to pay for.
            # `short_structure_stale_depth_scope`: `all` (default when the
            # veto is armed) or `downtrend_only`. Absent mode key = inert and
            # zero extra tape reads.
            _ss_mode = lane_mode(gate, "short_structure_stale_depth_veto")
            if _ss_mode in ("shadow", "live"):
                _ss_scope = str(gate.get("short_structure_stale_depth_scope",
                                         "all") or "all").strip().lower()
                _ss_in_scope = (_ss_scope != "downtrend_only"
                                or _seat_door == "downtrend_momentum")
                if _ss_in_scope:
                    _ss_veto = _stale_depth_squeeze(
                        _late_chase_tape_read(),
                        config.get("short_tape_stale_depth_gate"))
                    if _ss_veto is not None:
                        _ss_drift, _ss_leg, _ss_age = _ss_veto
                        logger.warning(
                            f"[gate][SHORT-STRUCTURE][STALE-DEPTH]"
                            f"{'' if _ss_mode == 'live' else '[SHADOW]'} "
                            f"{'SKIP' if _ss_mode == 'live' else 'WOULD SKIP'} "
                            f"{coin} SHORT via {_seat_door or 'structure'}: BTC "
                            f"trail-24h drift {_ss_drift:+.2f}%, 6h leg "
                            f"{_ss_leg:+.2f}% already realized, local 4h low "
                            f"{_ss_age:.0f} min old — squeeze, not follow-through"
                            + ("" if _ss_mode == "live"
                               else " — admit still granted (shadow lever)"))
                        if _ss_mode == "live":
                            # A refused candidate does NOT fall through to the
                            # tape-armed admit below: that branch would re-admit
                            # it off the same tape the veto just refused. The
                            # standard structure-block reason is returned.
                            structured_short = False
                            _ss_refused = True
        if not structured_short and not _ss_refused:
            # TAPE-ARMED follow-through admit (t_104c00f2, 2026-11-14): the
            # structure disjuncts above all demand VOL-SPIKE evidence
            # (60-min rolling impulse triggers, slow-burn, breakout/burst).
            # A low-vol grind decline satisfies none of them: the mammoth-era
            # funnel showed 50 conf>=0.60 SHORTs killed here in 4.4h that
            # priced +$44.25 (WR 44/50, zero -5% stops) while BTC ground down.
            # The tape-recovery veto already distinguishes the two classes
            # with a crossing CLOCK: an ACTIVE arm (fresh venture through the
            # band floor inside its clock) is crash follow-through — exactly
            # the population this gate was NOT built to cull ("no armed
            # crossing" is the veto's refusal signature). Invert the same
            # verdict: armed -> the decline is mechanically structured even
            # without an impulse. Band/clock config is SHARED with
            # tape_recovery_short_veto_gate (one clock, no knob misalignment;
            # absent block = inert). Tri-state lane key
            # `short_tape_structure`: off (default, zero fetches) / shadow
            # (WOULD-ADMIT accrual, still blocked) / live. Fail-safe mirror
            # of the veto (pinned): a data gap may never ADMIT either —
            # drift gap / history gap / malformed keys = inert. The veto's
            # placement law holds: this exempts ONLY the structure clause;
            # the veto itself, late-chase, liquidity floors, cooldowns and
            # slots all ran or run around it.
            _ts_mode = lane_mode(gate, "short_tape_structure")
            if _ts_mode in ("shadow", "live"):
                _tsv = config.get("tape_recovery_short_veto_gate") or {}
                _ts_mn, _ts_mx = _tsv.get("btc24_min_pct"), _tsv.get("btc24_max_pct")
                if _ts_mn is not None and _ts_mx is not None:
                    _ts_tt = None
                    try:
                        _ts_mn, _ts_mx = float(_ts_mn), float(_ts_mx)
                        _ts_tt = _late_chase_tape_read()
                        _ts_drift = (float(_ts_tt["drift"])
                                     if isinstance(_ts_tt, dict)
                                     and _ts_tt.get("drift") is not None else None)
                    except (TypeError, ValueError, KeyError):
                        _ts_drift = None  # malformed -> inert (never admits)
                    if _ts_drift is not None and _ts_mn <= _ts_drift < _ts_mx:
                        _ts_hist = _tape_history_read()
                        _ts_tcfg = _tsv.get("tape_state")
                        if not isinstance(_ts_tcfg, dict):
                            _ts_tcfg = {}
                        _ts_arms = tape_state_arms(_ts_hist, _ts_tcfg,
                                                   band_max=_ts_mx)
                        if isinstance(_ts_arms, dict) and any(
                                isinstance(a, dict) and a.get("active")
                                for a in _ts_arms.values()):
                            # STALE-DEPTH guard on the admit (2026-11-21
                            # flood, t_59ab9009 cohort accounting): an ACTIVE
                            # arm says the decline is mechanically
                            # structured, but not that it still has room.
                            # Once BTC is deeply down on the 24h trail, has
                            # not printed a new 4h local low for a while AND
                            # the 6h leg is already realized, the shorts this
                            # arm still feeds are the squeeze, not the
                            # follow-through. Measured on 133 closed shorts
                            # (Sep 1 - Nov 20): this cell fires ZERO times
                            # out of the +$7.64 book (11-15's three stale-deep
                            # instances sat at net6h -1.0/-3.2 and were
                            # losers; 11-20's 33-trade grind never went
                            # deeper than -7.1 drift; 11-14's 8-trade founder
                            # cohort was deep at fresh lows). Measured on the
                            # flood: 10 of 19 admits refused — all nine
                            # losers plus one +$0.46 scalp — while the seven
                            # pre-dawn admits and every 11-14/11-20 admit
                            # pass. n=4 out of sample: cheap on history,
                            # unproven, hence tri-state and log-heavy.
                            # Tri-state `short_tape_stale_depth_veto`: off
                            # (default, admit as before) / shadow (WOULD-SKIP
                            # accrual, admit stands) / live (SKIP = no admit;
                            # every other gate still runs around it).
                            _sd_mode = lane_mode(gate, "short_tape_stale_depth_veto")
                            _sd_veto = None
                            if _sd_mode in ("shadow", "live"):
                                _sd_veto = _stale_depth_squeeze(
                                    _ts_tt, config.get("short_tape_stale_depth_gate"))
                            if _sd_veto is not None:
                                _sd_drift, _sd_leg, _sd_age = _sd_veto
                                logger.warning(
                                    f"[gate][SHORT-TAPE-STRUCTURE][STALE-DEPTH]"
                                    f"{'' if _sd_mode == 'live' else '[SHADOW]'} "
                                    f"{'SKIP' if _sd_mode == 'live' else 'WOULD SKIP'} "
                                    f"{coin} SHORT score={score:.0f}: BTC trail-24h "
                                    f"drift {_sd_drift:+.2f}%, 6h leg {_sd_leg:+.2f}% "
                                    f"already realized, local 4h low {_sd_age:.0f} "
                                    f"min old — squeeze, not follow-through"
                                    + ("" if _sd_mode == "live"
                                       else " — admit still granted (shadow lever)"))
                            # Recovery ceiling (t_4a4ccea1, 2026-12-01 owner
                            # GO): same guard as the state_admission clause,
                            # applied to this arm-admit. The band + crossing
                            # clocks read the LAGGING trail-24h line; a
                            # V-bottom keeps drift in-band while the 6h leg
                            # has already turned up (measured 11-30/12-01:
                            # admits at drift -0.1..-0.7% with net6h
                            # +2.5..+3.6%). Key lives in the SHARED band
                            # block (tape_recovery_short_veto_gate) — one
                            # clock family, no knob misalignment; the veto
                            # itself ignores this key. Strictly-above trips
                            # (equal passes). Bool/malformed/non-finite or
                            # missing net6h read = inert (a protective skip
                            # never fires off a gap). Follows the clause's
                            # own tri-state mode: live = no admit (standard
                            # structure block applies), shadow = WOULD-SKIP
                            # accrual, admit stands. Rollback = delete key.
                            _rc = None if isinstance(
                                _tsv.get("net6h_recovery_max_pct"), bool) \
                                else _sd_finite(_tsv.get("net6h_recovery_max_pct"))
                            _rc_leg = (_sd_finite(_ts_tt.get("net6h"))
                                       if isinstance(_ts_tt, dict) else None)
                            _rc_trip = (_rc is not None and _rc_leg is not None
                                        and _rc_leg > _rc)
                            if _rc_trip:
                                logger.warning(
                                    f"[gate][SHORT-TAPE-STRUCTURE][RECOVERY]"
                                    f"{'' if _ts_mode == 'live' else '[SHADOW]'} "
                                    f"{'SKIP' if _ts_mode == 'live' else 'WOULD SKIP'} "
                                    f"{coin} SHORT score={score:.0f}: BTC 6h net "
                                    f"{_rc_leg:+.2f}% > recovery ceiling "
                                    f"{_rc:+.2f}% — 24h anchor lags the local "
                                    f"recovery, not follow-through"
                                    + ("" if _ts_mode == "live"
                                       else " — admit still granted (shadow lever)"))
                            if not (_sd_veto is not None and _sd_mode == "live") \
                                    and not (_rc_trip and _ts_mode == "live"):
                                _ts_detail = (
                                    f"{coin} SHORT score={score:.0f}, "
                                    f"slow={slow_count}: BTC trail-24h drift "
                                    f"{_ts_drift:+.2f}% in [{_ts_mn:+.1f}, "
                                    f"{_ts_mx:+.1f})% with ACTIVE arm — crash "
                                    f"follow-through tape "
                                    f"[{tape_state_stamp(_ts_hist, _ts_tcfg, band_max=_ts_mx)}]")
                                if _ts_mode == "live":
                                    logger.info(
                                        f"[gate][SHORT-TAPE-STRUCTURE] ADMIT {_ts_detail}")
                                    structured_short = True
                                else:
                                    logger.info(
                                        f"[gate][SHORT-TAPE-STRUCTURE][SHADOW] "
                                        f"WOULD ADMIT {_ts_detail} — structure "
                                        f"bar still applied (shadow lane)")
        if not structured_short:
            return (f"runner_gate_blocked (short needs downtrend momentum or "
                    f"fresh impulse+structure; score={score:.0f}, slow={slow_count})")
        return ""

    if side != "long":
        return ""

    # Crowded-mover long veto (t_1999904f): twin of risk_gates.
    # crowded_mover_gate, one shared config block `crowded_mover_gate`
    # (mode off/shadow/live). MUST precede the structured_daily_mover
    # bypass below — the bypass (conf>=0.80 + composite>=45) is the live
    # entry path of the target population (executed mover longs n=29,
    # -$2.64, 4 max_loss -$8.99); a check after it would be a no-op for
    # exactly the trades it exists to stop. Shadow logs WOULD-VETO for
    # counterfactual accrual; live vetoes. Categorical — conf is the
    # poison's carrier on this seat, no conf exemption offered.
    _cm_mode = str((config.get("crowded_mover_gate") or {}).get(
        "mode", "off")).strip().lower()
    if daily_mover and _cm_mode in ("shadow", "live"):
        _cm_detail = (f"{coin} LONG on crowded dailyMover at conf "
                      f"{conf:.2f}, score {score:.0f} (crowded-extension class)")
        if _cm_mode == "shadow":
            logger.warning(
                f"[gate][CROWDED-MOVER][SHADOW] WOULD VETO {_cm_detail} — "
                f"NOT vetoing (shadow mode; kill-switch lever)")
        else:
            logger.warning(f"[gate][CROWDED-MOVER] VETO {_cm_detail}")
            return "runner_gate_blocked (crowded daily mover veto)"

    structured_daily_mover = (
        daily_mover
        and conf >= float(gate.get("mover_min_confidence", 0.80))
        and score >= float(gate.get("mover_min_composite", 45.0))
        and (slow_count >= 1 or volume or breakout or burst)
    )
    structured_runner = fresh_impulse and (slow_count >= 1 or score >= min_score)

    if is_hip3:
        en = config.get("signal_enforcement") or {}
        gex_cfg = config.get("gex_signal") or {}
        if (
            bool(en.get("enabled", False))
            and bool(en.get("veto", True))
            and bool(en.get("gex_veto", True))
            and bool(gex_cfg.get("enabled", True))
        ):
            try:
                from hermes_trader.agents.options_gex import gex_override_caution
                near = float(gex_cfg.get("caution_near_wall_pct", 1.0))
                suppress, why = gex_override_caution(
                    coin, "long", near_wall_pct=near, allow_fetch=False
                )
                if suppress:
                    if bool(gex_cfg.get("shadow_mode", False)):
                        logger.info(f"[executor] GEX entry veto [SHADOW - not blocked] "
                                    f"on {coin}: {why}")
                    else:
                        return f"runner_gate_blocked ({why})"
            except Exception as e:
                logger.debug(f"[executor] GEX entry veto check failed for {coin}: {e}")
    if is_hip3 and score < min_hip3_score:
        return (f"runner_gate_blocked (HIP-3 composite {score:.0f} "
                f"< {min_hip3_score:.0f})")
    if forced and whale and not fresh_impulse:
        return "runner_gate_blocked (whale-only forced override; no fresh breakout/burst)"
    if uptrend and not fresh_impulse:
        # 2026-09-12 (VVV −$18.81 max_loss): the `structured_daily_mover` term
        # used to exempt 24h-mover admits from this late-chase test entirely —
        # the blind spot behind the 28-trade mover cohort (−$77.97, 10W/28,
        # −$2.78/trade vs the book's −$0.35, 2026-09-06→11 sweep). Movers now
        # hit the SAME conf-vs-bar dynamic test; their structure admission
        # (`structured_daily_mover`) still counts toward the final
        # fresh-impulse-or-structure requirement below.
        # Dynamic confidence bar: independent-signal corroboration lowers the
        # late-chase bypass bar so a 0.78 LLM with two aligned signals can
        # enter what a bare 0.90 bar (never reached; LLM tops out ~0.78)
        # would block forever. Clamped to min_confidence so corroboration can
        # never undercut the hard confidence floor. Feature off (drop <= 0 or
        # key absent) → the fixed bar, byte-identical to before.
        fixed_bar = float(gate.get("bypass_late_trend_chase_min_conf", 0))
        drop = float(gate.get("late_chase_dynamic_per_signal_drop", 0.0))
        tf_vote = bool(gate.get("late_chase_timesfm_vote", False))
        tf_drop = float(gate.get("late_chase_timesfm_drop", 0.0))
        corr, corr_names, corr_shadow = _late_chase_corroboration(analysis, config, side)
        if corr is None:
            bar, bar_note = fixed_bar, ""
        else:
            # Per-vote drop: the timesfm vote (only present in corr_names when
            # tf_vote is on) lowers the bar by its OWN `late_chase_timesfm_drop`;
            # the chronos vote keeps the shared `drop`. This keeps the tf vote a
            # separate, weaker lever (0.03) so it releases only the
            # both-aligned rung instead of the shared 0.10's over-release.
            weighted_drop = (
                sum(tf_drop if nm == "timesfm_aligned" else drop for nm in corr_names)
                if tf_vote else corr * drop
            )
            bar = max(fixed_bar - weighted_drop, min_conf)
            bar_note = (f" (dynamic bar {bar:.2f} from {fixed_bar:.2f}, "
                        f"{corr} signal{'s' if corr != 1 else ''} aligned: "
                        f"{'+'.join(corr_names) if corr_names else 'none'})")
        # Tri-state bypass (2026-09-06): `bypass_late_trend_chase` true = live
        # bypass (existing behavior); false + `bypass_late_trend_chase_shadow_mode`
        # true = SHADOW — the trade is still blocked (byte-identical reason, so
        # external log parsers keep working) but a loud [gate][SHADOW] line
        # accrues the would-bypass decision for the promote/die call; both
        # false/absent = off (fail-safe default, pre-feature behavior). The
        # bool is authoritative: shadow only matters when the bool is false.
        # Rationale: the 2026-09-05 24h day review attributed n=20 chase-bypass
        # entries at −$67.64 (incl. both max_loss stops, both conf 0.78 vs the
        # dynamic 0.77 bar) vs normal entries at +$37.15 — the relaxation
        # admits exactly the late-top class it should guard; shadow accrues the
        # conf-vs-bar + coin distribution for replay before re-enabling.
        # COLLAPSED to one key (2026-11-07, owner ask t_71c6d8ab):
        # `bypass_late_trend_chase` = "live" | "shadow" | "off" (case-
        # insensitive; invalid string fails safe to off with a loud warning).
        # A legacy bool keeps this lane's historical composition: bool true =
        # live (sibling shadow key ignored for the DECISION — it only ever
        # logged refusals), bool false + shadow sibling = shadow accrual,
        # both false/absent = off. Rationale: bool true + stale-true sibling
        # logged floor-REFUSALS with "(shadow mode)" text that read as a
        # shadowed lane while the lane was demonstrably live (11-06 audit).
        _bmode = lane_mode(gate, "bypass_late_trend_chase",
                           "bypass_late_trend_chase_shadow_mode",
                           legacy="bool_authoritative")
        tape_note = ""
        if conf >= bar and _bmode != "off":
            bypassed = (_bmode == "live")
            # BTC-loudness meta-gate on the bypass (2026-09-13, spec
            # .hermes/specs/late-chase-btc-tape-gate.md): consulted ONLY at
            # bypass candidates (conf >= bar); master flag off ⇒ returns
            # (True, "") with no fetch — byte-identical to before. A DENY
            # suppresses even a live bypass; shadow mode never changes the
            # outcome, it only annotates the accrual line with TAPE=verdict.
            _allowed, tape_note = _late_chase_tape_gate(
                gate, coin, side, conf, bar, suppresses=bypassed)
            if bypassed and not _allowed:
                bypassed = False
            # Composite-score floor (2026-09-14): a zero-composite candidate
            # has NO setup evidence at all — see helper docstring for the
            # cohort numbers. Runs after the tape gate so both annotations
            # land on shadow accruals; floor off ⇒ no-op, byte-identical.
            _allowed_c, comp_note = _late_chase_composite_gate(
                gate, coin, side, conf, bar, score, suppresses=bypassed)
            if bypassed and not _allowed_c:
                bypassed = False
            # Fired-trigger evidence floor (2026-10-27, B.49 ruling): a
            # zero-trigger bypass admit has NO setup evidence beyond the LLM
            # verdict itself — see helper docstring for the cohort numbers.
            # Runs after the composite gate so both annotations land on
            # shadow accruals; knob off ⇒ no-op, byte-identical.
            _allowed_t, trig_note = _late_chase_trigger_gate(
                gate, coin, side, conf, bar, analysis, suppresses=bypassed)
            if bypassed and not _allowed_t:
                bypassed = False
            # Sustained-fuel floor (2026-10-29, B.23 rerun owner ruling): the
            # bypass releases only to admits with continuation fuel fired
            # (default: daily_mover) — a fresh blip inside a late trend is
            # the naked-chase class; see helper docstring for the cohort
            # numbers. Runs after the trigger gate (strictly tighter when
            # both are on); knob off ⇒ no-op, byte-identical.
            _allowed_f, fuel_note = _late_chase_fuel_gate(
                gate, coin, side, conf, bar, analysis, suppresses=bypassed)
            if bypassed and not _allowed_f:
                bypassed = False
            if bypassed:
                logger.info(f"[executor] late-trend chase bypassed on {coin} "
                            f"(conf {conf:.2f} >= bar {bar:.2f}){bar_note}"
                            f"{tape_note}{comp_note}{trig_note}{fuel_note}")
                # B.27 scope-knob tag (2026-09-21): this entry got in via the
                # late-chase bypass — carried on the analysis dict so the open
                # path can hand it to select_exit_params(entry_class=...). Only
                # set when the bypass is LIVE (shadow accruals never tag);
                # harmless extra key if no regime_aware.scope is configured.
                analysis["_entry_class"] = "late_chase"
            elif _bmode == "shadow":
                logger.warning(
                    f"[gate][SHADOW] late_chase_bypass WOULD HAVE BYPASSED "
                    f"{coin} {side.upper()}: conf {conf:.2f} >= bar "
                    f"{bar:.2f}{bar_note}{tape_note}{comp_note}{trig_note}{fuel_note} — NOT "
                    f"bypassing (shadow mode), live rule stands")
            elif not (_allowed and _allowed_c and _allowed_t and _allowed_f):
                # Lane is LIVE but a floor refused: accrue exactly what the
                # pre-floor rule would have released. This refusal accrual
                # priced the floors on 11-06 (29 refused decisions =
                # $45.09 saved / $0.98 forgone, t_71c6d8ab). Prefix kept
                # parser-identical; only the suffix names the real reason.
                logger.warning(
                    f"[gate][SHADOW] late_chase_bypass WOULD HAVE BYPASSED "
                    f"{coin} {side.upper()}: conf {conf:.2f} >= bar "
                    f"{bar:.2f}{bar_note}{tape_note}{comp_note}{trig_note}{fuel_note} — NOT "
                    f"bypassing (floor refused; pre-floor rule would have "
                    f"released)")
        else:
            bypassed = False
        if not bypassed:
            # Log-only counterfactual (never changes pass/fail): timesfm
            # aligned this late-chase entry but its vote is not counted
            # (late_chase_timesfm_vote off) — had it counted, the bar would
            # have been `tf_drop` lower (its own knob, NOT the shared drop)
            # and this block may have released. Strictly rescue-side: the
            # candidate bar is the live bar minus the tf contribution and is
            # always <= the live bar (tf_drop is a positive, smaller lever;
            # if the tf vote were ever sized above the shared drop, the
            # guard below keeps the marker off rather than ever ADD a block).
            # Accrue these against P/L before flipping the vote on
            # (2026-09-02 two-model sweep).
            if (corr is not None and corr_shadow and tf_drop > 0
                    and tf_drop <= drop
                    and conf >= max(bar - tf_drop, min_conf)):
                logger.warning(
                    f"[gate][COUNTERFACTUAL] late_chase block RESCUED by "
                    f"timesfm additive vote for {coin} {side.upper()}: conf "
                    f"{conf:.2f} < live bar {bar:.2f} but >= candidate bar "
                    f"{max(bar - tf_drop, min_conf):.2f} "
                    f"({'+'.join(corr_shadow)}) — live rule stands, vote-on "
                    f"rule would have passed")
            # B.27 shadow accrual (log-only; flag off => no-op, byte-identical):
            # volume-accumulation WOULD-RELEASE line for the promote/die cohort.
            _late_chase_volume_accrual(gate, coin, side, conf, bar)
            return (f"runner_gate_blocked (late trend-only chase; no fresh "
                    f"breakout/burst, conf {conf:.2f}, bar {bar:.2f}){bar_note}")
    else:
        bypassed = False

    # Mover-bypass shadow (kanban t_b7876025, 2026-10-20): the CONF-BYPASS-BARS
    # state sweep (t_ec2c8bbf) measured the mover lane's released conf bands
    # ALL net-negative on the pplx seat's scale (-1.52/-1.56/-2.69 per trade,
    # worse as conf rises — conf uninformative-to-inverted, mirror of the trap
    # finding). `runner_entry_gate.mover_bypass_shadow_mode: true` converts the
    # structured_daily_mover admission into a shadow accrual: the entry falls
    # to the SAME byte-identical block reason it would get without the mover
    # term (external parsers keep working) while a loud [gate][SHADOW] line
    # accrues the would-admit cohort for the promote/die call — same doctrine
    # as bypass_late_trend_chase_shadow_mode (t_954c9739 precedent: shadow the
    # release, keep the counterfactual data accruing). Key absent/false =
    # live admission, byte-identical to before. COLLAPSED to one key
    # (2026-11-07, t_71c6d8ab): `mover_bypass` = "live" | "shadow" | "off";
    # "off" treats the mover term as ABSENT (byte-identical block below, no
    # accrual line). Legacy sibling keeps its historical meaning.
    # Fires ONLY where the mover
    # term is decisive (not fresh, not bypassed): fresh-impulse admits and the
    # late-chase bypass lane are untouched; a bypassed uptrend mover long was
    # admitted by the late-chase bar, not by this term.
    _mmode = lane_mode(gate, "mover_bypass", "mover_bypass_shadow_mode",
                       legacy="structural_shadow_only")
    if _mmode == "off" and structured_daily_mover:
        structured_daily_mover = False
    if (structured_daily_mover and not fresh_impulse and not bypassed
            and _mmode == "shadow"):
        logger.warning(
            f"[gate][SHADOW] mover_bypass WOULD HAVE ADMITTED {coin} LONG: "
            f"conf {conf:.2f} >= bar "
            f"{float(gate.get('mover_min_confidence', 0.80)):.2f}, score "
            f"{score:.0f}, slow {slow_count} — NOT admitting (shadow mode; "
            f"live rule blocks)")
        return (f"runner_gate_blocked (needs volume+breakout/burst "
                f"and structure; score={score:.0f}, slow={slow_count})")

    # Only require fresh impulse structure if we didn't just bypass above.
    if not (fresh_impulse or structured_daily_mover):
        if not bypassed:
            if not (structured_runner or structured_daily_mover):
                return (f"runner_gate_blocked (needs volume+breakout/burst "
                        f"and structure; score={score:.0f}, slow={slow_count})")
    return ""


def _dv_trap_veto_reason(analysis: Dict[str, Any], config: Dict[str, Any]) -> str:
    """Decision-voice entry trap-veto (clef-gate scope Change 2).

    The Clef-family decision voice (decision_voice.py, /v1/systemone) answers
    a `trap` noul per scan — "is ENTERING this setup right now actively
    dangerous". Evidence: WATCHLIST §C.19 gauntlet + overlay costing — trap
    >= 0.40 veto removes -$3.98 of the gated walk book's -$4.68 (clef as
    ENTRY DECIDER was rejected; as trap-veto it is the whole win).

    The bar travels with the OBSERVER's model profile (owner call
    2026-10-18): config-models/<dv profile>.json -> "trap_veto":
      {"mode": "shadow"|"live"|"off", "threshold": X}
      shadow -> log WOULD-BE-BLOCKED, allow the trade (the counterfactual
                join prices it against real close rows — the
                B.10/momentum_reentry pattern).
      live   -> hard block; the reason string flows into the existing
                runner_gate_blocked forensics path.
      off / threshold 0 or absent -> gate inert (no line at all).
    A malformed mode logs LOUD and fail-safes to shadow — never blocks on
    garbage. `decision_voice_gate.enabled` stays the master kill.
    Threshold lives in config, NOT baked in code (raw trap noul is logged,
    so every threshold variant is priced offline).

    FAIL-OPEN by doctrine: no dv row (observer off/failed) or a missing trap
    scalar = "no observation", never a block. Never raises.
    """
    try:
        gate = (config.get("decision_voice_gate") or {})
        if not bool(gate.get("enabled", False)):
            return ""
        from hermes_trader.agents.decision_voice import dv_gate_block
        tv = dv_gate_block("trap_veto", config)
        dv = analysis.get("decision_voice_at_entry") or {}
        trap = dv.get("trap")
        if trap is None:
            return ""  # fail-open: no observation
        threshold = float(tv.get("threshold") or 0.0)
        if threshold <= 0:
            return ""  # no profile block / threshold 0 = gate inert
        mode = str(tv.get("mode") or "shadow").strip().lower()
        if mode == "off":
            return ""
        if mode not in ("shadow", "live"):
            logger.warning(
                f"[gate] dv_trap_veto: dv profile trap_veto mode "
                f"{tv.get('mode')!r} (expected shadow|live|off) — fail-safe "
                f"to shadow, NOT blocking")
            mode = "shadow"
        trap = float(trap)
        if trap < threshold:
            return ""
        coin = analysis.get("coin") or "unknown"
        side = (analysis.get("side") or "long")
        conf = float(analysis.get("confidence", 0) or 0)
        score = float(analysis.get("composite_score", 0) or 0)
        if mode == "shadow":
            logger.warning(
                f"[gate][SHADOW] dv_trap_veto WOULD BE BLOCKED {coin} "
                f"{str(side).upper()}: trap {trap:.2f} >= {threshold:.2f}, "
                f"conf {conf:.2f}, composite {score:.0f}, "
                f"pid {analysis.get('perception_id', 'unknown')} — "
                f"NOT blocking (shadow accrual, clef-gate); live rule stands")
            return ""
        return (f"dv_trap_veto (trap {trap:.2f} >= {threshold:.2f})")
    except Exception as e:  # noqa: BLE001 — a broken gate never costs/blocks a trade
        logger.debug(f"[executor] dv_trap_veto gate failed for "
                     f"{analysis.get('coin')}: {e}")
        return ""


def _exit_type(reason: str) -> Optional[str]:
    """Coarse exit class from the leading token of a close reason string.

    "max_loss (7.05% spot / …)" → "max_loss"; "ai_close: …" → "ai_close";
    "operator_close:losing" → "operator_close"; "" → None.
    """
    if not reason:
        return None
    return reason.split(" ", 1)[0].split(":", 1)[0]


# Full-close booking dedupe (B.36 double-book class). coin_side_entry_px ->
# monotonic ts of the last BOOKED full close. A second booked full close of
# the SAME position (same coin/side/entry_px) within the window books
# NOTHING: on 2026-10-03 the killswitch flattened MON, the same-tick
# rehydrate re-synthesized the tracker from a stale position read, and the
# second flatten booked a SECOND CLOSE row — double-counted PnL feeding the
# daily-PnL comparator and the ledger. The reduce-only ORDER still goes to
# the exchange (flattening safety > ledger hygiene; a still-open position
# must get closed), only the BOOKING is deduped. Keyed on entry_px so a
# legitimate re-entry (different entry) books normally. Partial slices are
# NOT stamped — the DSL's follow-up close of the residual must book too.
# @_serialized already serializes callers, so no lock is needed.
_RECENTLY_CLOSED_WINDOW_S = 600.0
_recently_closed_full: Dict[str, float] = {}


def was_recently_booked_close(coin: str, side: str, entry_px: float) -> bool:
    """True when close_position_market booked a FULL close for this exact
    position (coin/side/entry_px) within the dedupe window. The stale-settle
    path consults this so a fill already booked by the executor's flatten is
    never booked a second time as an exchange_close — the actual §B.36 shape
    on 2026-10-03 was killswitch_daily_loss (20:12:20) + stale-settle
    exchange_close (20:17:42) for the SAME fill."""
    try:
        key = f"{coin}_{side}_{float(entry_px):.10g}"
    except (TypeError, ValueError):
        return False
    return (time.monotonic() - _recently_closed_full.get(key, 0.0)) < _RECENTLY_CLOSED_WINDOW_S


def _settle_exchange_side_flat(coin: str, state: Dict[str, Any]) -> bool:
    """Flat exchange read + LIVE DSL tracker = an exchange-side close.

    The position left the exchange WITHOUT going through
    close_position_market — the usual shape is the exchange-side SL/TP
    trigger bracket filling seconds before a bot close lands
    (UNI 2026-10-15 14:47:49Z: the SL trigger filled 42s BEFORE the
    dsl-fast max_loss close; the close hit `already_flat`, dropped the
    tracker, and booked NOTHING — the settle_stale_closes net never saw
    the tracker because the deregister destroyed the only evidence,
    leaving a ghost OPEN with no CLOSE row and no loss cooldown).

    Settle it NOW through the SAME stale-close path
    rehydrate_from_exchange uses (fill attribution from userFills, CLOSE
    row + outcome store, loss cooldown, B.36 double-book guard) at the
    moment of detection instead of waiting for the startup reconcile.

    Conservative, mirroring the existing rules:
    - No live tracker for this coin → nothing to settle; the plain stale
      tracker drop behaves exactly as before.
    - Untrusted read (equity <= 0 — a failed read looks exactly like a
      flat account, same rule as the no-fill verification branch) →
      trackers KEPT, next cycle reconciles.
    - Settled → that tracker is deregistered here. Unsettled ones are
      KEPT so rehydrate_from_exchange retries next cycle (the fill may
      not have propagated to userFills yet). NEVER deregister an
      unsettled tracker — that is exactly the evidence-destroying
      behavior this function exists to kill.

    Returns True when trackers were kept (caller must NOT deregister);
    False when it is safe for the caller to drop them.
    """
    from hermes_trader.agents import dsl_exit
    recs = []
    for side in ("long", "short"):
        t = dsl_exit._active_positions.get(f"{coin}_{side}")
        if t is not None:
            recs.append({
                "kind": "stale_close",
                "coin": t.coin, "side": t.side,
                "entry_px": t.entry_px, "size": abs(t.size),
                "leverage": int(getattr(t, "leverage", 0) or 1),
                "entry_time": t.entry_time,
            })
    if not recs:
        return False
    if not _confirmed_positive_equity(state):
        logger.warning(
            f"[executor] {coin}: exchange read flat but {len(recs)} live "
            f"tracker(s) and equity read untrusted — trackers KEPT "
            f"(reconciles next cycle)")
        return True
    logger.warning(
        f"[executor] {coin}: exchange read flat with live tracker(s) — "
        f"settling as exchange-side close (no order sent)")
    from hermes_trader.stale_close_settle import settle_stale_closes
    settled = settle_stale_closes(recs, memory=memory,
                                  read_agent_config=read_agent_config)
    settled_keys = {f"{s.get('coin')}_{s.get('side')}" for s in settled}
    for k in settled_keys:
        _c, _, _side = k.rpartition("_")
        if _c == coin and _side in ("long", "short"):
            deregister_position(coin, _side)
    if len(settled) < len(recs):
        logger.warning(
            f"[executor] {coin}: exchange-side close not attributable to a "
            f"fill yet — remaining tracker(s) KEPT for next-cycle settle")
        return True
    return False


@_serialized
def close_position_market(coin: str, exit_reason: str = "") -> Dict[str, Any]:
    """Market-close any open perp position for `coin`. Deregisters the DSL tracker on success.

    `exit_reason` (optional, caller-supplied) is recorded verbatim on the
    outcome store and the append-only ledger so a CLOSE row answers "why did
    this exit?" without log archaeology (DSL reasons arrive e.g. as
    "max_loss (…% spot / …% ROE)"; kill-switch / rotation / operator / AI
    closes supply their own tokens). Empty string = reason unknown — the
    ledger row then carries exit_reason=null, exit_type=null (back-compat).

    Returns include `entry_px`, `fill_px`, and `realized_pnl_pct` (leveraged,
    net of taker fees) whenever the close fills with a parseable avgPx — so the
    trading loop can log the actual realized PnL instead of an estimate based
    on the pre-trade mid.

    A result with NO fill evidence (ok:True, no avgPx — the reduce-only order
    matched nothing) is verified against the exchange before the tracker is
    dropped: position still open → `noop: no_fill_position_still_open`,
    tracker + SL/TP kept; confirmed flat → `noop:
    no_fill_position_already_flat`. A no-op close never books realized PnL.
    """
    user = resolve_user_address()
    if not user:
        return {"ok": False, "coin": coin, "error": "no_user_address"}

    # include_hip3=True so we can resolve HIP-3 positions (xyz:MU, vntl:*, ...).
    # Without this every close call for a HIP-3 position would fall into the
    # `already_flat` branch even when the position is real.
    state = fetch_account_state(user, include_hip3=True)
    pos = next(
        (p for p in state.get("asset_positions", [])
         if p.get("position", {}).get("coin") == coin),
        None,
    )
    if not pos:
        # A LIVE tracker here means the position left the exchange WITHOUT this
        # function. The settle helper keeps trackers on an untrusted read (including
        # inf/nan equity) instead of destroying the evidence.
        if not _confirmed_positive_equity(state):
            if _settle_exchange_side_flat(coin, state):
                return {"ok": False, "coin": coin, "noop": "already_flat_settle_pending"}
            return {"ok": False, "coin": coin, "error": "account_read_unconfirmed"}
        if _settle_exchange_side_flat(coin, state):
            return {"ok": True, "coin": coin, "noop": "already_flat_settle_pending"}
        # Nothing to settle — drop any stale tracker so we don't keep retrying.
        deregister_position(coin, "long")
        deregister_position(coin, "short")
        return {"ok": True, "coin": coin, "noop": "already_flat"}

    szi = _finite_float(pos["position"].get("szi"))
    entry_px = _finite_float(pos["position"].get("entryPx"))
    if szi is None or entry_px is None or entry_px <= 0:
        return {"ok": False, "coin": coin, "error": "bad_szi"}
    if szi == 0:
        if not _confirmed_positive_equity(state):
            return {"ok": False, "coin": coin, "error": "account_read_unconfirmed"}
        # Same shape as `not pos` above: flat read + live tracker = an
        # exchange-side close that never went through this function.
        if _settle_exchange_side_flat(coin, state):
            return {"ok": True, "coin": coin, "noop": "zero_szi_settle_pending"}
        deregister_position(coin, "long")
        deregister_position(coin, "short")
        return {"ok": True, "coin": coin, "noop": "zero_szi"}

    is_long = szi > 0
    side = "long" if is_long else "short"
    mid_price = _finite_float(get_hl_price(coin))
    if mid_price is None or mid_price <= 0:
        return {"ok": False, "coin": coin, "error": f"invalid_price_for_{coin}"}

    # Look up tracker leverage before close so the realized PnL can be computed
    # at the right multiplier even after deregister.
    from hermes_trader.agents import dsl_exit
    tracker = dsl_exit._active_positions.get(f"{coin}_{side}")
    leverage = tracker.leverage if tracker else 1

    # reduce_only: a close must only FLATTEN. Without it, the $10-min size floor in
    # place_hl_order overshoots a sub-$10 position and flips it to the opposite side
    # (the BIRD short<->long churn loop). reduce_only makes HL ignore the excess.
    res = place_hl_order(is_buy=not is_long, size=abs(szi), mid_price=mid_price, coin=coin,
                         reduce_only=True)
    out: Dict[str, Any] = {**res, "coin": coin, "side": side,
                            "entry_px": entry_px, "leverage": leverage}

    if res.get("ok"):
        raw_fill_px = res.get("avg_px")
        raw_fill_sz = res.get("total_sz")
        fill_px = _finite_float(raw_fill_px)
        filled_sz = _finite_float(raw_fill_sz)
        requested_sz = abs(szi)

        if raw_fill_px is None and raw_fill_sz is None:
            # A close with NO fill evidence (ok:True but no avgPx/total_sz) is
            # verified against the exchange before it is treated as a close.
            post = fetch_account_state(user, include_hip3=True) or {}
            if not _confirmed_positive_equity(post):
                logger.error(f"[executor] {coin} close: no fill evidence AND "
                             "post-close account read failed/empty — cannot "
                             "confirm flat; tracker + bracket KEPT")
                out["ok"] = False
                out["noop"] = "no_fill_postread_failed"
                return out
            post_pos = next(
                (p for p in post.get("asset_positions", [])
                 if p.get("position", {}).get("coin") == coin),
                None,
            )
            post_szi = 0.0
            if post_pos:
                post_szi = _finite_float(post_pos["position"].get("szi"))
            if post_pos and not _position_entry_px_valid(post_pos["position"]):
                logger.warning(f"[executor] {coin} close: malformed post-read entryPx — "
                               "no-op, tracker + bracket KEPT")
                out["noop"] = "no_fill_position_still_open"
                return out
            if post_pos and (post_szi is None or post_szi != 0):
                logger.warning(f"[executor] {coin} close: no fill evidence and "
                               f"post-read position size {post_szi!r} — no-op, tracker kept")
                out["noop"] = "no_fill_position_still_open"
                return out
            if _settle_exchange_side_flat(coin, post):
                out["noop"] = "already_flat_settle_pending"
                return out
            deregister_position(coin, side)
            cancel_open_orders_for_coin(coin)
            out["noop"] = "no_fill_position_already_flat"
            return out

        # Invalid fill details are not evidence of a flat book. In particular,
        # negative/boolean/NaN prices and sizes must not be booked or cleaned up.
        if fill_px is None or fill_px <= 0:
            out["noop"] = "invalid_fill_price"
            logger.warning(f"[executor] {coin} close: invalid fill price "
                           f"{raw_fill_px!r}; tracker + bracket KEPT")
            return out
        if filled_sz is None or filled_sz <= 0:
            out["noop"] = "fill_size_unconfirmed"
            logger.warning(f"[executor] {coin} close: unknown fill size "
                           f"{raw_fill_sz!r}; tracker + bracket KEPT, no CLOSE booked")
            return out
        if filled_sz > requested_sz and not math.isclose(
                filled_sz, requested_sz, rel_tol=1e-9, abs_tol=1e-12):
            out["noop"] = "fill_size_unconfirmed"
            logger.warning(f"[executor] {coin} close: overfilled close "
                           f"{filled_sz:g} of requested {requested_sz:g}; "
                           "no confirmation or CLOSE booked")
            return out

        _partial = (filled_sz < requested_sz and not math.isclose(
            filled_sz, requested_sz, rel_tol=1e-9, abs_tol=1e-12))
        _closed_sz = filled_sz if _partial else requested_sz
        if _partial:
            # A real partial fill may book its realized slice below, but it is
            # explicitly NOT a confirmed flat book: keep tracker + bracket.
            out["noop"] = "partial_fill_position_still_open"
            logger.warning(f"[executor] {coin} close: partial fill "
                           f"{filled_sz:g} of requested {requested_sz:g}; "
                           "booking slice only, tracker + bracket KEPT")

        # Full close — drop the tracker and clear the stranded reduce-only
        # SL/TP bracket so stale orders don't reject a future reduce-only
        # order on this coin.
        if not _partial:
            deregister_position(coin, side)
            cancel_open_orders_for_coin(coin)
            # BOOKING dedupe (B.36): a second booked full close of the SAME
            # position (coin/side/entry_px) within the window books nothing.
            # The order above still went to the exchange (flatten safety),
            # but the ledger/outcome-store row is skipped — the 2026-10-03
            # killswitch + rehydrate re-synth double-booked MON's close.
            _dedupe_key = f"{coin}_{side}_{entry_px:.10g}"
            _now_mono = time.monotonic()
            _prev_ts = _recently_closed_full.get(_dedupe_key, 0.0)
            if _now_mono - _prev_ts < _RECENTLY_CLOSED_WINDOW_S:
                logger.warning(
                    f"[executor] {coin} {side}: duplicate full close "
                    f"{_now_mono - _prev_ts:.0f}s after a booked close of the "
                    f"same position (entry {entry_px}) — order sent, NOT "
                    f"re-booking (B.36 dedupe)")
                out["noop"] = "duplicate_close_recent"
                return out
            _recently_closed_full[_dedupe_key] = _now_mono
            # prune stale stamps
            for _k in [k for k, ts in _recently_closed_full.items()
                       if _now_mono - ts >= _RECENTLY_CLOSED_WINDOW_S]:
                _recently_closed_full.pop(_k, None)
        if fill_px and entry_px > 0:
            # Book the realized slice at the actual fill price (avg_px), not the
            # pre-trade mid, on exactly what closed.
            # Spot move from the perspective of the position: long earns when
            # mark rises, short earns when mark falls.
            if is_long:
                spot_pct = (fill_px - entry_px) / entry_px * 100
            else:
                spot_pct = (entry_px - fill_px) / entry_px * 100
            # 2 round-trip taker fills at 2.5bps × leverage
            fees_pct = 0.025 * 2 * leverage
            out["fill_px"] = fill_px
            out["spot_pct"] = round(spot_pct, 4)
            out["realized_pnl_pct"] = round(spot_pct * leverage - fees_pct, 4)
            out["fees_pct"] = round(fees_pct, 4)
            # ── Trade-outcome store ─────────────────────────────────────────
            # Persist the realized exit so win-rate / payoff / risk-of-ruin /
            # Phase-3 stats have a real source (trades[].pnl was never written).
            # Single chokepoint → covers DSL, AI-close, and kill-switch exits.
            # Wrapped: a bookkeeping failure must never abort a close.
            try:
                _notional_entry = _closed_sz * entry_px
                _closed_at = int(time.time() * 1000)
                # Pull the entry-context snapshot (entry time + signals at entry +
                # enforcement) so this outcome row is self-contained for the forward
                # signal backtest. Empty {} for positions opened before this shipped.
                _ec = memory.pop_entry_context(coin, side)
                _entry_time = _ec.get("entry_time")
                _hold_min = (round((_closed_at - _entry_time) / 60000.0, 1)
                             if _entry_time else None)
                _gross_pnl_usd = _notional_entry * spot_pct / 100.0
                _fee_usd = _notional_entry * (fees_pct / max(leverage, 1)) / 100.0
                _funding_cost_usd = (
                    round(_ec["funding_rate_hr"]
                          * (_hold_min / 60.0 if _hold_min else 0)
                          * _notional_entry
                          * (1 if is_long else -1), 4)
                    if _ec.get("funding_rate_hr") is not None else None
                )
                _net_pnl_usd = _gross_pnl_usd - _fee_usd
                if _funding_cost_usd is not None:
                    _net_pnl_usd -= _funding_cost_usd
                memory.record_close({
                    "coin": coin, "side": side,
                    "entry_px": entry_px, "exit_px": fill_px,
                    "size_coin": _closed_sz, "notional_usd": round(_notional_entry, 4),
                    "spot_pct": out["spot_pct"],
                    "realized_pnl_pct": out["realized_pnl_pct"],   # leveraged, net fees
                    "realized_pnl_usd": round(_net_pnl_usd, 4),
                    "gross_pnl_usd": round(_gross_pnl_usd, 4),
                    "fee_usd": round(_fee_usd, 4),
                    "leverage": leverage,
                    "closed_at": _closed_at,
                    # why this exit happened (DSL reason verbatim, or the
                    # caller's token) + a coarse class for easy grouping:
                    # "max_loss (…% spot …)" → "max_loss".
                    "exit_reason": exit_reason or None,
                    "exit_type": _exit_type(exit_reason),
                    # forward-backtest fields:
                    "entry_time": _entry_time,
                    "hold_minutes": _hold_min,
                    "signals_at_entry": _ec.get("signals") or {},
                    "enforcement_at_entry": _ec.get("enforcement") or {},
                    "forced_override": _ec.get("forced_override"),
                    # execution-quality + regime (the audit data items a/c/d):
                    "entry_slip_bps": _ec.get("entry_slip_bps"),
                    "exit_slip_bps": (round((((fill_px - mid_price) / mid_price * 1e4)
                                             * (1 if is_long else -1)) * -1, 1)
                                      if (fill_px and mid_price) else None),
                    "regime_at_entry": _ec.get("regime"),
                    "is_hip3": ":" in coin,
                    # A/B duelist: the second model's verdict at entry (see
                    # research.py's duelist_at_entry). The duel report computes
                    # its hypothetical P&L from this + the realized fields.
                    "duelist_at_entry": _ec.get("duelist"),
                    # Decision voice at entry (verdict + trap/close_now
                    # scalars) — the clef-gate offline join prices the
                    # trap-veto / close-veto counterfactuals from this.
                    "decision_voice_at_entry": _ec.get("decision_voice"),
                    "perception_id": _ec.get("perception_id"),
                    # funding carry: rate_hr × hold_hrs × notional × side (long pays
                    # when rate>0). Estimate (entry-rate held constant over the hold).
                    "funding_cost_usd": _funding_cost_usd,
                })
                # Append-only ledger (separate from operational memory)
                try:
                    record_close(
                        coin=coin,
                        side=side,
                        entry_px=entry_px,
                        exit_px=fill_px,
                        notional_usd=round(_notional_entry, 4),
                        realized_pnl_pct=out["realized_pnl_pct"],
                        realized_pnl_usd=round(_net_pnl_usd, 4),
                        spot_pct=out["spot_pct"],
                        hold_minutes=_hold_min,
                        leverage=leverage,
                        fee_usd=round(_fee_usd, 4),
                        funding_cost_usd=_funding_cost_usd,
                        exit_reason=exit_reason or None,
                        exit_type=_exit_type(exit_reason),
                        perception_id=_ec.get("perception_id"),
                    )
                except Exception as _lc_e:
                    logger.debug(f"[executor] ledger record_close failed (non-fatal): {_lc_e}")
            except Exception as _rc_e:
                logger.warning(f"[outcome-store] record_close failed for {coin} (non-fatal): {_rc_e}")
            # Loss cooldown: a losing close arms an extended re-entry block on
            # this coin (config `loss_cooldown_min`, 0 = off). Anti-revenge rule:
            # TON was churned 3x in one day because the standard cooldown expired
            # and the AI re-bought the same falling name each time.
            # A max_loss (stop) close arms the LONGER `stop_loss_cooldown_min`
            # window when set — a stopped name is the falling-knife case the
            # plain cooldown was calibrated for, and re-entry into the same
            # regime is what compounds stop clusters (2026-09 ledger: top-5
            # stop coins held 53% of all stop losses).
            if out["realized_pnl_pct"] < 0:
                try:
                    _acfg = read_agent_config()
                    lc_min = float(_acfg.get("loss_cooldown_min", 0) or 0)
                    if _exit_type(exit_reason) == "max_loss":
                        lc_min = max(lc_min, float(_acfg.get("stop_loss_cooldown_min", 0) or 0))
                    if lc_min > 0:
                        until = int(time.time() * 1000 + lc_min * 60_000)
                        memory.set_loss_cooldown(coin, until)
                        logger.info(f"[executor] loss cooldown armed on {coin}: "
                                    f"{lc_min:.0f}min (closed {out['realized_pnl_pct']:.2f}%)")
                except Exception as e:
                    logger.warning(f"[executor] loss-cooldown arm failed for {coin}: {e}")
    return out
