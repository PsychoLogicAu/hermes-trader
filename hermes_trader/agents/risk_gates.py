"""Risk gates — every gate is a pure function returning {pass, reason?}.

All gates are evaluated; results are collected for telemetry (no short-circuit).
"""

from __future__ import annotations

import logging
import math
import time
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional

from hermes_trader.agents.config_store import (
    JsonUnderflowFloat,
    apply_seat_gate_bars,
    canonical_config_key,
    canonicalize_neutral_keys,
    effective_conf_floor,
    is_json_number_lexeme,
    is_neutral_config_key,
    is_nonzero_underflow,
    parse_confidence_floor,
    read_model_profile_for_model,
)

GateResult = Dict[str, Any]  # {pass: bool, reason?: str}

logger = logging.getLogger(__name__)

_BAD_CFG = object()

# These bars are consumed directly by nested classic gates.  The general and
# side-specific runner floors are deliberately excluded: their resolver has
# documented fail-through precedence, and re-validating the raw values here
# would change that contract.  aligned_min_conf also keeps its existing
# decision_profile_snapshot_aligned_min_conf_invalid error path.
_STRICT_NESTED_CONFIDENCE_KEYS = frozenset({
    "min_conf", "minConf",
    "counter_regime_min_conf", "counterRegimeMinConf",
    "crowded_with_min_conf", "crowdedWithMinConf",
    "bypass_low_volume_min_conf", "bypassLowVolumeMinConf",
    "conf_bar", "confBar", "escape_min_conf", "escapeMinConf",
    "neutral_low_conf_max", "neutralLowConfMax",
    "neutral_crowded_with_min_conf", "neutralCrowdedWithMinConf",
})
_STRICT_CONFIDENCE_ALIASES = {
    "minConf": "min_conf",
    "counterRegimeMinConf": "counter_regime_min_conf",
    "crowdedWithMinConf": "crowded_with_min_conf",
    "bypassLowVolumeMinConf": "bypass_low_volume_min_conf",
    "confBar": "conf_bar",
    "escapeMinConf": "escape_min_conf",
    "neutralLowConfMax": "neutral_low_conf_max",
    "neutralCrowdedWithMinConf": "neutral_crowded_with_min_conf",
}
_STRICT_NESTED_BOOLEAN_KEYS = frozenset({
    "neutral_crowded_with_shadow", "neutralCrowdedWithShadow",
})
_STRICT_NESTED_BOOLEAN_ALIASES = {
    "neutralCrowdedWithShadow": "neutral_crowded_with_shadow",
}


def _strict_nested_confidence_bar(raw: Any, key: str) -> float:
    """Return a finite [0,1] bar or fail the strict nested evaluation."""
    value = parse_confidence_floor(
        raw, allow_zero=True, strict_snapshot=True)
    if value is None:
        from hermes_trader.client.hl_client import SnapshotOnlyMarketError
        raise SnapshotOnlyMarketError(
            f"nested snapshot confidence bar {key} is invalid")
    return value


def _strict_nested_boolean(raw: Any, key: str) -> bool:
    """Require a JSON boolean instead of legacy truthiness coercion."""
    if not isinstance(raw, bool):
        from hermes_trader.client.hl_client import SnapshotOnlyMarketError
        raise SnapshotOnlyMarketError(
            f"nested snapshot boolean {key} is invalid")
    return raw


def _normalize_strict_nested_confidence_config(value: Any) -> Any:
    """Copy a snapshot config with strict gate-owned confidence bars parsed.

    JSON write/read can expose underflow as either JsonUnderflowFloat or its
    source string.  Parsing before any gate's legacy float()/or-default logic
    prevents both a zero gate-off bypass and a downstream TypeError.  Missing
    keys remain absent; cohort_admissions is a map of per-cohort floors.
    """
    if isinstance(value, dict):
        normalized = {}
        for key, item in value.items():
            if key in _STRICT_CONFIDENCE_ALIASES:
                parsed = _strict_nested_confidence_bar(item, key)
                canonical = _STRICT_CONFIDENCE_ALIASES[key]
                if canonical in value:
                    canonical_value = _strict_nested_confidence_bar(
                        value[canonical], canonical)
                    if canonical_value != parsed:
                        from hermes_trader.client.hl_client import SnapshotOnlyMarketError
                        raise SnapshotOnlyMarketError(
                            f"nested snapshot confidence alias conflict: {key}")
                    continue
                normalized[canonical] = parsed
            elif key in _STRICT_NESTED_BOOLEAN_ALIASES:
                parsed = _strict_nested_boolean(item, key)
                canonical = _STRICT_NESTED_BOOLEAN_ALIASES[key]
                if canonical in value:
                    canonical_value = _strict_nested_boolean(
                        value[canonical], canonical)
                    if canonical_value != parsed:
                        from hermes_trader.client.hl_client import SnapshotOnlyMarketError
                        raise SnapshotOnlyMarketError(
                            f"nested snapshot boolean alias conflict: {key}")
                    continue
                normalized[canonical] = parsed
            elif key == "cohort_admissions":
                if not isinstance(item, dict):
                    from hermes_trader.client.hl_client import SnapshotOnlyMarketError
                    raise SnapshotOnlyMarketError(
                        "nested snapshot cohort_admissions is invalid")
                normalized[key] = {
                    admission_key: _strict_nested_confidence_bar(
                        admission_value, f"cohort_admissions.{admission_key}")
                    for admission_key, admission_value in item.items()
                }
            elif key in _STRICT_NESTED_CONFIDENCE_KEYS:
                normalized[key] = _strict_nested_confidence_bar(item, key)
            elif key in _STRICT_NESTED_BOOLEAN_KEYS:
                normalized[key] = _strict_nested_boolean(item, key)
            else:
                normalized[key] = _normalize_strict_nested_confidence_config(item)
        return normalized
    if isinstance(value, list):
        return [_normalize_strict_nested_confidence_config(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_strict_nested_confidence_config(item) for item in value)
    return value


def _validate_raw_neutral_provenance(value: Any) -> None:
    """Validate raw neutral aliases before legacy canonicalization erases them."""
    if isinstance(value, dict):
        raw = getattr(value, "_raw_neutral", None)
        if raw:
            _normalize_strict_nested_confidence_config(raw)
        # A plain handoff may still contain the original aliases.  Validate
        # those keys too; provenance metadata is an additional raw-source
        # channel, not a substitute for validating the mapping itself.
        direct = {
            key: item for key, item in value.items()
            if is_neutral_config_key(key)
        }
        if direct:
            _normalize_strict_nested_confidence_config(direct)
        for item in value.values():
            _validate_raw_neutral_provenance(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_raw_neutral_provenance(item)


def _require_raw_neutral_provenance(value: Any) -> None:
    """Fail closed if a provenance-required snapshot was flattened to dict."""
    if isinstance(value, dict):
        if any(is_neutral_config_key(key) for key in value) and not getattr(
                value, "_raw_neutral", None):
            from hermes_trader.client.hl_client import SnapshotOnlyMarketError
            raise SnapshotOnlyMarketError(
                "nested snapshot raw neutral provenance is missing")
        for item in value.values():
            _require_raw_neutral_provenance(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _require_raw_neutral_provenance(item)



def _as_bool(raw: Any, default: bool = False) -> Any:
    """Strict config boolean: absent -> default; explicit false/true parsed;
    malformed -> _BAD_CFG so callers can fail OPEN instead of arming a gate."""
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
        return _BAD_CFG
    if isinstance(raw, (int, float)):
        return raw != 0
    return _BAD_CFG


def _num(raw: Any, default: Any, minimum: float = 0.0) -> Any:
    """Strict config number: absent -> default; malformed/non-finite/negative
    -> _BAD_CFG so the caller can select its posture."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return _BAD_CFG
    try:
        v = float(raw)
    except (TypeError, ValueError, OverflowError):
        return _BAD_CFG
    if not math.isfinite(v) or v < minimum:
        return _BAD_CFG
    return v


def _int(raw: Any, default: int, minimum: int = 1) -> Any:
    """Strict config integer: absent -> default; malformed/bool/too-small
    -> _BAD_CFG so the gate fails OPEN."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return _BAD_CFG
    try:
        v = int(raw)
    except (TypeError, ValueError, OverflowError):
        return _BAD_CFG
    if v < minimum:
        return _BAD_CFG
    return v


class GateContext:
    """Context passed to all risk gates."""
    def __init__(
        self,
        confidence: float,
        current_positions: List[Dict[str, Any]],
        trade_notional_usd: float,
        daily_pnl: float,
        market_volume_24h_usd: float,
        coin: str,
        trade_side: str,  # 'long' or 'short'
        has_binary_news_risk: bool,
        equity: float,
        total_open_notional: float,
        composite_score: float = 0.0,
        momentum_burst_fired: bool = False,
        volume_spike_fired: bool = False,
        breakout_fired: bool = False,
        # Fired-breakout direction + context (t_1999904f): "up"/"down"/None
        # from the trigger hit's side split, plus width/range-position/
        # freshness for the veto line. Default None = byte-identical for
        # every existing construction site; the direction gate is inert.
        breakout_side: Optional[str] = None,
        breakout_width_pct: Optional[float] = None,
        breakout_range_pos_pct: Optional[float] = None,
        breakout_bars_beyond: Optional[int] = None,
        slow_burn_fired: bool = False,
        whale_signal_fired: bool = False,
        binary_news_match: str = "",
        peak_daily_pnl: float = 0.0,
        chronos_median_pct: Optional[float] = None,
        chronos_spread_pct: Optional[float] = None,
        chronos_q10_path_pct: Optional[List[float]] = None,
        chronos_q90_path_pct: Optional[List[float]] = None,
        # Chronos-3 fields (version-tagged so the two forecasters stay distinct).
        # Same shape as the Chronos-2 fields above; defaults None = byte-identical
        # for every construction site that predates the Chronos-3 signal.
        chronos3_median_pct: Optional[float] = None,
        chronos3_spread_pct: Optional[float] = None,
        chronos3_q10_path_pct: Optional[List[float]] = None,
        chronos3_q90_path_pct: Optional[List[float]] = None,
        timesfm_q10_path_pct: Optional[List[float]] = None,
        timesfm_q90_path_pct: Optional[List[float]] = None,
        timesfm_median_pct: Optional[float] = None,
        tirex_q10_path_pct: Optional[List[float]] = None,
        tirex_q90_path_pct: Optional[List[float]] = None,
        timestral_q10_path_pct: Optional[List[float]] = None,
        timestral_q90_path_pct: Optional[List[float]] = None,
        duelist_verdict: Optional[str] = None,
        # The DUELIST's own confidence (t_848eb1c4). The live
        # duelist_veto_gate never reads it — it is keyed on OPPOSITE-SIDE
        # disagreement and escapes on the PRIMARY's conf. It is here for
        # abstention_veto_gate, whose key is the second voice's conf on its
        # own non-committal answer (measured 2026-11-06/07: the veto signal
        # is CEILING-keyed — the value sits in LOW-conf abstentions, and a
        # conf floor destroys the edge). Sourced from the same
        # `duelist_at_entry` snapshot as duelist_verdict (research.py);
        # default None = byte-identical for every other construction site,
        # and the gate fails open on it.
        duelist_confidence: Optional[float] = None,
        # Which duelist SEAT answered — the model name in the duel row
        # (`duelist_at_entry.model`). Under a seat-backup
        # (`llm.duelist.fallback`, t_848eb1c4) that is not necessarily the seat
        # the config names, and a confidence CEILING is compared against the
        # SECOND voice's own conf, so by the t_623a4dcf bar-ownership rule the
        # ceiling is looked up in THIS seat's model profile. None = seat unknown
        # → config block only (byte-identical for every other construction
        # site).
        duelist_model: Optional[str] = None,
        # Cohort admission (B.46): with-the-signal vwap entries carry the
        # cohort tag + answering model so the classic confidence gate can
        # apply the same model+cohort admission as the runner gate.
        # Default None = byte-identical for every other construction site.
        cohort_tag: Optional[str] = None,
        primary_model: Optional[str] = None,
        # State-admission clause (t_1999904f): the classic confidence gate
        # needs the same 24h-move state the runner-gate clause reads, or it
        # re-blocks every runner-gate admit at its own floor. Default
        # None/False = clause inert at every other construction site.
        daily_move_pct: Optional[float] = None,
        daily_mover_fired: bool = False,
        # Late-chase bypass lane tag (2026-10-27): the runner gate tags the
        # analysis dict `_entry_class = "late_chase"` when a candidate got in
        # via the LIVE late-trend-chase bypass (executor.py). Carried here so
        # a tail gate can price a LANE-SCOPED promotion — block only on this
        # admission class — while its universal posture stays shadow (B.49:
        # the universal promote is net-negative, the lane-scoped one is the
        # owner call). Default None = byte-identical for every other
        # construction site.
        entry_class: Optional[str] = None,
        # Runner -> classic handoff for the tape-age read. `loaded` is separate
        # from the value so a cached data gap (None) is not mistaken for an
        # unread context and fetched again.
        tape_age_h: Optional[float] = None,
        tape_age_h_loaded: bool = False,
        # Telemetry-only raw-input validity.  maybe_execute still uses its
        # legacy float coercion for the live gate, but malformed raw composite
        # values must not acquire rescue markers after that coercion.
        counter_regime_shadow_composite_valid: bool = True,
    ):
        self.confidence = confidence
        self.current_positions = current_positions
        self.trade_notional_usd = trade_notional_usd
        self.daily_pnl = daily_pnl
        self.peak_daily_pnl = peak_daily_pnl
        self.market_volume_24h_usd = market_volume_24h_usd
        self.coin = coin
        self.trade_side = trade_side
        self.has_binary_news_risk = has_binary_news_risk
        self.equity = equity
        self.total_open_notional = total_open_notional
        self.composite_score = composite_score
        self.momentum_burst_fired = momentum_burst_fired
        # Fresh-impulse trigger twins (volume_spike / breakout), carried for
        # the tail gates' impulse-class composite-escape denial — see
        # _tail_composite_escape_allowed. Default False = byte-identical
        # behaviour for every existing construction site.
        self.volume_spike_fired = volume_spike_fired
        self.breakout_fired = breakout_fired
        self.breakout_side = breakout_side
        self.breakout_width_pct = breakout_width_pct
        self.breakout_range_pos_pct = breakout_range_pos_pct
        self.breakout_bars_beyond = breakout_bars_beyond
        # True iff any 1h slow-burn trigger fired (volumeBuildup1h /
        # trendFlip1h / higherLows1h). Used as a counter-regime bypass: a
        # clean 1h accumulation pattern overrides the slow BTC proxy.
        self.slow_burn_fired = slow_burn_fired
        # True iff whale_index oi_funding_anomaly flagged this coin
        # (negative funding + flat price + high OI = whale accumulation).
        # Same gate-bypass role as slow_burn_fired; orthogonal signal.
        self.whale_signal_fired = whale_signal_fired
        # The headline + matched term that tripped the binary-news gate, for
        # log visibility ("which article blocked this?").
        self.binary_news_match = binary_news_match
        # Median move of this coin's Chronos-2 forecast, % vs last close.
        # Side-independent; fed by maybe_execute via get_chronos_signal_sync
        # (warm cache hit, or one bounded compute on a cold/expired cache —
        # never a cache-only peek, which raced the attach compute).
        # None = no usable forecast → chronos_mismatch_gate
        # has no opinion and passes.
        self.chronos_median_pct = chronos_median_pct
        # Chronos-2 p10-p90 spread, % vs last close (same warm sync read as
        # the median above). Fed to tail_spread_comparator (log-only, plan D4:
        # band-width veto vs quantile-path veto accrual). The ratio-aware
        # deadband counterfactual that also consumed it was removed 2026-09-18
        # (§C.1 die ruling). None = no spread (error signal) → consumers
        # have no opinion.
        self.chronos_spread_pct = chronos_spread_pct
        # Per-step Chronos-2 quantile paths, % vs last close (same sync read;
        # None on error signals / old shapes). Fed to
        # chronos_tail_trigger_gate — the shape-based counter-forecast veto
        # validated by the 2026-08-28 60-flag replay (adverse-quantile early
        # tail > path-mean > endpoint for loss avoidance).
        self.chronos_q10_path_pct = chronos_q10_path_pct
        self.chronos_q90_path_pct = chronos_q90_path_pct
        # Chronos-3 per-step quantile paths, % vs last close (same warm sync
        # pattern; None on error/disabled). Fed to
        # chronos3_tail_trigger_gate — a separate shadow accrual mirror so
        # the 3.x model's adverse tail is scored against the chronos-2 gate
        # and tirex on the SAME entries. Version-tagged fields never alias the
        # Chronos-2 ones.
        self.chronos3_median_pct = chronos3_median_pct
        self.chronos3_spread_pct = chronos3_spread_pct
        self.chronos3_q10_path_pct = chronos3_q10_path_pct
        self.chronos3_q90_path_pct = chronos3_q90_path_pct
        # TimesFM-3 per-step quantile paths, % vs last close (gate-side warm
        # sync read, same pattern as the chronos paths above; None on error
        # signals). Fed to forecast_agreement_veto_gate — the AND-agreement
        # tail veto from the 2026-09-02 two-model sweep.
        self.timesfm_q10_path_pct = timesfm_q10_path_pct
        self.timesfm_q90_path_pct = timesfm_q90_path_pct
        # Median move of this coin's TimesFM-3 forecast, % vs last close
        # (gate-side warm sync read, same pattern as chronos_median_pct and
        # the two q-path fields above). None = no usable forecast. Fed ONLY
        # to timesfm_mismatch_gate — the mirror of chronos_mismatch_gate on
        # the TimesFM signal. Shadow by default and shadow-CAPABLE (armed live
        # via timesfm_mismatch_gate.shadow_mode:false); a data gap can never
        # flag.
        self.timesfm_median_pct = timesfm_median_pct
        # TiRex 1.1 per-step quantile paths, % vs last close (gate-side warm
        # sync read from tirex_signal, same pattern as the chronos/timesfm
        # paths above; None on error/disabled). Fed to
        # tirex_tail_trigger_gate — chosen because in the 2026-09-16 MOE eval
        # (n=2,688 prod-regime anchors) tirex's adverse quantile beat every
        # other forecaster's at stop-out AUC on BOTH sides (long @3%: 0.898
        # vs chronos 0.863; short: 0.821 vs 0.797; paired bootstrap p<0.001).
        self.tirex_q10_path_pct = tirex_q10_path_pct
        self.tirex_q90_path_pct = tirex_q90_path_pct
        # Timestral-209M per-step quantile paths, % vs last close (gate-side
        # warm sync read from timestral_signal, same pattern as the
        # chronos/timesfm/tirex paths above; None on error/disabled). Fed to
        # timestral_tail_trigger_gate — accrual mirror so the newest
        # forecaster's adverse tail is scored against the armed chronos gate
        # and the tirex mirror on the SAME executed entries.
        self.timestral_q10_path_pct = timestral_q10_path_pct
        self.timestral_q90_path_pct = timestral_q90_path_pct
        # The A/B duelist's verdict at entry (LONG / SHORT / PASS / None),
        # carried from research.py's `duelist_at_entry` snapshot via
        # maybe_execute. None = the duelist is disabled or failed — the
        # veto has no opinion and passes.
        self.duelist_verdict = duelist_verdict
        # The duelist's OWN confidence (None = no verdict / older duel row).
        # Consumed only by abstention_veto_gate; duelist_veto_gate ignores
        # it (it escapes on the PRIMARY's conf).
        self.duelist_confidence = duelist_confidence
        self.duelist_model = duelist_model
        self.cohort_tag = cohort_tag
        self.primary_model = primary_model
        self.daily_move_pct = daily_move_pct
        self.daily_mover_fired = daily_mover_fired
        self.entry_class = entry_class
        # Lane-scoped-knob identity for the STATE-ADMISSION CLAUSE cohort
        # (t_fb899217). Declared here so the attribute always exists rather than
        # appearing mid-flight: `_state_conf_admission` sets it to
        # "state_admission" on an admit and `eval_all_gates` clears it per call.
        # Read by `_lane_identity_keys` for lane_min_short_volume_usd. Never
        # serialized into gate_results or the 'Trade result:' line.
        self.clause_tag: Optional[str] = None
        self.tape_age_h = tape_age_h
        self.tape_age_h_loaded = tape_age_h_loaded
        self.counter_regime_shadow_composite_valid = (
            counter_regime_shadow_composite_valid)


def _validate_decision_profile_snapshot(snapshot: Any) -> Optional[str]:
    """Validate the complete handoff required by a nested gate evaluation."""
    if not isinstance(snapshot, dict):
        return "missing_or_invalid_decision_profile_snapshot"
    config = snapshot.get("config")
    if not isinstance(config, dict) or not config:
        return "decision_profile_snapshot_config_invalid"
    for key in ("primary_profile", "duelist_profile"):
        if not isinstance(snapshot.get(key), dict):
            return f"decision_profile_snapshot_{key}_invalid"
    floor = snapshot.get("confidence_floor")
    # Direct snapshot floors remain numeric-only; valid numeric strings are a
    # resolver/profile input concern, not a reason to broaden this boundary.
    if isinstance(floor, bool) or not isinstance(floor, (int, float)):
        return "decision_profile_snapshot_confidence_floor_invalid"
    floor_value = parse_confidence_floor(floor, allow_zero=True)
    # Zero is the documented general-gate-off value; negative and >1 floors,
    # non-finite values, overflow, and nonzero underflow are invalid.
    if floor_value is None:
        return "decision_profile_snapshot_confidence_floor_invalid"
    decision_voice_gate = config.get("decision_voice_gate")
    if isinstance(decision_voice_gate, dict) and bool(
            decision_voice_gate.get("enabled", False)):
        slot = snapshot.get("decision_voice_slot")
        if not isinstance(slot, dict) or not slot:
            return "decision_profile_snapshot_decision_voice_slot_invalid"
    return None


def _tail_composite_escape_allowed(ctx: GateContext, cfg: Dict[str, Any],
                             *, no_close: Any = None, need: Any = None) -> bool:
    """Whether a tripped tail-trigger gate may be escaped via composite score.

    The impulse-class denial (2026-09-24, NIL knife cohort): on the fresh-
    impulse hype class — >= ``impulse_min_triggers`` (default 2) of the
    volume_spike / breakout / momentum_burst trio fired — the composite-score
    escape is CLOSED for tail gates. Conviction (conf >= min_conf) or nothing.

    Why: composite on this class is *earned by the blow-off itself* — one
    terminal re-acceleration wick fires all three triggers and mutes every
    forecaster gate at once. Executed-entry replay over the full log history
    (09-05..09-24, scratch/_tail_escape_replay.py): 4 entries where the
    chronos adverse tail tripped and composite escaped — MET 09-07 (comp 89.5,
    -$19.53), NIL 09-19 (-$1.10), ZEC 09-22 (conf+comp, -$0.28), NIL 09-24
    (comp 61.8, -$2.15) — 4/4 losers, net -$23.1, ALL with the full trio
    fired and every forecaster median negative. Same structural hole C.6
    closed on the regime gate (which also cites MET 09-07).

    Config: ``no_composite_escape_on_impulse`` per tail-gate block — code
    default False (byte-identical for any config without the key); armed via
    .agent-config.json. The conf escape path is never touched. Missing
    trigger flags default False => impulse count 0 => escape allowed
    (fail-open, old behaviour).
    """
    if no_close is None:
        no_close = _as_bool(cfg.get("no_composite_escape_on_impulse", False), False)
    if need is None:
        need = _int(cfg.get("impulse_min_triggers", 2), 2)
    if no_close is _BAD_CFG or need is _BAD_CFG:
        return True  # malformed config: fail OPEN (composite escape allowed)
    if not no_close:
        return True
    fired = sum(1 for f in (ctx.volume_spike_fired, ctx.breakout_fired,
                            ctx.momentum_burst_fired) if f)
    return fired < need


def _as_shadow(v: Any) -> bool:
    """Shadow flag parse: True (log-only) UNLESS explicit false. Accepts
    bool False or the strings 'false'/'False' (hot-reloaded JSON arrives as
    both shapes across config eras; same leniency as the clause-level key)."""
    return not (v is False or str(v).strip().lower() == "false")


def lane_mode(cfg: Any, key: str, shadow_key: "str | None" = None, *,
              legacy: str = "bool_authoritative") -> str:
    """One-tri-state collapse for the bypass lanes (owner ask 2026-11-07,
    t_71c6d8ab): the bool + legacy `*_shadow_mode` sibling pair expressed
    three different composition rules across the lanes, which read as a
    shadow lane that was actually live. NEW form: `key` itself holds the
    string "live" | "shadow" | "off" (case-insensitive). Invalid string ->
    fail-safe "off" + warning (a typo must never silently LOOSEN an entry
    gate). Legacy bool values keep each lane's historical composition so a
    config swap and a code deploy can never interleave mid-flight:
      bool_authoritative      (late-chase lane): true -> live (sibling
                              ignored for the decision); false+sibling ->
                              shadow; else off.
      shadow_wins_base_required (low-liquidity bypass): bool required;
                              true+sibling -> shadow; true alone -> live;
                              else off.
      structural_shadow_only (mover lane — the lane lives in code, there is
                              no master bool): key absent + sibling ->
                              shadow; key absent -> live.
    """
    raw = (cfg or {}).get(key)
    if isinstance(raw, str):
        m = raw.strip().lower()
        if m in ("live", "shadow", "off"):
            return m
        logger.warning(f"[lane-mode] {key}={raw!r} is not live/shadow/off — "
                       f"fail-safe 'off' (fix the config key)")
        return "off"
    sh = bool((cfg or {}).get(shadow_key)) if shadow_key else False
    if legacy == "shadow_wins_base_required":
        if not bool(raw):
            return "off"
        return "shadow" if sh else "live"
    if legacy == "structural_shadow_only" and raw is None:
        return "shadow" if sh else "live"
    if bool(raw):
        return "live"
    return "shadow" if sh else "off"


def tape_state_stamp(btc_history: Any, tape_cfg: Dict[str, Any], band_max: Any = None) -> str:
    """Render the short-clause tape-state stamp (t_860f95f8, 2026-10-30).

    LOG-ONLY: this can never change a verdict — it labels WHICH tape-phase
    a decision sits in so episode 2-3 accrual carries its own state instead
    of being reconstructed from candles after the fact. Two crossing-clock
    arms, both priced positive in the 10-22..29 cohort replay (avg ~+0.9
    per trade) while every non-crossing population bled:

      deep-arm     most recent up-crossing of trail-24h drift through
                   ``deep_arm_pct`` (default -3.0), armed within
                   ``deep_arm_clock_h`` (default 48) — true only after a
                   real crash registered and recovery began.
      shallow-arm  most recent up-crossing through ``shallow_arm_pct``
                   (default -2.0) within ``shallow_arm_clock_h`` (default 12)
                   — fresh re-cross of the band floor (catch-down
                   follow-through window; the cell flips sign by 24h).

    ``btc_history`` is ``[(bar_start_ms, close), ...]`` (1h bars, from
    ``market_regime.btc_tape_history``, injected by the callers ONLY when
    the config block exists). Pure: no I/O. Format per leg: ``age<age>h+``
    armed / ``<age>hx`` past clock / ``n`` no crossing; missing history ->
    ``no-history`` (fail-open).
    """
    arms = tape_state_arms(btc_history, tape_cfg, band_max=band_max)
    if arms is None:
        return "no-history"
    if arms == "malformed":
        return "malformed-history"
    parts = []
    for name in ("deep", "shallow"):
        a = arms[name]
        if a["age"] is None:
            parts.append(f"{name}=n")
        else:
            flag = "+" if a["active"] else ("d" if a["disarmed"] else "x")
            parts.append(f"{name}={a['age']:.1f}h{flag}<={a['clock']:g}")
    return " ".join(parts)


def tape_state_arms(btc_history: Any, tape_cfg: Dict[str, Any],
                    band_max: Any = None,
                    disarm_probe: Optional[Dict[str, Any]] = None,
                    strict: bool = False) -> Any:
    """Compute the crossing-clock arms behind the tape-state stamp, as data.

    Returns {"deep": {"age": h|None, "clock": h, "active": bool,
             "disarmed": bool}, "shallow": {...}}, or None when history is
    missing/short (``no-history``), or the string ``"malformed"`` on
    unparseable history. The stamp renders missing history fail-OPEN because
    it is log-only, but an ARM GATE (``tape_state.require_arm``) must treat
    both non-dict results as NOT armed: an arm may only open entry on
    positive crossing evidence.

    DISARM RULE (owner ruling 2026-10-30): any venture of trail-24h drift
    OUT of the band above the top (``band_max`` — or the ``disarm_above_pct``
    tape_state knob to override) disarms every crossing older than it; a
    re-arm requires a fresh venture below the floor (i.e. a NEWER crossing).
    Without this, a clock could stay "armed" while drift slid back into the
    band FROM ABOVE — the LHS slide the whole arm exists to refuse. Stamp
    marker for a crossed-but-disarmed leg: ``d``.

    PERSISTENCE TOLERANCE (owner ruling 2026-10-31): a venture must also
    PERSIST to disarm — ``disarm_confirm_bars`` (default 1 = the original
    any-single-close rule, byte-identical) is the number of consecutive
    hourly closes at/above the top required before that venture disarms.
    One bar 13bp over the ceiling (ASTER-case, 2026-10-31 00:00Z: +0.13%
    then straight back in-band) is noise; a real escape to green survives
    two closes. An unconfirmed venture is skipped and the scan keeps
    looking for an OLDER confirmed one. The run must be fully observable
    in the window: a venture still in progress needs conf closes.

    HARD KILL (owner ruling 2026-10-31, insurance): ``disarm_hard_above_pct``
    — any SINGLE hourly close at/above this level disarms immediately,
    no confirmation wait, whatever the persist setting. A violent reversal
    (10-27's 24h escape peaked +2.2) is lethal on sight even if the first
    close is a one-bar fluke. Absent = no hard kill (byte-identical).
    Values below the disarm top are clamped up to it (a level INSIDE the
    band would silently refuse all entries in it — nonsense config may
    only make the gate stricter, never inverted). A malformed value makes
    the whole arms read "malformed" -> the gate fails CLOSED.

    DISARM PROBE (t_0c635008, 2026-11-25, LOG-ONLY): ``disarm_probe`` re-runs the
    SAME arm math with the disarm inputs relaxed, so the ARM-SKIP branch can accrue
    what the disarm rule is refusing. Keys ``above_pct`` / ``hard_above_pct`` /
    ``confirm_bars`` override the matching ``tape_cfg`` keys (set one to ``None`` to
    disable that leg entirely). It changes no verdict — the gate calls this with the
    probe only to build a log line; absent/empty probe -> identical code path,
    byte-identical arms. Basis for the probe: in the 11-07..25 shadow window all
    3,196 ARM-SKIP decisions carry stamp flag 'd' (disarmed) on BOTH legs and zero
    carry 'x' (past clock), so widening deep/shallow_arm_clock_h admits exactly zero
    and the disarm rule is the only arm door left.
    """
    if strict:
        from hermes_trader.client.hl_client import SnapshotOnlyMarketError
        tape_cfg = _normalize_tape_state_snapshot_config(tape_cfg)
        if band_max is not None:
            band_max = _state_admission_snapshot_input(
                band_max, "tape_state.band_max")
        btc_history = _validate_tape_state_snapshot_history(btc_history)
    if not btc_history or len(btc_history) < 30:
        return None
    try:
        import bisect
        hist = sorted((int(t), float(c)) for t, c in btc_history if float(c) > 0)
        times = [t for t, _ in hist]
        series = []
        for t, c in hist:
            j = bisect.bisect_right(times, t - 86_400_000) - 1
            if j >= 0 and hist[j][1] > 0:
                if strict:
                    _delta = c - hist[j][1]
                    if (not math.isfinite(_delta)
                            or not math.isfinite(_delta * 100.0)):
                        raise SnapshotOnlyMarketError(
                            "state-admission derived tape drift overflows")
                drift = (c - hist[j][1]) / hist[j][1] * 100.0
                if strict and not math.isfinite(drift):
                    raise SnapshotOnlyMarketError(
                        "state-admission derived tape drift is non-finite")
                series.append((t, drift))
        if not series:
            return None
        now_ms = series[-1][0]
        # Probe seam: with no probe _src IS tape_cfg, so every read below (and
        # therefore every live arm) stays byte-identical.
        _src: Dict[str, Any] = tape_cfg
        if isinstance(disarm_probe, dict) and disarm_probe:
            _src = dict(tape_cfg)
            for _pk, _ck in (("above_pct", "disarm_above_pct"),
                             ("hard_above_pct", "disarm_hard_above_pct"),
                             ("confirm_bars", "disarm_confirm_bars")):
                if _pk in disarm_probe:
                    _src[_ck] = disarm_probe[_pk]
        if strict:
            _src = _normalize_tape_state_snapshot_config(_src)
        top = _src.get("disarm_above_pct", band_max)
        if top is not None:
            top = float(top)
        hard = _src.get("disarm_hard_above_pct")
        if hard is not None:
            hard = float(hard)  # malformed -> outer except -> "malformed"
            if top is not None and hard < top:
                hard = top      # clamp: an inside-band level is nonsense
        disarm_t = None
        if top is not None or hard is not None:
            if strict:
                from hermes_trader.client.hl_client import SnapshotOnlyMarketError
                _conf_raw = _src.get("disarm_confirm_bars", 1)
                if _conf_raw is None:
                    conf = 1
                else:
                    _conf_num = _state_admission_snapshot_integer(
                        _conf_raw, "tape_state.disarm_confirm_bars")
                    # The persistence run must be observable in the available
                    # series; a huge finite count otherwise silently disables
                    # the protective disarm by making persistence impossible.
                    if not 1 <= _conf_num <= len(series):
                        raise SnapshotOnlyMarketError(
                            "state-admission disarm_confirm_bars is outside "
                            "the available integer range")
                    conf = _conf_num
            else:
                try:
                    conf = max(1, int(_src.get("disarm_confirm_bars", 1)))
                except (TypeError, ValueError, OverflowError):
                    # OverflowError matters: JSON Infinity parses and int(inf)
                    # raises it. Malformed knobs use the STRICTER single-close
                    # rule rather than disabling disarm.
                    conf = 1  # malformed knob -> single-close rule
            for i in range(len(series) - 1, 0, -1):
                d = series[i][1]
                if hard is not None and d >= hard:
                    disarm_t = series[i][0]  # HARD KILL: single close
                    break
                if top is not None and d >= top > series[i - 1][1]:
                    j = i
                    while j < len(series) and series[j][1] >= top:
                        j += 1
                    if j - i >= conf:  # venture persisted: it disarms
                        disarm_t = series[i][0]
                        break
                    # unconfirmed transient: skip it, keep scanning older
        out: Dict[str, Any] = {}
        for name, pk, ck, dft in (("deep", "deep_arm_pct", "deep_arm_clock_h", (-3.0, 48.0)),
                                  ("shallow", "shallow_arm_pct", "shallow_arm_clock_h", (-2.0, 12.0))):
            depth = float(tape_cfg.get(pk, dft[0]))
            clock = float(tape_cfg.get(ck, dft[1]))
            cross_t = None
            for i in range(len(series) - 1, 0, -1):
                if series[i][1] > depth >= series[i - 1][1]:
                    cross_t = series[i][0]
                    break
            age = None if cross_t is None else (now_ms - cross_t) / 3_600_000
            disarmed = (cross_t is not None and disarm_t is not None
                        and cross_t <= disarm_t)
            out[name] = {"age": age, "clock": clock, "disarmed": disarmed,
                         "active": (age is not None and age <= clock
                                    and not disarmed)}
        return out
    except (TypeError, ValueError, OverflowError) as exc:
        if strict:
            from hermes_trader.client.hl_client import SnapshotOnlyMarketError
            raise SnapshotOnlyMarketError(
                "state-admission tape arm arithmetic is malformed") from exc
        return "malformed"


# Probe fan-out bound: this is an accrual flight-recorder, not a tuning knob, so
# a typo'd list of 200 probes must not become 200 log lines per ARM-SKIP.
DISARM_CF_MAX = 4


def parse_disarm_cf(raw: Any) -> List[Dict[str, Any]]:
    """Parse ``tape_state.disarm_cf`` into probe dicts (t_0c635008, LOG-ONLY).

    Accepts ONE dict or a LIST of dicts. Each probe may carry ``above_pct``,
    ``hard_above_pct``, ``confirm_bars`` (matching the disarm inputs; ``None``
    disables that leg entirely) plus an optional ``tag`` for the accrual line.
    Anything malformed yields NO probes — a broken probe block may never change
    a verdict, an ARM-SKIP why-line, or the stamp.
    """
    if isinstance(raw, dict):
        items: List[Any] = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return []
    out: List[Dict[str, Any]] = []
    for it in items[:DISARM_CF_MAX]:
        if not isinstance(it, dict):
            continue
        probe = {k: it[k] for k in ("above_pct", "hard_above_pct", "confirm_bars")
                 if k in it}
        if not probe:
            continue  # a probe that relaxes nothing accrues nothing
        tag = str(it.get("tag") or "").strip() or ",".join(
            f"{k}={'off' if probe[k] is None else probe[k]}" for k in sorted(probe))
        out.append({"tag": tag[:60], "probe": probe})
    return out


def disarm_cf_log_lines(analysis: Dict[str, Any], tapecfg: Dict[str, Any],
                        band_max: Any, live_stamp: str) -> List[str]:
    """Build the SHADOW-DISARM accrual lines (t_0c635008). NEVER raises, NEVER
    changes the verdict: the caller has already decided ARM-SKIP; these lines
    only record which relaxed disarm rule would have armed, so the refused
    population gets priced against the live ARM-SKIP baseline instead of argued.

    Audit F2 (2026-11-25): the fault guard is PER PROBE. One poison value — JSON
    `Infinity` parses cleanly and int(inf) raises OverflowError — must cost one
    accrual row, not the whole list. Faults log at WARNING, not DEBUG: DEBUG is
    not emitted by the live logger, so a DEBUG-only fault note would make the
    lost accrual invisible exactly when it matters.
    """
    lines: List[str] = []
    try:
        probes = parse_disarm_cf(tapecfg.get("disarm_cf"))
        hist = analysis.get("btc_history_1h")
        coin = str(analysis.get("coin") or "unknown")
        side = str(analysis.get("side") or "").upper() or "?"
    except Exception as exc:  # input shaping can never cost a decision
        logger.warning(f"[gate][STATE-ADMIT][DISARM-CF-FAULT] setup dropped: {exc}")
        return lines
    for p in probes:
        try:
            arms = tape_state_arms(hist, tapecfg, band_max=band_max,
                                   disarm_probe=p["probe"])
            if not isinstance(arms, dict):
                continue  # no-history / malformed -> nothing to accrue for this probe
            if not (arms["deep"]["active"] or arms["shallow"]["active"]):
                continue  # probe still refuses: that IS the answer, no line needed
            relaxed = dict(tapecfg)
            relaxed["disarm_above_pct"] = p["probe"].get(
                "above_pct", tapecfg.get("disarm_above_pct", band_max))
            relaxed["disarm_hard_above_pct"] = p["probe"].get(
                "hard_above_pct", tapecfg.get("disarm_hard_above_pct"))
            relaxed["disarm_confirm_bars"] = p["probe"].get(
                "confirm_bars", tapecfg.get("disarm_confirm_bars", 1))
            lines.append(
                f"[gate][STATE-ADMIT][SHADOW-DISARM] WOULD ADMIT {coin} {side}: "
                f"live arm [{live_stamp}] but relaxed disarm rule [{p['tag']}] "
                f"would arm [{tape_state_stamp(hist, relaxed, band_max=band_max)}] "
                f"— PROBE ONLY, NOT admitting (log-only; verdict unchanged)")
        except Exception as exc:  # this probe is dropped; the others still accrue
            # NB: deliberately NOT the accrual marker string — WOULD-ADMIT grep
            # counts must stay 1:1 with decisions.
            logger.warning(f"[gate][STATE-ADMIT][DISARM-CF-FAULT] probe "
                           f"[{p['tag']}] dropped: {exc}")
            continue
    return lines


# ---------------------------------------------------------------------------
# GENERIC DEDICATED SLOT BUDGET for admission clauses / lanes (t_38fa6d3a,
# 2026-11-20). First consumer: state_admission.short.max_clause_slots — the
# [-2.0, 0.0) tape-band clause's own slot budget, shadow-first.
#
# Why generic: the clause-slot-cap asymmetry (2026-11-03 measurement) is that
# the aligned-short lane has its own `max_lane_slots` budget while the
# state_admission clause has none (it eats the shared max_concurrent pool).
# The pricing study behind this helper (2026-11-20, dedicated clause book over
# the 11-07..20 shadow accrual, n=414): net scales ~linearly with the budget
# (+$36.28 @ N=10 / alpha +$24.31 vs +$9.63 fighting the shared book at real
# intervals, matched $69.87 sizing); below the contention floor supervision
# goes blind, so configured caps under the floor are corrected UP, not honored.
# ---------------------------------------------------------------------------

def _as_count(raw: Any) -> Optional[int]:
    """Config/occupancy scalar -> int, NON-FINITE values rejected as unusable.

    `float("inf")`, `"Infinity"`, `"1e999"` all parse without error and `int()`
    on them raises **OverflowError** — a bare `(TypeError, ValueError)` handler
    misses it, and the exception escapes the gate (the confidence/state-admission
    line in `eval_all_gates` has no per-gate try, so it drops the whole
    candidate; the HTTP path 500s). `json.loads` also accepts bare NaN/Infinity
    tokens in a hand-edited config. This is the exact defect class this repo
    already fixed twice (NaN bar `3c15e35d`, Infinity bar `258284fc`) — one
    guard here instead of a third recurrence.
    """
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val):
        return None
    return int(val)


def contention_floor(config: Dict[str, Any]) -> int:
    """Slot-count floor below which slot-freeing supervision is OFF.

    Mirrors the resolver used by `ai_close_slot_defer` / `dsl_exit` (owner
    call 2026-10-18): an EXPLICIT `dsl_exit.stale_flat_min_positions` pins
    the floor verbatim; absent/malformed = 60% of `max_concurrent` (3 at cap
    5, 6 at cap 10). The RATIO, not the number, is the load-bearing choice —
    below this floor the deterministic stale-flat timeout and the LLM
    close-defer guard both switch off for exactly the clause population
    (t_38fa6d3a sizing rule: a clause budget below the floor gives a book of
    never-armed bags whose only exit is the hard ATR stop).

    KNOWN DIVERGENCE (reviewer, 2026-11-21): `apply_seat_gate_bars` has no key
    whitelist, so a seat profile's `gate_bars` can override `max_concurrent` or
    `dsl_exit` and then the runner layer (raw config) and the classic layer
    (seat-merged `effective_config`) resolve different floors/limits. The
    composition is safe — a block at EITHER layer kills the entry and both
    occupancy reads happen inside one `_exec_lock`-serialised decision — but
    the clamp value is not guaranteed identical across layers. Whitelisting the
    seat-bar keys is a separate owner call (board register), not this change.
    """
    cfg = config if isinstance(config, dict) else {}
    dsl = cfg.get("dsl_exit")
    dsl = dsl if isinstance(dsl, dict) else {}
    raw = dsl.get("stale_flat_min_positions")
    if raw is not None:
        pinned = _as_count(raw)
        if pinned is not None:
            # An explicit 0 is a legitimate "no floor" (the stale-flat timeout
            # then fires at any book size) — it is NOT the ratio default.
            return max(0, pinned)
        # malformed / non-finite pin -> fall through to the ratio, never a 0.
    cap = _as_count(cfg.get("max_concurrent", 5))
    cap = max(1, cap if cap is not None else 5)
    return max(1, int(round(cap * 0.6)))


def clause_slot_budget(
    sub_cfg: Any,
    lane_open: int,
    *,
    slots_key: str = "max_clause_slots",
    shadow_key: str = "max_clause_slots_shadow",
    floor: int = 0,
) -> Optional[Dict[str, Any]]:
    """Dedicated n-slot budget for ONE admission clause/lane (t_38fa6d3a).

    GENERIC by design: the budget lives in the consumer's own config sub-block
    and the consumer supplies its own occupancy count (for this repo:
    ``ledger.count_open_with_lane(<tag>)`` over OPEN rows tagged
    ``config_snapshot.lane == <tag>``). First consumer: the ANSWERING seat's
    profile `state_admission.short.{max_clause_slots,max_clause_slots_shadow}`.
    Any future lane can carry its own keys (e.g. `max_lane_slots`) and call
    this helper with its own tag/count — no new gate plumbing.

    Contract:
      * key ABSENT (or sub_cfg not a dict) -> None = inert, byte-identical;
        callers must NOT read the ledger on this path (zero-cost absent key).
      * `shadow_key` absent/True -> LOG-ONLY: `allow` stays True and
        `shadow_would_skip` carries the would-block for accrual; only an
        explicit false binds the budget.
      * limit <= 0 -> fail-CLOSED, checked BEFORE any floor clamp: a cap is a
        restrictive knob, so 0/negative can never mean "unlimited" and must
        never be clamped UP into a live book (reviewer LE2, 2026-11-21: the
        original order armed a 5-slot book off a configured `0`).
      * key PRESENT but malformed/non-finite (typo, null, NaN, Infinity) ->
        NEVER inert: inert means looser than what the owner wrote. Armed at the
        floor when one exists, else fail-CLOSED at 0, with `malformed=True` so
        the caller logs the typo. Non-finite is rejected in `_as_count` because
        `int(float("inf"))` raises OverflowError, which the old handler missed
        and which then escaped both gate layers (reviewer LE1).
      * `floor` clamps a POSITIVE configured limit UP when it sits below the
        contention floor (the sizing rule above). 0 = no clamp.
      * unprovable occupancy (lane_open < 0 / unreadable / non-numeric) ->
        treated as FULL (fail-closed; the ledger's own -1 contract).

    Returns None (inert) or dict(armed=True, limit=int, used=int, shadow=bool,
    allow=bool, shadow_would_skip=bool, malformed=bool, reason=str).
    """
    if not isinstance(sub_cfg, dict):
        return None
    if slots_key not in sub_cfg:
        return None
    shadow = _as_shadow(sub_cfg.get(shadow_key, True))
    _fl = _as_count(floor)
    floor = _fl if (_fl is not None and _fl > 0) else 0
    limit = _as_count(sub_cfg.get(slots_key))
    malformed = limit is None
    if malformed:
        limit = floor
    if limit <= 0:
        # Fail-closed BEFORE the clamp (see contract above).
        return {
            "armed": True, "limit": int(limit), "used": max(0, _as_count(lane_open) or 0),
            "shadow": shadow, "allow": bool(shadow), "shadow_would_skip": bool(shadow),
            "malformed": malformed,
            "reason": (f"clause slot budget {int(limit)} (zero/negative budget"
                       f"{' — malformed slots value' if malformed else ''} — "
                       f"clause admits refused)"),
        }
    if floor > 0 and limit < floor:
        limit = floor
    used = _as_count(lane_open)
    if used is None or used < 0:  # unprovable occupancy -> full (fail-closed)
        used = limit
    full = used >= limit
    return {
        "armed": True, "limit": limit, "used": used, "shadow": shadow,
        "allow": (not full) or shadow,
        "shadow_would_skip": bool(full and shadow),
        "malformed": malformed,
        "reason": (f"clause slot budget full ({used}/{limit})" if full else ""),
    }


def clause_slot_budget_check(
    clause_cfg: Any,
    side: str,
    config: Dict[str, Any],
    *,
    tag: str = "state_admission",
    slots_key: str = "max_clause_slots",
    shadow_key: str = "max_clause_slots_shadow",
) -> Optional[Dict[str, Any]]:
    """Ledger-reading wrapper around `clause_slot_budget` for a SIDE clause
    (state_admission.{long,short} convention; any clause with side sub-blocks
    reuses it by passing its own tags/keys).

    Zero reads when the budget key is absent: the caller passes the clause
    dict it already read, and the ledger count happens ONLY when
    ``slots_key`` exists in that side's sub-block (absent key = byte-identical
    path, no I/O). The occupancy tag is written onto the OPEN row by the
    executor's `build_open_config_snapshot(lane=...)` — a per-lane book is
    separable AND restart-safe, the same discipline as the aligned lane.

    FAIL DIRECTION (reviewer LE1/I7, 2026-11-21): every ledger path is guarded.
    An import failure or a raising read is treated as occupancy UNREADABLE ->
    FULL (the ledger's own -1 contract), never as "budget inert"; an inert
    restrictive knob is an over-admit. `contention_floor` is likewise
    non-throwing for any config shape.
    """
    if not isinstance(clause_cfg, dict):
        return None
    sub = clause_cfg.get(str(side or "").strip().lower())
    if not isinstance(sub, dict) or slots_key not in sub:
        return None
    from hermes_trader.client.hl_client import (
        _OCCUPANCY_MISSING, _candle_read_only, _decision_occupancy_value,
        _record_decision_occupancy,
    )
    decision_used = _decision_occupancy_value(tag)
    floor = contention_floor(config)
    raw_limit = _as_count(sub.get(slots_key))
    resolved_limit = floor if raw_limit is None else raw_limit
    if _candle_read_only() and resolved_limit <= 0:
        # A nonpositive/malformed-zero-floor budget is deterministically full;
        # its verdict does not depend on occupancy and must not require a miss.
        used = (decision_used if decision_used is not _OCCUPANCY_MISSING else 0)
    elif decision_used is not _OCCUPANCY_MISSING:
        used = decision_used
    elif _candle_read_only():
        from hermes_trader.client.hl_client import (
            SnapshotOnlyMarketError, _snapshot_cache_value,
        )
        occupancy = _snapshot_cache_value("ledger_open_with_lane")
        if (not isinstance(occupancy, dict) or occupancy.get("error")
                or tag not in occupancy):
            raise SnapshotOnlyMarketError(
                f"lane occupancy snapshot is unavailable for {tag}")
        used = occupancy[tag]
    else:
        try:
            from hermes_trader.ledger import count_open_with_lane
            used = count_open_with_lane(tag)
        except Exception as exc:
            logger.warning(
                f"[gate][CLAUSE-SLOTS] occupancy UNREADABLE for lane tag '{tag}' "
                f"({type(exc).__name__}: {exc}) — treating the clause book as FULL "
                f"(fail-closed; an unreadable budget must not become inert)")
            used = -1
        _record_decision_occupancy(tag, used)
    budget = clause_slot_budget(sub, used, slots_key=slots_key,
                                shadow_key=shadow_key,
                                floor=floor)
    if budget and budget.get("malformed"):
        logger.warning(
            f"[gate][CLAUSE-SLOTS] malformed {slots_key}={sub.get(slots_key)!r} "
            f"in the clause config — armed at limit {budget['limit']} "
            f"(fail-closed); fix the config value")
    return budget


def _state_admission_snapshot_number(value: Any, label: str) -> float:
    """Validate one required numeric input for a nested snapshot evaluation."""
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError
    if value is None or isinstance(value, bool):
        raise SnapshotOnlyMarketError(
            f"state-admission {label} snapshot is missing or boolean")
    if is_nonzero_underflow(value):
        raise SnapshotOnlyMarketError(
            f"state-admission {label} snapshot is malformed")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        # Malformed configuration retains the clause's legacy inert-skip
        # behavior.  Missing/boolean/non-finite values above are the nested
        # snapshot errors that must not become an apparent admission.
        raise ValueError(f"state-admission {label} snapshot is malformed") from exc
    if not math.isfinite(number):
        raise SnapshotOnlyMarketError(
            f"state-admission {label} snapshot is non-finite")
    return number


def _state_admission_snapshot_integer(value: Any, label: str) -> int:
    """Parse an exact integer without float-rounding a malformed value."""
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError
    try:
        if isinstance(value, bool):
            raise ValueError("boolean is not an integer input")
        if is_nonzero_underflow(value):
            raise ValueError("underflow is not an integer input")
        if isinstance(value, str):
            # Match int(raw)'s exact lexical behavior: "2" is valid, while
            # "2.0" and near-fraction strings are not silently truncated.
            number = int(value)
        elif isinstance(value, int):
            number = value
        elif isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                raise ValueError("non-integral float")
            number = int(value)
        else:
            number = int(value)
            # Decimal and similar numeric values must not be truncated when
            # they are mathematically fractional.
            if value != number:
                raise ValueError("non-integral numeric value")
    except (TypeError, ValueError, OverflowError) as exc:
        raise SnapshotOnlyMarketError(
            f"state-admission {label} snapshot is not an exact integer") from exc
    return number


def _state_admission_snapshot_input(value: Any, label: str) -> float:
    """Validate a raw snapshot producer value without coercing it to a gap."""
    try:
        return _state_admission_snapshot_number(value, label)
    except ValueError as exc:
        from hermes_trader.client.hl_client import SnapshotOnlyMarketError
        raise SnapshotOnlyMarketError(
            f"state-admission {label} snapshot is malformed") from exc


def _state_admission_snapshot_tenth(value: float, label: str) -> float:
    """Round a validated finite value without allowing derived overflow."""
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError
    try:
        scaled = value * 10
        if not math.isfinite(scaled):
            raise SnapshotOnlyMarketError(
                f"state-admission {label} derived value is non-finite")
        result = round(scaled) / 10
    except (OverflowError, ValueError) as exc:
        raise SnapshotOnlyMarketError(
            f"state-admission {label} derived value is overflowing") from exc
    if not math.isfinite(result):
        raise SnapshotOnlyMarketError(
            f"state-admission {label} derived value is non-finite")
    return result


def _normalize_tape_state_snapshot_config(tape_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return one validated representation for strict stamp and arm reads."""
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError
    if not isinstance(tape_cfg, dict):
        raise SnapshotOnlyMarketError(
            "state-admission tape_state snapshot is malformed")
    out = dict(tape_cfg)
    for key in (
            "deep_arm_pct", "deep_arm_clock_h",
            "shallow_arm_pct", "shallow_arm_clock_h",
            "disarm_above_pct", "disarm_hard_above_pct"):
        if key not in out:
            continue
        raw = out[key]
        # Live disarm legs intentionally allow None to disable that leg.
        # The arm thresholds do not: a present null is malformed, not absent.
        if raw is None and key in ("disarm_above_pct", "disarm_hard_above_pct"):
            continue
        out[key] = _state_admission_snapshot_input(raw, f"tape_state.{key}")
    if "require_arm" in out and not isinstance(out["require_arm"], bool):
        raise SnapshotOnlyMarketError(
            "state-admission tape_state.require_arm snapshot is not boolean")
    raw_count = out.get("disarm_confirm_bars")
    if raw_count is not None:
        out["disarm_confirm_bars"] = _state_admission_snapshot_integer(
            raw_count, "tape_state.disarm_confirm_bars")
    return out


def _validate_tape_state_snapshot_history(btc_history: Any) -> Optional[List[Any]]:
    """Validate and normalize raw history before stamping or arm evaluation."""
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError
    if btc_history is None:
        return None
    if not isinstance(btc_history, (list, tuple)):
        raise SnapshotOnlyMarketError(
            "state-admission tape history snapshot has an invalid container")
    out: List[Any] = []
    for bar in btc_history:
        if not isinstance(bar, (list, tuple)) or len(bar) != 2:
            raise SnapshotOnlyMarketError(
                "state-admission tape history entry is malformed")
        timestamp = _state_admission_snapshot_integer(
            bar[0], "tape_history_timestamp")
        close = _state_admission_snapshot_input(bar[1], "tape_history_close")
        # The live producer filters non-positive bars.  In strict snapshot
        # mode they are malformed present data, not a silent gap sentinel.
        if close <= 0:
            raise SnapshotOnlyMarketError(
                "state-admission tape history close must be positive")
        out.append((timestamp, close))
    return out


def state_admission(analysis: Dict[str, Any], clause_cfg: Any,
                    allow_shorts: bool, *, strict_snapshot: bool = False):
    """Model-profile state-admission clause (kanban t_1999904f, 2026-10-17;
    re-keyed to tape 2026-10-25, kanban t_05afd186).

    A sub-conf-floor rescue gated by TAPE CONDITION. The original shape —
    conf band [0.40, 0.50) + max_conf 0.50 ceiling (long) and a 24h decline
    band [5, 8)% (short), welded from a 3-day d2-seat window — failed
    cross-corpus re-derivation on the d3-27b scale: every conf band between
    0.40 and 0.80 prices negative (the rescue band merely least-bad), and
    the decline band is ~zero/negative archived (split-halves +0.49/-2.38).
    The discriminators that DO replicate in both independent corpora
    (archived gauntlet book 10-04..13 + live shadow accrual, BN1+BN2 mark
    mirror, board t_05afd186): the BTC trail-24h drift at decision time
    and the dailyMover flag.

      LONG  — BTC 24h drift <= `btc24_max_pct` (rescue cell: oversold tape;
              joint n=21 BN2 alpha +15.17, WR 20/21) AND NOT a crowded
              dailyMover (crowded-extension poison: d2 n=158 -$2.08/trade,
              reproduced on the d3 scale; >10% THIN movers — flag off — are
              the best cell, so the flag, not dmove, is the discriminator).
              No conf band: optional `min_conf` survives only as a
              re-narrowing knob (default 0.0 = open envelope; strict
              snapshots reject a present null rather than defaulting it).
      SHORT — BTC 24h drift in [btc24_min_pct, btc24_max_pct) (kept cell
              [-3, 0): joint n=57 BN2 alpha +6.83; drift [0, 3) negative).
              Inert until BOTH tape keys are set — an unbounded sub-floor
              short rescue has no evidence behind it. Optional ``quality``
              sub-block (t_860f95f8, 2026-10-29): max_expert_spread_pct /
              max_chronos_tail_pct / max_tirex_median_pct veto the admit
              per-leg (crash-episode cohort: quality, not slots, was the
              binding constraint; 121-cohort book 98.3% WR, 0 max_loss).
              Absent sub-block = byte-identical pre-filter behavior; a
              leg whose key is set but whose read is missing SKIPs
              (refuse-only: quality can never rescue).  Strict snapshot
              ingestion rejects present-null/malformed nested blocks and
              limits instead of treating them as absent.
              Optional ``net6h_recovery_max_pct`` (t_4a4ccea1, 2026-12-01):
              recovery ceiling on the injected ``btc_net_6h`` read — the
              band/arm clocks lag a V-bottom recovery, so once the 6h leg
              has climbed strictly above the ceiling the rescue is refused
              (RECOVERY-SKIP). Key absent / read missing / malformed = inert
              on the ordinary path; strict snapshot ingestion rejects present
              invalid values.

    ``btc_drift_24h`` (%, lookback — the SAME cached 5m-candle BTC read the
    quiet_tape gate consumes) is injected by the CALLERS: the executor
    copies it from ``_late_chase_tape_read()``, the classic gate fetches
    ``market_regime.btc_tape_activity()``. No tape read = inert on the ordinary
    path; strict snapshot evaluation reports a missing required drift read.

    Applied at BOTH conf gates — the runner gate (executor) and the classic
    confidence gate below — because either alone re-blocks what the other
    admits (live proof 2026-10-17: three runner-gate ADMITs died at the
    classic gate's identical 0.65 floor). The clause population is
    trend-only by construction (0/199 fresh impulse), so an admit is a
    FULL gate pass; every OTHER gate still applies (short liquidity floor,
    counter-regime, quiet-tape, band-counter-breach, cooldowns, slots,
    daily-kill, sizing, exit DSL). allow_shorts is honored here because
    the clause fires before the short path's own kill-switch.

    ``clause_cfg`` comes from the ANSWERING model's profile
    (config-models/<primary_model>.json -> "state_admission"), read hot by
    the callers — the weld is structural: another model in the seat has
    no block = byte-identical general path. Absent/malformed block,
    unset side tape keys, or no tape read = inert (fail-open to the
    normal block).    ``shadow`` defaults to True (log-only, entry still
    blocked); shadow:true is also the kill-switch — only an explicit
    false goes live. A per-side ``shadow`` key INSIDE the long/short
    sub-block overrides the clause-level flag for that side only
    (clause false + short shadow true = shorts still accrue; clause true
    + short shadow false = shorts live while the long arm accrues).
    Sub-block shadow absent = clause-level value, byte-identical prior
    behavior. Returns (admit, why, shadow). No I/O; the ONLY logging is the
    t_0c635008 disarm-counterfactual accrual at the ARM-SKIP branch
    (SHADOW-DISARM lines / DISARM-CF-FAULT faults) — verdict-neutral by
    construction, and silent unless tape_state.disarm_cf is configured.
    Side-level inert paths (no side sub-block, unset tape keys, no tape
    read, malformed values) return a LABELLED why — the call sites log
    a SKIP line whenever the clause dict exists, so an empty why would
    emit "... SHORT:" with no reason and break the greppable skip
    accrual (live 2026-10-23: d3-27b seat profile has long-only
    state_admission -> blank SKIP line for every short candidate).
    Only the no-clause / not-a-dict-clause returns keep why="" —
    those emit no SKIP line at all.
    """
    if not isinstance(clause_cfg, dict):
        return False, "", True
    if strict_snapshot:
        # Apply the same strict alias/canonicalization boundary to profile
        # clauses as to gate config.  Ordinary calls retain legacy snake-case
        # lookup and conflict behavior.
        clause_cfg = _normalize_strict_nested_confidence_config(clause_cfg)
    _sh = clause_cfg.get("shadow", True)
    shadow = _as_shadow(_sh)
    side = str(analysis.get("side") or "").lower()

    def _number(value: Any, label: str, *, zero_if_none: bool = False,
                producer: bool = False) -> float:
        if zero_if_none and value is None:
            value = 0.0
        if strict_snapshot:
            if label == "min_conf":
                parsed = parse_confidence_floor(
                    value, allow_zero=True, strict_snapshot=True)
                if parsed is None:
                    from hermes_trader.client.hl_client import (
                        SnapshotOnlyMarketError as _SnapshotOnlyMarketError,
                    )
                    raise _SnapshotOnlyMarketError(
                        f"state-admission {label} snapshot is malformed")
                return parsed
            validator = (_state_admission_snapshot_input if producer
                         else _state_admission_snapshot_number)
            return validator(value, label)
        return float(value or 0) if zero_if_none else float(value)

    try:
        if strict_snapshot:
            # The snapshot preflight validates this field before any side or
            # band early return.  Keep direct strict admission aligned, while
            # preserving None/absent as the intentional recovery-data gap.
            _raw_net6h = analysis.get("btc_net_6h")
            if _raw_net6h is not None:
                analysis = dict(analysis)
                analysis["btc_net_6h"] = _state_admission_snapshot_input(
                    _raw_net6h, "btc_net_6h")
            conf = _number(analysis.get("confidence"), "confidence", producer=True)
        else:
            conf = float(analysis.get("confidence", 0) or 0)
        if side == "long":
            sub = clause_cfg.get("long")
            if not isinstance(sub, dict):
                return False, "clause has no 'long' block (inert)", shadow
            # Per-side shadow override (t_860f95f8 era): long.shadow beats
            # clause-level shadow for THIS side only, so one arm can trade
            # live while the other keeps accruing. Absent = clause-level.
            shadow = _as_shadow(sub.get("shadow", _sh))
            if bool(analysis.get("daily_mover_fired")):
                return False, "dailyMover fired (crowded-extension class)", shadow
            # Negative floors are nonsense: clamp (config-authoring guard,
            # 2026-10-31 review) so a typo can never widen the rescue envelope.
            min_conf = max(0.0, _number(
                sub.get("min_conf", 0.0), "min_conf",
                zero_if_none=(not strict_snapshot or "min_conf" not in sub)))
            if conf < min_conf:
                return False, f"conf {conf:.2f} < clause sanity floor {min_conf:.2f}", shadow
            _mx = sub.get("btc24_max_pct")
            if _mx is None:
                return False, "long tape key unset (btc24_max_pct) (inert)", shadow
            drift = analysis.get("btc_drift_24h")
            if drift is None and not strict_snapshot:
                return False, "no BTC trail-24h drift read (inert)", shadow
            _mx = _number(_mx, "btc24_max_pct")
            drift = _number(drift, "btc_drift_24h", producer=True)
            if float(drift) > _mx:
                return False, (f"TAPE-SKIP: BTC trail-24h drift {float(drift):+.2f}% > "
                               f"clause max {_mx:+.1f}% "
                               f"(outside rescue tape, conf {conf:.2f})"), shadow
            return True, (f"non-mover long on rescue tape: BTC 24h "
                          f"{float(drift):+.2f}% <= {_mx:+.1f}%, conf {conf:.2f}"), shadow
        if side == "short":
            if not allow_shorts:
                return False, "shorts disabled (allow_shorts off)", shadow
            sub = clause_cfg.get("short")
            if not isinstance(sub, dict):
                return False, "clause has no 'short' block (inert)", shadow
            # Per-side shadow override (mirror of the long side).
            shadow = _as_shadow(sub.get("shadow", _sh))
            # Negative floors are nonsense: clamp (config-authoring guard,
            # 2026-10-31 review) so a typo can never widen the rescue envelope.
            min_conf = max(0.0, _number(
                sub.get("min_conf", 0.0), "min_conf",
                zero_if_none=(not strict_snapshot or "min_conf" not in sub)))
            if conf < min_conf:
                return False, f"conf {conf:.2f} < clause sanity floor {min_conf:.2f}", shadow
            _mn, _mx = sub.get("btc24_min_pct"), sub.get("btc24_max_pct")
            if _mn is None or _mx is None:
                # tape keys unset -> short clause inert (never an unbounded rescue)
                return False, ("short tape keys unset "
                               "(btc24_min_pct/btc24_max_pct) (inert)"), shadow
            drift = analysis.get("btc_drift_24h")
            if drift is None and not strict_snapshot:
                # fail-open: no BTC tape read (a gap never triggers a rescue)
                return False, "no BTC trail-24h drift read (inert)", shadow
            _mn = _number(_mn, "btc24_min_pct")
            _mx = _number(_mx, "btc24_max_pct")
            drift = _number(drift, "btc_drift_24h", producer=True)
            if not (_mn <= float(drift) < _mx):
                return False, (f"TAPE-SKIP: BTC trail-24h drift {float(drift):+.2f}% outside "
                               f"clause window [{_mn:+.1f}, {_mx:+.1f})% "
                               f"(conf {conf:.2f})"), shadow
            # Tape-state stamp (t_860f95f8, 2026-10-30): LOG-ONLY phase label
            # (deep-arm / shallow-arm crossing clocks, config-exposed via
            # state_admission.short.tape_state). Never changes the verdict;
            # absent sub-block = byte-identical why-lines. The callers inject
            # ``btc_history_1h`` ONLY when the block exists (no fetch cost
            # otherwise); fail-open to 'no-history' on a candle gap.
            _st = ""
            _strict_arms = None
            _tapecfg = sub.get("tape_state")
            if strict_snapshot and "tape_state" in sub and not isinstance(_tapecfg, dict):
                from hermes_trader.client.hl_client import SnapshotOnlyMarketError
                raise SnapshotOnlyMarketError(
                    "state-admission tape_state snapshot is not an object")
            if not isinstance(_tapecfg, dict):
                _tapecfg = None
            if _tapecfg is not None:
                if strict_snapshot:
                    _tapecfg = _normalize_tape_state_snapshot_config(_tapecfg)
                    analysis = dict(analysis)
                    analysis["btc_history_1h"] = _validate_tape_state_snapshot_history(
                        analysis.get("btc_history_1h"))
                    # Validate the same arm/derived arithmetic even when the
                    # arm is only an annotation.  Its result is not a gate in
                    # stamp-only mode, but malformed raw data must not pass.
                    _strict_arms = tape_state_arms(
                        analysis.get("btc_history_1h"), _tapecfg, band_max=_mx,
                        strict=True)
                    if _strict_arms == "malformed":
                        from hermes_trader.client.hl_client import SnapshotOnlyMarketError
                        raise SnapshotOnlyMarketError(
                            "state-admission tape arm result is malformed")
                _st = " tape [" + tape_state_stamp(
                    analysis.get("btc_history_1h"), _tapecfg, band_max=_mx) + "]"
            # Arm GATE (t_860f95f8, 2026-10-30, owner ruling): the short band
            # is a CRASH-AFTERMATH harvest — entry is only legal after the
            # trail-24h drift has gone THROUGH the band floor and recovered
            # back (an active deep/shallow crossing clock). Band membership
            # alone is not sufficient: it admits the slide-into-band (LHS),
            # which is exactly the never-armed population measured at
            # -198.94 / 68 max_loss (10-29, n=250) vs +4.98/7 armed (10-30).
            # require_arm absent/false = byte-identical stamp-only behavior.
            # FAIL-CLOSED by design: an arm may only OPEN entry on positive
            # crossing evidence, so no-history/malformed = ARM-SKIP (the
            # stamp stays fail-open because it is log-only; a gate is not).
            if _tapecfg is not None and bool(_tapecfg.get("require_arm", False)):
                if strict_snapshot:
                    _arms = _strict_arms
                else:
                    _arms = tape_state_arms(
                        analysis.get("btc_history_1h"), _tapecfg, band_max=_mx)
                if not isinstance(_arms, dict) or not (_arms["deep"]["active"] or _arms["shallow"]["active"]):
                    # t_0c635008 (2026-11-25): the refusal stands — but the 11-07..25
                    # accrual shows WHY it stands (stamp flag 'd' = disarmed on both
                    # legs in 3,196/3,196 cases, zero 'x'), so the disarm rule is
                    # priced as a log-only probe instead of argued from two
                    # irreconcilable cohort reads. Probe lines never gate.
                    _live = _st.strip().removeprefix("tape [").removesuffix("]")
                    for _ln in disarm_cf_log_lines(analysis, _tapecfg, _mx,
                                                   _live or "no-history"):
                        logger.info(_ln)
                    return False, ("ARM-SKIP: crash arm not active (drift has not "
                                   f"gone through the band floor and recovered back; "
                                   f"deep clock {_tapecfg.get('deep_arm_clock_h', 48):g}h, "
                                   f"shallow clock {_tapecfg.get('shallow_arm_clock_h', 12):g}h)"
                                   + _st), shadow
            # Recovery ceiling (t_4a4ccea1, 2026-12-01 owner GO): the
            # trail-24h drift is an ANCHOR comparison — after a V-bottom
            # the anchor lags negative for up to a day while the 6h leg
            # has already turned up. Band membership AND the crossing
            # clocks both read that lagging line, so the crash-aftermath
            # rescue keeps firing into the local recovery (measured
            # 11-30/12-01: band admits at drift -0.1..-0.7% while BTC
            # net6h ran +2.5..+3.6%, coin 24h moves +0.6..+15.7%). The
            # ceiling refuses the rescue once BTC's 6h net has climbed
            # strictly ABOVE ``net6h_recovery_max_pct`` (equal passes —
            # same boundary convention as tape_eval.depth_exceeded).
            # Key absent = byte-identical prior behavior.  On the ordinary
            # path, malformed / bool / non-finite values and a missing net6h
            # read remain inert.  Strict snapshots distinguish an absent key
            # from a present null/invalid value instead of disabling the veto.
            if strict_snapshot and "net6h_recovery_max_pct" in sub:
                _rec = _number(sub["net6h_recovery_max_pct"],
                               "net6h_recovery_max_pct")
            else:
                _rec = None if isinstance(sub.get("net6h_recovery_max_pct"), bool) \
                    else _as_finite_float(sub.get("net6h_recovery_max_pct"))
            if _rec is not None:
                if strict_snapshot and analysis.get("btc_net_6h") is not None:
                    _leg = _number(analysis.get("btc_net_6h"), "btc_net_6h",
                                   producer=True)
                else:
                    _leg = _as_finite_float(analysis.get("btc_net_6h"))
                if _leg is not None and _leg > _rec:
                    return False, (f"RECOVERY-SKIP: BTC 6h net {_leg:+.2f}% > "
                                   f"recovery ceiling {_rec:+.2f}% (24h anchor "
                                   f"lags the local recovery; conf "
                                   f"{conf:.2f})" + _st), shadow
            # Quality gate (t_860f95f8, 2026-10-29): on band-days the short
            # population oversupplies the book ~7:1 and the binding
            # constraint is candidate QUALITY, not slots. Crash-episode
            # cohort profiling (10-23/24 band, 920 closed, gate-only BN2):
            # expert consensus spread and the chronos upside tail separate
            # winners 1.7-1.9x per trade; the tirex leg is a variance
            # killer (0 max_loss in the 43-trade filtered book). Absent
            # "quality" sub-block = byte-identical pre-filter behavior.
            # A leg whose key IS set but whose read is missing SKIPs
            # (fail-closed on this side only: a quality veto can only
            # refuse, never rescue).
            q = sub.get("quality")
            if strict_snapshot and "quality" in sub and not isinstance(q, dict):
                from hermes_trader.client.hl_client import SnapshotOnlyMarketError
                raise SnapshotOnlyMarketError(
                    "state-admission quality snapshot is not an object")
            if isinstance(q, dict):
                _legs = (("max_expert_spread_pct", "expert_spread_pct",
                          "expert consensus spread"),
                         ("max_chronos_tail_pct", "chronos_tail_pct",
                          "chronos upside tail"),
                         ("max_tirex_median_pct", "tirex_median_pct",
                          "tirex median forecast"))
                _passed = []
                for _kq, _ka, _lbl in _legs:
                    _lim = q.get(_kq)
                    if _lim is None:
                        if strict_snapshot and _kq in q:
                            # Present null is malformed strict config, not an
                            # absent optional leg; _number raises the strict
                            # SnapshotOnlyMarketError before any admission.
                            _lim = _number(None, _kq)
                        continue
                    _val = analysis.get(_ka)
                    if _val is None:
                        return False, (f"QUALITY-SKIP: no {_lbl} read "
                                       f"(inert, conf {conf:.2f})" + _st), shadow
                    _val = _number(_val, _ka, producer=True)
                    _lim = _number(_lim, _kq)
                    if _val > _lim:
                        return False, (f"QUALITY-SKIP: {_lbl} {float(_val):+.2f} "
                                       f"> max {float(_lim):+.2f} (conf {conf:.2f})"
                                       + _st), shadow
                    _passed.append(f"{_lbl.split()[0]} {float(_val):+.2f}<={float(_lim):+.2f}")
                if _passed:
                    return True, (f"short on kept tape: BTC 24h {float(drift):+.2f}% in "
                                  f"[{_mn:+.1f}, {_mx:+.1f})%, conf {conf:.2f} >= "
                                  f"clause floor {min_conf:.2f}, quality ["
                                  f"{"; ".join(_passed)}]" + _st), shadow
            return True, (f"short on kept tape: BTC 24h {float(drift):+.2f}% in "
                          f"[{_mn:+.1f}, {_mx:+.1f})%, conf {conf:.2f} >= "
                          f"clause floor {min_conf:.2f}" + _st), shadow
    except (TypeError, ValueError):
        return False, "malformed clause values (inert)", shadow
    return False, "non-directional side (inert)", shadow


def _decision_signal_object_error(sig: Any, enabled: Optional[bool]) -> Optional[str]:
    """Normalize a returned signal failure for a required nested read."""
    if sig is None or enabled is False:
        return None
    error = getattr(sig, "error", None)
    if error is None:
        return None
    if str(error) == "disabled":
        return "disabled" if enabled is True else None
    return str(error)


def _decision_signal_family_enabled(cfg: Any, key: str) -> bool:
    """Read a state-quality family's flag from the resolved config."""
    config_key = {
        "expert": "expert_select", "chronos": "chronos_signal",
        "tirex": "tirex_signal",
    }.get(key)
    raw_cfg = cfg.get(config_key) if isinstance(cfg, dict) and config_key else None
    return isinstance(raw_cfg, dict) and bool(raw_cfg.get("enabled", False))


def _decision_signal_read(
        snapshot: Optional[Dict[str, Any]], key: str, getter: Any,
        coin: str, side: str, *, allow_read: bool = True,
        enabled: Optional[bool] = None) -> tuple[Any, Optional[str]]:
    """Read a signal once into a decision-local snapshot, including errors."""
    if not isinstance(snapshot, dict):
        if not allow_read:
            return None, "missing_decision_signal_snapshot"
        try:
            sig = getter(coin, side)
            if enabled is None:
                return sig, None
            object_error = _decision_signal_object_error(sig, enabled)
            if enabled and sig is None:
                object_error = "signal_returned_none"
            return sig, object_error
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
    error_key = f"_{key}_error"
    if key in snapshot:
        sig = snapshot[key]
        error = snapshot.get(error_key)
        if not allow_read and enabled is False:
            return sig, None
        if not allow_read and enabled is not None:
            if enabled and sig is None:
                error = error or "signal_returned_none"
            else:
                object_error = _decision_signal_object_error(sig, enabled)
                if object_error:
                    error = error or object_error
            if error:
                snapshot[error_key] = error
        return sig, error
    if not allow_read:
        return None, "not_cached_in_decision"
    try:
        sig = getter(coin, side)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        snapshot[key] = None
        snapshot[error_key] = error
        return None, error
    if enabled is None:
        snapshot[key] = sig
        snapshot.pop(error_key, None)
        return sig, None
    object_error = _decision_signal_object_error(sig, enabled)
    if enabled and sig is None:
        object_error = "signal_returned_none"
    snapshot[key] = sig
    if object_error:
        snapshot[error_key] = object_error
    else:
        snapshot.pop(error_key, None)
    return sig, object_error


def inject_state_quality(analysis: Dict[str, Any], coin: str, side: str,
                         cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Attach the short-side quality-gate features to a clause analysis dict
    (t_860f95f8). Uses the SAME cache-first sync wrappers the trade-result
    attach path uses (get_chronos_signal_sync / get_tirex_signal_sync at
    executor _attach_*): the attach runs AFTER the conf gate for every
    evaluated coin, so a peek-only read at gate time cold-misses the very
    values the cohort audit measured (live proof 2026-10-29: first three
    post-flip candidates all SKIPped 'no chronos upside tail read'). The
    sync wrapper is cache-first, so for the clause cohort the compute is
    NOT extra cost — the same scan attaches (and pays for) the identical
    signal seconds later; whichever call lands first computes, the other
    cache-hits. Ordinary missing/failed reads stay absent and the clause
    SKIPs any leg whose key is set; an explicit nested snapshot instead
    requires a completed cache entry and propagates missing/failed context.

      expert_spread_pct  expert-select consensus width (the [expert] line's
                         spread= field) — peek only (pure; the expert pool
                         has its own worker cadence and is config-gated)
      chronos_tail_pct   adverse-quantile extreme over the first
                         window_steps path steps — IDENTICAL formula to the
                         chronos_tail_pct trade-result field, window from
                         chronos_tail_trigger_gate
      tirex_median_pct   TiRex 1.1 median forecast, 0.1-rounded like the
                         trade-result field for cross-log comparability
    """
    out = dict(analysis)
    signal_snapshot = analysis.get("_decision_signal_snapshot")
    require_signal_snapshot = bool(
        analysis.get("_require_decision_signal_snapshot", False))
    quality_cfg = cfg if isinstance(cfg, dict) else None
    if quality_cfg is None:
        profile_snapshot = analysis.get("_decision_profile_snapshot")
        if (isinstance(profile_snapshot, dict)
                and isinstance(profile_snapshot.get("config"), dict)):
            quality_cfg = profile_snapshot["config"]
    if require_signal_snapshot and not isinstance(signal_snapshot, dict):
        raise ValueError("state-quality requires a decision signal snapshot")
    if not isinstance(signal_snapshot, dict):
        signal_snapshot = {}
    try:
        from hermes_trader.agents.expert_select import peek_expert_select
        es, _signal_error = _decision_signal_read(
            signal_snapshot, "expert", lambda c, _side: peek_expert_select(c), coin, side,
            allow_read=not require_signal_snapshot,
            enabled=(_decision_signal_family_enabled(quality_cfg, "expert")
                     if require_signal_snapshot else None))
        if require_signal_snapshot and _signal_error:
            raise ValueError(_signal_error)
        _sp = es.spread_pct if es is not None else None
        if _sp is not None:
            out["expert_spread_pct"] = float(_sp)
    except Exception:
        if require_signal_snapshot:
            raise
        pass
    try:
        from hermes_trader.agents.chronos_signal import get_chronos_signal_sync
        cs, _signal_error = _decision_signal_read(
            signal_snapshot, "chronos", get_chronos_signal_sync, coin, side,
            allow_read=not require_signal_snapshot,
            enabled=(_decision_signal_family_enabled(quality_cfg, "chronos")
                     if require_signal_snapshot else None))
        if require_signal_snapshot and _signal_error:
            raise ValueError(_signal_error)
        if cs is not None and getattr(cs, "error", None) is None:
            _tcfg = None
            try:
                _src = quality_cfg
                if _src is None:
                    from hermes_trader.agents.config import get_config as _gcfg
                    _src = _gcfg()
                _tcfg = _src.get("chronos_tail_trigger_gate") or {}
            except Exception:
                _tcfg = {}
            _k = int(_tcfg.get("window_steps", 6) or 6)
            _tpath = getattr(cs, "q10_path_pct", None) if side == "long" else getattr(cs, "q90_path_pct", None)
            if _tpath and len(_tpath) >= _k:
                _tw = _tpath[:_k]
                _tail = min(_tw) if side == "long" else max(_tw)
                out["chronos_tail_pct"] = round(_tail * 10) / 10
    except Exception:
        if require_signal_snapshot:
            raise
        pass
    try:
        from hermes_trader.agents.tirex_signal import get_tirex_signal_sync
        ts, _signal_error = _decision_signal_read(
            signal_snapshot, "tirex", get_tirex_signal_sync, coin, side,
            allow_read=not require_signal_snapshot,
            enabled=(_decision_signal_family_enabled(quality_cfg, "tirex")
                     if require_signal_snapshot else None))
        if require_signal_snapshot and _signal_error:
            raise ValueError(_signal_error)
        _tm = ts.median_pct if (ts is not None and getattr(ts, "error", None) is None) else None
        if _tm is not None:
            out["tirex_median_pct"] = round(float(_tm) * 10) / 10
    except Exception:
        if require_signal_snapshot:
            raise
        pass
    return out


def _state_conf_admission(ctx: GateContext, cfg: Dict[str, Any],
                          res: Dict[str, Any], min_conf: float) -> Dict[str, Any]:
    """State-admission clause for the CLASSIC confidence gate (t_1999904f).

    Same clause, same profile, same helper as the runner gate's call site —
    without this the classic gate's identical floor re-blocks every
    runner-gate admit (live proof 2026-10-17). Mirrors
    ``_cohort_conf_admission``: exempts ONLY the confidence gate; every
    other classic gate (counter-regime, short liquidity, quiet-tape,
    slots, daily-kill...) still applies. Fail-open everywhere: no model,
    no clause, inert clause = the original block, byte-identical.
    """
    if res.get("pass"):
        return res
    model = str(getattr(ctx, "primary_model", "") or "").strip()
    if not model:
        return res
    require_snapshot = bool(getattr(ctx, "require_config_snapshot", False))
    profile_snapshot = (getattr(ctx, "decision_profile_snapshot", None)
                        if require_snapshot else None)
    if require_snapshot:
        if not isinstance(profile_snapshot, dict):
            raise ValueError("state-admission requires a resolved profile snapshot")
        primary_profile = profile_snapshot.get("primary_profile", {}) or {}
        clause = primary_profile.get("state_admission")
    else:
        clause = (read_model_profile_for_model(model) or {}).get("state_admission")
    if not isinstance(clause, dict):
        return res
    if require_snapshot:
        _skip = getattr(ctx, "_state_admission_snapshot_skip", None)
        if _skip is None:
            _prepare_state_admission_snapshot(ctx, cfg)
            _skip = getattr(ctx, "_state_admission_snapshot_skip", None)
        if _skip is not None:
            why, shadow = _skip
            _tag = f"{ctx.coin} {str(getattr(ctx, 'trade_side', '')).upper()}"
            logger.info(f"[gate][STATE-ADMIT][SKIP] {_tag}: {why}")
            return res
        _sa = getattr(ctx, "_state_admission_snapshot_analysis", None)
        if not isinstance(_sa, dict):
            raise ValueError("state-admission snapshot analysis was not prepared")
    else:
        try:
            from hermes_trader.agents.market_regime import btc_tape_activity
            _tt = btc_tape_activity()
        except Exception:
            _tt = None
        try:
            _sa_drift = (float(_tt["drift"])
                         if _tt and _tt.get("drift") is not None
                         else None)
        except (TypeError, ValueError):
            _sa_drift = None  # malformed producer -> inert (review fix 2026-10-31)
        try:
            _sa_net6h = (float(_tt["net6h"])
                         if _tt and _tt.get("net6h") is not None
                         and not isinstance(_tt["net6h"], bool)
                         else None)
        except (TypeError, ValueError):
            _sa_net6h = None  # malformed producer -> ceiling inert
        _sa = {
            "side": getattr(ctx, "trade_side", ""),
            "confidence": getattr(ctx, "confidence", 0) or 0,
            "daily_move_pct": getattr(ctx, "daily_move_pct", None),
            "daily_mover_fired": getattr(ctx, "daily_mover_fired", False),
            "btc_drift_24h": _sa_drift,
            "btc_net_6h": _sa_net6h,
        }
        side = str(getattr(ctx, "trade_side", "") or "").lower()
        if isinstance(clause.get("short"), dict) and isinstance(
                clause["short"].get("quality"), dict):
            # Short-side quality gate (t_860f95f8): cache-first sync reads
            # (same wrappers the post-gate attach uses — not extra compute).
            _sa = inject_state_quality(_sa, str(getattr(ctx, "coin", "") or ""),
                                       str(getattr(ctx, "trade_side", "") or ""), cfg)
        if isinstance(clause.get("short"), dict) and isinstance(
                clause["short"].get("tape_state"), dict):
            # Tape-state stamp (t_860f95f8): log-only; injected only when the
            # config block exists. Fail-open to no-history on a gap.
            try:
                from hermes_trader.agents.market_regime import btc_tape_history
                _th = btc_tape_history()
                if _th:
                    _sa["btc_history_1h"] = _th
            except Exception:
                pass
    admit, why, shadow = state_admission(
        _sa,
        clause,
        bool((cfg.get("runner_entry_gate") or {}).get("allow_shorts", False)),
        strict_snapshot=require_snapshot,
    )
    _tag = f"{ctx.coin} {str(getattr(ctx, 'trade_side', '')).upper()}"
    if admit:
        if shadow:
            logger.warning(
                f"[gate][STATE-ADMIT][SHADOW] WOULD ADMIT (classic conf gate) "
                f"{_tag}: {why} — NOT admitting (shadow mode; kill-switch lever)")
            return res
        # Dedicated clause slot budget (t_38fa6d3a): the runner-gate clone, so
        # the two layers can never disagree on the clause's own occupancy.
        # Absent budget key = zero ledger reads, byte-identical. Shadow budget
        # (default true) = log-only accrual; only an explicit false binds.
        _budget = clause_slot_budget_check(
            clause, str(getattr(ctx, "trade_side", "") or ""), cfg)
        if _budget is not None and _budget.get("shadow_would_skip"):
            logger.warning(
                f"[gate][CLAUSE-SLOTS][SHADOW] WOULD SKIP (classic conf gate) "
                f"{_tag}: {_budget['reason']} — NOT skipping (shadow mode; "
                f"log-only accrual)")
        elif _budget is not None and not _budget.get("allow"):
            logger.warning(
                f"[gate][CLAUSE-SLOTS] SKIP (classic conf gate) {_tag}: "
                f"{_budget['reason']} — clause admit refused (dedicated slot "
                f"budget)")
            _out = dict(res)
            _out["reason"] = (f"clause slot budget "
                              f"{_budget['used']}/{_budget['limit']}")
            return _out
        # Clause identity for LANE-SCOPED knobs (t_fb899217, owner ruling
        # 2026-11-25): stamp ctx so `_lane_identity_keys` can match
        # `lane_min_short_volume_usd` on "state_admission" (or
        # "<model>/state_admission"). Ordering is safe by construction:
        # eval_all_gates evaluates `confidence` (this gate) BEFORE
        # `short_liquidity`, so the stamp is in place before the floor resolves.
        # Stamped ONLY on the admitted path — a clause admit refused by the
        # dedicated slot budget returns above and must not acquire the identity.
        # Unlike `clause_lane_tag` above, this is NOT gated on the budget being
        # armed: the liquidity floor applies to every clause admit, and the
        # budget posture is orthogonal. ctx is not serialized into gate_results
        # or the Trade-result line, so with no config key present the observable
        # behaviour is byte-identical (the resolver falls through to the global
        # floor; pinned in tests/test_state_admission_lane_floor.py).
        setattr(ctx, "clause_tag", "state_admission")
        logger.warning(
            f"[gate][STATE-ADMIT] ADMIT (classic conf gate) {_tag}: {why} — "
            f"classic floor {min_conf:.2f} exempted by profile clause; all "
            f"other classic gates still apply")
        _out = {"pass": True, "via": "state_admission", "clause_why": why}
        if _budget is not None:
            # Key only present when the budget is ARMED, so an absent-key
            # profile's gate-result content (serialized into the 'Trade result:'
            # line and the execute API response) stays exactly as before
            # (reviewer C1 nit, 2026-11-21).
            _out["clause_lane_tag"] = "state_admission"
        return _out
    logger.info(f"[gate][STATE-ADMIT][SKIP] (classic conf gate) {_tag}: {why}")
    return res


def confidence_gate(ctx: GateContext, min_confidence: float) -> GateResult:
    if ctx.confidence >= min_confidence:
        return {"pass": True}
    return {"pass": False, "reason": f"confidence {ctx.confidence:.2f} < {min_confidence}"}


def _cohort_conf_admission(ctx: GateContext, cfg: Dict[str, Any],
                           res: GateResult, min_conf: float) -> GateResult:
    """Model+cohort admission for the CLASSIC confidence gate (B.46).

    Same key and floor as the runner gate's cohort_admissions (PR #84):
    the fade-short cohort's conf lives at p50 0.42 / max 0.58 (0/34 reach
    0.65) and the edge IS the low-conf band, so the general floor is a wall
    for it. Keyed "<answering model>/<cohort tag>" — welded to the
    gauntleted model; absent key / model mismatch / tagless / malformed =
    the original block result, byte-identical, fail-open. This exempts
    ONLY the confidence gate: the short-liquidity floor (squeeze risk on
    thin markets) and every other classic gate still apply — the cohort
    proves itself on liquid names first.
    """
    tag = str(getattr(ctx, "cohort_tag", "") or "").strip().lower()
    if not tag:
        return res
    adm = (cfg.get("runner_entry_gate") or {}).get("cohort_admissions") or {}
    key = f"{str(getattr(ctx, 'primary_model', '') or '').strip().lower()}/{tag}"
    if key not in adm:
        return res
    try:
        floor = float(adm[key])
    except (TypeError, ValueError):
        return res  # malformed -> original block (fail-open)
    if ctx.confidence >= floor:
        logger.info(
            f"[gate][COHORT] conf-gate ADMIT {ctx.coin} "
            f"{str(ctx.trade_side).upper()}: {key} conf {ctx.confidence:.2f} "
            f">= cohort floor {floor:.2f} (general {min_conf:.2f} exempted) — "
            f"all other classic gates incl. short liquidity still apply"
        )
        return {"pass": True, "via": f"cohort_admission:{key}",
                "cohort_floor": floor}
    return res


def max_concurrent_positions_gate(ctx: GateContext, max_concurrent: int) -> GateResult:
    if len(ctx.current_positions) < max_concurrent:
        return {"pass": True}
    return {"pass": False, "reason": f"max positions reached ({len(ctx.current_positions)}/{max_concurrent})"}


def per_trade_notional_cap_gate(ctx: GateContext, cap_usd: float) -> GateResult:
    cap = float(cap_usd or 0)
    if cap <= 0:
        return {"pass": True}
    # The executor normalizes the target notional into an exchange-valid coin
    # size before gates. Coin precision can create a few cents/dollars of cap
    # dust, e.g. target $650.00 -> valid size worth $650.05. Treat that as
    # still capped; larger overshoots remain blocked.
    precision_tolerance = max(0.25, cap * 0.005)
    if ctx.trade_notional_usd <= cap + precision_tolerance:
        return {"pass": True}
    return {"pass": False, "reason": f"trade notional ${ctx.trade_notional_usd:.2f} exceeds cap ${cap:.2f}"}


def effective_daily_kill_usd(config: Dict[str, Any], equity: float) -> float:
    """Daily kill threshold in USD (positive magnitude), equity-relative.

    thr = clamp(pct_of_equity * equity, min_usd, cap_usd). The pct form keeps
    the brake proportional as the account grows; the cap is the absolute
    ceiling ("never lose $X in one day no matter the equity"); the min stops
    a small account from halting on ordinary noise.
    Returns 0.0 when the kill switch is disabled (pct unset/0) — the entry
    gate, the halt timer AND the heartbeat's hard flatten then all stand
    down. This is the ENTRY-GATE / HALT threshold; the hard flatten fires
    at `flatten_daily_kill_usd` (a multiple of this) so the book has a
    grace band to recover in."""
    pct = float(_cfg(config, "daily_kill_pct_of_equity", 0) or 0)
    if pct <= 0:
        return 0.0
    thr = pct * max(0.0, float(equity or 0))
    cap = float(_cfg(config, "daily_kill_cap_usd", 0) or 0)
    if cap > 0:
        thr = min(thr, cap)
    floor = float(_cfg(config, "daily_kill_min_usd", 0) or 0)
    if floor > 0:
        thr = max(thr, floor)
    return thr


def flatten_daily_kill_usd(config: Dict[str, Any], equity: float) -> float:
    """Hard flatten threshold for the heartbeat kill-switch: the entry-gate /
    halt threshold times `daily_kill_flatten_mult` (default 1.25).

    The flatten is deliberately HIGHER than the halt so the book has a
    grace band (-T .. -mult*T): once the day breaches -T the halt blocks
    new entries, but the open positions are still alive and can claw the
    day back above the release band (clearing the halt early). A flat
    flatten at T would kill that recovery path — daily PnL is equity-based
    and stays pinned red once the book is empty, so the early release
    would be unreachable and the halt a hard 6h lock. 0 = disabled
    (kill switch off), mirroring effective_daily_kill_usd."""
    base = effective_daily_kill_usd(config, equity)
    if base <= 0:
        return 0.0
    mult = float(_cfg(config, "daily_kill_flatten_mult", 1.25) or 1.25)
    return base * mult


def hard_killswitch_should_fire(config: Dict[str, Any], equity: float,
                                open_positions: List[Dict[str, Any]],
                                daily_pnl: float,
                                clean_read: bool = True) -> tuple[bool, float]:
    """Pure decision for the heartbeat HARD daily-loss flatten: returns
    (should_fire, flatten_threshold_usd).

    Preserves the original guards (threshold>0, equity>0, positions open,
    pnl <= -threshold) and adds the 2026-10-03 plausibility gate: `clean_read`
    must be True — memory's equity plausibility filter rejected the last tick
    (suspected partial-dex degraded read) when it is False. A degraded
    aggregate can fabricate a catastrophic daily PnL: on 2026-10-03 a 429'd
    HIP-3 dex query dropped ~$948 of IDLE equity from the aggregate and the
    phantom -$948.16 fired the first-ever HARD fire, flattening the book on
    fiction (and double-booking the close via the rehydrate re-synth).
    A real crash with a clean feed still fires — the filter only trips on
    rejected reads, and a SUSTAINED real move is accepted after 180s."""
    thr = flatten_daily_kill_usd(config, equity)
    if thr <= 0 or equity <= 0 or not open_positions:
        return False, thr
    if not clean_read:
        logger.error(
            "[killswitch] daily-loss breach computed from an IMPLAUSIBLE "
            "equity read (memory rejected the last tick) — NOT flattening; "
            f"raw PnL ${daily_pnl:.2f}. If the loss is real it will "
            "re-assert on a clean read and fire then.")
        return False, thr
    return daily_pnl <= -thr, thr


def daily_loss_kill_switch(ctx: GateContext, max_daily_loss: float,
                           halt_remaining_min: float = 0.0) -> GateResult:
    """Block new ENTRIES when the day is deep in the red (or a halt timer is
    active). `max_daily_loss` is the effective USD threshold from
    effective_daily_kill_usd (0 = disabled → this gate passes). Block while
    daily_pnl <= -threshold OR a halt timer from a previous breach is still
    running. The halt is a TIMER (memory.arm_daily_halt) that expires or is
    cleared early on recovery — deliberately NOT a UTC-rollover lock, so a
    genuine regime change back can resume trading the same day."""
    if max_daily_loss <= 0:
        return {"pass": True}
    if halt_remaining_min > 0:
        return {"pass": False,
                "reason": (f"daily loss halt active ({halt_remaining_min:.0f}min "
                           f"remaining; lifts early on PnL recovery)")}
    if ctx.daily_pnl > -max_daily_loss:
        return {"pass": True}
    return {"pass": False,
            "reason": (f"daily loss killswitch triggered (PnL ${ctx.daily_pnl:.2f} "
                       f"<= -${max_daily_loss:.2f}, equity-relative)")}


def daily_giveback_gate(ctx: GateContext, halt_pct: float, min_peak_usd: float) -> GateResult:
    """Lock in a green day: once daily PnL has peaked at >= `min_peak_usd`, block
    NEW positions if it then retraces more than `halt_pct` from that peak. Existing
    positions keep riding their own stops; this only stops opening fresh risk so a
    won day can't fully round-trip. Disabled when halt_pct<=0. Resets at the UTC
    day roll (peak_daily_pnl resets in memory.track_daily_pnl)."""
    if halt_pct <= 0 or ctx.peak_daily_pnl < min_peak_usd:
        return {"pass": True}
    floor = ctx.peak_daily_pnl * (1.0 - halt_pct)
    if ctx.daily_pnl <= floor:
        return {"pass": False,
                "reason": (f"daily give-back halt: PnL ${ctx.daily_pnl:.0f} retraced "
                           f">{halt_pct*100:.0f}% from peak ${ctx.peak_daily_pnl:.0f} "
                           f"(floor ${floor:.0f}) — no new entries until UTC roll")}
    return {"pass": True}


def market_liquidity_floor(
    ctx: GateContext,
    min_volume: float,
    min_volume_hip3: Optional[float] = None,
    gate_config: Optional[dict] = None,
) -> GateResult:
    """Block trades on markets with insufficient 24h notional volume.

    HIP-3 tokenized-equity / commodity perps live on separate dexs and
    naturally carry less volume than BTC/ETH-style native markets (most
    `xyz:*` markets sit in the $1M–$50M range vs $1B+ for BTC). Applying
    the same 5M crypto floor incorrectly blocks adequately-liquid HIP-3
    markets like xyz:CRCL ($4.7M) and km:USTECH ($1.06M). When the coin
    is HIP-3 (colon-namespaced) and a separate `min_volume_hip3` is set,
    use that floor instead.

    High-confidence overrides: when `gate_config.bypass_low_volume=True`
    and confidence >= `gate_config.bypass_low_volume_min_conf`, allow the
    trade despite thin volume.

    `gate_config.bypass_low_volume_shadow_mode=True` (kanban t_ec2c8bbf
    follow-up, 2026-10-20) converts the bypass to SHADOW: the release never
    fires — the entry falls through to the byte-identical floor-block reason
    (existing parsers unaffected) while a `[gate][SHADOW] low_liquidity_bypass
    WOULD HAVE RELEASED` accrual line logs conf/vol/floor per episode, so the
    thin-liquidity counterfactual keeps accruing (sweep evidence: 14 live-era
    releases all at conf 0.85-0.88, 3 opened, net -$2.63). Key absent/false =
    byte-identical live behavior.
    """
    is_hip3 = ":" in (ctx.coin or "")
    floor = (min_volume_hip3 if (is_hip3 and min_volume_hip3 is not None) else min_volume)
    if ctx.market_volume_24h_usd >= floor:
        return {"pass": True}

    # High-confidence bypass
    if gate_config:
        # One-key tri-state (lane_mode, 2026-11-07): prefer
        # `bypass_low_volume: "live"|"shadow"|"off"`; the legacy bool +
        # `bypass_low_volume_shadow_mode` pair keeps its historical
        # composition (shadow sibling overrides the bool here) until the
        # config swaps to the string form.
        _lvmode = lane_mode(gate_config, "bypass_low_volume",
                            "bypass_low_volume_shadow_mode",
                            legacy="shadow_wins_base_required")
        if _lvmode != "off":
            min_conf = gate_config.get("bypass_low_volume_min_conf", 0.85)
            if ctx.confidence >= min_conf:
                if _lvmode == "shadow":
                    logger.warning(
                        f"[gate][SHADOW] low_liquidity_bypass WOULD HAVE RELEASED "
                        f"{ctx.coin} {ctx.trade_side.upper()}: conf {ctx.confidence:.2f} "
                        f">= {min_conf:.2f}, vol "
                        f"${ctx.market_volume_24h_usd/1e6:.2f}M below floor "
                        f"${floor/1e6:.2f}M — NOT releasing (shadow mode; live rule blocks)")
                else:
                    return {
                        "pass": True,
                        "via": "bypass_low_volume",
                        "reason": (
                            f"low-liquidity bypass on {ctx.coin} (conf {ctx.confidence:.2f} >= {min_conf:.2f})"
                        ),
                    }

    return {"pass": False, "reason": f"market 24h volume ${ctx.market_volume_24h_usd/1e6:.2f}M below floor ${floor/1e6:.2f}M"}


def short_liquidity_floor(ctx: GateContext, min_short_volume: float) -> GateResult:
    """SHORTS need materially more liquidity than longs — thin markets squeeze.

    Data (72h short segmentation): short BLEEDERS had a median 24h volume of
    ~$13M (XPL 0%/5 win, xyz:LITE -6.7%/10, PUMP, xyz:EWZ) while short WINNERS
    (XMR/TON/DOGE/BTC/ETH + commodities) had ~$223M — a 17x gap. Low-liquidity
    shorts ran to max_loss (the entire short bleed was 14 stopped shorts). Longs
    can tolerate a thin pump; a thin short gets squeezed. Applies ONLY to shorts;
    0/None disables (opt-in, reversible)."""
    if ctx.trade_side != "short" or not min_short_volume:
        return {"pass": True}
    if ctx.market_volume_24h_usd >= min_short_volume:
        return {"pass": True}
    return {"pass": False,
            "reason": (f"short on thin market: 24h vol ${ctx.market_volume_24h_usd/1e6:.1f}M "
                       f"< short floor ${min_short_volume/1e6:.0f}M (squeeze risk)")}


def _lane_identity_keys(ctx: GateContext, include_clause: bool = True) -> list:
    """The lane-admission identities a lane-scoped config key may match:
    "<primary_model>/<cohort_tag>", "<cohort_tag>", "<entry_class>".
    Shared by lane_gate_policy and lane_min_short_volume_usd (t_42e148eb) for
    key GENERATION; application semantics differ by design (policy merges all
    matching blocks; the floor takes first match, most-specific first). The
    CLAUSE identity is floor-only: the policy call site passes
    `include_clause=False` (t_fb899217 audit). NOTE:
    these identities are not lane-provenance — seat entries can carry them
    too (vwap-* cohort_tag, entry_class late_chase), so a cohort-only or
    entry_class key intentionally loosens the gate for THAT cohort on the seat
    path as well. The compound "<model>/<cohort>" key stays lane-exclusive."""
    keys = []
    cohort = getattr(ctx, "cohort_tag", None)
    model = getattr(ctx, "primary_model", None)
    if cohort and model:
        keys.append(f"{str(model).strip().lower()}/{str(cohort).strip().lower()}")
    if cohort:
        keys.append(str(cohort).strip().lower())
    if getattr(ctx, "entry_class", None):
        keys.append(str(ctx.entry_class).strip().lower())
    # State-admission clause identity (t_fb899217, owner ruling 2026-11-25: a
    # $3,000,000 SHORT liquidity floor scoped to this cohort). The clause's
    # cohort has no `cohort_tag` of its own — it is defined by WHICH GATE let the
    # entry past the confidence floor — so `_state_conf_admission` stamps it onto
    # ctx when it admits. Appended LAST: a cohort/entry_class key still wins, and
    # the compound "<model>/state_admission" form (seat-exclusive) is tried before
    # the bare "state_admission". Absent the stamp = no extra key = byte-identical.
    #
    # `include_clause=False` on the lane_gate_policy call site
    # (_apply_lane_gate_policy): a policy block RELEASES an entire gate for
    # whoever matches its key, which for the clause cohort would mean NO
    # short-liquidity floor at all — not the owner's $3M. That is a strictly
    # bigger lever than the t_fb899217 ruling and is not authorized by it; the
    # independent audit reproduced the release exactly (probe P10:
    # via="lane_gate_policy", lane_exempt="state_admission" on a $1.5M SHORT).
    # Widening the clause identity to gate exemptions must therefore be a CODE
    # change backed by its own owner card, never a config edit. Floor-only today,
    # pinned in tests/test_state_admission_lane_floor.py.
    clause_tag = getattr(ctx, "clause_tag", None) if include_clause else None
    if clause_tag:
        tag = str(clause_tag).strip().lower()
        if model:
            keys.append(f"{str(model).strip().lower()}/{tag}")
        keys.append(tag)
    return keys


def lane_short_floor(ctx: GateContext, effective_config: Dict[str, Any],
                     global_floor: float) -> float:
    """Lane-scoped override for the short-liquidity floor (owner decision
    2026-11-25, board t_42e148eb).

    Config `lane_min_short_volume_usd`: {lane_identity: usd_floor}, keyed by the
    same identities as lane_gate_policy; first match wins. The $20M floor was
    calibrated for SEAT-sized shorts (72h segmentation: thin markets squeeze
    ~17x harder) but it voided 91% of the aligned-short lane's measured book
    while its protective value above $1M did not survive the broader 32-day
    sample (knives distribute across liquidity; scratch/_lane_floor_grid.py:
    the $2-5M band is 14 fills 100%W 0 knives, the knife pocket sits at
    $6-10M). $2M is the owner-set lane floor; the global $1M market floor still
    kills sub-$1M junk for every path, lane included.

    Absent key = byte-identical global behavior. Value must be numeric >= 0
    (0 = floor disabled for that lane). Malformed block or value = loud
    [gate][LANE-FLOOR] warning and the GLOBAL floor stands (fail-safe: never
    silently loosen a liquidity gate). When an override applies, the one INFO
    line names the effective floor, and any resulting block reason carries
    it too ("short floor $2M") - greppable evidence, no blind spot.
    """
    block = effective_config.get("lane_min_short_volume_usd")
    if block is None:
        return global_floor
    if not isinstance(block, dict):
        logger.warning("[gate][LANE-FLOOR] lane_min_short_volume_usd is not "
                       "an object - global floor retained")
        return global_floor
    # Config keys normalized like lane_gate_policy's (pol_norm) so a
    # differently-cased key still matches instead of silently never firing.
    block = {str(k).strip().lower(): v for k, v in block.items()}
    for lane in _lane_identity_keys(ctx):
        if lane not in block:
            continue
        raw = block[lane]
        try:
            # bool is a subclass of int: `false` would float() to 0.0 and
            # SILENTLY disable the floor - the exact fail-open this guard
            # exists to prevent (independent review 2026-11-25, S1). NaN/Inf
            # are the repo's config-defect class (3c15e35d, 258284fc).
            if isinstance(raw, bool):
                raise ValueError("boolean is not a floor value")
            val = float(raw)
            if val < 0 or not math.isfinite(val):
                raise ValueError("floor must be a finite number >= 0")
        except (TypeError, ValueError):
            logger.warning(f"[gate][LANE-FLOOR] lane={lane} value {raw!r} is "
                           "not a finite number >= 0 - global floor retained")
            return global_floor
        if val != global_floor and ctx.trade_side == "short":
            logger.info(
                f"[gate][LANE-FLOOR] {ctx.coin} SHORT: short floor "
                f"${val / 1e6:.2f}M replaces global ${global_floor / 1e6:.2f}M "
                f"(lane={lane})")
        return val
    return global_floor


def history_floor_reason(coin: str, min_history_bars: int, fetch_daily) -> str:
    """Preflight gate: block coins younger than `min_history_bars` completed DAILY bars.

    Separate from the volume floors because a brand-new but high-volume listing sails
    through `min_market_volume_usd`/`min_hip3_volume_usd` with only a handful of daily
    bars. The perception scan's <50 check is on 5m bars (~4h), so it misses a coin that
    has barely EXISTED. Trading a coin with no track record is manipulation-prone and
    impossible to assess — gate on history AGE. (Upstream cd6eaeec677f.)

    `fetch_daily(coin, n)` returns daily candles (or None/[]). Returns a reason string
    to block, or "" to pass. Fail-OPEN on a transient fetch failure or empty read (don't
    punish a 429); only block on a short-but-NON-EMPTY history = a clear young coin.
    Disabled when min_history_bars <= 0. Pre-research preflight (needs a fetch), not a
    GateContext execute-stage gate.
    """
    try:
        min_hist = int(min_history_bars or 0)
    except (TypeError, ValueError):
        min_hist = 0
    if min_hist <= 0:
        return ""
    try:
        daily = fetch_daily(coin, min_hist + 5)
    except Exception:
        return ""  # transient fetch failure -> don't block
    if daily is not None and 0 < len(daily) < min_hist:
        return f"history_floor_preflight ({len(daily)}d < {min_hist}d history)"
    return ""


def reentry_cap_reason(coin: str, recent_entry_count: int, cap: int) -> str:
    """Block the (cap+1)-th entry on the same coin within the rolling window.

    The PnL audit found the book is fee-dominated by over-churned longs (BTC re-entered
    44x, ZEC/SOL 43x over ~8wk; $115 of the $165 fees). A per-coin re-entry cap recovers
    those fees — validated cost-swept: N=3 / rolling-24h ≈ +$24/56d with near-zero
    continuation risk (it only cuts the 3rd+ re-entry/coin/day, leaving legit rides intact).
    Risk-REDUCING. `recent_entry_count` = this coin's executed entries in the window
    (caller supplies it, e.g. memory.count_entries_since). cap <= 0 disables.
    """
    try:
        cap = int(cap or 0)
    except (TypeError, ValueError):
        cap = 0
    if cap <= 0:
        return ""
    n = int(recent_entry_count or 0)
    if n >= cap:
        return f"reentry_cap ({n} entries in window >= cap {cap})"
    return ""


def coin_allowlist_gate(ctx: GateContext, allowlist: List[str], blocklist: List[str]) -> GateResult:
    if blocklist and ctx.coin in blocklist:
        return {"pass": False, "reason": f"{ctx.coin} is on the coin blocklist"}
    if allowlist and ctx.coin not in allowlist:
        return {"pass": False, "reason": f"{ctx.coin} not on the allowlist"}
    return {"pass": True}


def cooldown_gate(ctx: GateContext, last_trade_time: Optional[int], cooldown_min: float) -> GateResult:
    if last_trade_time is None:
        return {"pass": True}
    elapsed = (int(time.time() * 1000) - last_trade_time) / 60_000
    if elapsed >= cooldown_min:
        return {"pass": True}
    return {"pass": False, "reason": f"cooldown active ({int(cooldown_min - elapsed)}min remaining)"}


def opposite_direction_guard(ctx: GateContext) -> GateResult:
    """Block ANY re-entry on a coin we already hold. A held position is managed
    solely by the DSL engine + the periodic AI close-check (CLOSE / HOLD); it is
    never flipped (opposite side = no auto-flip) NOR added to (same side =
    uncontrolled pyramid). The held-coin close-check sometimes returns a fresh
    LONG/SHORT on a strong held name; without this it would try to pyramid in
    (previously only the exchange margin check stopped it)."""
    existing = next((p for p in ctx.current_positions if p["coin"] == ctx.coin), None)
    if not existing:
        return {"pass": True}
    if existing["side"] != ctx.trade_side:
        return {"pass": False, "reason": f"opposite position exists ({ctx.coin} {existing['side']}) — no auto-flip"}
    return {"pass": False, "reason": f"already holding {ctx.coin} {existing['side']} — no pyramid/re-entry"}


# Major crypto coins for correlation cap
_CRYPTO_COINS = frozenset([
    "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "MATIC", "LINK",
    "DOT", "UNI", "ATOM", "NEAR", "FTM", "APT", "ARB", "OP", "INJ", "TIA",
    "SUI", "SEI", "WIF", "PEPE", "BONK", "FLOKI", "TRX", "LTC", "BCH", "ETC",
    "XLM", "ALGO", "AAVE", "MKR", "SNX", "CRV", "COMP", "YFI", "SUSHI", "1INCH",
])


# Sentinel: `max_crypto_short_correlated` ABSENT from config. Absent = inert
# (byte-identical to the old longs-only posture), which is NOT the same arm as
# "key present but unusable" — see the fail-direction note in correlation_cap.
_CFG_ABSENT = object()


def _as_cap(raw: Any) -> Optional[int]:
    """Correlation-cap knob -> int, with BOOLS REFUSED (never coerced).

    `float(False) == 0.0`, and for a restrictive cap 0 is fail-CLOSED ("refuse
    every major position") — so a hand-edited `"max_crypto_short_correlated":
    false`, which reads "off" to a human, would silently arm a cap that blocks
    every major short. Non-finite/typo rejection is inherited from `_as_count`
    (`int(float("inf"))` raises OverflowError, which the old bare `int()` call
    site let escape `eval_all_gates`)."""
    if isinstance(raw, bool):
        return None
    return _as_count(raw)


def correlation_cap(ctx: GateContext, max_crypto_correlated: Any,
                    max_crypto_short_correlated: Any = _CFG_ABSENT,
                    short_shadow: bool = True) -> GateResult:
    """Cap how many MAJOR-crypto positions we hold concurrently ON THE SAME
    SIDE (majors are one macro trade). Scoped 2026-09-04: the cap constrains
    adding ANOTHER major — a non-major candidate (ZEC, LIT, CASHCAT, ...) is not
    correlated with the majors basket in _CRYPTO_COINS and must not be blocked
    by it. Previously a full majors book rejected every new long regardless of
    the candidate's own membership, which cost hours of trend entry on
    uncorrelated names (replay: 12 solo-cap blocks in one evening session,
    nearly all non-majors). That scoping carries to the short side verbatim.

    SHORT SIDE (t_145c382f, CA-18): the cap used to be longs-only — `if
    ctx.trade_side != "long": return {"pass": True}` — so nothing ever bounded
    7-10 concurrent major SHORTS, which behave as one leveraged position and
    get squeezed together (2026-11-29 13:09 nine shorts -30.34; 2026-11-25 17:23
    seven shorts -28.41). `max_crypto_short_correlated` (owner bar starts at 3)
    counts same-side majors from `ctx.current_positions` with the SAME
    membership logic as longs; longs never count toward the short cap and vice
    versa.

    Fail direction (gate-knob-parsing contract):
      * key ABSENT -> inert, no marker, byte-identical (deploy the code, arm the
        accrual later with a config-only flip).
      * SHADOW is the shipped posture: `max_crypto_short_correlated_shadow`
        absent/true -> pass=True + `shadow_would_block` marker so the blocked
        cohort accrues before anything binds; only an explicit false blocks.
      * cap <= 0 is fail-CLOSED (checked before any other arm): a cap is a
        restrictive knob, so 0 can never mean "unlimited".
      * cap PRESENT but malformed (typo/null/NaN/Infinity/bool — `_as_cap`
        refuses bools so `"max_crypto_short_correlated": false` cannot arm a
        fail-closed 0 cap): never inert in the live posture — fail closed at 0 +
        WARNING naming the key. In the SHADOW posture (an observation knob)
        malformed = INERT + WARNING, because an accrual surface must not fire
        off a garbage read.
      * malformed `max_crypto_long_correlated` no longer raises out of the gate.
        The old call site's bare `int(...)` raised past `eval_all_gates` (there
        is no per-gate try) — `ValueError` for quoted forms, `OverflowError` for
        the JSON-number/float form — and the measured landing is that ONE
        candidate dropped (the lane path's per-spec try keeps the rest of the
        scan going) plus a 500 on the HTTP path. It now falls back to the
        documented default 2 + WARNING naming the key; that deliberately
        LOOSENS against the old coercion of `true`->1 / `false`->0, at a state
        the live config never reaches (live value is 2).
    KNOWN BLAST RADIUS (pre-existing class, t_6808ac70): `config_store
    .apply_seat_gate_bars` overlays a seat profile's `gate_bars` with no key
    whitelist, so a seat can arm, loosen or malform EITHER cap per-seat. Same
    unwhitelisted divergence `contention_floor`'s docstring already registers.
    No contention-floor clamp here: unlike a dedicated clause book, this cap
    only narrows one slice of the shared book, and the stale-flat/close-defer
    supervision counts the WHOLE active book, so a short cap of 1-2 cannot
    switch supervision off the way a sub-floor clause budget can.
    """
    side = ctx.trade_side
    shadow = False
    if side == "long":
        cap = _as_cap(max_crypto_correlated)
        if cap is None:
            logger.warning(
                f"[gate] max_crypto_long_correlated={max_crypto_correlated!r} is not a "
                f"finite integer — falling back to the documented default 2 (fix the key)")
            cap = 2
    elif side == "short":
        if max_crypto_short_correlated is _CFG_ABSENT:
            return {"pass": True}
        cap = _as_cap(max_crypto_short_correlated)
        shadow = bool(short_shadow)
        if cap is None:
            if shadow:
                logger.warning(
                    f"[gate] max_crypto_short_correlated={max_crypto_short_correlated!r} is "
                    f"not a finite integer — short correlation accrual INERT (fix the key)")
                return {"pass": True}
            logger.warning(
                f"[gate] max_crypto_short_correlated={max_crypto_short_correlated!r} is not a "
                f"finite integer and shadow is off — failing CLOSED (major shorts refused)")
            cap = 0
    else:
        return {"pass": True}

    held = sum(
        1 for p in ctx.current_positions
        if p["coin"] in _CRYPTO_COINS and p["side"] == side
    )
    if held < cap:
        return {"pass": True}
    # Cap is reached; it only binds candidates that are themselves majors.
    if ctx.coin not in _CRYPTO_COINS:
        return {"pass": True}
    reason = f"crypto {side} correlation cap reached ({held}/{cap})"
    if shadow:
        # Accrual posture: structurally cannot block, and the cap/held ints ride
        # the result so the cohort is countable without re-running the gate.
        return {"pass": True, "reason": reason, "shadow_would_block": True,
                "cap": int(cap), "held": int(held)}
    return {"pass": False, "reason": reason}


def equity_risk_cap(ctx: GateContext, max_total_notional_pct: float) -> GateResult:
    max_notional = ctx.equity * max_total_notional_pct
    projected_notional = ctx.total_open_notional + ctx.trade_notional_usd
    if projected_notional <= max_notional:
        return {"pass": True}
    return {
        "pass": False,
        "reason": f"total notional ${projected_notional:.0f} would exceed {max_total_notional_pct*100:.0f}% of equity (${max_notional:.0f})",
    }


def _neutral_funding_unknown(
        funding_data: Any, coin_class: str, by_class: Dict[str, Any]) -> bool:
    """Whether an armed neutral bar cannot trust the funding payload.

    This is called only when the new neutral key is present. A missing assets
    key remains compatible with legacy callers; a present empty/malformed list
    is not proof of a neutral market. Regime values are checked explicitly so
    UNKNOWN/BOGUS/non-string data cannot take the legacy NEUTRAL path.
    """
    if not isinstance(funding_data, dict) or not isinstance(by_class, dict):
        return True
    valid_regimes = {"NEUTRAL", "LONG_CROWDED", "SHORT_CROWDED"}
    if "regimes_by_class" in funding_data:
        raw_by_class = funding_data["regimes_by_class"]
        if not isinstance(raw_by_class, dict):
            return True
        if coin_class in raw_by_class:
            class_regime = raw_by_class[coin_class]
            if (not isinstance(class_regime, str)
                    or class_regime not in valid_regimes):
                return True
    if "regime" in funding_data:
        top_regime = funding_data["regime"]
        if (not isinstance(top_regime, str)
                or top_regime not in valid_regimes):
            return True
    if "assets" in funding_data:
        assets = funding_data["assets"]
        if not isinstance(assets, list) or not assets:
            return True
        for entry in assets:
            if not isinstance(entry, dict):
                return True
            asset = entry.get("asset")
            if not isinstance(asset, str) or not asset.strip():
                return True
    class_regime = by_class.get(coin_class)
    top_regime = funding_data.get("regime")
    if not class_regime and not top_regime:
        return True
    return False


def market_regime_gate(ctx: GateContext, counter_regime_min_conf: float = 0.7,
                       block_counter_trend_bypass: bool = False,
                       crowded_with_min_conf: float = 0.0,
                       no_composite_escape: bool = False,
                       neutral_crowded_with_min_conf: Any = _CFG_ABSENT,
                       neutral_crowded_with_shadow: Any = True) -> GateResult:
    """Block counter-regime trades unless conviction OR own-coin signal clears the bar.

      - aligned with regime → pass
      - regime neutral      → pass (subject to funding-regime override below)
      - counter-trend trade → pass if any of:
          * confidence >= counter_regime_min_conf
          * composite_score >= 50
          * momentumBurst fired (large fast move on 5m)
          * slow_burn_fired (1h vol surge or EMA cross — accumulation breakout)
        else block.

    The own-signal bypasses exist because the regime proxy (BTC for crypto,
    SP500 for equity) is slow; a strong individual signal should override
    a stale macro call.

    Funding-regime overlay (added 2026): SYMMETRIC enforcement — when the
    market-wide funding regime is crowded, any trade going AGAINST the crowd
    direction must clear a higher bar. This is direction-agnostic and will
    apply the same way when the regime flips:

      * SHORT_CROWDED + long  → counter-regime, elevated bar
      * LONG_CROWDED  + short → counter-regime, elevated bar
      * SHORT_CROWDED + short → aligned, normal bar (no bias added)
      * LONG_CROWDED  + long  → aligned, normal bar (no bias added)

    Elevated bar = confidence >= max(counter_regime_min_conf, 0.85)
                   OR composite_score >= 60
                   OR any binary trigger (momentumBurst / slow_burn / whale_signal)

    The bypass triggers are preserved on both sides — those are explicit
    "the regime proxy is stale" signals and we never want to hard-block on
    a clear individual setup, just enforce regime discipline by default.

    `no_composite_escape` (config `counter_regime_no_composite_escape`, C.6
    hard bar, live ON since 2026-09-21): for genuinely counter-TREND trades the
    composite-score escape is CLOSED — only confidence clears the gate. The
    cohort it was built from (n=14, net −$54.83) entered through the score hatch
    on fresh-breakout hype scans; every block logs a loud
    `[gate][COUNTER-TREND-BLOCK]` WARNING for the forward counterfactual review.

    `neutral_crowded_with_min_conf` independently extends the with-crowd
    squeeze check to trend-neutral SHORT_CROWDED shorts. It is ABSENT-inert:
    the old neutral pass is returned byte-identically until the key is present.
    A positive value is a confidence floor (`0` = off); `neutral_crowded_with_shadow`
    defaults to true, returning a structural pass with `shadow_would_block` and
    a warning. Explicit false makes a below-bar trade block `via:crowded_squeeze`.
    Malformed values are inert + warning in shadow, and fail closed + warning
    when shadow is explicitly false. The existing `crowded_with_min_conf` remains
    scoped to the aligned branch.
    """
    from hermes_trader.agents.market_regime import detect_regime
    regime = detect_regime(ctx.coin)
    # Regime-divergence shadow annotation (2026-09-27, WATCHLIST §C.16):
    # btc / alt-basket / own-coin trend reads attached to EVERY market_regime
    # gate result — pass and block alike — so they ride the `Trade result:`
    # line for accrual. Pure annotation: computed after the verdict inputs,
    # never read by any branch below, and failures collapse to gap-nulls.
    from hermes_trader.agents.market_regime import regime_divergence
    divergence = regime_divergence(ctx.coin)

    # Pull funding regime (cached) — used as a symmetric overlay on the
    # trend-regime gate. Both directions are treated identically: anything
    # going against the crowded side faces the elevated bar.
    #
    # PER-CLASS LOOKUP: the gate uses the funding regime of THIS coin's
    # asset class (crypto / equity / commodity), not a global crypto-only
    # signal. Without this, a SHORT_CROWDED crypto regime would gate longs
    # on oil (xyz:CL) and semis (xyz:ARM) — those have their own funding
    # markets and shouldn't be evaluated by the crypto crowd.
    funding_unknown = False
    try:
        from hermes_trader.agents.hyperfeed import market_get_funding_regime
        from hermes_trader.agents.market_regime import classify_asset
        funding_data = market_get_funding_regime()
        if not isinstance(funding_data, dict):
            raise ValueError("funding regime response is not an object")
        coin_class = classify_asset(ctx.coin)
        by_class = funding_data.get("regimes_by_class") or {}
        # Keep the legacy extraction and result metadata verbatim. The new
        # unknown check is conditional on the neutral key and never overwrites
        # the funding regime used by aligned/counter-funding calculations.
        funding_regime = (
            by_class.get(coin_class) or funding_data.get("regime", "NEUTRAL"))
        if neutral_crowded_with_min_conf is not _CFG_ABSENT:
            funding_unknown = _neutral_funding_unknown(
                funding_data, coin_class, by_class)
    except Exception:
        from hermes_trader.client.hl_client import _candle_read_only
        if _candle_read_only():
            raise
        funding_regime = "NEUTRAL"
        funding_unknown = neutral_crowded_with_min_conf is not _CFG_ABSENT

    # Symmetric counter-funding-regime detection.
    against_funding = (
        (funding_regime == "SHORT_CROWDED" and ctx.trade_side == "long") or
        (funding_regime == "LONG_CROWDED"  and ctx.trade_side == "short")
    )
    # WITH-crowd (squeeze-prone): trading the SAME side the crowd is already on
    # (short into SHORT_CROWDED / long into LONG_CROWDED). These are trend-aligned
    # but are exactly what gets squeezed on a reversal — they round-tripped the
    # 2026-06-06 day. Require elevated conviction so only strong setups join a
    # crowded book. Gated by crowded_with_min_conf (0 = off).
    with_crowd = (
        (funding_regime == "SHORT_CROWDED" and ctx.trade_side == "short") or
        (funding_regime == "LONG_CROWDED"  and ctx.trade_side == "long")
    )

    # Effective thresholds: only elevated when against the funding regime.
    # When aligned with funding regime, use the normal counter_regime_min_conf
    # so we never *raise* the bar for regime-aligned trades.
    effective_min_conf = counter_regime_min_conf
    effective_min_score = 50.0
    if against_funding:
        effective_min_conf = max(counter_regime_min_conf, 0.85)
        effective_min_score = 60.0

    # Context attached to every result so the log reads "why" without
    # re-deriving regime state after the fact. The divergence dict spreads
    # into every return path (§C.16 shadow annotation — display-only).
    base = {"regime": regime, "funding": funding_regime,
            "against_funding": against_funding, "counter_trend": False,
            "divergence": divergence}

    # Aligned with trend regime AND not against funding regime → easy pass,
    # UNLESS it's a with-crowd (squeeze-prone) entry that fails the elevated
    # conviction bar — those are the crowded shorts/longs that round-trip on a
    # squeeze, so a weak one is blocked here.
    aligned = (regime == "up" and ctx.trade_side == "long") or \
              (regime == "down" and ctx.trade_side == "short")
    if aligned and not against_funding:
        if with_crowd and crowded_with_min_conf > 0 and ctx.confidence < crowded_with_min_conf:
            return {"pass": False, "via": "crowded_squeeze",
                    **{**base, "with_crowd": True},
                    "reason": (f"with-crowd {ctx.trade_side} into {funding_regime} "
                               f"(squeeze risk) — need conf >= {crowded_with_min_conf:.2f}, "
                               f"have {ctx.confidence:.2f}")}
        return {"pass": True, "via": "aligned", **{**base, "with_crowd": with_crowd}}

    # Trend-regime neutral and not against funding regime → pass, unless the
    # independently scoped neutral with-crowd bar is armed.
    if regime == "neutral" and not against_funding:
        neutral_target = (
            (with_crowd and funding_regime == "SHORT_CROWDED"
             and ctx.trade_side == "short")
            or (funding_unknown
                and ctx.trade_side == "short"
                and neutral_crowded_with_min_conf is not _CFG_ABSENT)
        )
        if neutral_target and neutral_crowded_with_min_conf is not _CFG_ABSENT:
            neutral_context = {
                **base,
                "funding": "UNKNOWN" if funding_unknown else funding_regime,
                "with_crowd": with_crowd and not funding_unknown,
                "crowd_scope": "neutral",
            }
            if funding_unknown:
                neutral_context["funding_unknown"] = True
            # Parse inside the gate, not at eval_all_gates: absent is inert,
            # while present-but-malformed follows the selected posture.
            lexical_raw = neutral_crowded_with_min_conf
            if isinstance(lexical_raw, JsonUnderflowFloat):
                lexical_raw = lexical_raw.lexeme
            # Python float() and Decimal() accept Unicode decimal digits. The
            # new knob accepts ASCII numeric strings only; a non-ASCII string
            # bar is malformed rather than silently becoming a numeric value.
            bar: Any = _BAD_CFG
            if not (isinstance(lexical_raw, str) and not lexical_raw.isascii()):
                bar = _num(neutral_crowded_with_min_conf, _BAD_CFG, minimum=0.0)
            # float() underflows tiny nonzero lexical values to signed zero;
            # Decimal preserves their sign/nonzero value so they cannot take
            # the `bar <= 0` off path. JSON ingestion preserves those lexemes
            # in JsonUnderflowFloat; keep legacy _num behavior elsewhere.
            if (isinstance(lexical_raw, str)
                    and bar is not _BAD_CFG and bar == 0.0):
                # A zero significand is explicitly off even when an extreme
                # exponent makes Decimal parsing fail. Nonzero lexemes must
                # never reach the off branch after float underflow.
                significand = lexical_raw.strip().lower().split("e", 1)[0]
                if any(char in "123456789" for char in significand):
                    try:
                        lexical_bar = Decimal(lexical_raw.strip())
                    except (InvalidOperation, ValueError, OverflowError):
                        # A nonzero lexical value Decimal cannot parse is
                        # malformed, not an explicit zero and therefore not off.
                        bar = _BAD_CFG
                    else:
                        if lexical_bar.is_finite() and lexical_bar != 0:
                            bar = _BAD_CFG
            if bar is not _BAD_CFG and bar <= 0:
                return {"pass": True, "via": "neutral", **base}
            armed_context = {
                **neutral_context,
                "neutral_crowded_with_min_conf": (
                    float(bar) if bar is not _BAD_CFG else None
                ),
            }
            if (not funding_unknown and isinstance(bar, (int, float))
                    and ctx.confidence >= bar):
                return {"pass": True, "via": "neutral", **armed_context}

            raw_shadow = neutral_crowded_with_shadow
            shadow = (
                _BAD_CFG if isinstance(raw_shadow, JsonUnderflowFloat)
                else _as_bool(raw_shadow, True)
            )
            if isinstance(raw_shadow, (int, float)) and not isinstance(raw_shadow, bool):
                try:
                    if not math.isfinite(float(raw_shadow)):
                        shadow = _BAD_CFG
                except (TypeError, ValueError, OverflowError):
                    shadow = _BAD_CFG
            if shadow is _BAD_CFG:
                logger.warning(
                    "[gate] neutral_crowded_with_shadow is malformed; "
                    "defaulting to shadow (fix the key)")
                shadow = True
            if bar is _BAD_CFG:
                reason = (
                    f"neutral_crowded_with_min_conf={neutral_crowded_with_min_conf!r} "
                    "is not a finite non-negative confidence bar"
                )
                logger.warning(f"[gate] {reason}")
                if shadow:
                    return {"pass": True, "via": "neutral", **base}
                return {
                    "pass": False, "via": "crowded_squeeze",
                    **neutral_context, "reason": reason + " — failing CLOSED",
                    "malformed": True,
                }

            if funding_unknown:
                reason = (
                    "funding regime is unknown; neutral with-crowd squeeze risk "
                    "cannot be cleared"
                )
            else:
                reason = (
                    f"neutral with-crowd {ctx.trade_side} into {funding_regime} "
                    f"(squeeze risk) — need conf >= {bar:.2f}, "
                    f"have {ctx.confidence:.2f}"
                )
            if shadow:
                logger.warning(
                    f"[gate][SHADOW] neutral_crowded_with WOULD HAVE BLOCKED "
                    f"{ctx.coin} {ctx.trade_side.upper()} "
                    f"(conf {ctx.confidence:.2f}, bar {bar:.2f}): {reason} — "
                    f"NOT blocking (shadow mode)")
                return {
                    "pass": True, "via": "neutral",
                    **armed_context, "shadow_would_block": True,
                    "reason": reason,
                }
            return {
                "pass": False, "via": "crowded_squeeze",
                **armed_context, "reason": reason,
            }
        return {"pass": True, "via": "neutral", **base}

    # Past here the trade is counter-trend and/or against the funding crowd —
    # it must clear the (possibly elevated) bar via conviction or own-signal.
    base["counter_trend"] = not aligned
    if ctx.confidence >= effective_min_conf:
        return {"pass": True, "via": "confidence", **base}
    # C.6 hard bar (config `counter_regime_no_composite_escape`, default False):
    # for trades genuinely fighting the TREND regime (up/down and not aligned)
    # the composite-score escape is closed — conviction (conf vs
    # effective_min_conf) or nothing. Rationale (.hermes/WATCHLIST.md §C.6 cohort
    # 2026-09-21, n=14 net −$54.83): the fresh breakout/burst trio auto-clears
    # composite ≥ 50, so hype scans walked the door the regime gate was built to
    # guard (MET 09-07 comp 89.5 → −$19.53). Scoped to trend disagreement only —
    # a neutral-regime against-FUNDING trade keeps its score hatch (the cohort
    # is all regime up/down counter-trend). Aligned/neutral trades returned
    # earlier and are UNAFFECTED; the flag never touches the confidence path.
    # Loud WARNING below so the blocked cohort is greppable for the forward
    # counterfactual check.
    trend_counter = base["counter_trend"] and regime in ("up", "down")
    hard_bar = no_composite_escape and trend_counter
    if not hard_bar:
        if ctx.composite_score >= effective_min_score:
            return {"pass": True, "via": "composite", **base}
    # Binary-trigger bypass: a strong own-coin signal (momentum_burst / slow_burn
    # / whale) normally overrides the slow macro-regime call. `block_counter_trend_bypass`
    # (config, default False, reversible) DISABLES this bypass here — i.e. for trades
    # that are already counter-trend and/or against the funding crowd. Data (journal
    # P166-P177, ~-7% drawdown) showed low-conviction LONGS forced through via
    # `trigger:slow_burn` against a DOWN tape (SP500/MU/ORCL longs) and bleeding. With
    # the flag on, a counter-regime trade must clear REAL conviction (conf/score); a
    # lone momentum trigger no longer pushes it through against the regime. Aligned and
    # neutral-regime trades returned earlier (lines above) and are UNAFFECTED, so this
    # does NOT blanket-weaken the bypass — only where it fights a strong directional regime.
    if (ctx.momentum_burst_fired or ctx.slow_burn_fired or ctx.whale_signal_fired) \
            and not block_counter_trend_bypass:
        trig = ("momentum_burst" if ctx.momentum_burst_fired
                else "slow_burn" if ctx.slow_burn_fired else "whale")
        return {"pass": True, "via": f"trigger:{trig}", **base}

    blocked_via = "blocked_bypass" if block_counter_trend_bypass else "blocked"
    escapes = f"conf >= {effective_min_conf:.2f}" + (
        "" if hard_bar else f" or score >= {effective_min_score:.0f}")
    result = {
        "pass": False,
        "via": blocked_via,
        **base,
        "reason": (f"counter-regime {ctx.trade_side} vs {regime} trend "
                   f"(funding={funding_regime}) — need {escapes}"
                   f"{'' if (block_counter_trend_bypass or hard_bar) else ' or own-coin signal'}, "
                   f"have conf {ctx.confidence:.2f}, score {ctx.composite_score:.0f}"),
    }
    # LOUD, greppable line for the C.6 forward counterfactual: every trade this
    # gate blocks is one that WOULD have traded pre-hard-bar. The review recipe
    # (.hermes/WATCHLIST.md §C.6) prices these from the log — keep the tag and
    # field order stable: [gate][COUNTER-TREND-BLOCK] COIN side conf X score Y
    # regime R funding F bar B composite_escape ON|OFF.
    logger.warning(
        f"[gate][COUNTER-TREND-BLOCK] {ctx.coin} {ctx.trade_side} "
        f"conf {ctx.confidence:.2f} score {ctx.composite_score:.1f} "
        f"regime {regime} funding {funding_regime} bar {effective_min_conf:.2f} "
        f"composite_escape {'OFF' if hard_bar else 'ON'}")
    return result


_COUNTER_REGIME_SHADOW_CONFIG_KEY = "counter_regime_shadow_admission"
_COUNTER_REGIME_SHADOW_MARKER_KEY = "shadow_would_admit"
_COUNTER_REGIME_SHADOW_REGIMES = frozenset(("up", "down", "neutral"))
_COUNTER_REGIME_SHADOW_FUNDINGS = frozenset(
    ("NEUTRAL", "SHORT_CROWDED", "LONG_CROWDED", "UNKNOWN"))

# eval_all_gates registers this complete set on every normal return.  tape_age
# is the one conditional result (SHORT + armed/malformed-present config).
# Keeping the shape here lets both the producer and executor reject a partial
# map instead of mistaking two passing entries for the whole stack.
_COUNTER_REGIME_SHADOW_REQUIRED_RESULT_KEYS = frozenset((
    "confidence", "max_concurrent", "notional_cap", "daily_loss",
    "daily_giveback", "liquidity", "short_liquidity", "coin_filter",
    "no_pyramid", "cooldown", "correlation", "equity_risk",
    "market_regime", "news", "chronos_mismatch", "chronos_tail_trigger",
    "chronos3_tail_trigger", "chronos3_mismatch", "tail_spread_cmp",
    "band_counter_breach", "breakout_direction", "crowded_mover",
    "mild_tape_long", "overextension", "duelist_veto", "abstention_veto",
    "forecast_agreement_veto", "timesfm_mismatch", "timesfm_tail_trigger",
    "tirex_tail_trigger", "timestral_tail_trigger", "quiet_tape",
))
_COUNTER_REGIME_SHADOW_OPTIONAL_RESULT_KEYS = frozenset(("tape_age",))


def _counter_regime_shadow_complete_result_map(
        results: Any, *, allow_runner_entry_gate: bool = False) -> bool:
    """Whether *results* is the complete dispatcher shape, fail-closed."""
    if not isinstance(results, dict):
        return False
    keys = set(results)
    required = _COUNTER_REGIME_SHADOW_REQUIRED_RESULT_KEYS
    allowed = required | _COUNTER_REGIME_SHADOW_OPTIONAL_RESULT_KEYS
    if allow_runner_entry_gate:
        allowed = allowed | {"runner_entry_gate"}
    return required <= keys and keys <= allowed


def _counter_regime_shadow_bool(raw: Any) -> Any:
    """Accept JSON booleans only; malformed values stay inert."""
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    return _BAD_CFG


def _counter_regime_shadow_bar(raw: Any) -> Any:
    """Parse a bar without losing a nonzero value to float underflow."""
    if isinstance(raw, JsonUnderflowFloat):
        return _BAD_CFG
    if isinstance(raw, str):
        if not raw.isascii():
            return _BAD_CFG
        # JSON numbers are exact lexemes: whitespace is not stripped here.
        # Accepting " 0.5 " would make a malformed marker look valid.
        lexeme = raw
        if not is_json_number_lexeme(lexeme):
            return _BAD_CFG
        try:
            decimal_value = Decimal(lexeme)
        except (InvalidOperation, ValueError, OverflowError):
            return _BAD_CFG
        if (not decimal_value.is_finite() or decimal_value < 0
                or decimal_value > 1):
            return _BAD_CFG
        value = float(decimal_value)
        if not math.isfinite(value):
            return _BAD_CFG
        # A nonzero JSON lexeme that underflows to 0.0 is malformed, not an
        # explicit zero bar; otherwise a zero-confidence rescue becomes false.
        if value == 0.0 and decimal_value != 0:
            return _BAD_CFG
        return value
    if not isinstance(raw, (int, float)):
        return _BAD_CFG
    value = _num(raw, _BAD_CFG, minimum=0.0)
    if value is _BAD_CFG or value > 1.0:
        return _BAD_CFG
    return value


def _counter_regime_shadow_config_valid(config: Any) -> bool:
    """Validate the complete nested shadow block before any cleanup/emission.

    A malformed sibling bar or lane flag must invalidate the whole probe, not
    merely disable one lane while another lane emits a rescue row.  Missing
    keys retain their documented defaults; explicitly supplied values must be
    strict JSON booleans or valid bars.
    """
    if not isinstance(config, dict):
        return False
    shadow_cfg = config.get(_COUNTER_REGIME_SHADOW_CONFIG_KEY)
    if not isinstance(shadow_cfg, dict):
        return False
    for key in ("enabled", "conf_0_5", "neutral_low_conf"):
        if key in shadow_cfg and not isinstance(shadow_cfg[key], bool):
            return False
    for key in ("conf_bar", "neutral_low_conf_max"):
        if (key in shadow_cfg
                and _counter_regime_shadow_bar(shadow_cfg[key]) is _BAD_CFG):
            return False
    return True


def _counter_regime_shadow_strip_markers(value: Any, seen=None) -> None:
    """Remove stale telemetry markers recursively from a released result."""
    if seen is None:
        seen = set()
    if isinstance(value, (dict, list)):
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
    if isinstance(value, dict):
        value.pop(_COUNTER_REGIME_SHADOW_MARKER_KEY, None)
        for child in list(value.values()):
            _counter_regime_shadow_strip_markers(child, seen)
    elif isinstance(value, list):
        for child in value:
            _counter_regime_shadow_strip_markers(child, seen)


def _counter_regime_shadow_float(raw: Any) -> Optional[float]:
    """Strict finite JSON number for counter-regime telemetry.

    Unlike the legacy live-gate float coercion, this accepts only real numbers
    or exact ASCII JSON number lexemes.  Booleans, containers, null, Unicode,
    whitespace-padded strings, non-finite values, and nonzero underflow are
    all inert.  The same parser is used by producer and consumer.
    """
    if raw is None or isinstance(raw, (bool, JsonUnderflowFloat)):
        return None
    if isinstance(raw, str):
        if not raw.isascii() or not is_json_number_lexeme(raw):
            return None
        try:
            decimal_value = Decimal(raw)
            value = float(decimal_value)
        except (InvalidOperation, ValueError, OverflowError):
            return None
        if not decimal_value.is_finite() or not math.isfinite(value):
            return None
        if value == 0.0 and decimal_value != 0:
            return None
        return value
    if not isinstance(raw, (int, float)):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def counter_regime_shadow_admission(
    ctx: GateContext,
    config: Optional[Dict[str, Any]],
    gate_results: Dict[str, GateResult],
) -> List[Dict[str, Any]]:
    """Return rescue-only markers for the measured counter-regime SHORT cells.

    The live market_regime result is never changed.  A marker is emitted only
    when market_regime is the sole failing gate, the trade is a SHORT on the
    actual counter-trend refusal path, and the candidate confidence predicate
    would clear a block that the live bar actually fired on.  Aligned and
    with-crowd refusals, LONGS, co-blocked decisions, missing metadata, and
    malformed knob shapes are inert.

    The two default lanes are deliberately disjoint at 0.50:
      * conf_0_5: candidate conf >= conf_bar (default 0.50), preserving the
        funding overlay's max(bar, 0.85) floor when against_funding is true.
      * neutral_lowconf: funding == NEUTRAL and conf < neutral_low_conf_max
        (default 0.50), matching the measured low-confidence neutral cell.

    This is a read-only probe over the already-computed GateResult metadata;
    it performs no regime/funding fetch and is safe to call after every gate
    has run.  The caller wraps it in a fail-open boundary as eval_all_gates has
    no per-gate exception boundary.

    The block is read after the seat gate_bars overlay.  Putting it in the
    answering seat's profile therefore scopes accrual to that seat instead of
    mixing other seats' counter-regime cohorts.
    """
    try:
        if (not isinstance(config, dict)
                or not _counter_regime_shadow_config_valid(config)
                or not _counter_regime_shadow_complete_result_map(gate_results)):
            return []
        shadow_cfg = config.get(_COUNTER_REGIME_SHADOW_CONFIG_KEY)
        if not isinstance(shadow_cfg, dict):
            return []
        if shadow_cfg.get("enabled", False) is not True:
            return []
        if getattr(ctx, "trade_side", "") != "short":
            return []

        # GateResult pass is a real boolean in the producer.  Do not let
        # None/0/empty containers masquerade as a sole blocker, and do not
        # ignore a malformed sibling result.
        for value in gate_results.values():
            if (not isinstance(value, dict) or "pass" not in value
                    or not isinstance(value["pass"], bool)):
                return []
        failed = [
            key for key, value in gate_results.items()
            if value["pass"] is False
        ]
        if len(failed) != 1 or failed[0] != "market_regime":
            return []
        market = gate_results.get("market_regime")
        if not isinstance(market, dict) or market.get("pass") is not False:
            return []
        if market.get("via") not in ("blocked", "blocked_bypass"):
            return []
        if market.get("counter_trend") is not True:
            return []
        if any(key not in market for key in (
                "regime", "funding", "against_funding", "counter_trend")):
            return []
        if not isinstance(market.get("against_funding"), bool):
            return []
        regime = market.get("regime")
        funding = market.get("funding")
        if (not isinstance(regime, str)
                or regime not in _COUNTER_REGIME_SHADOW_REGIMES):
            return []
        if (not isinstance(funding, str)
                or funding not in _COUNTER_REGIME_SHADOW_FUNDINGS):
            return []
        reason = market.get("reason")
        if not isinstance(reason, str) or not reason:
            return []

        # Re-derive the producer's direction predicates instead of trusting
        # inconsistent metadata.  In particular, a SHORT into SHORT_CROWDED is
        # with-crowd (squeeze-prone), not a counter-regime rescue candidate.
        side = ctx.trade_side
        aligned = ((regime == "up" and side == "long")
                   or (regime == "down" and side == "short"))
        with_crowd = ((funding == "SHORT_CROWDED" and side == "short")
                      or (funding == "LONG_CROWDED" and side == "long"))
        expected_against = ((funding == "SHORT_CROWDED" and side == "long")
                            or (funding == "LONG_CROWDED" and side == "short"))
        against_funding = market["against_funding"]
        if (aligned or with_crowd
                or against_funding is not expected_against):
            return []
        expected_counter_trend = not aligned
        if market["counter_trend"] is not expected_counter_trend:
            return []
        # These branches return a pass in market_regime_gate before the
        # counter-trend block.  A synthetic blocked result for them is not a
        # rescue candidate.
        if ((aligned and not against_funding)
                or (regime == "neutral" and not against_funding)):
            return []

        # Re-derive every escape which could have made the real gate pass.
        # This is deliberately a pure predicate over ctx/config/metadata: the
        # telemetry path must not fetch a second regime/funding snapshot.
        try:
            block_bypass = bool(
                _cfg(config, "block_counter_trend_bypass", False))
            no_composite_escape = bool(
                _cfg(config, "counter_regime_no_composite_escape", False))
        except Exception:
            return []
        expected_via = "blocked_bypass" if block_bypass else "blocked"
        if market.get("via") != expected_via:
            return []

        conf = _counter_regime_shadow_bar(getattr(ctx, "confidence", None))
        if conf is _BAD_CFG:
            return []
        actual_base = _counter_regime_shadow_bar(
            _cfg(config, "counter_regime_min_conf", 0.7))
        if actual_base is _BAD_CFG:
            return []
        actual_bar = (max(actual_base, 0.85) if against_funding
                      else actual_base)
        # The live refusal must have been the confidence bar, not an
        # inconsistent/synthetic result that already cleared that bar.
        if conf >= actual_bar:
            return []

        if getattr(ctx, "counter_regime_shadow_composite_valid", True) is not True:
            return []
        composite = _counter_regime_shadow_float(
            getattr(ctx, "composite_score", None))
        if composite is None:
            return []
        effective_min_score = 60.0 if against_funding else 50.0
        trend_counter = expected_counter_trend and regime in ("up", "down")
        hard_bar = no_composite_escape and trend_counter
        if not hard_bar and composite >= effective_min_score:
            return []
        if ((getattr(ctx, "momentum_burst_fired", False)
             or getattr(ctx, "slow_burn_fired", False)
             or getattr(ctx, "whale_signal_fired", False))
                and not block_bypass):
            return []

        markers: List[Dict[str, Any]] = []
        if _counter_regime_shadow_bool(
                shadow_cfg.get("conf_0_5", False)) is True:
            candidate_base = _counter_regime_shadow_bar(
                shadow_cfg.get("conf_bar", 0.5))
            if candidate_base is not _BAD_CFG:
                candidate_bar = (max(candidate_base, 0.85)
                                 if against_funding else candidate_base)
                if conf >= candidate_bar:
                    markers.append({
                        "lane": "conf_0_5",
                        "candidate_op": ">=",
                        "confidence": conf,
                        "actual_bar": actual_bar,
                        "candidate_bar": candidate_bar,
                        "regime": regime,
                        "funding": funding,
                        "trade_side": "short",
                    })

        if _counter_regime_shadow_bool(
                shadow_cfg.get("neutral_low_conf", False)) is True:
            neutral_max = _counter_regime_shadow_bar(
                shadow_cfg.get("neutral_low_conf_max", 0.5))
            if (neutral_max is not _BAD_CFG and funding == "NEUTRAL"
                    and conf < neutral_max):
                markers.append({
                    "lane": "neutral_lowconf",
                    "candidate_op": "<",
                    "confidence": conf,
                    "actual_bar": actual_bar,
                    "candidate_bar": neutral_max,
                    "regime": regime,
                    "funding": funding,
                    "trade_side": "short",
                })
        return markers
    except Exception:
        # Accrual is fail-open: a malformed decision must never escape into
        # eval_all_gates and suppress the live block/attribution path.
        return []


def _attach_counter_regime_shadow_admission(
    ctx: GateContext,
    config: Optional[Dict[str, Any]],
    results: Dict[str, GateResult],
) -> None:
    """Attach markers without touching any live pass/block field."""
    try:
        # Validate the entire nested block before touching even a stale
        # marker.  Absent, disabled, and malformed config must remain
        # byte-inert, including pre-marked and prior-annotated results.
        if (not isinstance(config, dict)
                or not _counter_regime_shadow_config_valid(config)):
            return
        shadow_cfg = config.get(_COUNTER_REGIME_SHADOW_CONFIG_KEY)
        if not isinstance(shadow_cfg, dict):
            return
        active = shadow_cfg.get("enabled", False) is True
        market = results.get("market_regime")
        if active and isinstance(market, dict):
            if market.get("via") == "lane_gate_policy":
                # Lane release carries a prior snapshot.  Remove stale markers
                # from both the released result and that snapshot; otherwise a
                # pre-existing nested marker can survive a released pass.
                _counter_regime_shadow_strip_markers(market)
            else:
                market.pop(_COUNTER_REGIME_SHADOW_MARKER_KEY, None)
        markers = counter_regime_shadow_admission(ctx, config, results)
        if markers and isinstance(market, dict):
            market[_COUNTER_REGIME_SHADOW_MARKER_KEY] = markers
    except Exception:
        pass


def news_blackout_gate(ctx: GateContext) -> GateResult:
    if not ctx.has_binary_news_risk:
        return {"pass": True}
    detail = f" — {ctx.binary_news_match}" if ctx.binary_news_match else ""
    return {"pass": False,
            "reason": f"binary news risk (Fed/earnings/hack in recent news){detail} — standing down"}


def _cfg(config: Dict[str, Any], key: str, default: Any) -> Any:
    """Read a config value tolerating snake_case or camelCase keys."""
    if not isinstance(config, dict):
        return default
    if is_neutral_config_key(key):
        normalized = canonicalize_neutral_keys(config)
        return normalized.get(canonical_config_key(key), default)
    if key in config:
        return config[key]
    parts = key.split("_")
    camel = parts[0] + "".join(p.capitalize() for p in parts[1:])
    return config[camel] if camel in config else default


def chronos_mismatch_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Chronos direction-mismatch conviction gate (SHADOW by default).

    When the entry side contradicts the cached Chronos-2 forecast (long with
    median_pct < 0, short with median_pct > 0, beyond `min_abs_median_pct`),
    the trade must carry elevated conviction: conf >= `min_conf` (0.90 — the
    same bar as the late-trend-chase bypass) OR composite >= `min_composite`
    (60). A counter-forecast scalp at 0.82 confidence is exactly the PURR
    failure mode this gate is meant to surface.

    SHADOW MODE: with `shadow_mode` true (default) the gate STRUCTURALLY
    returns pass=True and only carries a `shadow_would_block` marker, which
    the executor logs loudly. It cannot alter live execution until the
    operator flips shadow_mode to false in .agent-config.json — one knob.

    Fail-safe: no forecast (cold cache, model not loaded, in_prompt off) or a
    directionally-neutral forecast (within the deadband) = no opinion = pass.

    The ratio-aware deadband counterfactual that once accrued here was REMOVED
    2026-09-18 (WATCHLIST §C.1 die ruling: 84 accruals joined at 53.2% win,
    net −$74.76 — the fixed deadband was doing real work). The live rule is
    unchanged: fixed `min_abs_median_pct` only.
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", True)):
        return {"pass": True}
    med = ctx.chronos_median_pct
    if med is None:
        return {"pass": True}
    deadband = float(cfg.get("min_abs_median_pct", 0.5) or 0.5)
    if abs(med) < deadband:
        return {"pass": True}
    mismatch = ((ctx.trade_side == "long" and med < 0)
                or (ctx.trade_side == "short" and med > 0))
    if not mismatch:
        return {"pass": True}
    min_conf = float(cfg.get("min_conf", 0.90) or 0.90)
    min_composite = float(cfg.get("min_composite", 60.0) or 60.0)
    if ctx.confidence >= min_conf or ctx.composite_score >= min_composite:
        return {"pass": True}
    reason = (f"chronos_mismatch ({ctx.trade_side} vs forecast {med:+.2f}%; "
              f"conf {ctx.confidence:.2f} < {min_conf:.2f}, "
              f"composite {ctx.composite_score:.1f} < {min_composite:.0f})")
    result: GateResult = {"reason": reason}
    if bool(cfg.get("shadow_mode", True)):
        result["pass"] = True
        result["shadow_would_block"] = True
    else:
        result["pass"] = False
    return result


def chronos_tail_trigger_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Chronos tail-trigger conviction gate (SHADOW by default).

    Shape-based counter-forecast veto, validated by the 2026-08-28 60-flag
    replay: when the ADVERSE quantile of the cached Chronos-2 forecast path
    (q10 for longs, q90 for shorts) breaches `-min_adv_path_pct` at ANY of
    the first `window_steps` steps (5m candles each — 6 = 30m ahead), the
    entry is vetoed unless it clears the same elevated-conviction bar as
    `chronos_mismatch` (conf >= min_conf OR composite >= min_composite).

    Why the tail instead of the path mean (the reduction the mismatch gate
    uses): the replay showed the mean/endpoint scalars save ≈$0.96 across 14
    executed flags while the K=6/X=3.0 tail trigger saved ≈$3.21 — it blocks
    the same 4 stop-outs (MOVE, TRUMP, FARTCOIN x2, all within ~25m of entry)
    but RELEASES the small mean-reverting winners the path-mean gate kills.
    The q10 path also overstates realized magnitude ~2x, so the threshold is
    a boolean trip-wire near half the 5% spot stop — not a magnitude
    forecast — and deliberately sits well inside the stop.

    SHADOW MODE: with `shadow_mode` true (default, and how the operator armed
    it 2026-08-28) the gate STRUCTURALLY returns pass=True and only carries a
    `shadow_would_block` marker, which the executor logs loudly next to the
    existing chronos_mismatch shadow line. It cannot alter live execution
    until the operator flips shadow_mode to false in .agent-config.json.

    Fail-safes (no-opinion pass): disabled; no warm cached signal (cold cache
    / model down / disabled); paths missing (pre-change cache entries); path
    shorter than window_steps; tail not breached.
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return {"pass": True}
    k = int(cfg.get("window_steps", 6) or 6)
    x = float(cfg.get("min_adv_path_pct", 3.0) or 3.0)
    if k <= 0 or x <= 0:
        return {"pass": True}
    path = (ctx.chronos_q10_path_pct if ctx.trade_side == "long"
            else ctx.chronos_q90_path_pct)
    if not path or len(path) < k:
        return {"pass": True}
    window = path[:k]
    tail = min(window) if ctx.trade_side == "long" else max(window)
    breached = tail <= -x if ctx.trade_side == "long" else tail >= x
    if not breached:
        return {"pass": True}
    min_conf = float(cfg.get("min_conf", 0.90) or 0.90)
    min_composite = float(cfg.get("min_composite", 60.0) or 60.0)
    comp_escape_open = _tail_composite_escape_allowed(ctx, cfg)
    if ctx.confidence >= min_conf or (
            comp_escape_open and ctx.composite_score >= min_composite):
        return {"pass": True}
    reason = (f"chronos_tail_trigger ({ctx.trade_side} entry, adverse q-path "
              f"{'min' if ctx.trade_side == 'long' else 'max'} of first {k} steps "
              f"= {tail:+.2f}% beyond {x:.1f}%; conf {ctx.confidence:.2f} < "
              f"{min_conf:.2f}, composite {ctx.composite_score:.1f} < "
              f"{min_composite:.0f})")
    if not comp_escape_open:
        reason += "; composite escape closed on fresh-impulse class"
    if bool(cfg.get("shadow_mode", True)):
        return {"pass": True, "reason": reason, "shadow_would_block": True}
    return {"pass": False, "reason": reason}


def chronos3_tail_trigger_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Chronos-3 tail-trigger conviction gate (SHADOW by default).

    Version-tagged mirror of ``chronos_tail_trigger_gate`` on the Chronos-3
    forecast path. Same shape rule: the ADVERSE quantile (q10 for longs,
    q90 for shorts) breaching `-min_adv_path_pct` at ANY of the first
    `window_steps` 5m steps vetoes unless the entry clears the elevated-conviction
    bar (conf >= min_conf OR composite >= min_composite).

    Why a separate gate rather than folding into chronos-2: the 3.x model is
    a different forecaster with its own quantile calibration (103 model
    quantiles vs the 2.x set), so its adverse tail must accrue as its own
    would-block stream — the log line and result key are version-numbered
    (`chronos3_tail_trigger` / `[chronos-3]`) and never alias the chronos-2
    gate. This is accrual-only until the operator promotes it; the threshold
    defaults to the chronos-2 X=3.0 shape so the two lines are comparable on
    the same executed entries, not because 3.0 is calibrated for the 3.x
    model.

    SHADOW MODE: with `shadow_mode` true (default) the gate structurally
    returns pass=True and carries a `shadow_would_block` marker plus
    `tail_pct` / `window_steps` join vars; it cannot alter execution until
    shadow_mode is flipped in .agent-config.json.

    Fail-safes (no-opinion pass): disabled; no warm cached signal; paths
    missing/short (cold cache, model down, error signal); tail not breached.
    A data gap can never block.
    """
    cfg = gate_cfg or {}
    enabled = _as_bool(cfg.get("enabled", False), False)
    if enabled is _BAD_CFG or not enabled:
        return {"pass": True}
    k = _int(cfg.get("window_steps", 6), 6)
    x = _num(cfg.get("min_adv_path_pct", 3.0), 3.0)
    min_conf = _num(cfg.get("min_conf", 0.90), 0.90)
    min_composite = _num(cfg.get("min_composite", 60.0), 60.0)
    close_escape = _as_bool(cfg.get("no_composite_escape_on_impulse", False), False)
    need = _int(cfg.get("impulse_min_triggers", 2), 2)
    shadow = _as_bool(cfg.get("shadow_mode", True), True)
    if any(v is _BAD_CFG for v in (k, x, min_conf, min_composite,
                               close_escape, need, shadow)):
        return {"pass": True}
    if k <= 0 or x <= 0:
        return {"pass": True}
    path = (ctx.chronos3_q10_path_pct if ctx.trade_side == "long"
            else ctx.chronos3_q90_path_pct)
    if not path or len(path) < k:
        return {"pass": True}
    window = path[:k]
    if not all(math.isfinite(v) for v in window):
        return {"pass": True}
    tail = min(window) if ctx.trade_side == "long" else max(window)
    breached = tail <= -x if ctx.trade_side == "long" else tail >= x
    if not breached:
        return {"pass": True}
    comp_escape_open = _tail_composite_escape_allowed(
        ctx, cfg, no_close=close_escape, need=need)
    if ctx.confidence >= min_conf or (
            comp_escape_open and ctx.composite_score >= min_composite):
        return {"pass": True}
    reason = (f"chronos3_tail_trigger ({ctx.trade_side} entry, adverse q-path "
              f"{'min' if ctx.trade_side == 'long' else 'max'} of first {k} steps "
              f"= {tail:+.2f}% beyond {x:.1f}%; conf {ctx.confidence:.2f} < "
              f"{min_conf:.2f}, composite {ctx.composite_score:.1f} < "
              f"{min_composite:.0f})")
    if not comp_escape_open:
        reason += "; composite escape closed on fresh-impulse class"
    if shadow:
        return {"pass": True, "reason": reason, "shadow_would_block": True,
                "tail_pct": tail, "window_steps": k}
    return {"pass": False, "reason": reason}


def chronos3_mismatch_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Chronos-3 direction-mismatch conviction gate (SHADOW by default).

    Version-tagged mirror of ``chronos_mismatch_gate`` on the CHRONOS-3 signal
    (``ctx.chronos3_median_pct``). The chronos-2 gate reads
    ``ctx.chronos_median_pct`` — a different checkpoint with its own quantile
    calibration — so the 3.x model's counter-forecast stream accrues as its own
    would-block line (``chronos3_mismatch`` / ``[chronos-3]``) and never aliases
    the chronos-2 gate. Verified 2026-12-14 before this gate existed: 14/14 of
    the last 14 live ``chronos_mismatch`` lines matched the chronos-2 median
    (1,431/1,442 corpus-wide at that snapshot; the corpus grows as logs accrue,
    so re-run scripts/analysis/chronos3_mismatch_version/scan.py to re-measure
    — the invariant is that 0 lines are priced by chronos-3) and 0 matched
    chronos-3 — the only mismatch gate was pricing the old signal; this gate is
    the missing 3.x twin.

    Rule (identical semantics to ``chronos_mismatch_gate``): when the entry side
    contradicts the cached Chronos-3 forecast (long with median_pct < 0, short
    with median_pct > 0, beyond ``min_abs_median_pct``), the entry must carry
    elevated conviction — conf >= ``min_conf`` (0.90) OR composite >=
    ``min_composite`` (60), the same escape bar as the chronos pair.

    The deadband is CONFIG-SET per model, not inherited: the chronos-2 gate
    ships 0.5%, but c3's medians run smaller (measured 2026-12-14 live: mean
    |median| 0.16-0.18%, |median|>=0.5 share 5-6% vs chronos-2 10-12%), so the
    shipped c3 block uses 0.25% for accrual density. Code default stays 0.5 for
    configs that omit the key; promotion needs scan-scale scoring at whatever
    deadband the operator picks.

    SHADOW MODE: with ``shadow_mode`` true (default, and how the shipped config
    leaves it) the gate STRUCTURALLY returns pass=True and carries a
    ``shadow_would_block`` marker plus the join variables, which the EXECUTOR
    logs loudly beside the chronos_mismatch and chronos3_tail_trigger lines. The
    operator arms it LIVE by setting ``shadow_mode: false`` in
    .agent-config.json — one knob, and the block branch ships with the NEXT
    image rebuild: the running image predates this gate, so the knob is inert
    until then. The
    posture knob is parsed STRICTLY (``_as_bool``), so string booleans
    ('false'/'no'/'off'/'0') arm live instead of silently staying shadow.

    Fail-safes (plain pass, no marker, no raise): disabled; median None (cold
    cache / model down / disabled signal); non-finite or non-numeric median
    (NaN/inf degrade to no-opinion — inf would otherwise satisfy the magnitude
    and direction tests and block in live mode); malformed posture or numeric
    knobs (``_as_bool``/``_num`` -> ``_BAD_CFG``) fail OPEN; a non-dict gate
    block returns plain pass rather than calling .get on it (the AttributeError
    would escape eval_all_gates, which has no per-gate catch).
    """
    if gate_cfg is None:
        cfg: Dict[str, Any] = {}
    elif isinstance(gate_cfg, dict):
        cfg = gate_cfg
    else:
        # A truthy non-dict gate block (JSON typo, profile scalar) must fail
        # OPEN instead of calling .get on it: the AttributeError would escape
        # eval_all_gates (no per-gate catch) and drop the whole decision.
        return {"pass": True}
    enabled = _as_bool(cfg.get("enabled", True), True)
    shadow = _as_bool(cfg.get("shadow_mode", True), True)
    deadband = _num(cfg.get("min_abs_median_pct", 0.5), 0.5)
    min_conf = _num(cfg.get("min_conf", 0.90), 0.90)
    min_composite = _num(cfg.get("min_composite", 60.0), 60.0)
    if any(v is _BAD_CFG for v in (enabled, shadow, deadband,
                                   min_conf, min_composite)):
        # Malformed/posture knobs fail OPEN (plain pass, no marker): the
        # documented shadow-default contract, and a raise here would drop the
        # whole decision (eval_all_gates has no per-gate catch).
        return {"pass": True}
    if not enabled:
        return {"pass": True}
    med = ctx.chronos3_median_pct
    if med is None:
        return {"pass": True}
    try:
        med = float(med)
    except (TypeError, ValueError, OverflowError):
        return {"pass": True}
    if not math.isfinite(med):
        return {"pass": True}
    if abs(med) < deadband:
        return {"pass": True}
    mismatch = ((ctx.trade_side == "long" and med < 0)
                or (ctx.trade_side == "short" and med > 0))
    if not mismatch:
        return {"pass": True}
    if ctx.confidence >= min_conf or ctx.composite_score >= min_composite:
        return {"pass": True}
    reason = (f"chronos3_mismatch ({ctx.trade_side} vs forecast {med:+.2f}%; "
              f"conf {ctx.confidence:.2f} < {min_conf:.2f}, "
              f"composite {ctx.composite_score:.1f} < {min_composite:.0f})")
    result: GateResult = {
        "reason": reason,
        "median_pct": med,
        "confidence": ctx.confidence,
        "composite_score": ctx.composite_score,
    }
    if shadow:
        result["pass"] = True
        result["shadow_would_block"] = True
    else:
        result["pass"] = False
    return result


def tirex_tail_trigger_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """TiRex tail-trigger conviction gate (shadow-capable; same shape as
    ``chronos_tail_trigger_gate``).

    Why a tirex mirror: the 2026-09-16 MOE evaluation (n=2,688 prod-regime
    anchors, scratch/eval/moirai_eval/) found TiRex's adverse quantile path to
    be the best stop-out judge of all four forecasters on BOTH sides — long
    tail-AUC 0.898 @3% vs chronos 0.863 / timesfm 0.840 / moirai2 0.860, short
    0.821 vs 0.797 / 0.775 / 0.721 — with the tirex−chronos gap significant
    under paired bootstrap (ΔAUC +0.030 @2%, +0.034 @3%, p<0.001).

    But at the gate's OPERATING POINT (trip threshold X=2.5) the two are
    exactly tied on capture (both 40.7% of @2.5% stop-outs; McNemar-discordant
    pairs 8 vs 8 — each catches what the other misses). AUC ranks distributions;
    a gate trips once. So this gate ships as an ACCRUAL MIRROR first: same
    rule, same escape bar, its own would-block marker, so live logs can answer
    "either/or or both" with executed-cohort P/L instead of offline ranking.

    Rule (identical semantics to chronos_tail_trigger_gate): when the ADVERSE
    quantile of the cached tirex path (q10 for longs, q90 for shorts) breaches
    ``-min_adv_path_pct`` at ANY of the first ``window_steps`` steps, veto
    unless the entry clears the elevated-conviction bar (conf >= min_conf OR
    composite >= min_composite).

    SHADOW MODE: with ``shadow_mode`` true (default) the gate structurally
    returns pass=True and carries a ``shadow_would_block`` marker + join vars;
    it cannot alter execution until the operator flips shadow_mode in
    .agent-config.json.

    Fail-safes (no-opinion pass): disabled; paths missing/short (cold cache,
    model down, error signal); tail not breached. A data gap can never block.
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return {"pass": True}
    k = int(cfg.get("window_steps", 6) or 6)
    x = float(cfg.get("min_adv_path_pct", 2.5) or 2.5)
    if k <= 0 or x <= 0:
        return {"pass": True}
    path = (ctx.tirex_q10_path_pct if ctx.trade_side == "long"
            else ctx.tirex_q90_path_pct)
    if not path or len(path) < k:
        return {"pass": True}
    window = path[:k]
    tail = min(window) if ctx.trade_side == "long" else max(window)
    breached = tail <= -x if ctx.trade_side == "long" else tail >= x
    if not breached:
        return {"pass": True}
    min_conf = float(cfg.get("min_conf", 0.90) or 0.90)
    min_composite = float(cfg.get("min_composite", 60.0) or 60.0)
    comp_escape_open = _tail_composite_escape_allowed(ctx, cfg)
    if ctx.confidence >= min_conf or (
            comp_escape_open and ctx.composite_score >= min_composite):
        return {"pass": True}
    reason = (f"tirex_tail_trigger ({ctx.trade_side} entry, adverse q-path "
              f"{'min' if ctx.trade_side == 'long' else 'max'} of first {k} steps "
              f"= {tail:+.2f}% beyond {x:.1f}%; conf {ctx.confidence:.2f} < "
              f"{min_conf:.2f}, composite {ctx.composite_score:.1f} < "
              f"{min_composite:.0f})")
    if not comp_escape_open:
        reason += "; composite escape closed on fresh-impulse class"
    if bool(cfg.get("shadow_mode", True)):
        return {"pass": True, "reason": reason, "shadow_would_block": True,
                "tail_pct": tail, "window_steps": k}
    return {"pass": False, "reason": reason}


def timestral_tail_trigger_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Timestral tail-trigger conviction gate (shadow-capable; same shape as
    ``chronos_tail_trigger_gate`` / ``tirex_tail_trigger_gate``).

    Why a timestral mirror: Timestral-209M entered the stack as a shadow
    forecaster (2026-10-21) and as the fifth expert_select candidate; its
    stop-out discrimination on OUR tape is unpriced. The only honest way to
    rank it against the armed chronos gate and the tirex mirror is the same
    accrual-mirror pattern the tirex gate shipped with: identical rule,
    identical escape bar, its own would-block marker, so live logs answer
    "who trips on which entries" with executed-cohort P/L, not benchmark
    tables (GIFT-Eval rank != 5m-crypto-tail rank).

    Rule (identical semantics to the other tail gates): when the ADVERSE
    quantile of the cached timestral path (q10 for longs, q90 for shorts)
    breaches ``-min_adv_path_pct`` at ANY of the first ``window_steps``
    steps, veto unless the entry clears the elevated-conviction bar
    (conf >= min_conf OR composite >= min_composite, composite escape closed
    on the fresh-impulse class when configured). Default trip X=2.5 matches
    the tirex/timesfm mirrors; timestral reports the FULL 21-level grid, so
    a later sweep can re-site the trip on a wider knot (0.05/0.95) without
    touching the gate shape.

    SHADOW MODE: with ``shadow_mode`` true (default) the gate structurally
    returns pass=True and carries a ``shadow_would_block`` marker + join
    vars; it cannot alter execution until the operator flips shadow_mode in
    .agent-config.json.

    Fail-safes (no-opinion pass): disabled; paths missing/short (cold cache,
    model down, error signal); tail not breached. A data gap can never block.
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return {"pass": True}
    k = int(cfg.get("window_steps", 6) or 6)
    x = float(cfg.get("min_adv_path_pct", 2.5) or 2.5)
    if k <= 0 or x <= 0:
        return {"pass": True}
    path = (ctx.timestral_q10_path_pct if ctx.trade_side == "long"
            else ctx.timestral_q90_path_pct)
    if not path or len(path) < k:
        return {"pass": True}
    window = path[:k]
    tail = min(window) if ctx.trade_side == "long" else max(window)
    breached = tail <= -x if ctx.trade_side == "long" else tail >= x
    if not breached:
        return {"pass": True}
    min_conf = float(cfg.get("min_conf", 0.90) or 0.90)
    min_composite = float(cfg.get("min_composite", 60.0) or 60.0)
    comp_escape_open = _tail_composite_escape_allowed(ctx, cfg)
    if ctx.confidence >= min_conf or (
            comp_escape_open and ctx.composite_score >= min_composite):
        return {"pass": True}
    reason = (f"timestral_tail_trigger ({ctx.trade_side} entry, adverse q-path "
              f"{'min' if ctx.trade_side == 'long' else 'max'} of first {k} steps "
              f"= {tail:+.2f}% beyond {x:.1f}%; conf {ctx.confidence:.2f} < "
              f"{min_conf:.2f}, composite {ctx.composite_score:.1f} < "
              f"{min_composite:.0f})")
    if not comp_escape_open:
        reason += "; composite escape closed on fresh-impulse class"
    if bool(cfg.get("shadow_mode", True)):
        return {"pass": True, "reason": reason, "shadow_would_block": True,
                "tail_pct": tail, "window_steps": k}
    return {"pass": False, "reason": reason}


def tail_spread_comparator(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Log-only comparator: path-tail veto vs band-width veto (plan D4, 2026-09-15).

    The armed chronos_tail_trigger_gate keys off the adverse QUANTILE PATH
    (min q10 / max q90 over the first `window_steps` steps). The 2026-09 model
    sweep (scratch/e2c_tail_vs_mean.py, 156k forecast-outcome pairs) found its
    stop-out AUC is nearly matched by the forecast BAND WIDTH (spread_pct) — a
    scalar requiring no path. This comparator records what each rule WOULD have
    done per evaluated entry so accrual can decide whether the path-based veto
    earns its complexity over a width-only veto.

    CONTRACT: never blocks. Always returns pass=True; on enabled, carries a
    `cmp` dict (tail_pct, spread_pct, tail_trip, spread_trip) for the executor
    to log. Fail-safe: any missing input -> trips False; disabled (default) ->
    plain {"pass": True}. Trip thresholds mirror the live tail gate by default
    (window_steps/min_adv_path_pct); spread threshold from spread_pct_threshold.
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return {"pass": True}
    k = int(cfg.get("window_steps", 6) or 6)
    x = float(cfg.get("min_adv_path_pct", 2.5) or 2.5)
    s_thr = float(cfg.get("spread_pct_threshold", 4.0) or 4.0)
    tail_pct = None
    tail_trip = False
    spread_trip = False
    try:
        path = (ctx.chronos_q10_path_pct if ctx.trade_side == "long"
                else ctx.chronos_q90_path_pct)
        if path and len(path) >= k > 0 and x > 0:
            window = path[:k]
            tail_pct = min(window) if ctx.trade_side == "long" else max(window)
            tail_trip = tail_pct <= -x if ctx.trade_side == "long" else tail_pct >= x
        spread = getattr(ctx, "chronos_spread_pct", None)
        if spread is not None and s_thr > 0:
            spread_trip = float(spread) >= s_thr
    except Exception:
        # A comparator bug must never touch execution.
        return {"pass": True}
    return {"pass": True, "cmp": {
        "tail_pct": tail_pct,
        "spread_pct": getattr(ctx, "chronos_spread_pct", None),
        "tail_trip": tail_trip,
        "spread_trip": spread_trip,
    }}


def timesfm_mismatch_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """TimesFM direction-mismatch conviction gate (SHADOW by default).

    The per-forecaster mirror of ``chronos_mismatch_gate`` on the TimesFM-3
    signal: when the entry side contradicts the cached TimesFM forecast
    (long with median_pct < 0, short with median_pct > 0, beyond
    ``min_abs_median_pct``), the entry must carry elevated conviction
    (conf >= ``min_conf`` (0.90) OR composite >= ``min_composite`` (60)) —
    the same escape bar as the chronos pair.

    SHADOW MODE: with ``shadow_mode`` true (default, and how the shipped
    config leaves it) the gate STRUCTURALLY returns pass=True and only
    carries a ``shadow_would_block`` marker plus the join variables, which
    the EXECUTOR logs loudly next to the chronos_mismatch shadow line. The
    operator arms it LIVE by setting ``shadow_mode: false`` in
    .agent-config.json — one knob, the same posture switch as the chronos
    pair (2026-12-13 owner ruling on scan #13: enable the mirror's live
    path; image rebuild required first because the block branch is code).
    The posture knob is parsed STRICTLY (``_as_bool``), so string booleans
    ('false'/'no'/'off'/'0') arm live instead of silently staying shadow
    (2026-12-14 review finding).

    Fail-safes (plain pass, no marker, no raise): disabled; median None (cold
    cache / model down / disabled / error signal); malformed/posture or
    numeric knobs (``_as_bool``/``_num`` -> ``_BAD_CFG``) fail OPEN — a data
    gap or a config typo can never flag, arm, or raise out of this gate (a
    non-dict gate block returns plain pass rather than calling .get on it).
    """
    if gate_cfg is None:
        cfg: Dict[str, Any] = {}
    elif isinstance(gate_cfg, dict):
        cfg = gate_cfg
    else:
        # A truthy non-dict gate block (JSON typo, profile scalar) must fail
        # OPEN instead of calling .get on it: the AttributeError would escape
        # eval_all_gates (no per-gate catch) and drop the whole decision.
        return {"pass": True}
    enabled = _as_bool(cfg.get("enabled", True), True)
    shadow = _as_bool(cfg.get("shadow_mode", True), True)
    deadband = _num(cfg.get("min_abs_median_pct", 0.5), 0.5)
    min_conf = _num(cfg.get("min_conf", 0.90), 0.90)
    min_composite = _num(cfg.get("min_composite", 60.0), 60.0)
    if any(v is _BAD_CFG for v in (enabled, shadow, deadband,
                                   min_conf, min_composite)):
        # Malformed/posture knobs fail OPEN (plain pass, no marker): the
        # documented shadow-default contract, and a raise here would drop the
        # whole decision (eval_all_gates has no per-gate catch).
        return {"pass": True}
    if not enabled:
        return {"pass": True}
    med = ctx.timesfm_median_pct
    if med is None:
        return {"pass": True}
    if abs(med) < deadband:
        return {"pass": True}
    mismatch = ((ctx.trade_side == "long" and med < 0)
                or (ctx.trade_side == "short" and med > 0))
    if not mismatch:
        return {"pass": True}
    if ctx.confidence >= min_conf or ctx.composite_score >= min_composite:
        return {"pass": True}
    reason = (f"timesfm_mismatch ({ctx.trade_side} vs forecast {med:+.2f}%; "
              f"conf {ctx.confidence:.2f} < {min_conf:.2f}, "
              f"composite {ctx.composite_score:.1f} < {min_composite:.0f})")
    result: GateResult = {
        "reason": reason,
        "median_pct": med,
        "confidence": ctx.confidence,
        "composite_score": ctx.composite_score,
    }
    if shadow:
        result["pass"] = True
        result["shadow_would_block"] = True
    else:
        result["pass"] = False
    return result


def timesfm_tail_trigger_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """TimesFM tail-trigger conviction gate (shadow-capable; promoted from
    shadow-only accrual 2026-09-17 per WATCHLIST §C.9).

    The per-forecaster mirror of ``chronos_tail_trigger_gate`` on the
    TimesFM-3 signal: when the ADVERSE quantile of the cached TimesFM path
    (q10 for longs, q90 for shorts — read via the same getattr pattern as
    ``forecast_agreement_veto_gate``) breaches the threshold at any of the
    first ``window_steps`` steps, the entry is vetoed unless it clears the
    elevated-conviction escape bar (conf >= min_conf (0.90) OR composite >=
    min_composite (60)).

    SHADOW-CAPABLE: with ``shadow_mode`` true (DEFAULT — accrual posture)
    the gate structurally returns pass=True and carries a
    ``shadow_would_block`` marker the executor logs; with ``shadow_mode``
    false it returns pass=False on its shape, exactly like the armed chronos
    gate. Promotion evidence (C.9 replay + re-time counterfactual, 2026-09-17):
    19 executed would-blocks net −$48.98, both split-halves negative, no
    single trade >50% of |net|; ~75% of savings survive re-timing
    (scratch/_timesfm_tail_retime_cf.py).

    Code defaults follow the timesfm sub-key of forecast_agreement_veto
    (the sweep-selected timesfm window from the 2026-09-02 two-model
    sweep): ``window_steps`` 12 (NOT 6) and ``min_adv_path_pct`` 2.0
    (NOT 3.0). Breach: tail <= -x for longs, tail >= x for shorts.

    Fail-safes (pass, no marker, no raise): disabled; path missing or
    shorter than the window (cold cache / disabled / error / pre-change
    signal); tail not breached. A data gap can never flag or block.

    LANE-SCOPED promotion (2026-10-27, B.49 owner ruling "both live"):
    ``block_late_chase_bypass: true`` arms the gate LIVE for one admission
    class only — entries the runner gate admitted via the LIVE late-chase
    bypass (``ctx.entry_class == "late_chase"``) — while ``shadow_mode: true``
    keeps the universal accrual posture for everything else. Evidence: the
    bypass cohort's tail-flag subset is clean alpha in the lane (flagged n=44
    net −$14.27 vs unflagged +$0.78) where the universal gate is net-negative
    (B.22). Blocked trades carry the reason string in ``blocked_by`` (the
    after-the-fact costing join). With ``shadow_mode: false`` the gate blocks
    globally regardless of this knob (the pre-existing C.9 live posture).
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", True)):
        return {"pass": True}
    k = int(cfg.get("window_steps", 12) or 12)
    x = float(cfg.get("min_adv_path_pct", 2.0) or 2.0)
    if k <= 0 or x <= 0:
        return {"pass": True}
    path = (getattr(ctx, "timesfm_q10_path_pct", None) if ctx.trade_side == "long"
            else getattr(ctx, "timesfm_q90_path_pct", None))
    if not path or len(path) < k:
        return {"pass": True}
    window = path[:k]
    tail = min(window) if ctx.trade_side == "long" else max(window)
    breached = tail <= -x if ctx.trade_side == "long" else tail >= x
    if not breached:
        return {"pass": True}
    min_conf = float(cfg.get("min_conf", 0.90) or 0.90)
    min_composite = float(cfg.get("min_composite", 60.0) or 60.0)
    comp_escape_open = _tail_composite_escape_allowed(ctx, cfg)
    if ctx.confidence >= min_conf or (
            comp_escape_open and ctx.composite_score >= min_composite):
        return {"pass": True}
    reason = (f"timesfm_tail_trigger ({ctx.trade_side} entry, adverse q-path "
              f"{'min' if ctx.trade_side == 'long' else 'max'} of first {k} steps "
              f"= {tail:+.2f}% beyond {x:.1f}%; conf {ctx.confidence:.2f} < "
              f"{min_conf:.2f}, composite {ctx.composite_score:.1f} < "
              f"{min_composite:.0f})")
    if not comp_escape_open:
        reason += "; composite escape closed on fresh-impulse class"
    lane_block = (bool(cfg.get("block_late_chase_bypass", False))
                  and (getattr(ctx, "entry_class", None) or "") == "late_chase")
    if bool(cfg.get("shadow_mode", True)) and not lane_block:
        return {
            "pass": True,
            "reason": reason,
            "shadow_would_block": True,
            "tail_pct": tail,
            "window_steps": k,
        }
    if lane_block:
        reason += "; late-chase bypass lane block (scoped promotion)"
    return {"pass": False, "reason": reason}


def forecast_agreement_veto_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Chronos ∧ TimesFM agreement tail-veto (SHADOW by default).

    Fires only when BOTH zero-shot forecasters see an adverse tail: the
    chronos q-path AND the timesfm q-path must breach their own threshold
    within their own window before the entry needs the elevated-conviction
    escape (conf >= min_conf OR composite >= min_composite). The 2026-09-02
    2-model parameter sweep (253 decision events, DSL-simmed P/L) found the
    AND shape to be the most split-half-robust veto cell: saved ~$24 vs ~$23
    for chronos-alone at K6/X2.5, while vetoing FEWER entries (44 vs 47 of 96)
    — timesfm alone vetoed with sign-flipping halves, so it must not veto by
    itself; agreement is its contribution.

    Per-model thresholds live under `chronos` / `timesfm` sub-keys (same
    window_steps / min_adv_path_pct semantics as chronos_tail_trigger_gate;
    sweep-selected defaults 6/2.5 and 12/2.0). Fail-safe: either model's
    paths missing (cold cache / disabled / inference error) = no agreement =
    pass. A data gap can never block a trade.
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return {"pass": True}

    def _breached(paths, side, k, x):
        if not paths or len(paths) < k:
            return False
        window = paths[:k]
        tail = min(window) if side == "long" else max(window)
        return tail <= -x if side == "long" else tail >= x

    ccfg = cfg.get("chronos") or {}
    tcfg = cfg.get("timesfm") or {}
    ck = int(ccfg.get("window_steps", 6) or 6)
    cx = float(ccfg.get("min_adv_path_pct", 2.5) or 2.5)
    tk = int(tcfg.get("window_steps", 12) or 12)
    tx = float(tcfg.get("min_adv_path_pct", 2.0) or 2.0)
    cpath = (ctx.chronos_q10_path_pct if ctx.trade_side == "long"
             else ctx.chronos_q90_path_pct)
    tpath = (getattr(ctx, "timesfm_q10_path_pct", None) if ctx.trade_side == "long"
             else getattr(ctx, "timesfm_q90_path_pct", None))
    if not _breached(cpath, ctx.trade_side, ck, cx):
        return {"pass": True}
    if not _breached(tpath, ctx.trade_side, tk, tx):
        return {"pass": True}
    min_conf = float(cfg.get("min_conf", 0.90) or 0.90)
    min_composite = float(cfg.get("min_composite", 60.0) or 60.0)
    if ctx.confidence >= min_conf or ctx.composite_score >= min_composite:
        return {"pass": True}
    reason = (f"forecast_agreement_veto (both models adverse: chronos first {ck} "
              f"steps vs {cx}%, timesfm first {tk} steps vs {tx}%; conf "
              f"{ctx.confidence:.2f} < {min_conf:.2f}, composite "
              f"{ctx.composite_score:.1f} < {min_composite:.0f})")
    if bool(cfg.get("shadow_mode", True)):
        return {"pass": True, "reason": reason, "shadow_would_block": True}
    return {"pass": False, "reason": reason}


def _fresh_5m_extreme(
    coin: str, side: str, lookback: int, px: float
) -> Optional[bool]:
    """Does the current price sit AT a fresh 5m extreme? The pop guard.

    True  = the still-forming 5m bar's open (the live price at the scan
            tick) is beyond the high/low of the last `lookback` CLOSED 5m
            bars -> a short-term pop is in flight.
    False = no fresh extreme -> the price is EXTENDING an existing range,
            not starting a new one.
    None  = no opinion (fetch failed / empty / not enough history) — the
            caller must fail closed.

    Deliberately measured on CLOSED bars with the forming bar's OPEN as the
    candidate price: the band_state verdict uses the forming bar's CLOSE
    (= live mid), but a Donchian extreme computed on the forming bar itself
    would compare the decision price against a range that includes it —
    self-referential. Closed prior bars + forming open is the honest read
    of "did the price just break out, or is it grinding an established
    range?" (the 5m guard of the 2026-09-06 band-release validation).
    """
    from hermes_trader.client.hl_client import fetch_hl_candles
    from hermes_trader.indicators.math import candle_val

    try:
        cs = fetch_hl_candles(coin, interval="5m", count=lookback + 2)
    except Exception:
        from hermes_trader.client.hl_client import _candle_read_only
        if _candle_read_only():
            raise
        return None
    if not cs:
        return None
    closed = cs[:-1]
    if len(closed) < lookback:
        return None
    prior = closed[-lookback:]
    try:
        if side == "long":
            return px >= max(candle_val(c, "h") for c in prior)
        return px <= min(candle_val(c, "l") for c in prior)
    except Exception:
        return None


def breakout_direction_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Breakout-direction veto (t_1999904f, d2 blocked-cohort counterfactual).

    Blocks an entry whose side fights the fired breakout: SHORT into
    breakoutUp, LONG into breakoutDown. Evidence (62 h d2 window, direction-
    classified old combined fires): 15/16 DEAD-band breakout shorts were
    up-pushes — −$116.62, WR 1/15 — and the GOOD short band fired breakout
    only 1/67, so the short-side veto costs almost nothing it would have
    won. The long side is the a-priori symmetry (falling-knife), n=1
    in-sample; mode accrues the split.

    Deliberately keyed on the TRIGGER TOKEN, not a live re-validation: the
    poison shorts had mostly reverted INSIDE the range by decision time
    (11/15, the worst subgroup at −$101.67 WR 0/11) — demanding "still
    beyond the edge" would have released the biggest losers.

    mode (config `breakout_direction_gate.mode`): "off" (default, inert) /
    "shadow" (pass + would-block marker for accrual) / "live" (block).
    Runs in the classic pipeline, so cohort-admitted entries face it too —
    unlike the runner gate's shape checks. A missing side (no breakout or
    pre-split hit) can never block.
    """
    mode = str(gate_cfg.get("mode", "off")).strip().lower()
    if mode not in ("shadow", "live"):
        return {"pass": True, "reason": "breakout_direction: disabled"}
    side = (ctx.breakout_side or "").lower()
    if side not in ("up", "down"):
        return {"pass": True, "reason": "breakout_direction: no side"}
    adverse = (ctx.trade_side == "short" and side == "up") or (
        ctx.trade_side == "long" and side == "down")
    if not adverse:
        return {"pass": True, "reason": "breakout_direction: aligned"}
    label = f"breakout{'Up' if side == 'up' else 'Down'}"
    w = ctx.breakout_width_pct
    detail = f"{label}{f':{w:.2f}%' if isinstance(w, (int, float)) else ''}"
    reason = (
        f"breakout_direction: {ctx.trade_side.upper()} into {detail} "
        f"(range_pos={ctx.breakout_range_pos_pct}, "
        f"bars_beyond={ctx.breakout_bars_beyond})"
    )
    if mode == "shadow":
        return {"pass": True, "reason": reason, "shadow_would_block": True}
    return {"pass": False, "reason": reason}


def crowded_mover_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Crowded-mover long veto (t_1999904f, d2 executed-cohort mover split).

    Blocks a LONG entered on a fired CROWDED dailyMover flag (24h move past
    the configured bar AND volume >= $3M — perception runner_mover_surface).
    Evidence (d2 seat window 2026-10-14..17): blocked mover longs n=158,
    -$2.08/trade, 28 max_loss; executed mover longs (the
    structured_daily_mover bypass path, conf 0.71-0.88) n=29, -$2.64 with
    4 max_loss (-$8.99) rescued only by the 10-16 up-tape. The discriminator
    is CROWDEDNESS, not stretch: >10% THIN movers (flag not fired) are the
    best cell in the window (n=32, 91% WR) — hence the flag, never a raw
    dmove threshold. Categorical: conf is the poison's carrier (it RISES
    with extension on this seat), so no conf exemption is offered.

    mode (config `crowded_mover_gate.mode`): "off" (default, inert) /
    "shadow" (pass + would-block marker for accrual) / "live" (block).
    LONG only — the short-side poison is the counter-breakout class, owned
    by breakout_direction_gate. Runs in the classic pipeline so cohort-
    admitted entries face it; the runner gate carries its own twin check
    (executor._runner_entry_block_reason) because the mover bypass lives
    there — either site alone would re-admit what the other blocks.
    """
    mode = str(gate_cfg.get("mode", "off")).strip().lower()
    if mode not in ("shadow", "live"):
        return {"pass": True, "reason": "crowded_mover: disabled"}
    if ctx.trade_side != "long":
        return {"pass": True, "reason": "crowded_mover: not long"}
    if not bool(getattr(ctx, "daily_mover_fired", False)):
        return {"pass": True, "reason": "crowded_mover: mover not fired"}
    reason = (
        f"crowded_mover: LONG on crowded dailyMover "
        f"(conf {ctx.confidence:.2f}, score {ctx.composite_score:.0f})"
    )
    if mode == "shadow":
        return {"pass": True, "reason": reason, "shadow_would_block": True}
    return {"pass": False, "reason": reason}


def mild_tape_long_veto_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Mild-down-tape LONG veto (B.53, board t_5384f2ce).

    Blocks a LONG while BTC trail-24h drift sits in the mild-down band
    [btc24_min_pct, btc24_max_pct) — the regime where the same tape the
    state-admission SHORT band lives in ([-3,0) / [-2,0) after the
    2026-10-28 floor trim) shows longs going flat-negative: mirror-priced
    long classes on that tape in the 2026-10-20..25 shadow window were
    ceiling-skip -37.92 (n=42, 14 max_loss) and sub-floor rescue -26.10
    (n=43, 16 max_loss); longs were negative in EVERY non-crash band, so
    the band edges are provisional and accrual is the point (promotion
    bar on the board task: n>=50 in-band would-blocks, blocked set
    negative at BN1+BN2, >=3 distinct regime episodes).

    The regime is the MIRROR of the short tape-keys band, so the two tile:
    mild-down tape admits clause shorts and wants longs out of the slots.
    Categorical on side+tape — no conf exemption: in that window the
    seat's conf rose with the extension that lost money (same failure the
    crowded_mover_gate docstring records).

    mode (config `mild_tape_long_veto_gate.mode`): "off" (default, inert)
    / "shadow" (pass + would-block marker for accrual) / "live" (block).
    Tape source is the SAME cached 5m BTC read the quiet_tape gate and the
    late-chase bypass consume (300s TTL); no tape read = inert (a gap must
    never fire a protective veto). Tape keys unset/malformed = inert.
    Runs in the classic pipeline so cohort/state-admitted longs face it;
    the runner gate carries its twin check (executor) because the mover
    bypass and conf-floor early-returns live there — either site alone
    re-admits what the other blocks.
    """
    mode = str(gate_cfg.get("mode", "off")).strip().lower()
    if mode not in ("shadow", "live"):
        return {"pass": True, "reason": "mild_tape_long: disabled"}
    if ctx.trade_side != "long":
        return {"pass": True, "reason": "mild_tape_long: not long"}
    _mn, _mx = gate_cfg.get("btc24_min_pct"), gate_cfg.get("btc24_max_pct")
    if _mn is None or _mx is None:
        return {"pass": True, "reason": "mild_tape_long: tape keys unset (inert)"}
    try:
        _mn, _mx = float(_mn), float(_mx)
    except (TypeError, ValueError):
        return {"pass": True, "reason": "mild_tape_long: malformed tape keys (inert)"}
    try:
        from hermes_trader.agents.market_regime import btc_tape_activity
        _tt = btc_tape_activity()
    except Exception:
        from hermes_trader.client.hl_client import _candle_read_only
        if _candle_read_only():
            raise
        _tt = None
    drift = _tt.get("drift") if isinstance(_tt, dict) else None
    if drift is None:
        return {"pass": True, "reason": "mild_tape_long: no BTC drift read (inert)"}
    if not (_mn <= float(drift) < _mx):
        return {"pass": True,
                "reason": (f"mild_tape_long: drift {float(drift):+.2f}% outside "
                           f"[{_mn:+.1f}, {_mx:+.1f})%")}
    reason = (f"mild_tape_long: LONG on BTC trail-24h drift {float(drift):+.2f}% in "
              f"[{_mn:+.1f}, {_mx:+.1f})% (conf {ctx.confidence:.2f}, "
              f"score {ctx.composite_score:.0f})")
    if mode == "shadow":
        return {"pass": True, "reason": reason, "shadow_would_block": True}
    return {"pass": False, "reason": reason}


# ── Tape-age SHORT quality bar (owner ruling 2026-12-17/18, t_d6f67b77) ─────
# Evidence (last-week ledger, 137 deduped closes = 103 wins / 34 losers,
# FULL_NET -34.96 USDC): the recovery-short class (n=92, 69 wins / 23 losers,
# net -20.31) turns positive when entries require tape_age_h >= 2.0 hours
# (kept 61: 48 wins / 13 losers, WR 78.7%, kept_net +3.32, delta +23.63);
# the full ledger kept 87 (72 wins / 15 losers, WR 82.8%, kept_net +10.67,
# delta +45.63). The bar is a QUALITY BAR (entry filter), not a time lock
# (D.12 precedent), and SHORT-only: LONG entries pass untouched with zero
# fetches. `tape_age_h` is the age of the coin's 24h-low CLOSE bar
# (chase_shadow.coin_features: (tdec_ms - lo_t) / 3_600_000.0, >=30 confirmed
# 1h bars). A fresh low (< 2h) is the recovery-short poison this gate refuses.
# Config block `tape_age_gate`: mode off/shadow/live, min_tape_age_h (hours).
# Absent block / mode off = inert, zero fetches. Shadow = pass +
# shadow_would_block marker. Live = block when tape_age_h < min_tape_age_h.
# Data gap (coin_features None / thin history / non-finite) = no opinion ->
# pass (fail-open; a quality bar must not block off a gap). Malformed-present
# threshold: live fails CLOSED at the documented default 2.0h + WARNING;
# shadow stays INERT + WARNING (observation posture). Bool threshold refused.
# Runs in the classic pipeline as the twin of the runner-gate check so
# sidestep-bypass entries face it too.
TAPE_AGE_MIN_DEFAULT = 2.0
# The producer examines a 24-close window; a larger threshold can never pass.
# Treat it as malformed rather than arming an effectively universal veto.
TAPE_AGE_MAX_H = 24.0


def coin_tape_age_read(coin: str) -> Optional[float]:
    """Zero-weight confirmed 1h series -> tape_age_h (hours since 24h-low close).

    Uses chase_shadow's per-decision coin-features observation so runner,
    chase, and classic consumers share one bounded read.  Module-level
    indirection remains over that helper so tests can monkeypatch it.  None on
    data gap / thin history (<30 bars) / non-finite.  Fail-open: any provider
    raise degrades to None, never escapes a gate.
    """
    from hermes_trader.client.hl_client import _candle_read_only
    if _candle_read_only():
        from hermes_trader.client.hl_client import SnapshotOnlyMarketError
        raise SnapshotOnlyMarketError(
            f"tape-age snapshot is unavailable for {coin}")
    try:
        import time
        from hermes_trader.agents.chase_shadow import coin_features_for_decision
        _bars, cf = coin_features_for_decision(coin, int(time.time() * 1000))
        if not isinstance(cf, dict):
            return None
        raw_age = cf.get("tape_age_h")
        # Producer arithmetic yields float; a bool (True==1.0) must not be
        # read as a 1h sensor value (reviewer nit, 2026-12-18).
        if isinstance(raw_age, bool):
            return None
        return _as_finite_float(raw_age)
    except Exception:
        return None


def tape_age_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """SHORT-entry tape-age quality bar (owner ruling 2026-12-17/18).

    Blocks a SHORT entry whose coin's 24h-low close bar is younger than
    `min_tape_age_h` hours (tape_age_h < bar). LONG entries pass untouched
    with zero fetches. Config block `tape_age_gate`:
      mode "off" (default, inert) / "shadow" (pass + marker) / "live" (block)
      min_tape_age_h (hours; live default 2.0 on malformed-present).
    Absent block / mode off = inert. A data gap = no opinion -> pass.
    Malformed-present threshold in live mode fails CLOSED at 2.0h; in shadow
    mode it stays INERT (observation posture). Bool threshold refused. Values
    above the producer's 24h window are malformed too, never a universal bar.
    """
    if not isinstance(gate_cfg, dict):
        logger.warning("[gate][TAPE-AGE] tape_age_gate malformed (%r) — "
                       "expected an object — INERT" % (gate_cfg,))
        return {"pass": True}
    mode = str(gate_cfg.get("mode", "off")).strip().lower()
    if mode not in ("shadow", "live"):
        return {"pass": True}
    if str(ctx.trade_side).lower() != "short":
        return {"pass": True}
    raw = gate_cfg.get("min_tape_age_h")
    min_age: Optional[float] = None
    if raw is None:
        logger.warning("[gate][TAPE-AGE] mode %r armed but min_tape_age_h "
                       "absent — gate INERT" % mode)
        return {"pass": True}
    if isinstance(raw, bool):
        logger.warning("[gate][TAPE-AGE] min_tape_age_h %r is a boolean, not "
                       "a threshold — refused" % raw)
        if mode == "live":
            min_age = TAPE_AGE_MIN_DEFAULT
            logger.warning("[gate][TAPE-AGE] live mode malformed threshold — "
                           "fail-closed at default %.1fh" % min_age)
        else:
            return {"pass": True}
    else:
        min_age = _as_finite_float(raw)
        if min_age is None:
            logger.warning("[gate][TAPE-AGE] min_tape_age_h %r not a finite "
                           "number" % raw)
            if mode == "live":
                min_age = TAPE_AGE_MIN_DEFAULT
                logger.warning("[gate][TAPE-AGE] live mode malformed threshold "
                               "— fail-closed at default %.1fh" % min_age)
            else:
                return {"pass": True}
        elif min_age <= 0:
            logger.warning("[gate][TAPE-AGE] min_tape_age_h %r must be > 0 "
                           "(0 or below would disable the bar)" % raw)
            if mode == "live":
                min_age = TAPE_AGE_MIN_DEFAULT
                logger.warning("[gate][TAPE-AGE] live mode non-positive "
                               "threshold — fail-closed at default %.1fh" % min_age)
            else:
                return {"pass": True}
        elif min_age > TAPE_AGE_MAX_H:
            logger.warning("[gate][TAPE-AGE] min_tape_age_h %r exceeds the "
                           "24h producer window — malformed" % raw)
            if mode == "live":
                min_age = TAPE_AGE_MIN_DEFAULT
                logger.warning("[gate][TAPE-AGE] live mode malformed threshold "
                               "— fail-closed at default %.1fh" % min_age)
            else:
                return {"pass": True}
    require_snapshot = bool(getattr(ctx, "require_config_snapshot", False))
    if require_snapshot:
        age = getattr(ctx, "tape_age_h", None)
        try:
            valid_age = (
                bool(getattr(ctx, "tape_age_h_loaded", False))
                and not isinstance(age, bool)
                and age is not None and math.isfinite(float(age)))
        except (TypeError, ValueError, OverflowError):
            valid_age = False
        if not valid_age:
            raise ValueError("tape-age snapshot is missing or stale")
    try:
        if getattr(ctx, "tape_age_h_loaded", False):
            # The runner already read this decision (including a cached None
            # data gap); classic must not issue a second store/API read.
            age = getattr(ctx, "tape_age_h", None)
        else:
            age = coin_tape_age_read(ctx.coin)
    except Exception:
        # Helper contract is fail-open; wrap at the classic call site too so a
        # violated helper contract cannot raise into the decision path (nit).
        age = None
    if age is None:
        return {"pass": True}
    if age >= min_age:
        return {"pass": True}
    reason = (f"tape_age: SHORT {ctx.coin} tape_age_h {age:.2f}h < "
              f"{min_age:.2f}h (fresh 24h low; conf {ctx.confidence:.2f})")
    if mode == "shadow":
        return {"pass": True, "reason": reason, "shadow_would_block": True}
    return {"pass": False, "reason": reason}


def overextension_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Signed over-extension WOULD-VETO accrual (board t_f0c07370, 2026-11-20).

    Trips when the 24h move is already >= `ext_pct` **in the trade direction**
    AND the primary's own confidence sits above `conf_min`. The seat's conviction
    rises with extension (rho(conf, signed daily move) = +0.41; conf terciles
    invert — 0.66-0.81 band carries 24.1% of stops and -36.36), so the bar is
    deliberately conf-conditioned, not categorical.

    Evidence (flip mirror, 2026-10-30..11-12 cohort, live floors long 0.50 /
    short 0.60, trap veto 0.55 applied identically; n=884 priced conf-eligible,
    BN2 total +$13.91, 106 stops — scratch/_abx_detgate_20261120.log):
      ext>=8%                 n=413  -27.21 BN2 / -48.53 BN1
      ext>=10%                n=307  -29.67 / -44.23
      ext>=10 & conf>0.62     n=221  -37.03 / -48.20   <- the cell (51 stops)
      ext>=10 & conf<=0.62    n=86    +7.36 /  +3.96   <- NOT a gate here
      ext>=8 & stop<1.5 ATR1h n=109  -25.30 (36% stop rate)
    The ATR leg is NOT in the rule on purpose: `stop_atr1<1.0 OR atr1>=5%`
    alone measures +17.55 — ATR width is a modifier on extension, never a gate
    of its own. And the seat cannot see its own bracket: the state carries no
    stop key at all, which is what the 2026-11-20 prompt-arm replay proved
    against this same cohort — arm A (state `risk_shape` + a 473-char penalty
    clause) netted -22.71 with 87% of flow lost, arm B (composite_score
    stripped) -14.86, AB -29.79. The fix therefore has to sit post-verdict in
    the gate stack, not in the prompt.

    mode (config `overextension_gate.mode`): "off" (default, inert) / "shadow"
    (pass + would-block marker) / "live" (block). **Ship and keep SHADOW**: the
    cohort is regime-split — every extension cell runs about -50 in the 11-01..05
    half and +30..+45 in 11-06..12 — so no single window justifies the flip, and
    the live book since the mammoth flip has 0 stop-outs, i.e. the mirror's stop
    anatomy is not yet reproduced live. Shadow accrual also has to settle the
    conflict with `crowded_mover_gate`'s evidence (>10% THIN movers are the best
    cell in its window, n=32, 91% WR), which a raw extension bar would sweep up.
    If this is ever armed LIVE, the runner-gate twin check is mandatory
    (crowded_mover / mild_tape_long precedent): bypass-fed entries early-return
    from the runner gate, so the classic gate alone would be bypassed.

    Join vars ride in gate_results (hence the `Trade result:` line) on EVERY
    decision while mode != off — `signed_ext_pct`, `ext_pct`, `conf_min`,
    `daily_mover_fired`, `entry_class`, `overextension_trip` — so the
    threshold/conf sweep and the crowded-vs-thin and lane-class splits price
    offline off one accrual instead of needing a re-trip per variant.
    Fail-safe (all three pinned by tests after the 2026-11-20 independent
    review): a missing/malformed/non-finite `daily_move_pct` is a DATA GAP and
    passes in BOTH modes — a data gap must never block. A non-finite or
    malformed BAR (NaN **or Infinity** — both parse cleanly and every
    comparison against them is False) falls back to the documented default, so
    a bad bar can never silently disarm the gate. A non-finite/malformed conf
    or composite_score degrades to 0.0 and can never fabricate a veto or raise
    out of the gate — `eval_all_gates` has no per-gate try/except, so a raise
    here would drop the whole decision, i.e. block while shadow.
    """
    if not isinstance(gate_cfg, dict):
        gate_cfg = {}  # config typo (a bare string/number) must not crash the eval
    mode = str(gate_cfg.get("mode", "off")).strip().lower()
    if mode not in ("shadow", "live"):
        return {"pass": True, "reason": "overextension: disabled"}
    try:
        _mv = getattr(ctx, "daily_move_pct", None)
        _mv = None if _mv is None else float(_mv)
        if _mv is not None and not math.isfinite(_mv):
            _mv = None  # NaN/inf from a garbage producer is a data gap, not a move
    except (TypeError, ValueError):
        _mv = None  # malformed producer -> inert, never a block
    try:
        _thr = float(gate_cfg.get("ext_pct", 10.0))
        _cmin = float(gate_cfg.get("conf_min", 0.62))
    except (TypeError, ValueError):
        _thr, _cmin = 10.0, 0.62  # malformed knob -> defaults, never a crash
    # Finiteness guards on the BARS, not just the input: `float("NaN")` and
    # `float("Infinity")` both parse without error, and EVERY comparison against
    # NaN or Infinity is False — so a non-finite `ext_pct`/`conf_min` would make
    # this gate silently never trip, in either mode (json.loads accepts bare
    # NaN/Infinity tokens in a hand-edited config, and float() accepts
    # "inf"/"Infinity"/"-Infinity"). Same fail direction the lane-branch review
    # pass caught (t_d8b728bb, NaN onset_flip_max_min); new code fails closed to
    # the documented default. Reviewer L1, 2026-11-20.
    if not math.isfinite(_thr):
        _thr = 10.0
    if not math.isfinite(_cmin):
        _cmin = 0.62
    # Signed in TRADE direction: a +12% mover trips a LONG, a -12% mover trips
    # a SHORT. Unsigned magnitude would mis-trad the counter-trend side.
    _signed = None if _mv is None else (_mv if ctx.trade_side == "long" else -_mv)
    try:
        _conf = float(ctx.confidence or 0.0)
    except (TypeError, ValueError):
        _conf = 0.0  # never raise out of a gate (no per-gate try/except upstream)
    if not math.isfinite(_conf):
        _conf = 0.0  # a NaN conf loses one accrual row; it must not invent a veto
    _trip = _signed is not None and _signed >= _thr and _conf > _cmin
    _jv = {
        "signed_ext_pct": _signed,
        "ext_pct": _thr,
        "conf_min": _cmin,
        "daily_mover_fired": bool(getattr(ctx, "daily_mover_fired", False)),
        "entry_class": getattr(ctx, "entry_class", None),
        "overextension_trip": _trip,
    }
    if _signed is None:
        return {"pass": True,
                "reason": "overextension: no 24h-move read (inert)", **_jv}
    if not _trip:
        return {"pass": True,
                "reason": (f"overextension: signed {_signed:+.1f}% / conf "
                           f"{_conf:.2f} below bar {_thr:.1f}% & conf "
                           f"{_cmin:.2f}"), **_jv}
    try:
        _score = float(ctx.composite_score or 0.0)
    except (TypeError, ValueError):
        _score = 0.0  # the reason string must never raise on the trip path (S2)
    if not math.isfinite(_score):
        _score = 0.0
    reason = (f"overextension: {str(ctx.trade_side).upper()} already moved "
              f"{_signed:+.1f}% in trade direction (bar {_thr:.1f}%) with "
              f"conf {_conf:.2f} > {_cmin:.2f}, score "
              f"{_score:.0f}, mover_fired="
              f"{str(bool(getattr(ctx, 'daily_mover_fired', False))).lower()}, "
              f"class={getattr(ctx, 'entry_class', None) or '-'}")
    if mode == "shadow":
        return {"pass": True, "reason": reason, "shadow_would_block": True, **_jv}
    return {"pass": False, "reason": reason, **_jv}


def _resolve_band_params(
        ctx: GateContext, cfg: Dict[str, Any], agent_cfg: Dict[str, Any],
        require_snapshot: bool):
    """Resolve band parameters once for both preflight and evaluation."""
    if "band_snapback" not in agent_cfg:
        return None
    bs = agent_cfg.get("band_snapback")
    if require_snapshot and not isinstance(bs, dict):
        raise ValueError("band_snapback snapshot is not an object")
    # The legacy ordinary path used `or {}` and then `.get`; retain its
    # malformed-config behavior instead of silently converting truthy bad
    # values into a no-opinion pass.
    bs = bs or {}
    if not bool(bs.get("enabled")):
        return None
    # Per-coin overrides are part of the snapshot handoff, not an optional
    # preflight optimization.  Both callers must use the resulting window and
    # shadow posture.
    ov = (bs.get("overrides") or {}).get(ctx.coin) or {}
    bs = {**bs, **{k: v for k, v in ov.items() if v is not None}}
    umbrella_shadow = bool(bs.get("shadow_mode", False))
    interval = str(bs.get("interval", "1h"))
    span = max(2, int(bs.get("band_span", 16)))
    try:
        drift_ref = int(cfg.get("drift_ref_span", span) or span)
    except (TypeError, ValueError):
        drift_ref = span
    drift_ref = max(1, drift_ref)
    return bs, interval, span, drift_ref, umbrella_shadow


def band_counter_breach_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Band counter-trend breach conviction gate (SHADOW by default).

    Deterministic encoding of the shape the research prompt tells the LLM is
    a reversion, not a continuation: the band (same interval/params as the
    band_snapback trigger config) is TRENDING — drift > max_drift_pct — and
    price is >= `min_breach_pct` beyond the OPPOSITE-side edge:

      band drifts DOWN, price above the upper edge  + LONG entry
          -> top of a relief rally = start of the next down-swing
      band drifts UP,   price below the lower edge  + SHORT entry
          -> bottom of a pullback = start of the next up-swing

    The bounce/dip entry fights the drift and the nearest short-term
    reversion is back toward the band — AGAINST the entry. The LLM has been
    rationalizing exactly this as "the drift is already priced in ->
    continuation" (GRASS long 2026-08-26 19:07: 1h band DOWN 6.4% drift,
    px +6.6% vs upper edge, entered long at 0.82 conf -> -9.6% ROE). When
    the breach shape matches the entry side, the trade must clear the
    elevated bar: confidence >= `min_conf` (0.90). A genuinely
    high-conviction continuation still gets through; the 0.82
    rationalization does not. There is deliberately NO composite-score
    bypass on this gate — the composite is a multi-trigger tally and the
    shape it would excuse here is precisely the one this gate encodes.

    SHADOW MODE: with `shadow_mode` true the gate STRUCTURALLY returns
    pass=True and only carries a `shadow_would_block` marker, which the
    executor logs loudly — same pattern as chronos_mismatch_gate. It cannot
    alter live execution until the operator flips shadow_mode to false in
    .agent-config.json. `enabled` false (code default) disables it
    entirely.

    Candles are fetched inside the gate on the band interval (same
    interval/width as the band_snapback trigger config plus the drift
    reference: band_span + drift_ref_span + a few extra bars), so the
    read-side TTL cache in hl_client makes this a hit when perception's band
    trigger already pulled the same series seconds earlier — no extra network
    cost in the common path, and the gate stays self-contained (no
    GateContext plumbing).

    DRIFT REFERENCE (`drift_ref_span`, this gate's config block): the band
    edges stay the trigger's `band_span` MA, but the drift/direction verdict
    samples the SAME edge `drift_ref_span` bars back — the lag knob the
    trigger rework collapsed onto band_span, re-opened here for the gate
    alone. A late-chase entry is late against the LONGER trend, and a 16-bar
    EMA hugs price so tightly its own-window drift is structurally ~4-5x
    smaller (the GRASS 2026-08-26 tick read 6.4% over 48 bars but only 1.1%
    over 16 — the gate slept). Live value 32; absent = band_span = pre-key
    behaviour byte-identical. The drift gate's max_drift_pct stays the same
    1.5% bar.

    Fail-safes: disabled / no band config / candle fetch failure / short
    history / band not trending / breach below `min_breach_pct` / entry on
    the WITH-drift side (chasing the drift, not the bounce) = no opinion = pass.
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return {"pass": True}
    from hermes_trader.agents.config_store import read_agent_config
    from hermes_trader.client.hl_client import fetch_hl_candles
    from hermes_trader.indicators.math import candle_val
    from hermes_trader.indicators.triggers import band_state

    require_snapshot = bool(getattr(ctx, "require_config_snapshot", False))
    if require_snapshot:
        snapshot = getattr(ctx, "decision_profile_snapshot", None)
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("config"), dict):
            raise ValueError("band gate requires a config snapshot")
        agent_cfg = snapshot["config"]
    else:
        try:
            agent_cfg = read_agent_config() or {}
        except Exception as e:
            logger.debug(f"[gate] band_counter_breach: agent-config read failed: {e}")
            return {"pass": True}
    if not isinstance(agent_cfg, dict):
        if require_snapshot:
            raise ValueError("band gate received an invalid config snapshot")
        # HEAD called `.get` directly.  Preserve that ordinary malformed-config
        # failure rather than changing it into a silent pass.
        agent_cfg.get("band_snapback")
    resolved = _resolve_band_params(ctx, cfg, agent_cfg, require_snapshot)
    if resolved is None:
        # Absent/disabled band_snapback is the legacy no-opinion path.
        return {"pass": True}
    bs, interval, span, drift_ref, umbrella_shadow = resolved

    try:
        candles = fetch_hl_candles(ctx.coin, interval=interval,
                                   count=span + drift_ref + 4)
    except Exception as e:
        logger.debug(f"[gate] band_counter_breach: candle fetch failed for {ctx.coin}: {e}")
        if require_snapshot:
            raise ValueError(f"band candle snapshot unavailable: {e}") from e
        return {"pass": True}
    if not candles:
        if require_snapshot:
            raise ValueError("band candle snapshot is empty")
        return {"pass": True}
    try:
        st = band_state(
            candles,
            band_span=span,
            max_drift_pct=float(bs.get("max_drift_pct", 1.5)),
            ma_type=str(bs.get("ma_type", "ema")),
            drift_ref=drift_ref,
        )
    except Exception as e:
        logger.debug(f"[gate] band_counter_breach: band_state failed for {ctx.coin}: {e}")
        if require_snapshot:
            raise ValueError(f"band state snapshot unavailable: {e}") from e
        return {"pass": True}
    if st is None or not st["trending"]:
        if require_snapshot and st is None:
            raise ValueError("band state snapshot is unavailable")
        return {"pass": True}

    # Breach = price beyond the OPPOSITE-side edge of the drift: drift DOWN
    # + above the upper edge (bounce) / drift UP + below the lower edge (dip).
    # The entry side must be the bounce/dip side — the counter-trend one.
    min_breach = float(cfg.get("min_breach_pct", 1.0) or 1.0)
    if st["direction"] == "DOWN" and ctx.trade_side == "long":
        breach = st["breach_opposite_pct"]
        shape = f"bounce above the upper edge of a DOWN-drifting {interval} band (drift {st['drift_pct']:.1f}%, breach {breach:.1f}%)"
    elif st["direction"] == "UP" and ctx.trade_side == "short":
        breach = st["breach_opposite_pct"]
        shape = f"dip below the lower edge of an UP-drifting {interval} band (drift {st['drift_pct']:.1f}%, breach {breach:.1f}%)"
    else:
        return {"pass": True}  # WITH the drift (or no breach) — not this shape
    if breach < min_breach:
        return {"pass": True}

    # ── Drift-confirmed release (2026-09-06, 28-block cohort counterfactual) ──
    # A shape the gate got WRONG: a genuine trend leg where the band is
    # confirming the drift (drift >= `min_drift_pct`) AND the price is NOT
    # popping — it's extending an established range (no fresh 5m extreme).
    # The 28-block replay: the conf>=0.90 escape never fired (max conf 0.85),
    # the block re-timed every entry deeper into the rip (ARB 09-05: all 7
    # band blocks lost to re-timing; the same shape with drift>=2.5 + no
    # fresh 5m extreme = +$25.90 executable, 7/8W), while the fresh-5m-
    # extreme rows were the pops the gate exists to kill (LIT max-loss,
    # DOGE stale-flat — net -$10.15 if released). So: only the drift-
    # CONFIRMED, non-pop quadrant escapes. Config-gated; fail-closed on
    # missing 5m data (the release NEVER fires on a guard the gate cannot
    # compute — the pop side is the gate's whole reason to exist).
    rel = cfg.get("drift_confirmed_release") or {}
    # Shadow-mode contract: while shadow_mode is ON the gate MUST log the
    # would-block and structurally pass — the release is a LIVE-execution
    # escape and must not fire (and must not suppress the would-block log)
    # in shadow.
    if bool(rel.get("enabled", False)) and not (
            bool(cfg.get("shadow_mode", True)) or umbrella_shadow):
        try:
            min_drift = float(rel.get("min_drift_pct", 2.5))
        except (TypeError, ValueError):
            min_drift = 2.5
        if st["drift_pct"] >= min_drift:
            try:
                pop_lookback = int(rel.get("pop_lookback_5m", 48))
            except (TypeError, ValueError):
                pop_lookback = 48
            px = candle_val(candles[-1], "c") if candles else 0.0
            pop = _fresh_5m_extreme(
                ctx.coin, ctx.trade_side, pop_lookback, px)
            if require_snapshot and pop is None:
                raise ValueError("5m candle snapshot is unavailable or incomplete")
            if pop is False:  # None (no opinion) / True (pop) -> keep blocking
                return {
                    "pass": True,
                    "via": "drift_confirmed",
                    "reason": (
                        f"[gate:band_counter_breach] {ctx.coin} {ctx.trade_side} "
                        f"RELEASING (drift-confirmed): {shape} but band drift "
                        f"{st['drift_pct']:.1f}% >= {min_drift:.1f}% AND no fresh "
                        f"5m extreme (pop_lookback {pop_lookback}) — a confirmed "
                        f"trend leg, not the counter-trend pop. conf "
                        f"{ctx.confidence:.2f}."
                    ),
                }

    min_conf = float(cfg.get("min_conf", 0.90) or 0.90)
    if ctx.confidence >= min_conf:
        return {"pass": True, "via": "confidence"}
    reason = (
        f"[gate:band_counter_breach] {ctx.coin} {ctx.trade_side} at conf "
        f"{ctx.confidence:.2f} < {min_conf:.2f}: {shape} — the counter-trend "
        f"chase at the top/bottom of a drift needs >= {min_conf:.2f} conviction"
    )
    if bool(cfg.get("shadow_mode", True)) or umbrella_shadow:
        logger.warning(
            f"[gate] band_counter_breach would-block {ctx.coin} {ctx.trade_side} "
            f"(conf {ctx.confidence:.2f} < {min_conf:.2f}): {shape} — shadow_mode "
            f"ON, logging only, not blocking. Set "
            f"band_counter_breach_gate.shadow_mode=false to enable."
        )
        return {"pass": True, "reason": reason, "shadow_would_block": True}
    return {"pass": False, "reason": reason}


def duelist_veto_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Duelist-veto conviction gate (SHADOW by default).

    The fifth member of the shadow-gate house pattern. When the primary
    issues a DIRECTIONAL call (LONG/SHORT) and the A/B duelist — a second
    model answering the same research prompt — takes the OPPOSITE side,
    the entry is vetoed unless it clears the elevated-conviction bar
    (conf >= `min_conf` OR composite >= `min_composite`). History: the gate
    shipped keyed on the duelist's PASS as abstention, validated by the
    2026-08-31 48h replay (removed 12 of 41 entries, net +$1.83 vs the
    −$2.72 baseline). The 2026-09-03 re-key moved the trigger from PASS to
    explicit VETO; when the chat-era VETO verdict was retired (2026-10-19)
    that trigger went with it — the gate now keys on OPPOSITE-SIDE
    disagreement only. The replay numbers above belong to the old keys and
    DO NOT transfer.

    The veto is deliberately STRICT by default (no conviction-escape): the
    48h replay's +$1.83 result was computed with the strict rule, and an
    escape bar (conf >= 0.90) would have changed the count because several
    vetoed entries ran at 0.82. `min_conf` / `min_composite` therefore
    implement the "deliberately conservative" escape — set them high to let
    strong-conviction entries override a duelist objection.

    SHADOW MODE: with `shadow_mode` true (default, and how it ships) the
    gate STRUCTURALLY returns pass=True and only carries a
    `shadow_would_block` marker, which the executor logs loudly next to the
    other shadow gates (`[gate][SHADOW] duelist_veto WOULD HAVE BLOCKED …`).
    The executed-trade result dict carries the full `gate_results`, so the
    marker lands in the session log's `execute` event and the
    `Trade result:` log line for free — joinable to the ledger (by
    analysis_id/coin/side) and to the duel JSONL (by ts/coin).

    Fail-safes (no-opinion pass): disabled; duelist verdict absent (the
    duelist is disabled or the second LLM call failed); the duelist AGREES
    (its verdict matches the primary's side) or ABSTAINS NEUTRALLY with PASS.
    A data gap can never block a trade.

    RE-KEYED 2026-09-03 (operator decision): the veto used to fire on the
    duelist's PASS — treating every abstention as an objection. With VETO
    then a first-class verdict ("this setup is a trap — avoid like the
    plague"), PASS was redefined in the prompt as *neutral* abstention, and
    the gate fired on EXPLICIT VETO (or an opposite-side call) instead.
    SUPERSEDED 2026-10-19: the chat-era VETO verdict was retired (not in
    the prompt, not parsed), so the explicit-VETO trigger went with it —
    opposite-side disagreement remains the only veto shape.
    Motivation (historical): the 2026-09-03 headroom replay (32 trades since the
    Qwen2.5-Coder-7B anchor) found the PASS-keyed veto blocking 27/32 entries
    — a flow-reducer whose blocked cohort was net +$0.57, i.e. flipping it
    live would have LOST money, because bare PASS carried no quality
    information (the duelist PASSed ~84% of everything). An explicit NO was
    the objection; PASS just means "nothing excited me".
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return {"pass": True}
    dl = ctx.duelist_verdict
    if not dl:
        return {"pass": True}
    dl_upper = str(dl).upper()
    # The veto only fires when the duelist would trade AGAINST the primary's
    # entry. A PASS primary never reaches this gate (route_verdict routes
    # PASS to "none" unless a force-execute hint fires, in which case the
    # force path re-evaluates every gate — including this one — on the
    # upgraded side).
    if (ctx.trade_side == "long" and dl_upper == "SHORT") or \
         (ctx.trade_side == "short" and dl_upper == "LONG"):
        # The duelist took the OPPOSITE side — it doesn't just object to this
        # entry, it would trade against it. The veto shape (kept from the
        # pre-2026-09-03 rule: an explicit directional disagreement).
        pass
    else:
        # The duelist AGREES with the primary (same side), ABSTAINS neutrally
        # (PASS — "not excited" != "avoid"), or the verdict is unrecognised
        # (incl. the retired VETO token) — no objection, pass.
        return {"pass": True}
    min_conf = float(cfg.get("min_conf", 0.90) or 0.90)
    min_composite = float(cfg.get("min_composite", 60.0) or 60.0)
    if ctx.confidence >= min_conf or ctx.composite_score >= min_composite:
        return {"pass": True}
    reason = (f"duelist_veto ({ctx.trade_side} entry, duelist said "
              f"{dl_upper}; conf {ctx.confidence:.2f} < {min_conf:.2f}, "
              f"composite {ctx.composite_score:.1f} < {min_composite:.0f})")
    if bool(cfg.get("shadow_mode", True)):
        return {"pass": True, "reason": reason, "shadow_would_block": True}
    return {"pass": False, "reason": reason}


# Per-day would-block tally for abstention_veto_gate's flow cap. Module
# state keyed by UTC date (trade logs are UTC, so the day boundary matches
# the ledger's); the key rolls over by itself, so no cleanup task exists.
# Tests reset it directly (tests/test_abstention_veto_gate.py).
_abstention_veto_blocks: Dict[str, int] = {}


def abstention_veto_gate(ctx: GateContext, gate_cfg: Dict[str, Any]) -> GateResult:
    """Second-voice ABSTENTION veto (shadow-only as shipped, t_848eb1c4).

    The other duelist gate — `duelist_veto_gate` — can only object when the
    second model takes the OPPOSITE side. Measured 2026-11-06/07 on the
    2026-10-20→11-06 window (72 executed entries, two full 205-scan passes,
    qwen3.8-flash-next-iq3_s answering the duelist prompt): OPPOSITE-side
    disagreement was **0/72 in BOTH passes**. What that voice actually does
    is DECLINE to endorse the entry — and the veto value sits in its
    LOW-confidence declines. This gate keys on exactly that.

    KEY (ceiling, not floor): it fires when the duelist's own confidence in
    its non-committal answer is `<= max_confidence`. A conf FLOOR is the
    house pattern and it is WRONG here — it inverts this signal: pass1
    `>= 0.55` fired 12× and netted **−$2.19**, while the 0.55 CEILING fired
    42× at **+$21.22** (pass2: 44×, +$18.17; all four half-windows positive
    in both passes, 40/46 rule-set overlap). Read it as "the second voice
    was not even sure it was right to shrug".

    ESCAPE (primary conviction, checked FIRST so its marker wins): the entry
    passes when the PRIMARY's conf ≥ `escape_min_conf` OR its composite ≥
    `escape_min_composite` — the same conviction-override shape as
    `duelist_veto_gate`. With escape at 0.78/60 the flow cut drops from
    58–61% of entries to 32–49% while keeping +$15–16 of the gross.

    FLOW CAP (`max_blocks_per_day`, 0/absent = uncapped): the uncapped rule
    vetoes over half the book, which is a flow-reducer long before it is an
    edge. The counter is bumped for every would-block — INCLUDING shadow
    ones — so the accrued cohort is what a live flip would actually have
    blocked; a suppression is marked `via: "flow-cap"` and stays greppable.

    SIZE OF THE PRIZE (why this ships shadow-only): most of the gross is
    "the primary was already unconvincing" — the sub-0.65 admissions the
    L0 config fix already closed (−$16.29 of the −$24.03 cohort book). The
    voice's MARGINAL value is +$4.93 (pass1) / +$1.88 (pass2), i.e. 1–2
    trades at the $2.52 risk unit: inside noise at n=72. Score any future
    flip MARGINAL-over-L0, CI-excludes-0 in both passes, 4/4 half-window
    signs, enrichment ≥1.15×, winners-forgone ≤60%, reject if one coin
    carries it (XMR alone cost −8.6R in all three qwen arms), and on a
    SECOND accrual window — the same abstention-keyed shape LOST money in
    the 2026-09-03 headroom replay (blocked 27/32, blocked cohort +$0.57),
    so the sign is regime-dependent. Evidence trail: t_4432a31a comments
    9–12, skill `hermes-trader-llm-model-comparison` →
    references/second-voice-veto-shape.md, scratch/_veto_rule_spec.md.

    VERDICT SEMANTICS: "non-agreeing" = the duelist's answer is not the
    entry's own side. OPPOSITE-side disagreement is delegated to
    `duelist_veto_gate` (the two gates' would-block cohorts stay
    separately attributable, so promoting one never double-counts the
    other). Everything else — PASS (the abstention token), CLOSE, an
    unrecognised token — counts as a declined endorsement. Cohort disjointness
    is provable for the live parser: `duelist_veto_gate`'s only remaining
    trigger is opposite-side, because the chat-era first-class VETO verdict
    was retired 2026-10-19 (650726a, "not in the prompt, not parsed"), so no
    chat seat can emit the token this gate would double-count. (docs/CONFIG.md
    still describes the VETO shape in its 2026-09-03 sections — stale prose,
    tracked on the board, not a live trigger.)

    Fail-safes (a data gap can never block): gate disabled; no duelist
    verdict; NO duelist confidence (the field is new — a duel row written
    before it existed, or a seat whose parser never emitted one); conf not
    coercible to float; conf at parse_verdict's `0.0` MASK (an unparseable or
    truncated answer arrives as PASS + conf 0.0, which would otherwise read as
    the strongest possible veto — `via: "parse-mask"`). Passing results carry
    a `via` marker (agree / opposite-side / conviction-escape / above-ceiling /
    flow-cap / parse-mask) so the accrued corpus can separate "why it passed"
    without re-running the rule.

    SHADOW MODE (the shipped posture): with `shadow_mode` true (default)
    the gate STRUCTURALLY returns pass=True and carries
    `shadow_would_block`; the executor logs it loudly
    (`[gate][ABSTENTION-VETO][SHADOW] WOULD HAVE BLOCKED …`) and the marker
    rides the `gate_results` dict into the session-log `execute` event and
    the `Trade result:` line — joinable to the ledger by analysis_id/coin/
    side and to the duel JSONL by ts/coin. That accrual surface IS the
    deliverable; no live flip is implied.
    """
    cfg = gate_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return {"pass": True}
    dl = ctx.duelist_verdict
    if not dl:
        return {"pass": True}
    if ctx.duelist_confidence is None:
        # No confidence recorded for this duel (a duel row written before
        # the field existed, or a seat whose answer carried none): the voice
        # has no measurable conviction, which is NOT an objection.
        return {"pass": True}
    try:
        dl_conf = float(ctx.duelist_confidence)
    except (TypeError, ValueError):
        return {"pass": True}
    if dl_conf <= 0.0:
        # parse_verdict's MASK, not a measurement: an answer with no parseable
        # final JSON comes back verdict="PASS" + confidence=0.0
        # (research.py:1862-1863). PASS counts as a declined endorsement here,
        # so without this guard a truncated or unparseable answer registers as
        # the STRONGEST possible abstention (0.0 is the minimum conf) and even
        # consumes a flow-cap slot. The mask is indistinguishable from a model
        # reporting literal zero conviction — parse_verdict exposes no parse-ok
        # flag — so the safe reading wins: an unmeasured conviction is not an
        # objection. Corpus-side tell: such a row also loses its whole bracket,
        # so duelist_stop_px/tp_px are both null (see research._px_or_none).
        return {"pass": True, "via": "parse-mask"}
    dl_upper = str(dl).upper()
    side_upper = str(ctx.trade_side or "").upper()
    if dl_upper == side_upper:
        return {"pass": True, "via": "agree"}
    if {dl_upper, side_upper} == {"LONG", "SHORT"}:
        # The duelist would trade AGAINST this entry — that objection is
        # duelist_veto_gate's job, not this gate's.
        return {"pass": True, "via": "opposite-side"}
    esc_conf = float(cfg.get("escape_min_conf", 0.78) or 0.78)
    esc_comp = float(cfg.get("escape_min_composite", 60.0) or 60.0)
    if ctx.confidence >= esc_conf or ctx.composite_score >= esc_comp:
        return {"pass": True, "via": "conviction-escape"}
    max_conf_raw = cfg.get("max_confidence", 0.55)
    if max_conf_raw is None:
        # An explicit `max_confidence: null` from a SEAT profile (see
        # eval_all_gates' seat-keyed override): this voice has no fitted
        # ceiling, and borrowing a bar measured on another seat's confidence
        # distribution would fabricate a cohort. Fail open, separately
        # greppable.
        return {"pass": True, "via": "no-seat-bar",
                "bar_source": cfg.get("bar_source", "seat-profile-null")}
    max_conf = float(max_conf_raw or 0.55)
    bar_source = str(cfg.get("bar_source", "config-block"))
    if dl_conf > max_conf:
        return {"pass": True, "via": "above-ceiling", "bar_source": bar_source}
    reason = (f"abstention_veto ({ctx.trade_side} entry, duelist said "
              f"{dl_upper} at conf {dl_conf:.2f} <= {max_conf:.2f} "
              f"[seat {ctx.duelist_model or 'unspecified'} bar={bar_source}]; primary "
              f"conf {ctx.confidence:.2f} < {esc_conf:.2f}, composite "
              f"{ctx.composite_score:.1f} < {esc_comp:.0f})")
    cap = int(cfg.get("max_blocks_per_day", 0) or 0)
    if cap > 0:
        day = time.strftime("%Y-%m-%d", time.gmtime())
        blocks = _abstention_veto_blocks
        if getattr(ctx, "require_config_snapshot", False):
            # A nested observation must not advance the live flow-cap book.
            # Keep a decision-local copy for this evaluation instead.
            blocks = getattr(ctx, "_probe_abstention_blocks", None)
            if not isinstance(blocks, dict):
                blocks = dict(_abstention_veto_blocks)
                ctx._probe_abstention_blocks = blocks
        if blocks.get(day, 0) >= cap:
            return {"pass": True, "via": "flow-cap",
                    "reason": f"abstention_veto suppressed by flow cap "
                              f"({cap}/day): {reason}"}
        blocks[day] = blocks.get(day, 0) + 1
    # `bar_source` rides the result (not just the reason prose) because the
    # accrual is read from gate_results JSON: with a seat-backup the two
    # cohorts are priced by different bars and must stay separable.
    if bool(cfg.get("shadow_mode", True)):
        return {"pass": True, "reason": reason, "bar_source": bar_source,
                "shadow_would_block": True}
    return {"pass": False, "reason": reason, "bar_source": bar_source}


def _quiet_tape_variant(
    name: str,
    label: str,
    vcfg: Dict[str, Any],
    fetch_tape,
) -> Optional[Dict[str, Any]]:
    """Evaluate ONE quiet_tape variant. Returns None when the variant is
    disabled or has no opinion (data gap / non-positive thresholds), else a
    dict with `would_block` (bool — the raw verdict, independent of mode),
    `live` (bool — shadow_mode false), and `reads` {vol, drift}.

    2026-09-11 change: a record is ALWAYS returned when the tape read is
    available — quiet OR loud (previously only on a fire) — so the gate's
    `variants` map carries the individual gate variables for every decision
    in the `Trade result:` JSON. When `would_block` is set, `reason` carries
    the `quiet_tape[<name>]` prefix (the per-variant join/audit key, with
    the live read values + thresholds). A data gap returns None (no opinion;
    a gap can never block a trade)."""
    if not bool(vcfg.get("enabled", False)):
        return None
    tape = fetch_tape()
    if tape is None:
        return None
    vol_pct = float(vcfg.get("vol_pct", 2.5) or 0.0)
    drift_pct = float(vcfg.get("drift_pct", 2.0) or 0.0)
    if vol_pct <= 0 or drift_pct <= 0:
        return None
    would_block = tape["vol"] < vol_pct and abs(tape["drift"]) < drift_pct
    out = {
        "would_block": would_block,
        "live": not bool(vcfg.get("shadow_mode", True)),
        "reads": {"vol": round(float(tape["vol"]), 4),
                  "drift": round(float(tape["drift"]), 4)},
    }
    if would_block:
        out["reason"] = (f"quiet_tape[{name}] (broad tape inactive: {label} trail24h vol "
                         f"{tape['vol']:.2f}% < {vol_pct:.2f}% AND |drift| "
                         f"{abs(tape['drift']):.2f}% < {drift_pct:.2f}%)")
    return out


def quiet_tape_gate(
    ctx: GateContext,
    gate_cfg: Dict[str, Any],
    coin_blocklist: Optional[List[str]] = None,
) -> GateResult:
    """Quiet broad-tape entry gate — multi-variant (2026-09-10/11).

    Each VARIANT blocks a NEW entry when its broad-tape read is quiet:
    trailing-24h realized vol < `vol_pct` AND |trailing-24h drift| <
    `drift_pct`. Two variants ship:

      `btc` — the BTC proxy (the original gate, 2026-09-10). Motivation
        (scratch/_regime_bleed.py + _coin_vs_btc.py): the 09-05/06/07 bleed
        (−$106.81 = 99% of the 30d loss) hit on the quietest broad tape of
        the month — BTC trail24h vol 0.76–1.37% vs a ~2.0% median — where a
        100%-long 5x book became a coin flip. Thresholds from
        scratch/_quiet_tape_sweep.py (n=516); the corrected-criterion replay
        (scratch/_quiet_tape_replay_merge.py, 2026-09-11) picked 1.5/2.0 as
        the best ELIGIBLE cell (Δ +74.62, blocked cohort −$74.62, all three
        sub-windows ≤ 0) over the max-Δ live cell 2.5/2.0 (Δ +130.50 but
        mid-window +$3.62 → not robust).

      `alt` — the alt-basket proxy (2026-09-11): an equal-weight index of
        the top-N main-dex alts by 24h volume (BTC excluded, vol-floored) —
        the tape the bot actually trades, which on a quiet-BTC day can be
        loud (2026-09-11: BTC vol 1.74% / drift −1.9% = quiet, while the
        basket read 4.2% / −6.6% = active). Thresholds 4.5/2.0 from
        scratch/_quiet_tape_alt_sweep_corrected.py (same 516 pairs / 3
        sub-windows as the BTC sweep, corrected sub-window criterion):
        vol<4.5 is the conservative vol row with a net-negative blocked
        cohort; 4.5/2.0 is the tightest drift cell on that row (n=50,
        blocked cohort −$52.20, avg win +$1.04 vs avg loss −$3.48).

    Config shapes (both accepted, hot-reloaded):
      flat (legacy, BTC-only):  {"enabled":…, "shadow_mode":…, "vol_pct":…, "drift_pct":…}
      multi-variant:           {"btc": {…}, "alt": {…}, "merge": "and"|"or"}
                                — per-variant enabled/shadow_mode/thresholds

    Merge semantics (`merge`, default "or"):
      `or`  — BLOCK iff any LIVE (shadow_mode false) variant reads quiet.
              The original (2026-09-10/11) merge.
      `and` — BLOCK iff ALL AVAILABLE reads are quiet (a data gap = that
              variant has no opinion: it can neither block nor release the
              other variant's quiet verdict — BTC quiet + ALT gap still
              blocks, so a broken alt feed cannot silently revert to
              BTC-alone protection). Owner call 2026-09-11: AND ends the
              tape-wide stalemate (any single quiet read used to veto the
              whole tape) at the cost of releasing the BTC-quiet/ALT-loud
              cohort; the released-cohort P/L accrues out-of-sample via the
              `[gate][ACC]` line before the merge choice is confirmed.
    Shadow variants never block under either merge — they carry
    `shadow_would_block` + `shadow_reasons` (one `quiet_tape[<name>]`
    reason per firing shadow variant), which the executor logs loudly.
    A data gap on ANY variant is a no-opinion pass for that variant; a gap
    can never block a trade.

    Accrual instrumentation (2026-09-11): the result ALWAYS carries
    `variants` — per enabled variant: `would_block` (raw verdict), `live`,
    `reads` {vol, drift} (null on data gap), plus `merge` and
    `released_by_merge` (AND merge passed while ≥1 LIVE variant would have
    blocked alone — the OR-vs-AND counterfactual join key, logged by the
    executor as `[gate][ACC]`). These ride in `gate_results` → every
    `Trade result:` line (blocked AND executed), so the ledger join gets
    both the verdict and the raw readings per decision.
    """
    cfg = gate_cfg or {}
    if "btc" in cfg or "alt" in cfg:
        variants = {"btc": cfg.get("btc") or {}, "alt": cfg.get("alt") or {}}
        merge = str(cfg.get("merge", "or") or "or").lower()
    else:
        # Legacy flat shape → the BTC variant only (OR merge is vacuous
        # with one variant).
        variants = {"btc": cfg, "alt": {}}
        merge = "or"
    if merge not in ("and", "or"):
        merge = "or"
    if not any(bool(v.get("enabled", False)) for v in variants.values()):
        return {"pass": True}
    from hermes_trader.agents.market_regime import (
        alt_basket_tape_activity,
        btc_tape_activity,
    )
    # The alt basket respects the operator's coin_blocklist (same list the
    # coin_filter gate applies) so a blocked name can't skew the tape read.
    try:
        _blocklist = tuple(coin_blocklist or ())
    except Exception:
        _blocklist = ()
    fetchers = {
        "btc": (lambda: btc_tape_activity(), "BTC"),
        "alt": (lambda: alt_basket_tape_activity(blocklist=_blocklist), "alt-basket"),
    }
    evaluated = {}
    gaps = []
    for name in ("btc", "alt"):
        vcfg = variants.get(name) or {}
        fetch, label = fetchers[name]
        r = _quiet_tape_variant(name, label, vcfg, fetch)
        if r is not None:
            evaluated[name] = r
        elif (bool(vcfg.get("enabled", False))
              and float(vcfg.get("vol_pct", 2.5) or 0.0) > 0
              and float(vcfg.get("drift_pct", 2.0) or 0.0) > 0):
            # Enabled with sane thresholds but no tape read (data gap):
            # no opinion (a gap can never block a trade) — but it still rides
            # along in `variants` with reads=None so the gap is visible in
            # the Trade result JSON. (Disabled / non-positive thresholds are
            # inert, not gaps — they don't ride along.)
            gaps.append(name)
    if not evaluated and not gaps:
        return {"pass": True}

    if merge == "and":
        # All AVAILABLE LIVE reads must be quiet (shadow variants never
        # merge — they only accrue). A missing live read (gap/disabled) is
        # no opinion — it cannot block, and it cannot release the other
        # variant's quiet verdict (BTC quiet + ALT gap still blocks, so a
        # broken alt feed cannot silently revert to BTC-alone protection).
        live_eval = [r for r in evaluated.values() if r["live"]]
        blocked = bool(live_eval) and all(r["would_block"] for r in live_eval)
    else:  # "or"
        blocked = any(r["would_block"] and r["live"] for r in evaluated.values())
    _blocked_pre_momentum = blocked

    # ── Momentum-release clause (2026-10-06, WATCHLIST §B.17) ─────────
    # The rip accrual (scratch/_quiet_tape_rip_accrual.py re-run 2026-10-06:
    # 111 blocks, 32 sole-blocks, 16 episodes, 13 ripped) showed the gate's
    # blind spot: every ripped episode sat on a coin ALREADY moving in the
    # LLM's called direction (side-aligned trail24h drift +12…+19%, coin
    # vol 7–10%) while the BTC/alt tape read quiet. The clause releases a
    # quiet_tape block when the COIN's own trail24h read is loud in the
    # called direction: side-aligned |drift| >= `aligned_drift_pct` OR
    # coin vol >= `coin_vol_pct` (in-sample sweep: A=12/V=8 catches 11/13
    # rips at the cost of 3 saves; n=16 is thin, so SHADOW-FIRST — the
    # clause logs WOULD-HAVE-RELEASED accruals until ~15 more sole-block
    # episodes price it out-of-sample).
    # Config: `momentum_release: {enabled, shadow_mode, aligned_drift_pct,
    # coin_vol_pct}` under quiet_tape_gate (either config shape). Absent or
    # disabled = clause inert (byte-identical legacy behaviour). A coin-tape
    # data gap is no opinion — it can never release a block.
    momentum = None
    mcfg = cfg.get("momentum_release") or {}
    if blocked and bool(mcfg.get("enabled", False)):
        from hermes_trader.agents.market_regime import coin_tape_activity
        _A = float(mcfg.get("aligned_drift_pct", 12.0) or 0.0)
        _V = float(mcfg.get("coin_vol_pct", 8.0) or 0.0)
        _ct = coin_tape_activity(ctx.coin)
        if _ct is not None and _A > 0 and _V > 0:
            # side-aligned drift: long wants drift >= +A, short <= -A
            _ad = _ct["drift"] if ctx.trade_side == "long" else -_ct["drift"]
            _fires = _ad >= _A or _ct["vol"] >= _V
            _live = not bool(mcfg.get("shadow_mode", True))
            momentum = {
                "fires": _fires,
                "live": _live,
                "reads": {"vol": round(float(_ct["vol"]), 4),
                          "drift": round(float(_ct["drift"]), 4),
                          "aligned_drift": round(float(_ad), 4)},
                "thresholds": {"aligned_drift_pct": _A, "coin_vol_pct": _V},
            }
            if _fires:
                momentum["reason"] = (
                    f"quiet_tape_momentum (coin {ctx.coin} trail24h "
                    f"aligned drift {_ad:+.2f}% vs bar {_A:.2f}% OR coin vol "
                    f"{_ct['vol']:.2f}% vs bar {_V:.2f}% — coin is loud in "
                    f"the called direction while the broad tape reads quiet)")
                if _live:
                    blocked = False  # release the entry

    shadow_fired = [r for r in evaluated.values() if r["would_block"] and not r["live"]]
    live_fired = [r for r in evaluated.values() if r["would_block"] and r["live"]]
    # OR-vs-AND counterfactual: the entry passes (or is blocked elsewhere)
    # while ≥1 LIVE variant would have blocked alone. Under OR this is the
    # same set as `live_fired` minus the blocked case; under AND it is the
    # released cohort. Always computed — cheap, and it is the join key.
    # NOTE: computed from the PRE-momentum-release verdict (the momentum
    # clause has its own `momentum` accrual key; the two must not conflate).
    released_by_merge = (not _blocked_pre_momentum) and bool(live_fired)

    reason = " ; ".join(r["reason"] for r in evaluated.values() if r["would_block"])
    out: Dict[str, Any] = {"pass": not blocked}
    if reason:
        out["reason"] = reason
    if shadow_fired:
        out["shadow_would_block"] = True
        out["shadow_reasons"] = [r["reason"] for r in shadow_fired]
    out["variants"] = {
        name: {
            "would_block": r["would_block"],
            "live": r["live"],
            "reads": r["reads"],
        }
        for name, r in evaluated.items()
    }
    for name in gaps:
        vcfg = variants.get(name) or {}
        out["variants"][name] = {
            "would_block": False,
            "live": not bool(vcfg.get("shadow_mode", True)),
            "reads": None,  # data gap — no opinion
        }
    out["merge"] = merge
    if momentum is not None:
        # Momentum-release accrual key (rides gate_results → Trade result
        # JSON; the executor logs `quiet_tape_momentum WOULD HAVE RELEASED`
        # when fires && shadow). `blocked_pre` marks the pre-clause verdict
        # so the join can tell a shadow clause from a live release.
        momentum["blocked_pre"] = _blocked_pre_momentum
        out["momentum"] = momentum
    if released_by_merge:
        out["released_by_merge"] = True
        out["released_reasons"] = [r["reason"] for r in live_fired]
    return out


def _apply_lane_gate_policy(ctx: GateContext, effective_config: Dict[str, Any],
                            results: Dict[str, Any]) -> Dict[str, Any]:
    """Lane-scoped gate allow/disallow.

    Config `lane_gate_policy`: {lane_key: {gate_name: bool}}. The lane_key
    matches the admission identity the lane already carries on GateContext:
    `ctx.cohort_tag` (e.g. "aligned_short_live"), its synthesized compound
    "<primary_model>/<cohort_tag>" (e.g. "mechanical/aligned_short_live"), or
    `ctx.entry_class` (e.g. "late_chase"). Value false = DISALLOW that
    execute-stage gate for admits that came through that lane: a FAIL verdict
    is overridden to a pass with via="lane_gate_policy" and a loud
    `[gate][LANE-EXEMPT]` WARNING so the exempted cohort stays greppable for
    counterfactual review (same accrual discipline as every other clause).
    The released result CARRIES the original verdict's annotation keys
    (regime/funding/counter_trend/divergence) at top level — live consumers
    (divergent_sizing_shadow — LIVE-enabled; C.16 Trade-result annotations)
    read them there; replacing the dict wholesale blinded them for exactly
    the released cohort (independent review 2026-11-24). A gate_name that is
    not among the evaluated results (config typo) emits a loud
    `[gate][LANE-POLICY]` warning instead of failing silently. true =
    explicitly allowed (gate on, the default). Anything malformed (non-bool
    value, junk lane block) fails SAFE: the gate stays on.

    Rationale (owner decision 2026-11-24, board t_42e148eb): the counter-trend
    gate re-reads BTC's 100x1h EMA trend at execute time and overrode the
    aligned-short lane's own tape adjudication (fast arm net6h) on a strictly
    staler window — for the mechanical cohort conf is 0.00 by construction and
    the composite escape is closed (C.6), so the gate was a hard wall, not a
    bar: 0 conversions since lane re-arm. Counterfactual on the class
    (scratch/_42e148eb_regime_wall_cf.py, gate-read replica): 17 wall-blocked
    admits, the only two that clear the short-liquidity floor (ZEC/LIT 11-23)
    were blocked by this gate ALONE and are green. The short-liquidity floor
    stays ON for every lane (owner: "the liquidity floor is fine").
    UPDATE 2026-11-25: the floor VALUE became lane-overridable via
    `lane_min_short_volume_usd` ($2M for this cohort, owner call) — the gate
    itself still runs everywhere; nothing about this policy mechanism changed.
    """
    try:
        policy = effective_config.get("lane_gate_policy") or {}
        if not isinstance(policy, dict):
            return results
        pol_norm = {str(k).strip().lower(): v for k, v in policy.items()
                    if isinstance(v, dict)}
        policy = pol_norm
        # Floor-vs-policy scope (t_fb899217): the clause cohort identity is NOT
        # usable here — see `_lane_identity_keys(include_clause=...)`.
        lane_keys = _lane_identity_keys(ctx, include_clause=False)
        for lane in lane_keys:
            lane_pol = policy.get(lane)
            if not isinstance(lane_pol, dict):
                continue
            for gate_name, allowed in lane_pol.items():
                if allowed is not False:
                    continue  # true/unknown = gate stays on (fail-safe)
                # Tape-age SHORT quality bar is a global entry filter, not a
                # lane-scoped gate: generic lane_gate_policy must not release
                # it (reviewer adversarial probe 2026-12-18; owner ruling
                # 2026-12-17/18). Policy entry has NO effect; gate stays ON.
                if gate_name == "tape_age":
                    logger.warning(
                        f"[gate][LANE-POLICY] lane={lane} gate=tape_age: "
                        "global SHORT quality bar is not lane-exemptable — "
                        "policy entry has NO effect")
                    continue
                prior = results.get(gate_name)
                if prior is None:
                    logger.warning(
                        f"[gate][LANE-POLICY] lane={lane} gate={gate_name}: NOT "
                        "an evaluated gate name — policy entry has NO effect "
                        "(typo? names are the eval_all_gates result keys)")
                    continue
                if not isinstance(prior, dict) or prior.get("pass"):
                    continue
                logger.warning(
                    f"[gate][LANE-EXEMPT] {ctx.coin} {ctx.trade_side.upper()}: "
                    f"gate={gate_name} DISALLOWED for lane={lane} — releasing. "
                    f"prior verdict: {prior.get('reason', gate_name)}")
                # Carry the prior verdict's annotation keys (regime/funding/
                # counter_trend/divergence/...) at TOP LEVEL: live consumers —
                # divergent_sizing_shadow (executor, LIVE-enabled) and the
                # C.16 Trade-result annotations — read results[gate] there.
                # Wholesale replacement blinded them for released lane entries
                # (independent review 2026-11-24).
                results[gate_name] = {**prior, "pass": True,
                                      "via": "lane_gate_policy",
                                      "lane_exempt": lane, "gate": gate_name,
                                      "prior": prior}
    except Exception:
        # Fail-safe direction (gates stay ON), but NEVER silent: a swallowed
        # raise mid-loop can leave a partially-applied policy — log it.
        logger.warning("[gate][LANE-POLICY] lane_gate_policy apply raised; "
                       "partial application possible (unapplied entries leave "
                       "their gates ON)", exc_info=True)
    return results


def _prepare_state_admission_snapshot(
        ctx: GateContext, config: Dict[str, Any]) -> None:
    """Stage only the state-clause inputs that its pure evaluation can reach.

    This runs AFTER the actual confidence/cohort decision.  In particular, an
    inert clause must not turn a missing tape/history/quality snapshot into a
    probe error, and a LONG must never read short-only quality or history.
    The resulting analysis is consumed by ``_state_conf_admission``; that
    function remains the single place that computes the verdict and slot budget.
    """
    ctx._state_admission_snapshot_skip = None
    ctx._state_admission_snapshot_analysis = None
    profile_snapshot = getattr(ctx, "decision_profile_snapshot", None)
    if not isinstance(profile_snapshot, dict):
        return
    model = str(getattr(ctx, "primary_model", "") or "").strip()
    if not model:
        return
    primary_profile = profile_snapshot.get("primary_profile", {}) or {}
    clause = primary_profile.get("state_admission")
    if not isinstance(clause, dict):
        return

    side = str(getattr(ctx, "trade_side", "") or "").lower()
    allow_shorts = bool((config.get("runner_entry_gate") or {}).get(
        "allow_shorts", False))
    base = {
        "coin": getattr(ctx, "coin", "") or "",
        "side": side,
        "confidence": getattr(ctx, "confidence", None),
        "daily_move_pct": getattr(ctx, "daily_move_pct", None),
        "daily_mover_fired": bool(getattr(ctx, "daily_mover_fired", False)),
    }
    # Confidence is required snapshot context, not a legacy zero fallback.
    _state_admission_snapshot_input(base.get("confidence"), "confidence")

    def _shadow_for(sub_block=None):
        sub = sub_block if isinstance(sub_block, dict) else {}
        return _as_shadow(sub.get("shadow", clause.get("shadow", True)))

    def _pure(analysis: Dict[str, Any], clause_cfg: Dict[str, Any]):
        try:
            return state_admission(
                analysis, clause_cfg, allow_shorts, strict_snapshot=True)
        except (TypeError, ValueError, OverflowError):
            sub = clause_cfg.get(side) if isinstance(clause_cfg.get(side), dict) else {}
            return False, "malformed clause values (inert)", _shadow_for(sub)

    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError as _SnapshotOnlyMarketError,
    )

    def _skip_dry() -> bool:
        # A sentinel drift lets the pure helper produce its normal labelled
        # inert/malformed reason without touching the market snapshot.
        dry = dict(base)
        dry["btc_drift_24h"] = 0.0
        try:
            admit, why, shadow = _pure(dry, clause)
        except _SnapshotOnlyMarketError:
            # Keep the legacy inert skip only for strings that the old float
            # coercion could not parse.  Other strict failures must propagate.
            side_sub = (clause.get(side)
                        if isinstance(clause.get(side), dict) else {})
            raw_min = side_sub.get("min_conf")
            if not isinstance(raw_min, str):
                raise
            try:
                float(raw_min)
            except (TypeError, ValueError, OverflowError):
                ctx._state_admission_snapshot_skip = (
                    "malformed clause values (inert)", _shadow_for(side_sub))
                return True
            raise
        if not admit:
            ctx._state_admission_snapshot_skip = (why, shadow)
            return True
        return False

    sub = clause.get(side) if isinstance(clause.get(side), dict) else None
    if side not in ("long", "short") or not isinstance(sub, dict):
        _skip_dry()
        return
    if side == "short" and not allow_shorts:
        _skip_dry()
        return
    if side == "long" and base["daily_mover_fired"]:
        _skip_dry()
        return

    # Mirror the pure helper's early exits before doing any tape read.  The
    # sentinel dry run also handles malformed confidence/floor values with the
    # same no-opinion result as the ordinary path.
    try:
        raw_min = sub.get("min_conf", 0.0) or 0.0
        clause_min = max(0.0, float(raw_min))
        confidence = float(base["confidence"] or 0)
    except (TypeError, ValueError, OverflowError):
        _skip_dry()
        return
    if confidence < clause_min:
        _skip_dry()
        return
    required_keys = ("btc24_max_pct",) if side == "long" else (
        "btc24_min_pct", "btc24_max_pct")
    for key in required_keys:
        raw = sub.get(key)
        if raw is None:
            _skip_dry()
            return
        try:
            # Keep the pure helper's float semantics for bool/non-finite
            # values.  Only an actually unparseable bound is an early inert
            # exit; bool/non-finite values must reach the final pure evaluation.
            float(raw)
        except (TypeError, ValueError, OverflowError):
            _skip_dry()
            return

    from hermes_trader.agents import market_regime
    tape = market_regime.btc_tape_activity()

    _sa = dict(base)
    # Validate raw producer values before any legacy float coercion.  A present
    # boolean/malformed/non-finite value is an error, not a missing-data gap;
    # an actually absent leg remains None for the clause's documented inert
    # recovery behavior.
    raw_drift = tape.get("drift") if isinstance(tape, dict) else None
    _sa["btc_drift_24h"] = (
        _state_admission_snapshot_input(raw_drift, "btc_drift_24h")
        if raw_drift is not None else None)
    raw_net6h = tape.get("net6h") if isinstance(tape, dict) else None
    _sa["btc_net_6h"] = (
        _state_admission_snapshot_input(raw_net6h, "btc_net_6h")
        if raw_net6h is not None else None)
    if side == "long":
        # LONG has no quality/history consumers in the pure clause.
        ctx._state_admission_snapshot_analysis = _sa
        return

    def _variant(*, remove_quality: bool = False,
                 remove_tape_state: bool = False,
                 remove_disarm: bool = False) -> Dict[str, Any]:
        out = dict(clause)
        sub_out = dict(sub)
        if remove_quality:
            sub_out.pop("quality", None)
        if remove_tape_state:
            sub_out.pop("tape_state", None)
        if remove_disarm and isinstance(sub_out.get("tape_state"), dict):
            tape_cfg = dict(sub_out["tape_state"])
            tape_cfg.pop("disarm_cf", None)
            sub_out["tape_state"] = tape_cfg
        out["short"] = sub_out
        return out

    if isinstance(sub.get("tape_state"), dict):
        # Band membership precedes the tape-state stamp/arm in the pure
        # helper.  Check it without recovery or quality so an out-of-band
        # refusal cannot cause a history read.
        band_clause = _variant(remove_quality=True, remove_tape_state=True)
        band_clause["short"].pop("net6h_recovery_max_pct", None)
        band_admit, why, shadow = _pure(_sa, band_clause)
        if not band_admit:
            ctx._state_admission_snapshot_skip = (why, shadow)
            return

    tape_cfg = sub.get("tape_state")
    require_arm = bool(isinstance(tape_cfg, dict)
                       and tape_cfg.get("require_arm", False))
    if isinstance(tape_cfg, dict):
        # The pure helper renders the stamp before evaluating arm/recovery.
        # Preserve that annotation.  Missing/stale log-only gaps use the
        # non-recording optional reader; a fresh raw value is retained unchanged
        # so strict state_admission validates it and its derived arithmetic
        # before stamping instead of silently converting it to no-history.
        from hermes_trader.client.hl_client import (
            SnapshotOnlyMarketError, _candle_read_only, _snapshot_cached_optional,
        )
        try:
            if require_arm or not _candle_read_only():
                history = market_regime.btc_tape_history()
            else:
                # Missing/stale annotation remains fail-open.  Fresh values
                # are returned unchanged for strict admission validation.
                history = _snapshot_cached_optional(
                    "tape_hist_cache", market_regime._TAPE_HIST_TTL_S,
                    "BTC tape-history snapshot")
        except SnapshotOnlyMarketError:
            if require_arm:
                raise
            history = None
        if require_arm and not history:
            raise SnapshotOnlyMarketError(
                "required BTC tape-history snapshot is missing")
        _sa["btc_history_1h"] = history

    # Evaluate arm and recovery in the pure helper's order, with quality
    # removed.  A refusal here means no quality input is reachable; retaining
    # tape_state/disarm_cf also preserves the intended disarm accrual logs.
    prior_admit, why, shadow = _pure(
        _sa, _variant(remove_quality=True))
    if not prior_admit:
        ctx._state_admission_snapshot_skip = (why, shadow)
        return

    quality = sub.get("quality")
    quality_legs = (
        ("max_expert_spread_pct", "expert", "expert_spread_pct"),
        ("max_chronos_tail_pct", "chronos", "chronos_tail_pct"),
        ("max_tirex_median_pct", "tirex", "tirex_median_pct"),
    )
    selected_quality = []
    if isinstance(quality, dict):
        selected_quality = [leg for leg in quality_legs
                            if quality.get(leg[0]) is not None]

    if selected_quality:
        signal_snapshot = getattr(ctx, "decision_signal_snapshot", None)
        if not isinstance(signal_snapshot, dict):
            raise ValueError("state-quality requires a decision signal snapshot")
        out = dict(_sa)
        out["_decision_signal_snapshot"] = signal_snapshot
        out["_require_decision_signal_snapshot"] = True
        for limit_key, signal_key, output_key in selected_quality:
            try:
                # Staging conversion only decides whether to read the next
                # leg.  An unparseable limit remains an inert clause skip;
                # final strict evaluation validates the raw limit and rejects
                # boolean/non-finite values instead of retaining float coercion.
                float(quality[limit_key])
            except (TypeError, ValueError, OverflowError):
                ctx._state_admission_snapshot_skip = (
                    "malformed clause values (inert)", _shadow_for(sub))
                return
            if signal_key == "expert":
                from hermes_trader.agents.expert_select import peek_expert_select
                getter = lambda c, _side: peek_expert_select(c)
            elif signal_key == "chronos":
                from hermes_trader.agents.chronos_signal import get_chronos_signal_sync
                getter = get_chronos_signal_sync
            else:
                from hermes_trader.agents.tirex_signal import get_tirex_signal_sync
                getter = get_tirex_signal_sync
            sig, signal_error = _decision_signal_read(
                signal_snapshot, signal_key, getter, ctx.coin, side,
                allow_read=False,
                enabled=_decision_signal_family_enabled(config, signal_key))
            if signal_error:
                raise ValueError(signal_error)
            value = None
            if sig is not None and getattr(sig, "error", None) is None:
                if signal_key == "expert":
                    spread = getattr(sig, "spread_pct", None)
                    if spread is not None:
                        value = _state_admission_snapshot_input(
                            spread, "expert_spread_pct")
                elif signal_key == "chronos":
                    from hermes_trader.client.hl_client import SnapshotOnlyMarketError
                    # Only an absent block gets the legacy default.  A present
                    # falsy scalar/container is malformed, not an empty dict.
                    tail_cfg = config.get("chronos_tail_trigger_gate", {})
                    if not isinstance(tail_cfg, dict):
                        raise SnapshotOnlyMarketError(
                            "state-admission chronos window config is malformed")
                    if "window_steps" not in tail_cfg:
                        steps = 6
                    else:
                        # Strict mode distinguishes an absent default from a
                        # present null/malformed value.
                        steps = _state_admission_snapshot_integer(
                            tail_cfg["window_steps"],
                            "chronos_tail_trigger_gate.window_steps")
                        if steps < 1:
                            raise SnapshotOnlyMarketError(
                                "state-admission chronos window_steps is invalid")
                    path = getattr(sig, "q90_path_pct", None)
                    if path is not None:
                        if not isinstance(path, (list, tuple)):
                            raise SnapshotOnlyMarketError(
                                "state-admission chronos_tail_pct snapshot must be "
                                "a list or tuple of numbers")
                        # Validate every present producer item, including items
                        # outside the evaluated window; only the maximum uses
                        # the configured prefix.
                        path_values = [
                            _state_admission_snapshot_input(
                                item, "chronos_tail_pct")
                            for item in path
                        ]
                    else:
                        path_values = []
                    if path_values and len(path_values) >= steps:
                        value = _state_admission_snapshot_tenth(
                            max(path_values[:steps]), "chronos_tail_pct")
                else:
                    median = getattr(sig, "median_pct", None)
                    if median is not None:
                        value = _state_admission_snapshot_tenth(
                            _state_admission_snapshot_input(
                                median, "tirex_median_pct"), "tirex_median_pct")
            if value is None:
                # The pure helper stops at this missing leg; later legs are
                # unreachable and must not be fanned out eagerly.
                ctx._state_admission_snapshot_analysis = out
                return
            out[output_key] = value
            try:
                # Match the pure loop's conversion/comparison before reading
                # the next leg.  A veto or malformed current leg ends staging.
                if float(value) > float(quality[limit_key]):
                    ctx._state_admission_snapshot_analysis = out
                    return
            except (TypeError, ValueError, OverflowError):
                ctx._state_admission_snapshot_analysis = out
                return
        _sa = out

    ctx._state_admission_snapshot_analysis = _sa


def _preflight_snapshot_market(
        ctx: GateContext, config: Dict[str, Any]) -> None:
    """Validate nested market inputs before evaluating any gate.

    The probe scope has already copied the live caches.  These reads therefore
    only inspect that copy; a miss raises instead of starting a fetch or
    silently converting missing verdict inputs into a no-opinion pass.
    """
    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError, _candle_read_only, fetch_hl_candles,
    )
    if not _candle_read_only():
        raise SnapshotOnlyMarketError(
            "nested market evaluation requires an active snapshot scope")

    from hermes_trader.agents import hyperfeed, market_regime

    # market_regime_gate always consumes these three reads.  Preflight them
    # before confidence/liquidity/other gates so a cold cache cannot produce a
    # partially evaluated but apparently complete verdict.
    market_regime.detect_regime(ctx.coin)
    market_regime.regime_divergence(ctx.coin)
    hyperfeed.market_get_funding_regime()

    # Quiet-tape variants fetch only the variants enabled by the resolved
    # config.  The conditional coin-tape release remains guarded by the same
    # snapshot readers if it becomes reachable after a quiet verdict.
    quiet_cfg = config.get("quiet_tape_gate") or {}
    if not isinstance(quiet_cfg, dict):
        raise SnapshotOnlyMarketError("quiet_tape_gate snapshot is invalid")
    if "btc" in quiet_cfg or "alt" in quiet_cfg:
        variants = {
            "btc": quiet_cfg.get("btc") or {},
            "alt": quiet_cfg.get("alt") or {},
        }
    else:
        variants = {"btc": quiet_cfg, "alt": {}}
    try:
        # Match quiet_tape_gate's normalization exactly.  A malformed
        # non-iterable blocklist is an empty blocklist there, not a preflight
        # error.
        blocklist = tuple(_cfg(config, "coin_blocklist", []) or ())
    except Exception:
        blocklist = ()
    for name, variant in variants.items():
        if not isinstance(variant, dict):
            raise SnapshotOnlyMarketError(
                f"quiet_tape_{name} snapshot is invalid")
        if not bool(variant.get("enabled", False)):
            continue
        if name == "btc":
            market_regime.btc_tape_activity()
        elif name == "alt":
            market_regime.alt_basket_tape_activity(blocklist=blocklist)

    # Mild-tape veto has an explicit armed side and requires both tape keys.
    mild_cfg = config.get("mild_tape_long_veto_gate") or {}
    if isinstance(mild_cfg, dict) and str(
            mild_cfg.get("mode", "off")).strip().lower() in ("shadow", "live"):
        if (str(ctx.trade_side).lower() == "long"
                and mild_cfg.get("btc24_min_pct") is not None
                and mild_cfg.get("btc24_max_pct") is not None):
            try:
                # The gate parses both thresholds before its tape read and is
                # inert on malformed values.
                float(mild_cfg.get("btc24_min_pct"))
                float(mild_cfg.get("btc24_max_pct"))
            except (TypeError, ValueError, OverflowError):
                pass
            else:
                market_regime.btc_tape_activity()

    # Band candles are required only when both the gate and its trigger are
    # enabled.  An absent band_snapback key is deliberately not an error: it is
    # the legacy disabled/no-opinion configuration.
    band_cfg = config.get("band_counter_breach_gate") or {}
    if not isinstance(band_cfg, dict):
        raise SnapshotOnlyMarketError("band gate snapshot is invalid")
    if bool(band_cfg.get("enabled", False)):
        resolved = _resolve_band_params(ctx, band_cfg, config, True)
        if resolved is not None:
            bs, interval, span, drift_ref, umbrella_shadow = resolved
            candles = fetch_hl_candles(
                ctx.coin, interval=interval, count=span + drift_ref + 4)
            release = band_cfg.get("drift_confirmed_release") or {}
            if not isinstance(release, dict):
                raise SnapshotOnlyMarketError(
                    "drift-confirmed release snapshot is invalid")
            if (bool(release.get("enabled", False))
                    and not (bool(band_cfg.get("shadow_mode", True))
                             or umbrella_shadow)):
                # Compute the pure band shape first.  A configured release is
                # not a required 5m read when the drift/breach branch cannot
                # reach _fresh_5m_extreme.
                from hermes_trader.indicators.triggers import band_state
                try:
                    st = band_state(
                        candles, band_span=span,
                        max_drift_pct=float(bs.get("max_drift_pct", 1.5)),
                        ma_type=str(bs.get("ma_type", "ema")),
                        drift_ref=drift_ref,
                    )
                except Exception as exc:
                    raise SnapshotOnlyMarketError(
                        f"band state snapshot unavailable: {exc}") from exc
                if st is None:
                    raise SnapshotOnlyMarketError(
                        "band state snapshot is unavailable")
                try:
                    min_drift = float(release.get("min_drift_pct", 2.5))
                except (TypeError, ValueError):
                    min_drift = 2.5
                min_breach = float(band_cfg.get("min_breach_pct", 1.0) or 1.0)
                direction_match = (
                    (st.get("direction") == "DOWN" and ctx.trade_side == "long")
                    or (st.get("direction") == "UP" and ctx.trade_side == "short"))
                if (st.get("trending") and direction_match
                        and st.get("breach_opposite_pct") is not None
                        and float(st["breach_opposite_pct"]) >= min_breach
                        and float(st.get("drift_pct", 0.0)) >= min_drift):
                    try:
                        lookback = int(release.get("pop_lookback_5m", 48))
                    except (TypeError, ValueError):
                        lookback = 48
                    fetch_hl_candles(
                        ctx.coin, interval="5m", count=lookback + 2)

    # Tape-age has a decision-local handoff rather than a fresh reader.  If an
    # armed SHORT gate needs an opinion, an unread or cached gap is incomplete.
    tape_cfg = config.get("tape_age_gate")
    if (isinstance(tape_cfg, dict)
            and str(ctx.trade_side).lower() == "short"
            and str(tape_cfg.get("mode", "off")).strip().lower()
            in ("shadow", "live")):
        raw = tape_cfg.get("min_tape_age_h")
        mode = str(tape_cfg.get("mode", "off")).strip().lower()
        needs_age = mode == "live" and raw is not None
        if mode == "shadow" and raw is not None:
            try:
                value = float(raw)
                needs_age = (
                    not isinstance(raw, bool) and math.isfinite(value)
                    and 0 < value <= TAPE_AGE_MAX_H)
            except (TypeError, ValueError, OverflowError):
                needs_age = False
        if needs_age:
            age = getattr(ctx, "tape_age_h", None)
            try:
                valid_age = (
                    bool(getattr(ctx, "tape_age_h_loaded", False))
                    and not isinstance(age, bool)
                    and age is not None and math.isfinite(float(age)))
            except (TypeError, ValueError, OverflowError):
                valid_age = False
            if not valid_age:
                raise SnapshotOnlyMarketError(
                    "tape-age snapshot is missing or stale")

def eval_all_gates(
    ctx: GateContext,
    config: Optional[Dict[str, Any]] = None,
    last_trade_time: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate all risk gates and collect results."""
    require_snapshot = bool(getattr(ctx, "require_config_snapshot", False))
    profile_snapshot = (getattr(ctx, "decision_profile_snapshot", None)
                        if require_snapshot else None)
    if require_snapshot:
        profile_error = _validate_decision_profile_snapshot(profile_snapshot)
        if profile_error:
            raise ValueError(profile_error)
        if not isinstance(config, dict):
            raise ValueError("nested gate evaluation requires a config snapshot")
        if not isinstance(getattr(ctx, "decision_signal_snapshot", None), dict):
            raise ValueError("nested gate evaluation requires a decision signal snapshot")
        if profile_snapshot.get("_raw_neutral_provenance_required"):
            if config:
                _validate_raw_neutral_provenance(config)
            _require_raw_neutral_provenance(profile_snapshot)
            if config:
                _require_raw_neutral_provenance(config)
        _validate_raw_neutral_provenance(profile_snapshot)
        effective_config = _normalize_strict_nested_confidence_config(
            profile_snapshot["config"])
        _preflight_snapshot_market(ctx, effective_config)
        # Only the explicit nested decision context may use the resolved
        # profile/config snapshot.  Ordinary callers, including config={}, keep
        # the legacy runtime-config fallback and hot profile resolution.
        min_conf = profile_snapshot.get("confidence_floor")
        if min_conf is None:
            raise ValueError("resolved snapshot has no confidence floor")
        _floor_src = profile_snapshot.get("confidence_floor_source", "snapshot")
        try:
            min_conf = float(min_conf)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("resolved snapshot has an invalid confidence floor") from exc
    else:
        from hermes_trader.agents.config import get_config
        runtime_config = get_config()
        effective_config = config or runtime_config
        effective_config = apply_seat_gate_bars(
            effective_config, str(getattr(ctx, "primary_model", "") or ""))
        min_conf, _floor_src = effective_conf_floor(
            effective_config, ctx.trade_side,
            str(getattr(ctx, "primary_model", "") or ""),
            general_key="min_ai_confidence", default_general=0.8)
    # PER-EVAL clause identity (independent audit of t_fb899217, probe P9):
    # `_state_conf_admission` stamps `ctx.clause_tag` when it admits, and
    # `lane_short_floor` / `_apply_lane_gate_policy` read it later in THIS call.
    # Clear any stamp left by an earlier evaluation of the same object so a
    # scoped floor can never ride into a decision the clause did not admit —
    # measured leak: re-evaluating an admitted ctx at conf 0.90 kept the $3M
    # floor. Today unreachable (one GateContext per decision, executor:1561;
    # one eval_all_gates call, executor:1624), but the failure class costs one
    # line to delete.
    ctx.clause_tag = None
    results = {}
    # Regime-aware confidence floor: a WITH-TREND (aligned) trade — long in an up
    # regime, SHORT in a DOWN regime — gets a lower bar (`aligned_min_conf`) than
    # the default `min_ai_confidence`. The 0.78 default was calibrated on the
    # LONG-side 0.70-0.80 leak; applying it to aligned shorts made us sit out
    # selloffs (e.g. SOL SHORT 0.72 / -6.3% / $399M blocked). Demand full
    # conviction only to fight the trend (neutral/counter-trend keep the default).
    aligned_min_conf = effective_config.get("aligned_min_conf")
    if require_snapshot and aligned_min_conf is not None:
        aligned_value = parse_confidence_floor(
            aligned_min_conf, allow_zero=True, strict_snapshot=True)
        if aligned_value is None:
            raise ValueError(
                "decision_profile_snapshot_aligned_min_conf_invalid")
        aligned_min_conf = aligned_value
    if aligned_min_conf is not None:
        try:
            from hermes_trader.agents.market_regime import detect_regime
            _rg = detect_regime(ctx.coin)  # cached (TTL); market_regime_gate reuses it
            _aligned = (_rg == "up" and ctx.trade_side == "long") or \
                       (_rg == "down" and ctx.trade_side == "short")
            if _aligned:
                min_conf = min(min_conf, float(aligned_min_conf))
        except Exception:
            from hermes_trader.client.hl_client import _candle_read_only
            if _candle_read_only():
                raise
            pass
    results["confidence"] = _cohort_conf_admission(
        ctx, effective_config, confidence_gate(ctx, min_conf), min_conf)
    # State-admission clause (t_1999904f): same profile clause the runner
    # gate applies — without it the classic gate's identical floor re-blocks
    # every runner-gate admit (live proof 2026-10-17, three INJ LONGs).
    if not results["confidence"].get("pass"):
        results["confidence"] = _state_conf_admission(
            ctx, effective_config, results["confidence"], min_conf)
    results["max_concurrent"] = max_concurrent_positions_gate(ctx, _cfg(effective_config, "max_concurrent", 3))
    results["notional_cap"] = per_trade_notional_cap_gate(ctx, _cfg(effective_config, "max_trade_notional_usd", 300))
    # Equity-relative daily kill + halt timer (see daily_loss_kill_switch).
    _kill_thr = effective_daily_kill_usd(effective_config, ctx.equity)
    _halt_min = 0.0
    if _kill_thr > 0:
        # A read-only probe can attach a detached halt snapshot to its context.
        # Normal GateContext instances do not have this attribute and retain the
        # existing singleton read byte-for-byte.
        _halt_override = getattr(ctx, "daily_halt_remaining_min", None)
        if require_snapshot and _halt_override is not None:
            _halt_min = float(_halt_override)
        else:
            try:
                from hermes_trader.agents import memory as _mem
                _halt_min = _mem.memory.daily_halt_remaining_min()
            except Exception:
                pass
    results["daily_loss"] = daily_loss_kill_switch(ctx, _kill_thr, _halt_min)
    results["daily_giveback"] = daily_giveback_gate(
        ctx,
        float(_cfg(effective_config, "daily_giveback_halt_pct", 0.0) or 0.0),
        float(_cfg(effective_config, "daily_giveback_min_peak_usd", 20.0) or 0.0),
    )
    runner_gate_cfg = effective_config.get("runner_entry_gate") or {}
    results["liquidity"] = market_liquidity_floor(
        ctx,
        float(_cfg(effective_config, "min_market_volume_usd", 5_000_000) or 5_000_000),
        float(_cfg(effective_config, "min_hip3_volume_usd", 500_000) or 500_000),
        gate_config=runner_gate_cfg,
    )
    results["short_liquidity"] = short_liquidity_floor(
        ctx, lane_short_floor(
            ctx, effective_config,
            float(_cfg(effective_config, "min_short_volume_usd", 0) or 0))
    )
    results["coin_filter"] = coin_allowlist_gate(
        ctx,
        _cfg(effective_config, "coin_allowlist", []),
        _cfg(effective_config, "coin_blocklist", []),
    )
    results["no_pyramid"] = opposite_direction_guard(ctx)
    results["cooldown"] = cooldown_gate(ctx, last_trade_time, _cfg(effective_config, "cooldown_min", 60))
    # CA-18 (t_145c382f): the majors cap now covers the SHORT side too, SHADOW
    # by default so the would-block cohort accrues before anything binds. Key
    # ABSENT = inert (byte-identical); only `max_crypto_short_correlated`
    # present arms it and only `max_crypto_short_correlated_shadow: false` makes
    # it block. The numeric parse lives inside correlation_cap (one decision
    # point): the bare int() here used to raise past eval_all_gates — which has
    # no per-gate try — on a malformed/Infinity value.
    results["correlation"] = correlation_cap(
        ctx,
        _cfg(effective_config, "max_crypto_long_correlated", 2),
        max_crypto_short_correlated=_cfg(effective_config, "max_crypto_short_correlated", _CFG_ABSENT),
        short_shadow=_as_shadow(_cfg(effective_config, "max_crypto_short_correlated_shadow", True)),
    )
    results["equity_risk"] = equity_risk_cap(ctx, _cfg(effective_config, "max_total_notional_pct", 1.0))
    results["market_regime"] = market_regime_gate(
        ctx, _cfg(effective_config, "counter_regime_min_conf", 0.7),
        bool(_cfg(effective_config, "block_counter_trend_bypass", False)),
        float(_cfg(effective_config, "crowded_with_min_conf", 0.0) or 0.0),
        no_composite_escape=bool(
            _cfg(effective_config, "counter_regime_no_composite_escape", False)),
        neutral_crowded_with_min_conf=_cfg(
            effective_config, "neutral_crowded_with_min_conf", _CFG_ABSENT),
        neutral_crowded_with_shadow=_cfg(
            effective_config, "neutral_crowded_with_shadow", True),
    )
    results["news"] = news_blackout_gate(ctx)
    # Shadow by default (see gate docstring): structurally passes and logs a
    # would-block until shadow_mode is flipped in .agent-config.json.
    results["chronos_mismatch"] = chronos_mismatch_gate(
        ctx, effective_config.get("chronos_mismatch_gate") or {})
    # Tail-trigger (shape-based) counter-forecast veto. Same warm cache and
    # same elevated-conviction bar as chronos_mismatch, but keys off the
    # ADVERSE quantile PATH (min q10 / max q90 over the first `window_steps`
    # 5m steps) rather than the path-mean scalar. SHADOW until shadow_mode
    # is flipped. Passes when the warm cache has no per-step paths.
    results["chronos_tail_trigger"] = chronos_tail_trigger_gate(
        ctx, effective_config.get("chronos_tail_trigger_gate") or {})
    # Chronos-3 version-tagged tail mirror (separate signal, separate gate). Same
    # shape rule and escape bar as chronos_tail_trigger, but reads the
    # chronos3_q10/q90 paths. SHADOW by default; accrues against the chronos-2
    # and tirex lines on the SAME executed entries. Never aliases the chronos-2
    # gate result.
    results["chronos3_tail_trigger"] = chronos3_tail_trigger_gate(
        ctx, effective_config.get("chronos3_tail_trigger_gate") or {})
    # Chronos-3 version-tagged MISMATCH mirror (separate signal, separate gate).
    # Same rule and escape bar as chronos_mismatch, but reads the chronos3
    # median. Shadow by default; accrues an independent 3.x would-block stream on
    # the SAME executed entries. Never aliases the chronos-2 gate result.
    results["chronos3_mismatch"] = chronos3_mismatch_gate(
        ctx, effective_config.get("chronos3_mismatch_gate") or {})
    # Log-only comparator (plan D4): path-tail vs band-width veto agreement.
    # Structurally cannot block; disabled unless tail_spread_comparator.enabled.
    results["tail_spread_cmp"] = tail_spread_comparator(
        ctx, effective_config.get("tail_spread_comparator") or {})
    # Band counter-trend breach (GRASS shape): disabled by default in the
    # shadow-gate config block below; when enabled it runs in shadow_mode
    # (would-block marker) until the operator promotes it.
    results["band_counter_breach"] = band_counter_breach_gate(
        ctx, effective_config.get("band_counter_breach_gate") or {})
    # Breakout-direction veto (t_1999904f): short-into-breakoutUp /
    # long-into-breakoutDown. mode off/shadow/live; runs BEFORE the runner
    # gate's cohort exemption applies (classic pipeline), so cohort-admitted
    # entries face it too.
    results["breakout_direction"] = breakout_direction_gate(
        ctx, effective_config.get("breakout_direction_gate") or {})
    # Crowded-mover long veto (t_1999904f): LONG on a fired crowded
    # dailyMover flag. mode off/shadow/live; classic-pipeline twin of the
    # runner gate's check (executor) — cohort-admitted longs face it here,
    # bypass-fed entries face it there.
    results["crowded_mover"] = crowded_mover_gate(
        ctx, effective_config.get("crowded_mover_gate") or {})
    # Mild-down-tape LONG veto (B.53, t_5384f2ce): LONG while BTC trail-24h
    # drift in the mild band (mirror of the short tape-keys band). mode
    # off/shadow/live; classic-pipeline twin of the runner gate's check —
    # cohort/state-admitted longs early-return there, so this marker is
    # their only accrual surface at shadow.
    results["mild_tape_long"] = mild_tape_long_veto_gate(
        ctx, effective_config.get("mild_tape_long_veto_gate") or {})
    # Tape-age SHORT quality bar (owner ruling 2026-12-17/18, t_d6f67b77):
    # classic-pipeline twin of the runner-gate check — sidestep-bypass entries
    # skip the runner gate, so this is their only block surface. SHORT-only;
    # LONG entries pass untouched. Conditional registration preserves
    # byte-identity for LONG / absent / mode-off (reviewer finding 2026-12-18):
    # only SHORT + armed (shadow/live) or malformed-present top-level config
    # adds the result key. Absent/off/unknown-mode dicts skip the gate entirely
    # (zero fetches, no key).
    _taage_cfg = effective_config.get("tape_age_gate")
    _taage_armed = (
        isinstance(_taage_cfg, dict)
        and str(_taage_cfg.get("mode", "off")).strip().lower() in ("shadow", "live")
    )
    if str(ctx.trade_side).lower() == "short" and (
        _taage_armed
        or (_taage_cfg is not None and _taage_cfg is not False
            and not isinstance(_taage_cfg, dict))
    ):
        results["tape_age"] = tape_age_gate(ctx, _taage_cfg)
    # Signed over-extension WOULD-VETO accrual (t_f0c07370, 2026-11-20): the
    # seat's conviction RISES with extension and the mirror prices the
    # ext>=10% & conf>0.62 cell at -37.03 BN2, while both prompt fixes failed
    # (-22.71 / -14.86) — so this accrues post-verdict, SHADOW only, with
    # per-decision join vars for the threshold/conf/crowdedness sweeps.
    results["overextension"] = overextension_gate(
        ctx, effective_config.get("overextension_gate") or {})
    # Duelist veto: the A/B duelist's OPPOSITE-SIDE call on the primary's
    # directional entry (re-keyed 2026-09-03 to explicit VETO; the explicit-
    # VETO trigger retired 2026-10-19 with the chat-era VETO verdict —
    # opposite-side only now, and a neutral PASS never objected anyway).
    # Strict veto (no escape by default); shadow
    # until the operator flips shadow_mode to false. Passes when the duelist
    # has no verdict (disabled / failed) or AGREES with the primary — a data
    # gap can never block a trade.
    results["duelist_veto"] = duelist_veto_gate(
        ctx, effective_config.get("duelist_veto_gate") or {})
    # Second-voice ABSTENTION veto (t_848eb1c4): the duelist DECLINED to
    # endorse the entry and was unsure of its own shrug (its conf <= the
    # ceiling), unless the primary's own conviction escapes it. The
    # opposite-side shape above can never fire for this voice (0/72 in both
    # measurement passes), so this is the gate that actually sees it.
    # Shadow as shipped — the marker in gate_results IS the accrual.
    #
    # Seat-keyed ceiling (t_848eb1c4, option B): `max_confidence` is compared
    # against the SECOND voice's own conf, so by the t_623a4dcf bar-ownership
    # rule it belongs in THAT seat's model profile —
    # `gate_bars.abstention_veto_gate.max_confidence`. With a seat-backup
    # (`llm.duelist.fallback`) the answering seat can change mid-run, and a
    # borrowed ceiling silently mis-prices the cohort: measured 2026-11-07 over
    # the live duel log, ceiling 0.55 selects ~40% of qwen3.8-flash-next's
    # non-agreeing answers but ~99% of Spark-X2.6's (44,017 of 44,592 — its
    # abstention conf mass sits at 0.20/0.30/0.35/0.42), which degenerates into
    # the flat PASS-keyed shape that LOST money in the 2026-09-03 headroom
    # replay. ONLY the ceiling travels with the seat: the escape bars compare
    # the PRIMARY's conf (they stay in the config block / the primary seat's
    # profile) and `max_blocks_per_day` is book-wide. A seat profile may also
    # say `max_confidence: null` = "no fitted ceiling for this voice" → the gate
    # fails open with via: "no-seat-bar" instead of borrowing a bar. The result
    # carries `bar_source` ("config-block" / "duelist-seat-profile") so the
    # accrued cohorts are separable by which bar priced them.
    av_cfg = dict(effective_config.get("abstention_veto_gate") or {})
    if ctx.duelist_model:
        if require_snapshot:
            dl_profile = profile_snapshot["duelist_profile"]
        else:
            dl_profile = read_model_profile_for_model(str(ctx.duelist_model)) or {}
        dl_bars = dl_profile.get("gate_bars")
        if isinstance(dl_bars, dict) and isinstance(dl_bars.get("abstention_veto_gate"), dict):
            seat_bars = dl_bars["abstention_veto_gate"]
            if "max_confidence" in seat_bars:
                av_cfg["max_confidence"] = seat_bars["max_confidence"]
                av_cfg["bar_source"] = "duelist-seat-profile"
    results["abstention_veto"] = abstention_veto_gate(ctx, av_cfg)
    # Forecast-agreement tail veto: chronos AND timesfm both adverse. Shadow
    # until shadow_mode is flipped (2026-09-02 sweep: the AND shape is the
    # most split-half-robust veto cell). Passes when either model's paths
    # are missing — a data gap can never block a trade.
    results["forecast_agreement_veto"] = forecast_agreement_veto_gate(
        ctx, effective_config.get("forecast_agreement_veto_gate") or {})
    # TimesFM mirror legs (per-forecaster counterfactuals — timesfm-alone;
    # the AND leg is forecast_agreement_veto above). timesfm_mismatch is
    # shadow by default and shadow-CAPABLE since the 2026-12-13 scan #13 owner
    # ruling: accrual posture by default, armed live via shadow_mode:false in
    # config (image rebuild carries the block branch). timesfm_tail_trigger
    # is shadow-CAPABLE since the 2026-09-17 C.9 promotion: accrual posture by
    # default, armed live via shadow_mode:false in config. enabled controls
    # whether each runs. A data gap (missing median / q-paths) can never flag.
    results["timesfm_mismatch"] = timesfm_mismatch_gate(
        ctx, effective_config.get("timesfm_mismatch_gate") or {})
    results["timesfm_tail_trigger"] = timesfm_tail_trigger_gate(
        ctx, effective_config.get("timesfm_tail_trigger_gate") or {})
    # TiRex tail-trigger mirror (2026-09-17): accrual-first twin of the armed
    # chronos gate — best stop-out AUC of all four forecasters offline, but
    # capture-tied with chronos at the live operating point (see gate
    # docstring), so it shadows until executed-cohort evidence picks either.
    results["tirex_tail_trigger"] = tirex_tail_trigger_gate(
        ctx, effective_config.get("tirex_tail_trigger_gate") or {})
    # Timestral tail-trigger mirror (2026-10-21): accrual-first twin on the
    # newest forecaster — its 5m-crypto-tail skill is unpriced on our tape,
    # so it shadows until executed-cohort would-block counts vs the chronos
    # gate and tirex mirror settle the ranking.
    results["timestral_tail_trigger"] = timestral_tail_trigger_gate(
        ctx, effective_config.get("timestral_tail_trigger_gate") or {})
    # Quiet broad-tape entry gate (2026-09-10, WATCHLIST §B.17): blocks a new
    # entry when BTC's trailing-24h vol AND |drift| are both below the sweep-
    # chosen thresholds (2.5/2.0). The bleed-day broad-tape was the quietest
    # of the month; per-coin variants measured vacuous. Shadow by default —
    # the would-block marker accrues until shadow_mode is flipped. A data gap
    # (btc_tape_activity() → None) can never block a trade.
    results["quiet_tape"] = quiet_tape_gate(
        ctx, effective_config.get("quiet_tape_gate") or {},
        coin_blocklist=_cfg(effective_config, "coin_blocklist", []),
    )
    # Lane-scoped allow/disallow (config `lane_gate_policy`): a lane's admit
    # identity (cohort_tag/entry_class) may DISALLOW specific gates that were
    # built for the LLM-scan population and structurally can't be satisfied by
    # mechanical lane cohorts. Must run AFTER every gate is evaluated and
    # BEFORE the blocked/block_reasons aggregation below.
    results = _apply_lane_gate_policy(ctx, effective_config, results)

    # The nested probe deliberately skips the outer runner gate.  A cohort or
    # confidence admission must not resurrect a SHORT rejected by the runner's
    # side kill-switch.  Represent that kill-switch as a real result so the
    # executor's complete-map/verdict validation remains internally consistent.
    if require_snapshot and str(ctx.trade_side).lower() == "short":
        runner_cfg = effective_config.get("runner_entry_gate") or {}
        if not isinstance(runner_cfg, dict):
            raise ValueError("nested runner gate config snapshot is invalid")
        if not bool(runner_cfg.get("allow_shorts", False)):
            results["runner_entry_gate"] = {
                "pass": False, "reason": "runner_gate_blocked (shorts disabled)",
            }

    # Log-only rescue probes run AFTER the complete gate stack, lane policy,
    # and nested side kill-switch: a marker is valid only when market_regime is
    # the sole remaining blocker.  The helper is fail-open and only adds
    # telemetry; it never changes pass, blocked, block_reasons, or the live
    # counter-regime floor.
    _attach_counter_regime_shadow_admission(ctx, effective_config, results)

    block_reasons = []
    blocked = False
    for key, result in results.items():
        if not result.get("pass"):
            blocked = True
            block_reasons.append(result.get("reason", key))

    return {"results": results, "blocked": blocked, "block_reasons": block_reasons}


def lane_reject_reason(res: Dict[str, Any]) -> str:
    """One-line attribution for the LIVE lane's
    `[aligned-short-lane][LIVE] <coin> maybe_execute -> executed=False reason=<X>`
    (board t_c777983d). maybe_execute rejections come in two shapes:

    - pre-gate refusals carry `reason` (mode_off, ai_veto, cooldown, sizing,
      margin, notional floor, order_failed, no_fill...), and
    - gate blocks (eval_all_gates) carry NO `reason` — they carry `blocked_by`,
      the list of per-gate reason strings (ctx values embedded, e.g.
      "confidence 0.42 < 0.65"), plus the full `gate_results` map.

    Printing only `reason` made every reject of the 9/10 rejected LIVE admits
    in the 11-01..06 live experiment read `reason=-`, so which gate ate the
    cohort was unmeasurable. Pure result-dict decode — never changes gate
    behavior. The executed=False fallbacks are self-describing so a future
    result-shape drift shows up as `unattributed(keys:...)` in the log
    instead of '-'.
    """
    reason = res.get("reason")
    if reason:
        return str(reason)
    # gate_results is the most complete source: key -> {"pass": bool,
    # "reason": str | None}. eval_all_gates appends result.get("reason", key)
    # to blocked_by, so a gate returning an explicit {"pass": False,
    # "reason": None} puts a bare None in the list — naming failing gates
    # from gate_results keeps EVERY blocked gate named even with mixed
    # None/reason entries (independent-review nit, t_c777983d).
    fails = [(k, v.get("reason"))
             for k, v in (res.get("gate_results") or {}).items()
             if isinstance(v, dict) and not v.get("pass", True)]
    if fails:
        return "; ".join(str(r) if r else f"gates:{k}" for k, r in fails)
    parts = [str(r) for r in (res.get("blocked_by") or []) if r]
    if parts:
        return "; ".join(parts)
    if res.get("executed"):
        return "-"  # success line — the reason slot is meaningless
    return "unattributed(keys:" + ",".join(sorted(res)) + ")"


# ── Lane shadow emitter: ALIGNED-SHORT + EARLY-LONG (board t_2e23804b) ─────
# Turn the per-scan probe records perception._aligned_short_probe collected
# into `[aligned-short-lane][SHADOW] WOULD ADMIT` accrual lines — the lane's
# ONLY live trace (no lane code touches entry/exit state; promotion is a
# separate decision, priced by the counterfactual review off these lines).
# Mirrors the quiet_tape SHADOW/ACC pattern: mode-gated at the caller, loud
# warning line, join key = coin + ts.
# SPEC ADDENDUM (review round-1) fields on every line: lane/variant (both
# sides tagged), ema4h_dist + bucket (nearx = the anti band, recorded not
# blocking), struct_flags, btc_tape_drift, anti= tags, and lane_priority
# (mode#rank — slot order across the two lanes is explicit per line; cell
# P/L is book-order-dependent, so the accrual replays books under each mode).
#
# Cadence control: a coin grinding down stays a candidate across MANY scans
# (~90s apart), so an un-filtered emit would print dozens of clones per
# episode. Re-entry cooldown per coin (default 180 min — the same COOLDOWN
# the scratch/_optD2_walk.py cohort walk applies) keeps cadence in the
# plausible 1-8/day range the accrual review assumes.
_as_lane_last_emit: Dict[str, float] = {}

# Whipsaw guard TAGS (t_59ab9009; LIVE admission use landed t_d442381f):
# whip_extreme — BTC 24h drift within this many pp of its own 12h minimum,
# i.e. the tape is making its worst move RIGHT NOW (flash bottom; the 11-09
# 07:05-07:55 cluster, 8x max_loss, had btc24 == its 12h min at entry —
# scratch/_whipsaw_scoping.py catches that cluster at every swept threshold).
# whip_bounce — BTC 1h change at/above this, the V is already underway.
# The SHADOW emit records them in anti= and the LIVE picker annotates
# whip_tags= on admits — BOTH tags are ANNOTATION-ONLY since 2026-11-22
# (bounce skip retired: under the -4.5 ceiling the protected deep cohort
# is unreachable, and in-band the skip measured pure cost, two windows:
# scratch/_bounce_scope_probe_20261122.py; history: blanket skip n=0/22d,
# bounce-only +$80.52/21 pre-ceiling-flip 2026-11-13).
# whip_extreme was ALREADY annotate-only from the t_9b3276ab rescope:
# under the tape gate it is TRUE for 100% of ARMED entries (the gate arms
# while the tape drops and a dropping tape's 24h drift sits at its own
# 12h min) — blocking on it empties the armed book (n=0/22d,
# scratch/_lane_bucket_guard_20261113.py). Both sides read these
# constants through whip_guard_tags() below — tag and any future block
# cannot drift.
_WHIP_EXTREME_PP = 0.10
_WHIP_BOUNCE_PP = 0.50

# Front-clock freshness stamp for the SHADOW emit (t_bd66da2e, 2026-12-03).
# Pricing of the ceiling-blocked deep-drift cohort (drift < btc24_min_pct)
# split by the 5m local-low clock: fresh-front entries (low4h_age_min <= 15)
# measured -$3.45/trade (56% WR, n=94) while stale-front entries (>= 60m)
# measured +$2.52/trade (74% WR, n=38; fit-era only, OOS n=0). The stamp lets
# the next deep-drift episode accrue BOTH cells natively instead of rebuilding
# the clock offline. RECORD-ONLY, rides breadth_tags (like retrace_pp), and a
# missing age degrades to '-'/'n/a' — never a signal, never a block.
_FRONT_FRESH_MIN = 15.0
_FRONT_STALE_MIN = 60.0


def _front_age_tag(tape: Optional[Dict[str, Any]],
                   lane: Optional[str], side: str) -> str:
    """Record-only front-clock tag: 'front_age_m=<n> front=<label>'.

    Scoped to aligned_short SHORT (the lane cohort the ceiling cell prices).
    ``low4h_age_min`` lives on the same tape dict as vol/drift/net6h — no new
    fetch. Missing/None/non-finite age -> 'front_age_m=- front=n/a', never a
    raise and never an opinion; this never changes admission.
    """
    if lane != "aligned_short" or side.upper() != "SHORT" or not tape:
        return ""
    age = _as_finite_float(tape.get("low4h_age_min"))
    if age is None:
        return "front_age_m=- front=n/a"
    lab = ("fresh" if age <= _FRONT_FRESH_MIN
           else "mid" if age <= _FRONT_STALE_MIN else "stale")
    return f"front_age_m={age:.0f} front={lab}"


# ── Solidarity shadow lane tag (board CEILING-SOLIDARITY, t_6c8beaa5) ──────
# SHORTER-TIMELINE label for the multi-day plummet, where both the lane's
# btc24_min_pct depth ceiling and the state_admit [-2,0) band sit outside the
# tape for days: BTC 1h leg <= -0.4%, the candidate's own 1h leg <=
# min(BTC 1h, -0.5%) (coins falling in solidarity), front fresh
# (low4h_age_min <= 15m) and the coin BELOW its 15m VWAP (the bounce has not
# Accrual basis (re-priced 2026-12-06 with the SHIPPED 3-bar HLC3 VWAP — the
# original scratch artifact used a 15-bar OHLC4 (75m) VWAP, so its +2.75%
# figure described the artifact cohort, not this tag's): 1,228 episode-deduped
# / 1,060 priced lane records: current dump (>=2026-12-03) SOLID+FRESH+belowVWAP
# n=41 mean +2.33% WR 90% maxloss 5%; earlier record n=63 mean +0.48% WR 79%.
# The cell is dump-specific (earlier = lane baseline), so it ships SHADOW-ONLY:
# this is a LABEL, no admission path reads it, and LIVE still idles on
# depth_exceeded. Bounce danger unchanged (current dump lane cell: median MFE6
# +6.75% vs realized +1.18%, 83% banked <half). Rollback key
# aligned_short_lane.solidarity_tag=false drops it byte-clean (string 'false'
# honored). Records with none of the three keys at all stay byte-clean (no
# tag); present-but-unreadable reads -> solidarity=n/a, never a raise.
_SOL_BTC1H_MAX = -0.4
_SOL_COIN1H_MAX = -0.5
_SOL_FRESH_MAX_MIN = 15.0
_SOL_VWAP_MAX = 0.0


def _solidarity_tag(cand: Dict[str, Any], tape: Optional[Dict[str, Any]],
                    lane_cfg: Dict[str, Any], lane: Optional[str],
                    side: str) -> str:
    """Record-only shorter-timeline tag for the solidarity shadow lane.

    Scoped to aligned_short SHORT. Returns ''
    for every other lane/side and when the hot rollback key is explicit
    false. The rule is the measured candidate:
      BTC 1h <= -0.4 AND coin 1h <= min(BTC 1h, -0.5) AND low4h_age <= 15m
      AND coin below its 15m VWAP (distance < 0).
    allow -> 'shadow_lane=solidarity_short solidarity=allow(...)';
    miss -> 'solidarity=deny(...)'; a record carrying ANY of the three keys
    with an unreadable value -> 'solidarity=n/a'; a record with none of the
    keys at all -> '' (byte-clean: pre-deploy rows / synthetic fixtures).
    Never raises; never changes admission.
    """
    if lane != "aligned_short" or str(side or "").upper() != "SHORT":
        return ""
    raw = (lane_cfg or {}).get("solidarity_tag", True)
    on = _as_shadow(raw) if isinstance(raw, str) else bool(raw)
    if not on:
        return ""
    # Records that never carry the shorter-timeline reads (pre-deploy lane rows,
    # synthetic fixtures) stay BYTE-CLEAN — no tag at all. A present-but-
    # unreadable read (None / malformed) is a no-opinion and says so: n/a.
    if not any(k in cand for k in ("coin1h_net_pct", "low4h_age_min",
                                   "vwap15_dist_pct")):
        return ""
    b1 = _as_finite_float(tape.get("btc1h")) if isinstance(tape, dict) else None
    c1 = _as_finite_float(cand.get("coin1h_net_pct"))
    age = _as_finite_float(cand.get("low4h_age_min"))
    vd = _as_finite_float(cand.get("vwap15_dist_pct"))
    if b1 is None or c1 is None or age is None or vd is None:
        return "solidarity=n/a"
    allow = (b1 <= _SOL_BTC1H_MAX and c1 <= min(b1, _SOL_COIN1H_MAX)
             and age <= _SOL_FRESH_MAX_MIN and vd < _SOL_VWAP_MAX)
    body = (f"btc1h:{b1:+.2f},coin1h:{c1:+.2f},"
            f"front:{age:.0f},vwap:{vd:+.2f}")
    return (f"shadow_lane=solidarity_short solidarity=allow({body})"
            if allow else f"solidarity=deny({body})")


# ── Ceiling-legs re-open tag (board t_6cea2cf8, 2026-12-04) ──────────────
# Candidate rule measured on the lane accrual (532 cell admits / 222 deep
# fills, 10-21..12-03, including the 12-03 legs dump): keep the live depth
# ceiling at -4.5, but mark a ceiling-blocked deep tape as WOULD-re-open when
# the front is stale (low4h_age_min >= 60m) OR fresh (<= 15m) with drift
# <= -8% AND net6h <= -2% (the legs-continuation band, not the shallow fresh
# band that lost -$231 on 10-30). Book walk (cap 5, lane selection):
# deployed ceiling -4.5 = +$164.76 (82 fills, 4/5 episodes, OOS +$51.42);
# this rule = +$251.73 (112 fills, 5/5, OOS +$108.77). The fresh leg is
# FIT -$7.6 / OOS +$20.6 (Dec legs only), so it accrues in SHADOW ONLY —
# this tag NEVER changes LIVE admission (the live path still returns [] on
# depth_exceeded). Missing/malformed tape -> 'deny', never a raise; hot
# rollback key aligned_short_lane.ceiling_legs_tag=false removes the tag
# byte-clean. The tag rides every deep-drift WOULD ADMIT line, so the next
# episode prices the rule natively via `grep ceiling_legs=allow`.
_CEILING_LEGS_DRIFT = -8.0
_CEILING_LEGS_NET6H = -2.0


def _ceiling_legs_tag(tape: Optional[Dict[str, Any]], lane: Optional[str],
                      side: str, lane_cfg: Dict[str, Any]) -> str:
    """Record-only re-open tag: 'ceiling_legs=allow(stale|fresh@-8)|deny'.

    Scoped to aligned_short SHORT and to tapes DEEPER than the configured
    live ceiling (a shallow tape stays byte-identical — no tag). Reads only
    the same tape dict as the front-clock stamp; malformed/missing inputs
    degrade to 'deny' (never a raise, never an opinion). The two allow arms
    reproduce the measured candidate exactly: stale front at any 6h depth, or
    fresh front with drift <= -8% AND net6h <= -2%. This is a label for the
    shadow book, not a live gate. Rule boundary note: this rule counts age
    == 60 as stale (>=60), while the pre-existing ``front=`` label treats
    <=60 as mid; price accrual on ``ceiling_legs=``, not ``front=stale``.
    Hot rollback accepts JSON ``false``, numeric 0, or the string 'false'.
    """
    if lane != "aligned_short" or side.upper() != "SHORT" or not tape \
            or not isinstance(tape, dict):
        return ""
    live = (lane_cfg or {}).get("live")
    if not isinstance(live, dict):
        return ""
    ceil = _as_finite_float(live.get("btc24_min_pct"))
    drift = _as_finite_float(tape.get("drift"))
    if ceil is None or drift is None or drift >= ceil:
        return ""
    age = _as_finite_float(tape.get("low4h_age_min"))
    n6 = _as_finite_float(tape.get("net6h"))
    if age is not None and age >= _FRONT_STALE_MIN:
        return "ceiling_legs=allow(stale)"
    if (age is not None and age <= _FRONT_FRESH_MIN
            and drift <= _CEILING_LEGS_DRIFT
            and n6 is not None and n6 <= _CEILING_LEGS_NET6H):
        return "ceiling_legs=allow(fresh@-8)"
    return "ceiling_legs=deny"


def whip_guard_tags(lane: Optional[str],
                    tape: Optional[Dict[str, Any]]) -> List[str]:
    """Whipsaw guard tags for one candidate — the single source of truth.

    Pure: reads only the lane name + the tape dict; missing/None keys
    degrade to untagged (no-opinion), never to a signal or a block. Scoped
    to the aligned_short lane (whip tags never reach early_long). The
    SHADOW emit extends anti= with the result (record-only); the LIVE
    picker annotates both tags on admits and skips on neither
    (t_9b3276ab rescope, then full skip retire 2026-11-22 — see the
    constants block).
    """
    tags: List[str] = []
    if lane != "aligned_short" or not tape:
        return tags
    # Hot-reload JSON can hand these keys back as strings ('-Infinity' parses
    # through float() but poisons comparisons): cast+finite-guard EVERY scalar
    # this function compares, else a malformed tape crashes the emit instead
    # of degrading to untagged (no-opinion).
    _d24 = _as_finite_float(tape.get("drift"))
    _dmin = _as_finite_float(tape.get("drift_min12"))
    if (_d24 is not None and _dmin is not None
            and _d24 <= _dmin + _WHIP_EXTREME_PP):
        tags.append("whip_extreme")
    _b1h = _as_finite_float(tape.get("btc1h"))
    if _b1h is not None and _b1h >= _WHIP_BOUNCE_PP:
        tags.append("whip_bounce")
    return tags


def _as_finite_float(raw: Any) -> Optional[float]:
    """Config/tape scalar -> finite float, anything else -> None.

    Same rejection semantics as _as_count: ``"Infinity"``/``"1e999"`` parse
    cleanly through float() and poison comparisons, so the guard is
    math.isfinite AFTER the cast, never a truthiness or ``is None`` check.
    """
    try:
        v = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _shadow_finite_float(raw: Any) -> Optional[float]:
    """Shadow-only config numeric knob.

    Numeric strings are intentionally castable under the repo's existing
    finite-float convention; JSON booleans are rejected explicitly because
    ``float(True)`` would otherwise coerce to 1.0 and arm a shadow marker from
    a malformed ``true`` value.
    """
    if isinstance(raw, bool):
        return None
    return _as_finite_float(raw)


def aligned_short_lane_emit(
    candidates: List[Dict[str, Any]],
    lane_cfg: Dict[str, Any],
    *,
    open_coins: set,
    slots_used: int,
    max_slots: int,
    conf_by_coin: Dict[str, Optional[float]],
) -> int:
    """Emit the cycle's WOULD ADMIT lines. Returns the number emitted.

    Shadow-v1 admission mirror (what a LIVE lane admit would have faced at
    emit time): slots_used + this-cycle's already-emitted admits <
    max_slots (max_concurrent), no existing position in the coin, per-coin
    re-entry cooldown. Candidates are WALKED in lane_priority order —
    short_first (default: the proven cell books first) | long_first |
    composite — so when slots bind, the slot goes to the top-ranked line;
    lane_priority=<mode>#<rank> names the mode and the candidate's rank in
    this cycle's ordering (rank is among ALL candidates, so skipped lines
    leave gaps — honest book order). BTC tape is a LOG field only —
    recorded, never a block in shadow v1. conf rides the line only if the
    seat was actually asked this cycle (conf-if-asked). LONG lines carry a
    native upgate= tag (t_982bccdd): the proposed up-tape gate for the
    early_long door evaluated on the live tape read — record-only, never a
    block, see the in-code note at the emit site.

    Anti-rules are RECORDED in anti=, never blocking: nearx (the near-cross
    bucket), tapeup_only (an aligned early-long with NO struct support while
    BTC 24h drift >= 0 — the tapeup-only anti-cell from the early-upswing
    decomp), whip_extreme (aligned_short while the BTC 24h drift sits within
    _WHIP_EXTREME_PP of its own 12h minimum — a crash in progress / flash
    bottom, the 11-09 stop-out signature, t_59ab9009) and whip_bounce
    (aligned_short while BTC 1h change >= _WHIP_BOUNCE_PP — the V-rebound is
    already underway). Missing tape keys degrade to untagged, never to a
    signal.

    Caller owns failure isolation (the trading loop wraps this in try/except);
    internally a btc_tape data gap degrades to `btc_tape=n/a`, never a skip.
    """
    if not candidates or not bool((lane_cfg or {}).get("enabled", False)):
        return 0
    cooldown_ms = float(lane_cfg.get("reentry_cooldown_min", 180.0)) * 60_000
    now_ms = int(time.time() * 1000)
    mode = str((lane_cfg or {}).get("lane_priority", "short_first"))
    if mode not in ("short_first", "long_first", "composite"):
        mode = "short_first"

    tape = None
    try:
        from hermes_trader.agents.market_regime import btc_tape_activity
        tape = btc_tape_activity()
    except Exception:
        from hermes_trader.client.hl_client import _candle_read_only
        if _candle_read_only():
            raise
        tape = None
    tape_s = (f"vol{tape['vol']:+.2f}%/drift{tape['drift']:+.2f}%"
              if tape else "n/a")
    drift_s = f"{tape['drift']:+.2f}%" if tape else "n/a"

    def _prio(c: Dict[str, Any]):
        _comp = -float(c.get("comp") or 0.0)
        if mode == "composite":
            return (0, _comp, str(c.get("coin")))
        rank = 0 if c.get("lane") == "aligned_short" else 1
        if mode == "long_first":
            rank = 1 - rank
        return (rank, _comp, str(c.get("coin")))

    emitted = 0
    for rank, cand in enumerate(sorted(candidates, key=_prio), 1):
        coin = str(cand.get("coin") or "")
        if not coin:
            continue
        if coin in (open_coins or set()):
            logger.debug(f"[aligned-short-lane] {coin} skipped: position open")
            continue
        if slots_used + emitted >= max_slots:
            logger.debug(
                f"[aligned-short-lane] {coin} skipped: slots "
                f"{slots_used + emitted}/{max_slots} full")
            continue
        _last = _as_lane_last_emit.get(coin, 0.0)
        if now_ms - _last < cooldown_ms:
            logger.debug(f"[aligned-short-lane] {coin} skipped: cooldown")
            continue
        if coin in conf_by_coin:
            _cf = conf_by_coin[coin]
            conf_s = f"conf={_cf:.2f}" if _cf is not None else "conf=n/a"
        else:
            conf_s = "conf=n/a(not-asked)"
        variant = cand.get("variant") or []
        struct = cand.get("struct_flags") or []
        antis = []
        if cand.get("ema4h_bucket") == "nearx":
            antis.append("nearx")
        if (cand.get("lane") == "early_long" and "aligned" in variant
                and not struct and tape is not None and tape["drift"] >= 0):
            antis.append("tapeup_only")
        antis.extend(whip_guard_tags(cand.get("lane"), tape))
        # Breadth-onset shadow TAGS (t_d8b728bb, record-only, hot-rollback
        # key aligned_short_lane.breadth_tags=false — the key gates the TAGS
        # only; the perception flip-tracker bookkeeping keeps running either
        # way, intended so a re-enable starts warm): burstcnt = DN momentum
        # flips across the universe in the trailing 30min (breadth thrust —
        # flips cluster on dump days and LEAD the drift band arming,
        # scratch/_breadth_onset.py: from that vantage med MFE12 -3.6% vs the
        # lane's post-plunge ~-1.5); flip_age_m = minutes since THIS coin's
        # own DN flip (leg freshness at entry); retrace_pp = how far the BTC
        # 24h drift sits above its own 12h minimum — the freshness attr from
        # the 11-10 cohort forensics (at-extreme entries -259, just-off-
        # extreme +282). All three are entry-time computable; missing input
        # degrades to '-', never to a signal or a block.
        breadth_s = ""
        if bool(lane_cfg.get("breadth_tags", True)):
            try:
                from hermes_trader.agents.perception import (dn_burst_count,
                                                             dn_flip_age_s)
                _age = dn_flip_age_s(coin)
                _age_s = "-" if _age is None else f"{_age / 60.0:.0f}"
                breadth_s = f"burstcnt={dn_burst_count()} flip_age_m={_age_s}"
            except Exception:
                breadth_s = "burstcnt=- flip_age_m=-"
            _rp = None
            if (tape is not None and tape.get("drift") is not None
                    and tape.get("drift_min12") is not None):
                _rp = tape["drift"] - tape["drift_min12"]
            breadth_s += f" retrace_pp={'-' if _rp is None else f'{_rp:+.2f}'}"
            # Front-clock stamp (t_bd66da2e): low4h_age_min rides the same
            # tape read; record-only, so the deep-drift ceiling cell accrues
            # fresh-vs-stale entries natively (grep front=fresh|stale).
            _fa = _front_age_tag(tape, cand.get("lane"),
                                 str(cand.get("side") or ""))
            if _fa:
                breadth_s += f" {_fa}"
        # probe records carry lowercase short/long; the line + every
        # downstream parse (test LINE_RE, review script) is UPPERCASE.
        side = str(cand.get("side") or "short").upper()
        _f = float(cand.get("ema4h_fast", 0))
        _s = float(cand.get("ema4h_slow", 0))
        _f1 = float(cand.get("ema1d_fast", 0))
        _s1 = float(cand.get("ema1d_slow", 0))
        ema1d_s = ("n/a" if side == "SHORT" else
                   f"{cand.get('ema1d_pair')}"
                   f":{_f1:.6g}{'>' if _f1 > _s1 else '<'}{_s1:.6g}")
        # Up-gate native TAG (t_982bccdd, record-only, hot-rollback key
        # aligned_short_lane.upgate_tag=false — the key gates the TAG only).
        # The early_long door's counterfactual (scratch/_early_long_lane_cf.py,
        # 2026-11-23, n=193 priced WOULD-ADMIT decisions) is REGIME-GATED, not
        # conf-gated: up-tape bounce +$0.83/tr WR90% (n=30, alpha +$10.6, zero
        # max_loss) vs down/chop -$0.42..-0.80/tr where alpha ~0 — it is just
        # long-beta into a falling market. This tag evaluates the PROPOSED gate
        # (btc 24h drift > upgate_drift_min, default 0.0, hot-tunable) against
        # the same live tape read the gate would face, so the gated-door cohort
        # accrues via `grep upgate=allow` with no offline drift recompute.
        # LONG side only — SHORT lines stay byte-identical. Missing/non-finite
        # drift or bar degrades to '-', never to an opinion, never a raise.
        upgate_s = ""
        if side == "LONG" and bool(lane_cfg.get("upgate_tag", True)):
            _bar = _as_finite_float(lane_cfg.get("upgate_drift_min", 0.0))
            if _bar is None:
                _bar = 0.0
            _d = _as_finite_float(tape.get("drift")) if tape else None
            if _d is not None:
                upgate_s = (f"upgate={'allow' if _d > _bar else 'deny'}"
                            f"(drift{_d:+.2f}%)")
            else:
                upgate_s = "upgate=-"
        legs_s = ""
        _ceiling_tag_raw = lane_cfg.get("ceiling_legs_tag", True)
        # Rollback must survive both JSON boolean false and the hot-reload
        # string shapes ('false'/'FALSE'); _as_shadow is the repo's central
        # explicit-false parser. Numeric 0 stays off via bool().
        if (bool(_ceiling_tag_raw) if not isinstance(_ceiling_tag_raw, str)
                else _as_shadow(_ceiling_tag_raw)):
            legs_s = _ceiling_legs_tag(tape, cand.get("lane"), side, lane_cfg)
        sol_s = _solidarity_tag(cand, tape, lane_cfg, cand.get("lane"), side)
        logger.warning(
            f"[aligned-short-lane][SHADOW] WOULD ADMIT {coin} {side} "
            f"ts={cand.get('ts')} mid={cand.get('mid')} comp={cand.get('comp')} "
            f"mom6h_net={float(cand.get('mom6h_net', 0)):+.1f}% "
            f"ema4h={cand.get('ema4h_pair')} "
            f"{_f:.6g}{'<' if _f < _s else '>'}{_s:.6g} "
            f"btc_tape={tape_s} {conf_s} slots={slots_used}/{max_slots} "
            f"lane={cand.get('lane')} variant={','.join(variant) or '-'} "
            f"ema4h_dist={float(cand.get('ema4h_dist_pct', 0)):+.3f}% "
            f"ema4h_dist_bucket={cand.get('ema4h_bucket') or 'n/a'} "
            f"ema1d={ema1d_s} struct_flags={','.join(struct) or '-'} "
            f"btc_tape_drift={drift_s} anti={','.join(antis) or '-'} "
            f"lane_priority={mode}#{rank} "
            + (f"{breadth_s} " if breadth_s else "")
            + (f"{legs_s} " if legs_s else "")
            + (f"{sol_s} " if sol_s else "")
            + (f"{upgate_s} " if upgate_s else "") +
            f"— NOT admitting (shadow v1; exit mirror max_loss 5 / protect 1 / "
            f"retrace .25 / breach 2 / stale 720m priced off-line)")
        _as_lane_last_emit[coin] = now_ms
        emitted += 1
    return emitted


# ---------------------------------------------------------------------------
# ALIGNED-SHORT lane LIVE admission — the promotion experiment (board
# t_2e23804b, owner call 2026-10-30: "the market is dumping, can we enable
# aligned_short / aligned_dn4h for a bit?" scoped to 5 lane slots).
#
# This is the ONLY place the lane reaches the entry path. It selects from the
# same probe records the SHADOW emit consumes and applies the cell the 8.2-day
# accrual actually proved — lane=aligned_short, variant aligned_dn4h, bucket
# deep, mom6h_net deep enough, BTC 24h drift < 0 — inside a DEDICATED
# max_lane_slots budget. Everything after this point is the normal entry path:
# the analysis it returns carries cohort_tag + primary_model so the conf floors
# admit it through `runner_entry_gate.cohort_admissions` (the SAME map both
# gate layers read — drop that key or flip live.enabled and both re-block:
# that is the hot rollback), while sizing, the short-liquidity floor (owner
# call: NO lane-specific override), cooldowns, daily kill, brackets and the
# DSL exit all apply unchanged.
#
# Measured basis (scratch/_lane_slot_cap.py over the 608-line accrual): the
# rule at 5 slots = 43 fills, 77% WR, +$58.44 net; restricted to names that
# clear today's live $20M short-liquidity floor = 11 fills, +$12.37. The
# smaller number is what this path can actually book — say so, don't quote 58.
#
# ARM REDESIGN (2026-10-30, owner: "we missed the immediate opportunity —
# properly set up the rules to catch the next one"). The flip was paused
# before any deploy; what went in instead is an objective tape gate so the
# lane is armed by the dump, not by an operator noticing it. Measured on the
# same accrual (scratch/_lane_arm_rules.py, tape rebuilt from BTC 5m and
# self-checked against the drift printed on every WOULD ADMIT line, p50 error
# 0.04 pct-points):
#   drift<0 alone (the first draft)  armed 56% of hours -> +$43.89, n=40
#   drift<=-2 AND vol>=2             armed  6% of hours -> +$100.48, n=17
#   BTC 6h net <= -2 (onset)         armed  3% of hours -> +$131.90, n=20
#   (drift<=-2&vol>=2) OR 6h<=-2  <- ARMED n=21, +$134.43, ex-3-best +$78.83
#     and the book it filters OUT is −$22.59 — a net loser, so the gate is
#     removing the wrong trades, not just fewer trades.
# Onset matters more than depth: on the 10-22 dump the 24h-drift clauses armed
# 4-13h late (or never), the 6h trigger armed at hour 0. That is why the fast
# clause is an OR, not an AND.
#
# Fail-closed by construction: absent/disabled `live` block = zero work and no
# log noise; a BTC-tape data gap = no admit (this gate only ever REMOVES
# entries the rest of the stack would take); a missing vol or net6h scalar
# disables only its own clause; an unprovable lane occupancy
# (count_open_with_lane < 0) = no admit.
# ---------------------------------------------------------------------------

LANE_LIVE_MODEL = "mechanical"


def aligned_short_lane_live_admit(
    candidates: List[Dict[str, Any]],
    lane_cfg: Dict[str, Any],
    *,
    open_coins: set,
    slots_used: int,
    max_slots: int,
    lane_open: int,
    last_entry_ts_by_coin: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Select this cycle's live lane entries. Returns admission specs.

    Ordering mirrors the accrual's booking order (composite descending) so
    the live cohort is the same subset the slot-capped replay priced.
    Whipsaw tags (t_59ab9009 lineage): whip_guard_tags() results annotate
    whip_tags= on admits and skip on NOTHING (bounce skip retired
    2026-11-22 — see the constants block for the measured history).
    ONSET arm (live.onset_arm, default false): when the tape band does NOT
    arm but a DN breadth thrust is firing (dn_burst_count >= onset_burst_min)
    the lane may arm, per candidate gated on a fresh own DN flip
    (flip_age_m <= onset_flip_max_min) — the leg's front. The depth ceiling
    gates this arm too; evidence + design notes in the block.
    Absent/false key = byte-identical.
    """
    live = (lane_cfg or {}).get("live")
    if not isinstance(live, dict) or not bool(live.get("enabled", False)):
        return []
    if not candidates:
        return []

    try:
        lane_slots = int(live.get("max_lane_slots", 5))
    except (TypeError, ValueError):
        lane_slots = 5
    if lane_slots <= 0:
        return []
    try:
        mom_max = float(live.get("mom_max_pct", -6.0))
    except (TypeError, ValueError):
        mom_max = -6.0
    # REQUIRE_BUCKET: a probe bucket name ("deep"/"nearx") admits only that
    # bucket; "any" (or "") is the documented WILDCARD — no bucket constraint.
    # Literal equality against "any" was the t_42e148eb root cause: the live
    # config has said require_bucket="any" since the 11-13 LIVE re-arm
    # (dcf1f37) while this line compared it with == against the candidate's
    # bucket, so EVERY band candidate died on a DEBUG-level bucket skip —
    # zero ADMITs across nine days (11-13..11-22) while the shadow book
    # priced +$48.85/22 fills in the same window. Era-1 ran require_bucket=
    # "deep" (377b9ff) and traded normally (XPL 11-04), which is exactly why
    # the blindness stayed invisible until an armed cycle was replayed.
    require_bucket = str(live.get("require_bucket", "deep")).strip().lower()
    _bucket_wild = require_bucket in ("", "any")
    if not _bucket_wild and require_bucket not in ("deep", "nearx"):
        # A typo'd literal reproduces the same silent-zero shape as the root
        # cause — make that shape loud at the only point it can be seen.
        logger.warning(
            f"[aligned-short-lane][LIVE] require_bucket={require_bucket!r} is "
            "neither 'any' nor a probe bucket (deep/nearx) — every candidate "
            "will skip on the bucket cell (the t_42e148eb failure shape)")
    # ARM = which TAPE STATE the lane is allowed to fire in. The 8.2-day
    # accrual measured these as the winner (scratch/_lane_arm_rules.py):
    # "confirmed dump" (24h drift deep AND dailyized vol expanded) OR the
    # "fast arm" (BTC 6h net already deep) — armed only 7% of hours yet kept
    # +$134 of the book at 5 slots while the part it filtered out was −$23
    # (a net LOSER). Drift alone (the earlier knob, drift<0) sits armed 56%
    # of hours and books +$44: the vol floor and the 6h onset trigger are
    # doing the work.
    # Keys use the SHARED tape vocabulary (market_regime.tape_eval, 2026-10-30)
    # so this arm and state_admission's short band (t_860f95f8) read as one
    # scale: btc24_max_pct / vol_min_pct / net6h_max_pct. btc24_min_pct is the
    # DEPTH CEILING: unset (default) = no lower bound, deeper tape still
    # arms; set = a tape deeper than the bound idles the whole arm (see the
    # ceiling block below — the band reading alone is a no-op for an OR'd arm).
    # Values stay LANE-SPECIFIC on purpose — the same tape means
    # opposite things to the two books. A malformed value disables its own
    # clause (tape_eval reads it as "not configured"), which fails closed.
    arm_cfg = {"btc24_max_pct": -2.0, "vol_min_pct": 2.0, "net6h_max_pct": -2.0}
    for _k in ("btc24_min_pct", "btc24_max_pct", "vol_min_pct",
               "net6h_max_pct"):
        if live.get(_k) is not None:
            arm_cfg[_k] = live[_k]
    try:
        cooldown_ms = float(lane_cfg.get("reentry_cooldown_min", 180.0)) * 60_000
    except (TypeError, ValueError):
        cooldown_ms = 180 * 60_000

    tape = None
    from hermes_trader.agents.market_regime import tape_eval
    try:
        from hermes_trader.agents.market_regime import btc_tape_activity
        tape = btc_tape_activity()
    except Exception:
        from hermes_trader.client.hl_client import _candle_read_only
        if _candle_read_only():
            raise
        tape = None
    arm_st = tape_eval(tape, arm_cfg)
    drift = arm_st["drift"]
    if drift is None:
        logger.warning("[aligned-short-lane][LIVE] no BTC tape drift — "
                       "admitting nothing this cycle (fail closed)")
        return []
    _vol_raw, _n6_raw = arm_st["vol"], arm_st["net6h"]

    def _fmt(x):
        try:
            return f"{float(x):+.2f}%"
        except (TypeError, ValueError):
            return "n/a"

    vol_s, net6h_s = _fmt(_vol_raw), _fmt(_n6_raw)
    # Confirmed-dump clause (deep 24h drift WITH vol expansion) OR the fast
    # clause (6h onset trigger) — both answered by the SHARED tape_eval, so
    # the lane arm and the state_admission short band use one boundary
    # convention and one vocabulary. A missing scalar disables only its own
    # clause — it can never arm the lane (fail closed in the restrictive
    # direction; the gate only ever REMOVES entries).
    confirmed, fast = arm_st["confirmed_dump"], arm_st["fast_arm"]
    # DEPTH CEILING (t_2e23804b, 2026-10-30): `btc24_min_pct` set = a tape
    # DEEPER than the bound idles the WHOLE ARM, not just the confirmed
    # clause. Without this line the key is a no-op here — measured twice:
    # sweeping it −6.0…−3.0 changed not one fill of the 13-fill/20-fill books
    # because the fast clause co-fires in every real dump, and probing the
    # four −$15.86 stops with btc24_min_pct=-4.5 gave confirmed=False,
    # fast=True, ARMED=True. With the ceiling applied to the arm verdict the
    # books move from +$29.08 (ex-3-best −$16.31) to +$74.00 (ex-3-best
    # +$28.61), max_loss 3 -> 1. Value −4.0 = the MIDPOINT of the flat range
    # (−4.78…−3.55), not an edge: the data has one deep cluster (three fills
    # at drift −4.78, two of them stopped) and one winner at −3.55, so every
    # value in between gives an identical book and only the midpoint is
    # unfitted. Unset (default) = depth_exceeded always False = today's
    # behaviour, byte-identical.
    # Checked BEFORE the arm verdict so the log says why the lane held back.
    if arm_st["depth_exceeded"]:
        logger.info(
            f"[aligned-short-lane][LIVE] idle: tape deeper than btc24_min_pct "
            f"{_fmt(arm_cfg.get('btc24_min_pct'))} — drift {drift:+.2f}%, "
            f"net6h {net6h_s} (depth ceiling: the squeeze stops measured at "
            f"−4.78/−4.94/−5.02 were fresh-front entries, and the day-old "
            f"grind idles here too; it re-opens once drift recovers above "
            f"the bound)")
        return []
    # ONSET arm (t_d8b728bb follow-through, t_6fb2c227 full-read 2026-11-18,
    # scratch/_whipsaw_live_key_read_20261118.py): arm on a breadth THRUST
    # instead of the tape band — dn_burst_count() (DN momentum flips
    # universe-wide, trailing 30min) >= onset_burst_min (default 8), with
    # the candidate's OWN DN flip fresh (dn_flip_age_s <=
    # onset_flip_max_min, default 60min): the front of the leg. Native-tag
    # read over n=442 WOULD ADMIT lines (11-12..11-18): band book 15 fills
    # +$46.23; fills entered WITH onset firing 3W/3 +$20.74, med MFE6
    # -7.16% vs -3.31% for fills without — reproducing the offline cohort
    # (8W/9, +$18.87) ONLY as a SHALLOW-side arm (band not armed yet). As a
    # depth-CEILING override it dies: onset x drift<-4.5 n=12 7W net
    # -45.14 — the 11-14 23:37 burst=51/flip-12min cluster is 4x -$15.86
    # squeeze stops (tape exhaustion, not onset). The ceiling block above
    # therefore gates this arm too: it returns before onset is ever
    # consulted; whip tags here too are annotation-only (skip retired
    # 2026-11-22). live.onset_arm
    # absent/false = byte-identical to the band-only arm; a dead tracker or
    # an untracked coin never arms and never admits (fail closed).
    onset_armed = False
    _burst = None
    _flip_age_fn = None
    if not (confirmed or fast) and bool(live.get("onset_arm", False)):
        try:
            from hermes_trader.agents.perception import (dn_burst_count,
                                                         dn_flip_age_s)
            _burst = dn_burst_count()
            _flip_age_fn = dn_flip_age_s
            onset_armed = _burst >= float(live.get("onset_burst_min", 8))
        except Exception:
            onset_armed = False
    try:
        onset_flip_max_min = float(live.get("onset_flip_max_min", 60))
    except (TypeError, ValueError):
        onset_flip_max_min = 60.0
    if onset_flip_max_min != onset_flip_max_min:
        # NaN parses through float() and `age > NaN` is always False, which
        # would bypass the freshness gate (reviewer probe 2026-11-18).
        # NaN only enters via non-standard JSON, but fail closed anyway.
        onset_flip_max_min = 60.0
    if not (confirmed or fast or onset_armed):
        _on = ("" if not bool(live.get("onset_arm", False)) else
               f" — onset arm: burstcnt={'-' if _burst is None else _burst} "
               f"< onset_burst_min {live.get('onset_burst_min', 8)}")
        logger.info(
            f"[aligned-short-lane][LIVE] idle: tape is not a dump — "
            f"drift {drift:+.2f}% vs btc24_max_pct "
            f"{_fmt(arm_cfg.get('btc24_max_pct'))}, vol {vol_s} vs vol_min_pct "
            f"{_fmt(arm_cfg.get('vol_min_pct'))}, net6h {net6h_s} vs "
            f"net6h_max_pct {_fmt(arm_cfg.get('net6h_max_pct'))}{_on}")
        return []
    arm = ("confirmed+fast" if (confirmed and fast)
           else "confirmed" if confirmed else "fast")
    if onset_armed:
        arm = "onset"

    # Tape-state stamp (t_860f95f8 vocabulary) — LOG-ONLY phase label, so the
    # lane's own accrual cross-reads with the state_admission short clause's
    # why-lines instead of being reconstructed from candles afterwards.
    # Costs a candle read ONLY when `live.tape_state` is configured (same cost
    # rule as the clause); a candle gap labels no-history and never changes a
    # verdict.
    stamp = None
    if isinstance(live.get("tape_state"), dict):
        try:
            from hermes_trader.agents.market_regime import btc_tape_history
            stamp = tape_state_stamp(btc_tape_history(), live["tape_state"])
        except Exception:
            from hermes_trader.client.hl_client import _candle_read_only
            if _candle_read_only():
                raise
            stamp = "no-history"
    _stamp_txt = f" tape_state={stamp}" if stamp else ""

    if lane_open < 0:
        logger.warning("[aligned-short-lane][LIVE] lane occupancy unreadable — "
                       "admitting nothing this cycle (fail closed)")
        return []

    def _comp(c: Dict[str, Any]) -> float:
        try:
            return float(c.get("comp") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    now_ms = int(time.time() * 1000)
    tag = str(live.get("cohort_tag", "aligned_short_live")).strip().lower()
    picked: List[Dict[str, Any]] = []
    seen: set = set()

    for cand in sorted(candidates, key=lambda c: (-_comp(c), str(c.get("coin")))):
        coin = str(cand.get("coin") or "")
        if not coin or coin in seen:
            continue
        # The cell, spelled out — anything the probe tagged differently is not
        # this experiment, no matter what the config says.
        if str(cand.get("lane") or "") != "aligned_short" or \
                str(cand.get("side") or "").lower() != "short" or \
                "aligned_dn4h" not in (cand.get("variant") or []):
            continue
        if not _bucket_wild and \
                str(cand.get("ema4h_bucket") or "").lower() != require_bucket:
            logger.debug(f"[aligned-short-lane][LIVE] {coin} skip: bucket "
                         f"{cand.get('ema4h_bucket')} != {require_bucket}")
            continue
        _mom_raw = cand.get("mom6h_net")
        if _mom_raw is None:
            logger.debug(f"[aligned-short-lane][LIVE] {coin} skip: no mom6h_net")
            continue
        try:
            mom = float(_mom_raw)
        except (TypeError, ValueError):
            logger.debug(f"[aligned-short-lane][LIVE] {coin} skip: no mom6h_net")
            continue
        if mom > mom_max:
            logger.debug(f"[aligned-short-lane][LIVE] {coin} skip: mom6h_net "
                         f"{mom:+.1f}% > {mom_max:+.1f}%")
            continue
        # WHIP TAGS — ANNOTATION ONLY (bounce skip RETIRED 2026-11-22,
        # t_24cd25fd-B; was blanket-any-tag t_d442381f, then bounce-only
        # skip t_9b3276ab). History: blanket skip admitted n=0/22d;
        # bounce-only skip measured +$80.52/n=21 vs unguarded +$71.15/25
        # on the 22d pre-flip window (2026-11-13). That edge did NOT
        # survive the -4.5 depth ceiling: the cohort the guard protected
        # (deep+bounce -$64.00) sits deeper than the ceiling already
        # gates, so the skip's live population collapsed to in-band rows
        # where it is pure cost — two consecutive dump windows of in-band
        # cost (-$15.19 at 11-18 read; -$23.17 at 11-22 read: skip removes
        # 3 fills worth +$23.16, ZERO onset-arm rows; live book +$124.77/29
        # with skip vs +$147.94/32 without, scratch/_bounce_scope_probe_
        # 20261122.py). Tags keep emitting (shadow anti= + live whip_tags=)
        # so accrual can re-open this if a future config makes deep rows
        # reachable again.
        _whips = whip_guard_tags(cand.get("lane"), tape)
        # ONSET arm per-candidate gate: the thrust is universe-wide, but the
        # coin must be at the FRONT of its own leg — own DN flip fresh.
        # Untracked coin / dead tracker = skip (fail closed).
        _flip_m = None
        if arm == "onset":
            try:
                _age_s = _flip_age_fn(coin) if _flip_age_fn else None
            except Exception:
                _age_s = None
            if _age_s is None or _age_s > onset_flip_max_min * 60.0:
                logger.info(
                    f"[aligned-short-lane][LIVE] {coin} skip: onset arm "
                    f"needs own flip_age_m <= {onset_flip_max_min:.0f} — "
                    f"{'untracked' if _age_s is None else f'{_age_s / 60.0:.0f}'}")
                continue
            _flip_m = _age_s / 60.0
        if coin in (open_coins or set()):
            logger.debug(f"[aligned-short-lane][LIVE] {coin} skip: position open")
            continue
        if lane_open + len(picked) >= lane_slots:
            logger.info(f"[aligned-short-lane][LIVE] {coin} skip: lane slots "
                        f"{lane_open + len(picked)}/{lane_slots} full")
            continue
        if slots_used + len(picked) >= max_slots:
            logger.info(f"[aligned-short-lane][LIVE] {coin} skip: pool slots "
                        f"{slots_used + len(picked)}/{max_slots} full")
            continue
        _last = int((last_entry_ts_by_coin or {}).get(coin, 0) or 0)
        if _last and now_ms - _last < cooldown_ms:
            logger.debug(f"[aligned-short-lane][LIVE] {coin} skip: re-entry "
                         f"cooldown {int((now_ms - _last) / 60000)}min")
            continue
        seen.add(coin)
        picked.append({
            "coin": coin,
            "side": "short",
            "mid": cand.get("mid"),
            "comp": cand.get("comp"),
            "mom6h_net": mom,
            "ema4h_bucket": cand.get("ema4h_bucket"),
            "ema4h_dist_pct": cand.get("ema4h_dist_pct"),
            "ema4h_pair": cand.get("ema4h_pair"),
            "lane": "aligned_short",
            "variant": list(cand.get("variant") or []),
            "btc_tape_drift": drift,
            "btc_tape_vol": _vol_raw,
            "btc_net6h": _n6_raw,
            "arm": arm,
            **({"onset_burstcnt": _burst,
                "onset_flip_age_m": (round(_flip_m, 1)
                                     if _flip_m is not None else None)}
               if arm == "onset" else {}),
            "whip_tags": ",".join(_whips) or "-",
            **({"tape_state": stamp} if stamp else {}),
            "cohort_tag": tag,
            "ts": now_ms,
        })
        logger.warning(
            f"[aligned-short-lane][LIVE] ADMIT {coin} SHORT "
            f"ts={now_ms} mid={cand.get('mid')} comp={cand.get('comp')} "
            f"mom6h_net={mom:+.1f}% ema4h={cand.get('ema4h_pair')} "
            f"btc_tape_drift={drift:+.2f}% btc_tape_vol={vol_s} "
            f"btc_net6h={net6h_s} arm={arm}"
            f"{f' onset_burstcnt={_burst} onset_flip_age_m={_flip_m:.0f}' if arm == 'onset' else ''}"
            f"{_stamp_txt} "
            f"ema4h_dist={float(cand.get('ema4h_dist_pct', 0) or 0):+.3f}% "
            f"ema4h_dist_bucket={cand.get('ema4h_bucket') or 'n/a'} "
            f"lane={cand.get('lane')} variant={','.join(cand.get('variant') or []) or '-'} "
            f"whip_tags={','.join(_whips) or '-'} "
            f"lane_slots={lane_open + len(picked)}/{lane_slots} "
            f"pool_slots={slots_used + len(picked)}/{max_slots} "
            f"cohort={LANE_LIVE_MODEL}/{tag} — entering via maybe_execute "
            "(all live gates incl. short liquidity apply)")
    return picked


def build_aligned_short_lane_analysis(spec: Dict[str, Any]) -> Dict[str, Any]:
    """The synthetic analysis a lane entry carries into maybe_execute.

    Deliberately minimal and honest: there is NO seat call behind it, so
    confidence is 0.0 and `reasoning` says so. The lane still clears both conf
    floors because `cohort_tag` + `primary_model` resolve to the
    `cohort_admissions` key the owner set — which is exactly why the key is the
    hot-rollback switch (remove it and conf 0.0 blocks at both layers).
    Sizing note (go-live review 2026-10-31): the live sizing path is ATR
    equal-risk (risk_pct x equity / stop distance) — independent of the 0.0
    confidence. The legacy equity-fraction branch DOES tier by confidence
    (`conviction_tiers`, and conf 0.0 would land on the SMALLEST tier, 0.7x),
    so if `conviction_sizing` is ever flipped on alongside ATR sizing off, lane
    entries size at the lowest tier — conservative, never inflated.
    """
    ts = int(spec.get("ts") or time.time() * 1000)
    coin = str(spec.get("coin") or "")
    tag = str(spec.get("cohort_tag") or "aligned_short_live")
    return {
        "id": f"lane-{tag}-{coin}-{ts}",
        "coin": coin,
        "verdict": "SHORT",
        "side": "short",
        "confidence": 0.0,
        "composite_score": spec.get("comp"),
        "mid": spec.get("mid"),
        "primary_model": LANE_LIVE_MODEL,
        "cohort_tag": tag,
        "_lane_tag": tag,
        "perception_id": f"{coin}-lane-{ts}",
        "created_at": ts,
        "reasoning": (
            f"[aligned-short-lane] mechanical rule, NO seat call: "
            f"arm={spec.get('arm')}, "
            f"mom6h_net={float(spec.get('mom6h_net', 0) or 0):+.1f}%, "
            f"ema4h bucket={spec.get('ema4h_bucket')}, "
            f"btc drift={float(spec.get('btc_tape_drift', 0) or 0):+.2f}% "
            f"vol={float(spec.get('btc_tape_vol', 0) or 0):+.2f}% "
            f"net6h={float(spec.get('btc_net6h', 0) or 0):+.2f}%"
            + (f" tape_state={spec['tape_state']}"
               if spec.get("tape_state") else "")
        ),
    }
