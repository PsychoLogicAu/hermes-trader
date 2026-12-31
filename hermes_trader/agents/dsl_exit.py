"""DSL (Dynamic Stop-Loss) exit engine.

Manages exit logic for open positions with a two-phase design:

  Phase 1 — Loss protection from entry until price moves up `protect_pct`.
  Phase 2 — Profit locking with tiered retrace thresholds once PnL is positive.

Unlike a plain SL order, DSL trails upward as price rises and only exits
when the mark price breaches the computed floor.

Phase 1 (Loss protection):
  - max_loss_pct below entry → hard stop
  - protect_pct above entry → transition to Phase 2
  - min(profit_floor, entry - max_loss)

Phase 2 (Profit locking):
  - trailing floor at entry + (peak - entry) * (1 - retrace_pct)
  - retrace_pct increases with unrealized profit (tiers)
  - hard_timeout after entry → emergency exit

Usage:
    dsl = ExitPolicy(max_loss_pct=3.0, protect_pct=1.5, ...)
    verdict = dsl.check(position_entry_price, current_mark_price, entry_time)
    if verdict.exit:
        close_position(reason=verdict.reason)
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from decimal import (
    Decimal, InvalidOperation, MAX_EMAX, MAX_PREC, MIN_EMIN, localcontext,
)
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Tuple

from hermes_trader.agents.risk_gates import _shadow_finite_float

logger = logging.getLogger(__name__)

_POSITION_SHRINK_FACTOR = Decimal("0.995")


def is_position_shrink(old_size: Any, new_size: Any) -> bool:
    """Return whether a positive size shrank by strictly more than 0.5%.

    Decimal and Fraction operands make the exact 0.995 boundary independent of
    binary-float multiplication rounding and caller decimal context.  Non-numeric,
    non-finite, and non-positive inputs are not shrink evidence.
    """
    if isinstance(old_size, Fraction) or isinstance(new_size, Fraction):
        try:
            # Existing Fraction operands need no string round-trip.  Avoiding
            # that round-trip prevents Python's integer-string digit limit from
            # turning a valid large rational below-boundary shrink into False.
            old_exact = (old_size if isinstance(old_size, Fraction)
                         else Fraction(str(old_size)))
            new_exact = (new_size if isinstance(new_size, Fraction)
                         else Fraction(str(new_size)))
        except (ArithmeticError, TypeError, ValueError):
            return False
        if old_exact <= 0 or new_exact <= 0 or new_exact > old_exact:
            return False
        return new_exact < old_exact * Fraction(199, 200)
    try:
        old = Decimal(str(old_size))
        new = Decimal(str(new_size))
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        return False
    if (not old.is_finite() or not new.is_finite()
            or old <= 0 or new <= 0):
        return False
    try:
        with localcontext() as ctx:
            # The product needs the old coefficient's digits plus the three
            # significant digits in 0.995.  Include the new operand's digits
            # as headroom and never inherit a caller's reduced precision.
            ctx.prec = min(
                MAX_PREC,
                max(28, len(old.as_tuple().digits)
                    + len(new.as_tuple().digits) + 10),
            )
            ctx.Emax = MAX_EMAX
            ctx.Emin = MIN_EMIN
            return new < old * _POSITION_SHRINK_FACTOR
    except (ArithmeticError, ValueError):
        return False


# Persist tracker state so a daemon restart doesn't lose peak/floor ratchets.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DSL_STATE_FILE = os.environ.get(
    "HERMES_DSL_STATE_FILE",
    os.path.join(_REPO_ROOT, ".dsl-state.json"),
)
_STATE_VERSION = 1


@dataclass
class RetraceTier:
    """A profit tier with its own retrace threshold.

    Example: when price is 10% above entry, retrace threshold is 30% —
    so the floor trails at entry + (peak - entry) * (1 - 0.30).
    """
    pct_above_entry: float  # Min profit % above entry to activate this tier
    retrace_threshold: float  # Fraction of peak profit to give back (0-1)


@dataclass
class ExitVerdict:
    """Result of a DSL floor check."""
    exit: bool = False
    reason: str = ""
    floor_price: Optional[float] = None
    peak_price: Optional[float] = None
    phase: str = ""  # "phase1" or "phase2"
    unrealized_pct: float = 0.0  # spot price-move %, not leveraged
    coin: str = ""
    position_side: str = ""  # "long" or "short" (distinct from `phase`)
    leverage: int = 1


@dataclass
class ExitPolicy:
    """DSL exit policy configuration.

    Tuning profiles:
      Conservative: max_loss_pct=5, retrace=10, protect=3, hard_timeout=360min
      Moderate:     max_loss_pct=2.5, retrace=7, protect=1.5, hard_timeout=180min
      Aggressive:   max_loss_pct=1.5, retrace=5, protect=0.8, hard_timeout=90min
    """
    max_loss_pct: float = 2.5  # Max loss SPOT % below entry (hard stop)
    # Max loss ROE (margin) % — leverage-aware safety net. At 40x leverage a
    # 2.5% spot move = 100% ROE = entire margin gone, so the spot threshold
    # alone is meaningless on high-lev trades. The effective floor used at
    # check time is min(max_loss_pct, max_loss_roe_pct / leverage). Set to a
    # high value (e.g. 100) to disable the leveraged cap and use spot only.
    max_loss_roe_pct: float = 50.0
    protect_pct: float = 1.5  # Price must rise this % above entry before Phase 2
    retrace_threshold: float = 0.30  # Give back 30% of peak profit (Phase 2 default)
    hard_timeout_minutes: float = 180.0  # Emergency exit after this long
    # ── Breakeven ratchet (guaranteed-profit lock) ──────────────────────
    # Once a position's PEAK profit clears `breakeven_trigger_pct` (spot %),
    # the trailing floor may never fall below `breakeven_lock_pct` (spot %)
    # above entry. This is strictly risk-REDUCING on the upside: it only ever
    # raises the floor (for longs), never touches max_loss, and never affects
    # a position that hasn't yet reached the arm threshold. It targets the
    # documented leak where medium winners (peak +2–4%) round-trip back to
    # ~flat before the retrace floor catches them. Disabled when trigger<=0.
    breakeven_trigger_pct: float = 0.0  # Peak spot % that arms the lock (0 = off)
    breakeven_lock_pct: float = 0.0     # Floor spot % above entry once armed
    # ── ATR-scaled primary stop (volatility-aware max_loss) ─────────────
    # A fixed max_loss_pct is wrong across a universe whose 4h ATR spans
    # 0.8%–5%: it's noise-tight on volatile coins and slack on quiet ones.
    # When enabled, the Phase-1 stop becomes `atr_stop_mult × entry_atr_pct`
    # (the coin's ATR as a % of entry price, captured once at registration),
    # clamped to [atr_stop_floor_pct, atr_stop_ceiling_pct]. The leverage-aware
    # max_loss_roe_pct cap still applies on top. Positions registered without
    # an ATR (entry_atr_pct<=0) fall back to the fixed max_loss_pct.
    atr_stop_enabled: bool = False
    atr_stop_mult: float = 1.5
    atr_stop_floor_pct: float = 1.0
    atr_stop_ceiling_pct: float = 4.0
    # ── Stale-flat timeout (slot opportunity cost) ──────────────────────
    # Cut a position that has NEVER armed phase-2 (peak profit < protect_pct)
    # after this many minutes — it is statistically a drifter occupying a
    # scarce slot. Evidence 2026-06-12: ETH held 20h below protect at -6% ROE
    # while SIX breakout-override candidates (incl. xyz:RKLB) died at
    # max_concurrent. Positions that ever reached protect are EXEMPT (the
    # hard_timeout bucket's +3.41% avg is driven by agers that peaked).
    # 0 = off.
    stale_flat_timeout_minutes: float = 0.0
    # Contention floor for the stale-flat timeout (upstream 43fcd9581781,
    # LIT post-mortem): its only purpose is freeing capital for QUEUED
    # candidates, which exist when the book is full. Below this many active
    # trackers the position keeps its protect/stop/hard-timeout exits and
    # rides. 0 restores unconditional behavior.
    stale_flat_min_positions: int = 3
    # Deep-negative stale-flat SHADOW clause (B.37-B, 2026-10-07): when the
    # book is BELOW the contention floor the stale-flat timeout above never
    # fires, so a never-armed deep bleeder rides to the max_loss stop (the
    # ADA 2026-10-06 shape). This clause logs what a deep-negative cut would
    # have done — shadow accrual only, never exits (replay n=36: net-negative
    # at every depth; A live first, revisit with accrual data). Shape:
    # {"enabled": bool, "depth_pct": float}; {} = inert.
    stale_flat_deep_release: Dict[str, Any] = field(default_factory=dict)
    phase2_tiers: List[RetraceTier] = field(default_factory=lambda: [
        RetraceTier(5.0, 0.30),   # 5% profit → give back 30%
        RetraceTier(10.0, 0.40),  # 10% profit → lock tighter, give back 40%
        RetraceTier(20.0, 0.50),  # 20% profit → lock even tighter
        RetraceTier(50.0, 0.60),  # 50% profit → lock most profit
    ])
    consecutive_breaches_required: int = 1  # Number of consecutive floor breaches before exit
    # ── Patch A: don't exit inside the noise band (sub-first-tier) ──────────
    # Phase-3 finding: on strong movers we trailing-exited at +0.6–1.2% (the 0.30
    # give-back applied to a barely-green position) while the trend kept running,
    # then re-bought higher and stopped at the top. Below the FIRST phase-2 tier,
    # if a floor breach would fire but the pull-back from peak is still INSIDE the
    # name's volatility noise band, HOLD — let it clear the tier (real trend) or
    # fall to the hard max_loss stop (which is checked earlier and NOT suppressed).
    # The band is ATR-RELATIVE (noise_band_atr_mult × entry_atr_pct), not a
    # hardcoded %, so it generalizes across vol regimes. Same class of fix as the
    # old too-tight 1.2% stop: exiting inside the noise band is -EV churn.
    noise_band_enabled: bool = False
    noise_band_atr_mult: float = 1.0  # pull-back tolerated = this × entry ATR% (only sub-first-tier)
    # NOTE: the old "Trailing TP" (server-side TP trail, config key
    # dsl_exit.trailing_tp) was culled in chore/cull-trailing-tp: the book's
    # runners top out ~+11% spot while the trail TP (peak*0.97) only beat the
    # DSL retrace floor above ~+13.6% peaks, and short-side trails were always
    # rejected by adjust_tp_order's longs-only parameter guard. Runner
    # protection = scale-out TP + DSL retrace floor (0.25/0.35/0.40 tiers).
    # ── Floor-exit grace window (2026-09-08, SOPH hair-trigger fix) ────────
    # For the first `floor_exit_grace_sec` seconds after entry, FLOOR-based
    # exits (breakeven ratchet / phase-1 / phase-2 retrace breach) cannot
    # fire — the position keeps re-ratcheting peak/floor state, but the
    # breach check is suppressed. The catastrophic stops are UNAFFECTED:
    # max_loss (checked earlier, returns before this gate) and the
    # exchange-side 1.5x-ATR backup SL remain fully armed during the grace.
    # Motivation: the first daemon tick after entry ratchets the peak to the
    # ENTRY CANDLE'S high, which includes the pre-fill spike the order was
    # chasing; the breakeven lock then arms on a wick the position never
    # owned and a pull back to entry kills the trade in <60s (SOPH 09-07
    # 18:08 UTC held 12s / 09-08 03:51 UTC held 24s, both floor_breach at
    # ~entry while price ran +3.7–11.5% spot afterward). The peak-seed fix
    # (fast_exit_pass first-tick mid-seed) addresses the root cause; this
    # grace is the belt-and-suspenders net for any other sub-first-tier
    # noise exit in the first seconds. 0 = off.
    floor_exit_grace_sec: float = 0.0


def dsl_spot_cap(pol: ExitPolicy, entry_atr_pct: float = 0.0) -> Tuple[float, bool]:
    """The Phase-1 max-loss cap in SPOT % terms, BEFORE the leverage-aware ROE cap.

    Returns `(cap, atr_scaled)`: the ATR-scaled cap when `atr_stop` is enabled AND
    this position captured an entry ATR (clamped to floor/ceiling so an ATR spike at
    entry cannot set an unbounded stop), otherwise the fixed `max_loss_pct`.
    `atr_scaled` is what the caller's log line marks `[atr]`.

    Split out (board t_fd8e13ed) because the level has a SECOND consumer now: the
    executor rests the only exchange-side stop here, so the exchange-side and
    loop-side stops must be the same number by construction, not by copy-paste.
    """
    if pol.atr_stop_enabled and entry_atr_pct > 0:
        return (min(max(float(entry_atr_pct) * float(pol.atr_stop_mult),
                        float(pol.atr_stop_floor_pct)),
                    float(pol.atr_stop_ceiling_pct)), True)
    return float(pol.max_loss_pct), False


def effective_max_loss_spot_pct(pol: ExitPolicy, leverage: int,
                                entry_atr_pct: float = 0.0) -> float:
    """The effective DSL hard stop in SPOT %: the spot cap and the ROE/margin cap
    combine as `min(spot_cap, max_loss_roe_pct / leverage)` — whichever fires first.

    Single source of truth for "where is the stop for THIS position". Consumers:
    DSLTracker.check (the loop-side stop) and the executor's server-side backup SL
    (board t_fd8e13ed). Pinned by tests/test_backup_sl_dsl_level.py against the
    level the tracker actually fires at, so the two can never drift apart silently.
    """
    cap, _ = dsl_spot_cap(pol, entry_atr_pct)
    lev = max(1, int(leverage) or 1)
    return float(min(cap, float(pol.max_loss_roe_pct) / lev))


class DslConfigError(ValueError):
    """The dsl_exit config block is malformed. Callers must REFUSE the entry
    (or fall back to a logged default) — never coerce with bool()/float()
    truthiness, which turns a hand-written "false" into ENABLED.
    (Independent review deleg_7b772f90: string 'false' sized $176.67 at a 3%
    ATR stop where boolean false sized $1060 at the configured 0.5% cap.)"""


def _dsl_finite_float(value: Any, key: str):
    """Absent/None -> None (the caller applies the ExitPolicy default). A real
    number or numeric string -> float. Anything else (bool, NaN/inf,
    non-numeric string) -> DslConfigError."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise DslConfigError(f"{key} must be a number, got boolean {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise DslConfigError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(out):
        raise DslConfigError(f"{key} must be finite, got {value!r}")
    return out


def _dsl_mapping(value: Any, key: str) -> Dict[str, Any]:
    """Return a mapping for a nested DSL block, or refuse malformed shapes."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise DslConfigError(
            f"{key} must be a mapping, got {type(value).__name__} {value!r}")
    return value


def _dsl_bool(value: Any, key: str, default: bool = False,
              allow_none: bool = True) -> bool:
    """Require a real JSON boolean; never use truthiness for config flags."""
    if value is None and allow_none:
        return default
    if not isinstance(value, bool):
        raise DslConfigError(
            f"{key} must be a boolean (true/false), got {value!r}")
    return value


def _dsl_int(value: Any, key: str, default: int) -> int:
    """Normalize a finite integer config value without silent truncation."""
    if value is None:
        return default
    number = _dsl_finite_float(value, key)
    if number is None:
        return default
    if not number.is_integer():
        raise DslConfigError(f"{key} must be an integer, got {value!r}")
    return int(number)


def _dsl_int_or_default(value: Any, key: str, default: int) -> int:
    """Legacy stale-flat knob: malformed values fail open to the class default.

    This field has an existing contract that entry still executes with the default
    when the value is unusable. Normalize it here so the post-order int() cannot
    raise, without changing that contract.
    """
    try:
        number = _dsl_finite_float(value, key)
        if number is None:
            return default
        if isinstance(value, str):
            # Legacy int(raw or 0) rejects fractional numeric strings such as
            # "1.5" and "7.0"; do not silently accept them as floats.
            return int(value)
        return int(number)
    except (DslConfigError, TypeError, ValueError, OverflowError):
        return default


def _dsl_tiers(raw: Any, key: str) -> List[Dict[str, float]]:
    """Validate and normalize phase-2 tier dictionaries before RetraceTier(**t)."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise DslConfigError(
            f"{key} must be a list, got {type(raw).__name__} {raw!r}")
    out: List[Dict[str, float]] = []
    for index, tier in enumerate(raw):
        tier_key = f"{key}[{index}]"
        if not isinstance(tier, dict):
            raise DslConfigError(
                f"{tier_key} must be a mapping, got {type(tier).__name__} {tier!r}")
        unknown = set(tier) - {"pct_above_entry", "retrace_threshold"}
        if unknown:
            raise DslConfigError(f"{tier_key} has unknown keys: {sorted(unknown)!r}")
        if "pct_above_entry" not in tier or "retrace_threshold" not in tier:
            raise DslConfigError(
                f"{tier_key} must contain pct_above_entry and retrace_threshold")
        pct = _dsl_finite_float(tier["pct_above_entry"],
                                f"{tier_key}.pct_above_entry")
        retrace = _dsl_finite_float(tier["retrace_threshold"],
                                    f"{tier_key}.retrace_threshold")
        if pct is None or retrace is None:
            raise DslConfigError(f"{tier_key} values must not be null")
        out.append({"pct_above_entry": pct, "retrace_threshold": retrace})
    return out


def normalize_dsl_config(dsl_cfg: Dict[str, Any] | None) -> Dict[str, Any]:
    """Validate and normalize the complete `.agent-config.json` dsl_exit block.

    The executor calls this before ANY order is placed and refuses the entry on
    DslConfigError. Numeric fields and tier entries are normalized to finite
    floats so every later reader sees the same values. Nested blocks and flags
    are validated too: a malformed phase2_tiers/regime_aware/noise_band value
    must never survive to post-order RetraceTier or ExitPolicy construction.
    Absent keys retain the existing class defaults; numeric strings are accepted
    and coerced, while booleans, non-finite numbers, and malformed shapes refuse.
    """
    if dsl_cfg is None:
        dsl_cfg = {}
    if not isinstance(dsl_cfg, dict):
        raise DslConfigError(
            f"dsl_exit must be a mapping, got {type(dsl_cfg).__name__} {dsl_cfg!r}")

    # Preserve unrelated keys, but replace every key consumed by the entry path
    # with its validated/normalized value.
    out: Dict[str, Any] = dict(dsl_cfg)
    for key, default in (
            ("max_loss_pct", ExitPolicy.max_loss_pct),
            ("max_loss_roe_pct", ExitPolicy.max_loss_roe_pct),
            ("protect_pct", ExitPolicy.protect_pct),
            ("retrace_threshold", ExitPolicy.retrace_threshold),
            ("hard_timeout_minutes", ExitPolicy.hard_timeout_minutes),
            ("breakeven_trigger_pct", ExitPolicy.breakeven_trigger_pct),
            ("breakeven_lock_pct", ExitPolicy.breakeven_lock_pct),
            ("stale_flat_timeout_minutes", 0.0),
            ("floor_exit_grace_sec", 0.0),
            ("fast_exit_interval_sec", 15.0)):
        value = _dsl_finite_float(dsl_cfg.get(key), f"dsl_exit.{key}")
        out[key] = default if value is None else value

    if "stale_flat_min_positions" in dsl_cfg and dsl_cfg["stale_flat_min_positions"] is None:
        # Preserve the existing explicit-null behavior: None means no floor.
        out["stale_flat_min_positions"] = 0
    else:
        out["stale_flat_min_positions"] = _dsl_int_or_default(
            dsl_cfg.get("stale_flat_min_positions"),
            "dsl_exit.stale_flat_min_positions",
            ExitPolicy.stale_flat_min_positions)
    raw_breaches = dsl_cfg.get("consecutive_breaches_required")
    out["consecutive_breaches_required"] = (
        1 if raw_breaches is None or
        (raw_breaches == 0 and not isinstance(raw_breaches, bool))
        else _dsl_int(raw_breaches, "dsl_exit.consecutive_breaches_required", 1))

    if "phase2_tiers" in dsl_cfg:
        out["phase2_tiers"] = _dsl_tiers(
            dsl_cfg["phase2_tiers"], "dsl_exit.phase2_tiers")

    atr_raw = _dsl_mapping(dsl_cfg.get("atr_stop"), "dsl_exit.atr_stop")
    atr: Dict[str, Any] = dict(atr_raw)
    # Preserve the stricter existing rule for this flag: explicit null is invalid.
    atr["enabled"] = _dsl_bool(atr_raw.get("enabled", False),
                               "dsl_exit.atr_stop.enabled", allow_none=False)
    for key, default in (("atr_mult", ExitPolicy.atr_stop_mult),
                         ("floor_pct", ExitPolicy.atr_stop_floor_pct),
                         ("ceiling_pct", ExitPolicy.atr_stop_ceiling_pct)):
        value = _dsl_finite_float(atr_raw.get(key), f"dsl_exit.atr_stop.{key}")
        atr[key] = default if value is None else value
    out["atr_stop"] = atr

    deep_raw = _dsl_mapping(dsl_cfg.get("stale_flat_deep_release"),
                            "dsl_exit.stale_flat_deep_release")
    deep: Dict[str, Any] = dict(deep_raw)
    deep["enabled"] = _dsl_bool(deep_raw.get("enabled"),
                                "dsl_exit.stale_flat_deep_release.enabled")
    depth = _dsl_finite_float(deep_raw.get("depth_pct"),
                              "dsl_exit.stale_flat_deep_release.depth_pct")
    deep["depth_pct"] = 0.0 if depth is None else depth
    out["stale_flat_deep_release"] = deep

    noise_raw = _dsl_mapping(dsl_cfg.get("noise_band"), "dsl_exit.noise_band")
    noise: Dict[str, Any] = dict(noise_raw)
    noise["enabled"] = _dsl_bool(noise_raw.get("enabled"), "dsl_exit.noise_band.enabled")
    mult = _dsl_finite_float(noise_raw.get("atr_mult"), "dsl_exit.noise_band.atr_mult")
    noise["atr_mult"] = ExitPolicy.noise_band_atr_mult if mult is None else mult
    out["noise_band"] = noise

    regime_raw = _dsl_mapping(dsl_cfg.get("regime_aware"), "dsl_exit.regime_aware")
    regime: Dict[str, Any] = dict(regime_raw)
    regime["enabled"] = _dsl_bool(regime_raw.get("enabled"),
                                  "dsl_exit.regime_aware.enabled")
    scope = regime_raw.get("scope")
    if scope is not None and not isinstance(scope, str):
        raise DslConfigError(
            f"dsl_exit.regime_aware.scope must be a string, got {scope!r}")
    regime["scope"] = scope if scope is not None else ""
    trend_raw = _dsl_mapping(regime_raw.get("trend_ride"),
                             "dsl_exit.regime_aware.trend_ride")
    trend: Dict[str, Any] = dict(trend_raw)
    for key, default in (("protect_pct", 3.0), ("retrace_threshold", 0.55)):
        value = _dsl_finite_float(
            trend_raw.get(key), f"dsl_exit.regime_aware.trend_ride.{key}")
        trend[key] = default if value is None else value
    if "phase2_tiers" in trend_raw:
        trend["phase2_tiers"] = _dsl_tiers(
            trend_raw["phase2_tiers"],
            "dsl_exit.regime_aware.trend_ride.phase2_tiers")
    regime["trend_ride"] = trend
    out["regime_aware"] = regime
    return out


def effective_max_loss_from_config(dsl_cfg: Dict[str, Any] | None, leverage: int,
                                   entry_atr_pct: float = 0.0) -> float:
    """Same maths read straight from the `.agent-config.json` dsl_exit block, with
    the ExitPolicy class defaults for absent keys.

    For call sites that run BEFORE an ExitPolicy object exists — the pre-sizing
    liquidation-reachability clamp and the primary-stop equal-risk sizing
    (executor). Key names mirror `_policy_from_config` (the atr_stop sub-block
    uses `enabled`/`atr_mult`/`floor_pct`/`ceiling_pct`). Both go through
    normalize_dsl_config, so a malformed block raises DslConfigError here
    instead of bool()/float() truthiness or a bare TypeError."""
    norm = normalize_dsl_config(dsl_cfg)
    atr = norm["atr_stop"]
    return effective_max_loss_spot_pct(
        ExitPolicy(
            max_loss_pct=norm["max_loss_pct"],
            max_loss_roe_pct=norm["max_loss_roe_pct"],
            atr_stop_enabled=atr["enabled"],
            atr_stop_mult=atr["atr_mult"],
            atr_stop_floor_pct=atr["floor_pct"],
            atr_stop_ceiling_pct=atr["ceiling_pct"],
        ),
        leverage, entry_atr_pct)


def _shadow_config() -> Dict[str, Any]:
    """Read root shadow-signal blocks from live config. Fail-open: {} on any problem."""
    try:
        from hermes_trader.agents.config_store import read_agent_config
        cfg = read_agent_config()
        if isinstance(cfg, dict):
            return cfg
    except Exception as e:  # noqa: BLE001 — shadow accrual must never break the loop
        logger.debug(f"[dsl] shadow config read failed: {e}")
    return {}


class DSLTracker:
    """Tracks DSL state for a single open position.

    Must be called on every price tick (e.g., from the scan loop's WS mids).
    """
    def __init__(self, coin: str, side: str, entry_px: float,
                 entry_time: float, policy: Optional[ExitPolicy] = None,
                 leverage: int = 1, entry_atr_pct: float = 0.0) -> None:
        self.coin = coin
        self.side = side  # "long" | "short"
        self.entry_px = entry_px
        self.entry_time = entry_time
        self.policy = policy or ExitPolicy()
        self.leverage = int(leverage) if leverage else 1
        # ATR as % of entry price, captured ONCE at registration so the stop
        # width is stable for the life of the trade (never recomputed per tick).
        self.entry_atr_pct = float(entry_atr_pct or 0.0)

        # State
        self.peak_px = entry_px
        # Best price seen via SAMPLED MARKS only (every check() tick) — never
        # ratcheted from candle extremes. `peak_px` includes intrabar wicks
        # (ratchet_peak, GRASS 2026-08-26), so "peak_px >= protect_pct" does
        # NOT mean the phase-2 floor ever armed: arming happens in check() on
        # the sampled mark. CHIP 2026-10-06: wick ratcheted peak to exactly
        # protect (1.0%) while the best mark was +0.77%, so the ai_close
        # slot-defer guard (executor._ai_close_slot_defer_check) read a wick
        # as "armed" and let an LLM stale-close through. Consumers that need
        # the same arming semantics as check() must use mark_peak_px.
        self.mark_peak_px = entry_px
        self.consecutive_breaches = 0
        self._last_floor: Optional[float] = None
        # Last-seen exchange position size (abs szi). 0.0 = unknown (legacy
        # state / pre-first-reconcile) — adopted silently on the next
        # rehydrate. Used to detect position ADDS so entry_px can be
        # refreshed to the exchange's average (P0 bug 2026-07-13, upstream
        # f94156259ec5: a manual add left the tracker on the FIRST fill's
        # entry, so every floor, stop, and PnL read ran off the wrong basis —
        # SKHY showed +6.44% ROE on a trade that realized -$0.29).
        self.size = 0.0
        # Last mark price seen by check() (every fast-exit tick). Lets the
        # research prompt show a held coin's CURRENT PnL, not just its one-way
        # peak ("best move since entry"). 2026-09-11 VVV long: the annotation
        # showed "best move +0.2%" for the whole 80min hold while the position
        # sank to −5%, so every scan read it as "barely moved" and the model
        # never CLOSEd it. None until the first check() tick (also after a
        # restart, until the next tick rehydrates a live mark).
        self.last_mark_px: Optional[float] = None
        # A/B shadow-signal accrual flags (one log per position per signal; persisted)
        self._early_cut_shadow_logged = False
        self._paired_stop_shadow_logged = False

    def refresh_entry_basis(self, new_entry_px: float, new_size: float) -> None:
        """Adopt the exchange's average entryPx after a position ADD.

        Floors/stops need no explicit recompute — every check() derives them
        from entry_px/peak_px fresh — but peak_px is clamped to the new basis
        so a long added above its old peak (or short below) doesn't start
        with a negative profit range."""
        self.entry_px = float(new_entry_px)
        self.size = float(new_size)
        if self.is_long():
            self.peak_px = max(self.peak_px, self.entry_px)
            self.mark_peak_px = max(self.mark_peak_px, self.entry_px)
        else:
            self.peak_px = min(self.peak_px, self.entry_px)
            self.mark_peak_px = min(self.mark_peak_px, self.entry_px)

    def is_long(self) -> bool:
        return self.side == "long"

    def ratchet_peak(self, hi: Optional[float], lo: Optional[float]) -> bool:
        """Ratchet the peak from a candle's extreme (and/or a mid print).

        The mid-only peak (updated in check()) misses intrabar wicks that
        sample cadence can't see — GRASS 2026-08-26: the position spiked
        +1.37% inside one 5m candle and back, so the best SAMPLED mid was
        +0.73%, phase-2 never armed, and the trade rode out to the stale-flat
        timeout at a loss. Ratcheting from the last candle's high (longs) /
        low (shorts) means a wick can't be missed: the peak can only ever move
        in the ratchet direction, so a stale or duplicated extreme is
        harmless — worst case the floor is set a touch earlier.

        Args:
            hi: candle high and/or a current mid (a mid >= peak also counts).
            lo: candle low (shorts' ratchet side).
        Returns True if the peak moved (and state was persisted).
        """
        changed = False
        with _check_lock:
            if hi is not None:
                if self.is_long():
                    if hi > self.peak_px:
                        self.peak_px = hi
                        changed = True
                else:
                    if lo is not None and lo < self.peak_px:
                        self.peak_px = lo
                        changed = True
            elif lo is not None and not self.is_long() and lo < self.peak_px:
                self.peak_px = lo
                changed = True
        if changed:
            _save_state()
        return changed

    def _unrealized_pct(self, mark_px: float) -> float:
        if self.is_long():
            return (mark_px - self.entry_px) / self.entry_px * 100
        return (self.entry_px - mark_px) / self.entry_px * 100

    def _verdict(self, **kwargs: Any) -> ExitVerdict:
        """ExitVerdict pre-filled with coin/side/leverage so callers don't repeat."""
        return ExitVerdict(coin=self.coin, position_side=self.side,
                           leverage=self.leverage, **kwargs)

    def _active_tier(self, mark_px: float) -> RetraceTier:
        """Find the highest active retrace tier based on current profit."""
        upct = self._unrealized_pct(mark_px)
        active = RetraceTier(0.0, self.policy.retrace_threshold)  # default
        for tier in self.policy.phase2_tiers:
            if upct >= tier.pct_above_entry:
                active = tier
        return active

    def check(self, mark_px: float) -> ExitVerdict:
        """Evaluate DSL floor against current mark price. Call on every tick."""
        elapsed_min = (time.time() - self.entry_time) / 60
        upct = self._unrealized_pct(mark_px)
        is_long = self.is_long()
        pol = self.policy

        # Remember the live mark so the research prompt can show CURRENT PnL
        # (see last_mark_px). Updated before any early-return branch so even a
        # stale-flat/hard-timeout exit leaves the freshest mark behind.
        self.last_mark_px = mark_px

        # Update peak (for longs: highest price seen; for shorts: lowest)
        peak_changed = False
        if is_long and mark_px > self.peak_px:
            self.peak_px = mark_px
            peak_changed = True
        elif not is_long and mark_px < self.peak_px:
            self.peak_px = mark_px
            peak_changed = True
        # Mark-only peak (never wick-ratcheted) — the arming witness for
        # consumers that must match check()'s phase-2 arming semantics
        # (ai_close slot-defer guard). See mark_peak_px in __init__.
        if is_long and mark_px > self.mark_peak_px:
            self.mark_peak_px = mark_px
        elif not is_long and mark_px < self.mark_peak_px:
            self.mark_peak_px = mark_px

        # ── Effective max-loss in SPOT % terms ───────────────────────
        # Two thresholds combine into one effective floor:
        #   * `max_loss_pct`        — direct spot-% cap (e.g. 2.5%)
        #   * `max_loss_roe_pct`    — ROE/margin cap, divided by leverage
        # At 40x leverage, max_loss_roe_pct=50 → 1.25% spot cap, which is
        # MUCH tighter than max_loss_pct=2.5. The min() takes whichever
        # fires first. Without this leverage-aware check, a 40x BTC long
        # would happily lose 100% ROE before the 2.5% spot trigger.
        lev = max(1, self.leverage)
        # ATR-scaled stop: replaces the fixed spot cap when enabled AND this
        # tracker captured an ATR at registration; clamped so an ATR spike at
        # entry can't set an unbounded stop. ROE cap still applies after.
        # The maths moved into dsl_spot_cap()/effective_max_loss_spot_pct() because
        # the executor now rests the ONLY exchange-side stop at this same level
        # (board t_fd8e13ed) — loop-side and exchange-side stop must be one number.
        spot_cap, _ = dsl_spot_cap(pol, self.entry_atr_pct)  # label for reason strings
        # Single source of truth (independent review deleg_7b772f90): the
        # loop-side stop is the SAME helper the executor's backup SL and
        # pre-sizing use. The old local min(spot_cap, pol.max_loss_roe_pct / lev)
        # duplicate let a numeric-string ROE cap size/place successfully while
        # THIS line raised TypeError (str / int).
        effective_max_loss = effective_max_loss_spot_pct(pol, lev, self.entry_atr_pct)
        # Reason string surfaces both inputs so it's obvious post-hoc
        # which cap was binding for a given exit.

        # ── A/B shadow signals (log-only accrual) ─────────────────────
        # A: early-cut at -1.5% spot (shadow-only; never exits).
        # B: paired max_loss_pct 2.0 + risk_per_trade_pct 0.0021 (shadow-only;
        #    never resizes or exits live). Both read root config blocks.
        # Each signal gets its own try/except so a malformed A block cannot
        # suppress valid B accrual (and vice versa).
        try:
            _shadow_root = _shadow_config()
        except Exception as e:  # noqa: BLE001 — shadow accrual must never break the loop
            logger.debug(f"[dsl] shadow config read failed: {e}")
            _shadow_root = {}
        _shadow_flags_changed = False
        try:
            _early_cfg = _shadow_root.get("early_cut_shadow", {}) or {}
            if isinstance(_early_cfg, dict) and _early_cfg.get("enabled") is True \
                    and not self._early_cut_shadow_logged:
                _early_depth = _shadow_finite_float(_early_cfg.get("depth_pct"))
                if _early_depth is not None and _early_depth > 0 \
                        and math.isfinite(upct) and upct <= -_early_depth:
                    logger.warning(
                        f"[dsl][SHADOW] early_cut WOULD HAVE EXITED "
                        f"{self.coin}_{self.side} at {mark_px} "
                        f"({elapsed_min:.0f}min, unrealized {upct:+.2f}% <= "
                        f"-{_early_depth:.2f}%, entry {self.entry_px}, "
                        f"peak {self.peak_px}, leverage {lev}x) — NOT exiting "
                        f"(shadow accrual, A)")
                    self._early_cut_shadow_logged = True
                    _shadow_flags_changed = True
        except Exception as e:  # noqa: BLE001 — accrual must never break the loop
            logger.debug(f"[dsl] early_cut shadow accrual skipped: {e}")
        try:
            _paired_cfg = _shadow_root.get("paired_stop_sizing_shadow", {}) or {}
            if isinstance(_paired_cfg, dict) and _paired_cfg.get("enabled") is True \
                    and not self._paired_stop_shadow_logged:
                _shadow_max_loss = _shadow_finite_float(_paired_cfg.get("max_loss_pct"))
                if _shadow_max_loss is not None and _shadow_max_loss > 0 \
                        and math.isfinite(upct):
                    _shadow_eff = min(_shadow_max_loss, float(pol.max_loss_roe_pct) / lev)
                    _loss_pct = max(0.0, -upct)
                    if math.isfinite(_shadow_eff) and _loss_pct >= _shadow_eff:
                        logger.warning(
                            f"[dsl][SHADOW] paired_stop_sizing WOULD HAVE EXITED "
                            f"{self.coin}_{self.side} at {mark_px} "
                            f"({elapsed_min:.0f}min, loss {_loss_pct:.2f}% >= "
                            f"shadow cap {_shadow_eff:.2f}% spot; live cap "
                            f"{effective_max_loss:.2f}% spot; shadow max_loss_pct "
                            f"{_shadow_max_loss:.2f}%, roe_cap {pol.max_loss_roe_pct}/{lev}x) "
                            f"— NOT exiting (shadow accrual, B)")
                        self._paired_stop_shadow_logged = True
                        _shadow_flags_changed = True
        except Exception as e:  # noqa: BLE001 — accrual must never break the loop
            logger.debug(f"[dsl] paired_stop_sizing shadow accrual skipped: {e}")
        if _shadow_flags_changed:
            # Persist immediately: several live-exit early returns below do not
            # reach the normal floor/peak save path.
            _save_state()

        # ── Stale-flat timeout ────────────────────────────────────────
        # Only for positions that never armed phase-2: peak profit < protect.
        # AND only when the book is actually CONTENDED (counterfactual
        # 2026-07-11, n=28 closes: median +0.75% forfeited per close — LIT
        # closed flat at 19:35 and rallied +14% overnight — while the
        # timeout's whole purpose is freeing capital for a queue that, on a
        # small book, does not exist. Below the contention floor the position
        # keeps its protect/stop/hard-timeout exits and simply rides.)
        _stale_min_pos = int(getattr(pol, "stale_flat_min_positions", 3) or 0)
        if (pol.stale_flat_timeout_minutes > 0 and elapsed_min >= pol.stale_flat_timeout_minutes
                and len(_active_positions) >= _stale_min_pos):
            if is_long:
                peak_profit = (self.peak_px - self.entry_px) / self.entry_px * 100
            else:
                peak_profit = (self.entry_px - self.peak_px) / self.entry_px * 100
            if peak_profit < pol.protect_pct:
                return self._verdict(
                    exit=True,
                    reason=(f"stale_flat_timeout ({elapsed_min:.0f}min below protect; "
                            f"peak {peak_profit:.2f}% < {pol.protect_pct}%)"),
                    floor_price=None, peak_price=self.peak_px, phase="timeout",
                    unrealized_pct=upct,
                )

        # ── Deep-negative stale-flat SHADOW (B.37-B, 2026-10-07) ──────
        # The contention-floor gate above means an uncontended never-armed
        # bag rides to the max_loss stop even when it is deeply negative
        # (the ADA shape). Candidate fix: fire the stale-flat cut on an
        # UNCONTENDED book when the mark is beyond `deep_release_pct` spot.
        # n=36 replay (scratch/_b37_cf_replay_1007.py): net-NEGATIVE at every
        # depth -1.0..-2.5 vs pure defer (the age gate cuts recovering bags,
        # and clause A fires earlier on the same trades) — so this ships
        # SHADOW ONLY: log what it would have done, accrue the counterfactual,
        # never exit. Config: dsl_exit.stale_flat_deep_release
        # {enabled, depth_pct}; inert when missing.
        _deep_cfg = getattr(pol, "stale_flat_deep_release", None) or {}
        if (bool(_deep_cfg.get("enabled", False))
                and pol.stale_flat_timeout_minutes > 0
                and elapsed_min >= pol.stale_flat_timeout_minutes
                and len(_active_positions) < _stale_min_pos):
            _deep = float(_deep_cfg.get("depth_pct", 0.0) or 0.0)
            if _deep > 0 and upct <= -_deep:
                if is_long:
                    _peak = (self.peak_px - self.entry_px) / self.entry_px * 100
                else:
                    _peak = (self.entry_px - self.peak_px) / self.entry_px * 100
                if _peak < pol.protect_pct:
                    logger.warning(
                        f"[dsl][SHADOW] stale_flat_deep_release WOULD HAVE "
                        f"EXITED {self.coin}_{self.side} at {mark_px} "
                        f"({elapsed_min:.0f}min, unrealized {upct:+.2f}% <= "
                        f"-{_deep:.2f}%, peak {_peak:.2f}% < protect "
                        f"{pol.protect_pct}%, book {len(_active_positions)}/"
                        f"{_stale_min_pos} uncontended) — NOT exiting "
                        f"(shadow accrual, B.37-B)")

        # ── Hard timeout ──────────────────────────────────────────────
        if elapsed_min >= pol.hard_timeout_minutes:
            return self._verdict(
                exit=True, reason=f"hard_timeout ({elapsed_min:.0f}min)",
                floor_price=None, peak_price=self.peak_px, phase="timeout",
                unrealized_pct=upct,
            )

        # ── Compute floor ───────────────────────────────────────────
        # Floor only moves UP (for longs) — once it rises above entry,
        # it never falls back. This prevents giving back locked profit.
        if is_long:
            profit_pct = (mark_px - self.entry_px) / self.entry_px * 100
            loss_pct = (self.entry_px - mark_px) / self.entry_px * 100

            # Max loss check (uses leverage-aware effective floor)
            if loss_pct >= effective_max_loss:
                roe_loss = loss_pct * lev
                return self._verdict(
                    exit=True,
                    reason=(f"max_loss ({loss_pct:.2f}% spot / {roe_loss:.1f}% ROE "
                            f">= {effective_max_loss:.2f}% spot cap; "
                            f"spot_cap={spot_cap:.2f}{'[atr]' if (pol.atr_stop_enabled and self.entry_atr_pct > 0) else ''}, "
                            f"roe_cap={pol.max_loss_roe_pct}/{lev}x)"),
                    floor_price=self.entry_px * (1 - effective_max_loss / 100),
                    peak_price=self.peak_px, phase="phase1", unrealized_pct=upct,
                )

            if profit_pct >= pol.protect_pct:
                # Phase 2: floor = entry + profit_range * (1 - retrace)
                tier = self._active_tier(self.peak_px)  # Use PEAK for tier, not current
                profit_range = self.peak_px - self.entry_px
                floor = self.entry_px + profit_range * (1 - tier.retrace_threshold)
            else:
                # Phase 1: floor at effective max loss
                floor = self.entry_px * (1 - effective_max_loss / 100)
        else:
            # Short side
            profit_pct = (self.entry_px - mark_px) / self.entry_px * 100
            loss_pct = (mark_px - self.entry_px) / self.entry_px * 100

            if loss_pct >= effective_max_loss:
                roe_loss = loss_pct * lev
                return self._verdict(
                    exit=True,
                    reason=(f"max_loss ({loss_pct:.2f}% spot / {roe_loss:.1f}% ROE "
                            f">= {effective_max_loss:.2f}% spot cap; "
                            f"spot_cap={spot_cap:.2f}{'[atr]' if (pol.atr_stop_enabled and self.entry_atr_pct > 0) else ''}, "
                            f"roe_cap={pol.max_loss_roe_pct}/{lev}x)"),
                    floor_price=self.entry_px * (1 + effective_max_loss / 100),
                    peak_price=self.peak_px, phase="phase1", unrealized_pct=upct,
                )

            if profit_pct >= pol.protect_pct:
                tier = self._active_tier(self.peak_px)
                profit_range = self.entry_px - self.peak_px
                floor = self.entry_px - profit_range * (1 - tier.retrace_threshold)
            else:
                floor = self.entry_px * (1 + effective_max_loss / 100)

        # ── Breakeven ratchet ─────────────────────────────────────────
        # Once PEAK profit has cleared the arm threshold, clamp the floor to a
        # locked-in gain so the position can't round-trip back to flat. Uses
        # PEAK (not current) so a dip after a high doesn't disarm it. Long-only
        # raises the floor; short-only lowers it — never loosens either side.
        if pol.breakeven_trigger_pct > 0:
            if is_long:
                peak_profit_pct = (self.peak_px - self.entry_px) / self.entry_px * 100
                if peak_profit_pct >= pol.breakeven_trigger_pct:
                    floor = max(floor, self.entry_px * (1 + pol.breakeven_lock_pct / 100))
            else:
                peak_profit_pct = (self.entry_px - self.peak_px) / self.entry_px * 100
                if peak_profit_pct >= pol.breakeven_trigger_pct:
                    floor = min(floor, self.entry_px * (1 - pol.breakeven_lock_pct / 100))

        # Floor should never decrease for longs (or increase for shorts)
        prev_floor = self._last_floor
        if prev_floor is not None:
            if is_long:
                floor = max(floor, prev_floor)
            else:
                floor = min(floor, prev_floor)

        self._last_floor = floor
        if peak_changed or prev_floor != floor:
            _save_state()

        # ── Floor breach check ────────────────────────────────────────
        breached = (is_long and mark_px < floor) or (not is_long and mark_px > floor)
        # Grace window (2026-09-08 SOPH hair-trigger fix): for the first
        # `floor_exit_grace_sec` seconds after entry, a floor breach is
        # suppressed — the peak/floor state keeps ratcheting (so the net is
        # armed the moment the grace expires) but the exit cannot fire. This
        # is the belt-and-suspenders net behind the peak-seed fix in
        # fast_exit_pass. The catastrophic stops are UNAFFECTED: max_loss
        # returned earlier in this method, and the exchange-side 1.5x-ATR
        # backup SL sits independently of the DSL floor. Peak/floor state is
        # already persisted above this point, so a daemon restart mid-grace
        # resumes with the armed floor intact once the grace elapses.
        if breached and pol.floor_exit_grace_sec > 0 \
                and elapsed_min * 60 < pol.floor_exit_grace_sec:
            self.consecutive_breaches = 0
            self._last_floor = floor
            return self._verdict(
                exit=False,
                reason=f"floor_exit_grace ({int(elapsed_min * 60)}s < {int(pol.floor_exit_grace_sec)}s)",
                floor_price=floor, peak_price=self.peak_px,
                phase="phase1", unrealized_pct=upct,
            )
        # Patch A — noise-band suppression (sub-first-tier only). The hard
        # max_loss stop already returned above; this only governs the trailing
        # give-back of a barely-green position. If peak profit hasn't yet cleared
        # the first phase-2 tier AND the current pull-back from peak is inside the
        # ATR noise band, treat it as NOT breached (hold) so we don't concede
        # inside the noise. Requires an ATR captured at entry; degrades to current
        # behavior when absent.
        if breached and pol.noise_band_enabled and self.entry_atr_pct > 0:
            first_tier_pct = min((t.pct_above_entry for t in pol.phase2_tiers), default=3.0)
            peak_profit_pct = (abs(self.peak_px - self.entry_px) / self.entry_px) * 100
            pullback_pct = (abs(self.peak_px - mark_px) / self.entry_px) * 100
            band = pol.noise_band_atr_mult * self.entry_atr_pct
            if peak_profit_pct < first_tier_pct and pullback_pct <= band:
                self.consecutive_breaches = 0
                self._last_floor = floor
                return self._verdict(
                    exit=False, reason="noise_band_hold", floor_price=floor,
                    peak_price=self.peak_px,
                    phase="phase1", unrealized_pct=upct,
                )
        if breached:
            self.consecutive_breaches += 1
            if self.consecutive_breaches >= pol.consecutive_breaches_required:
                return self._verdict(
                    exit=True,
                    reason=f"floor_breach ({self.consecutive_breaches}x consec, floor={floor:.2f})",
                    floor_price=floor, peak_price=self.peak_px,
                    phase="phase2" if self._unrealized_pct(mark_px) >= pol.protect_pct else "phase1",
                    unrealized_pct=upct,
                )
        else:
            self.consecutive_breaches = 0

        return self._verdict(
            exit=False, reason="", floor_price=self._last_floor,
            peak_price=self.peak_px,
            phase="phase2" if self._unrealized_pct(mark_px) >= pol.protect_pct else "phase1",
            unrealized_pct=upct,
        )

    def status(self, mark_px: float) -> Dict[str, Any]:
        """Return current DSL status dict (for logging/MCP)."""
        verdict = self.check(mark_px)
        return {
            "coin": self.coin,
            "side": self.side,
            "entry_px": self.entry_px,
            "mark_px": mark_px,
            "peak_px": verdict.peak_price,
            "floor_px": verdict.floor_price,
            "unrealized_pct": round(verdict.unrealized_pct, 2),
            "phase": verdict.phase,
            "consecutive_breaches": self.consecutive_breaches,
            "exit": verdict.exit,
            "exit_reason": verdict.reason,
        }

# ── Global tracker registry ──────────────────────────────────────────

# Concurrency: the fast-exit daemon thread (trading_loop) and the main loop
# BOTH run DSL checks / registry writes, so two classes of race exist:
#   * two threads `check()` the SAME tracker → both see the floor breach,
#     both market-close (double-close).
#   * one thread iterates/rewrites the registry (register/deregister/_save_state)
#     while another mutates it → RuntimeError: dict changed size during
#     iteration, or a torn peak/floor written to disk.
# `_check_lock` serializes ALL per-tracker state mutations (check() + ratchet_peak);
# `_registry_lock` serializes registry add/remove/persist. `_registry_lock` is an
# RLock because rehydrate_from_exchange() calls load_state() (same thread).
# Hierarchy is always check → registry (a check that ratchets persists under
# registry); the registry lock NEVER requests the check lock, so no deadlock.
_check_lock = threading.Lock()
_registry_lock = threading.RLock()

_active_positions: Dict[str, DSLTracker] = {}
# Reconciliation evidence is journaled separately from the live tracker registry.
# A failed ledger append or a process restart must not erase the old-size/entry
# context needed to retry the same CLOSE or SCALE_OUT event.
_pending_reconciliations: Dict[str, Dict[str, Any]] = {}
_pending_state_invalid = False
_loaded_from_disk = False


def _tracker_to_dict(t: DSLTracker) -> Dict[str, Any]:
    return {
        "coin": t.coin,
        "side": t.side,
        "leverage": t.leverage,
        "entry_px": t.entry_px,
        "size": t.size,
        "entry_time": t.entry_time,
        "entry_atr_pct": t.entry_atr_pct,
        "peak_px": t.peak_px,
        "mark_peak_px": t.mark_peak_px,
        "consecutive_breaches": t.consecutive_breaches,
        "last_floor": t._last_floor,
        "early_cut_shadow_logged": t._early_cut_shadow_logged,
        "paired_stop_shadow_logged": t._paired_stop_shadow_logged,
        "policy": asdict(t.policy),
    }


def _validate_tracker_policy(policy: ExitPolicy) -> None:
    """Reject malformed persisted policy values before they reach stop math."""
    numeric_fields = (
        "max_loss_pct", "max_loss_roe_pct", "protect_pct", "retrace_threshold",
        "hard_timeout_minutes", "breakeven_trigger_pct", "breakeven_lock_pct",
        "atr_stop_mult", "atr_stop_floor_pct", "atr_stop_ceiling_pct",
        "stale_flat_timeout_minutes", "noise_band_atr_mult", "floor_exit_grace_sec",
    )
    for name in numeric_fields:
        if _position_finite_float(getattr(policy, name)) is None:
            raise ValueError(f"tracker policy {name} must be finite numeric")
    for name in ("atr_stop_enabled", "noise_band_enabled"):
        if not isinstance(getattr(policy, name), bool):
            raise ValueError(f"tracker policy {name} must be boolean")
    for name in ("stale_flat_min_positions", "consecutive_breaches_required"):
        raw = getattr(policy, name)
        number = _position_finite_float(raw)
        if number is None or number < 0 or not number.is_integer():
            raise ValueError(f"tracker policy {name} must be a nonnegative integer")
    if not isinstance(policy.phase2_tiers, list):
        raise ValueError("tracker policy phase2_tiers must be a list")
    for tier in policy.phase2_tiers:
        if not isinstance(tier, RetraceTier):
            raise ValueError("tracker policy tier must be an object")
        if (_position_finite_float(tier.pct_above_entry) is None
                or _position_finite_float(tier.retrace_threshold) is None):
            raise ValueError("tracker policy tier numerics must be finite")
    if not isinstance(policy.stale_flat_deep_release, dict):
        raise ValueError("tracker policy stale_flat_deep_release must be an object")
    deep = policy.stale_flat_deep_release
    if deep:
        if "enabled" in deep and not isinstance(deep["enabled"], bool):
            raise ValueError("tracker deep-release enabled must be boolean")
        if "depth_pct" in deep and _position_finite_float(deep["depth_pct"]) is None:
            raise ValueError("tracker deep-release depth_pct must be finite numeric")


def _validate_raw_policy_fields(raw: Dict[str, Any]) -> None:
    """Validate persisted policy values before any coercion/default fallback."""
    numeric_fields = (
        "max_loss_pct", "max_loss_roe_pct", "protect_pct", "retrace_threshold",
        "hard_timeout_minutes", "breakeven_trigger_pct", "breakeven_lock_pct",
        "atr_stop_mult", "atr_stop_floor_pct", "atr_stop_ceiling_pct",
        "stale_flat_timeout_minutes", "noise_band_atr_mult", "floor_exit_grace_sec",
    )
    for name in numeric_fields:
        if name in raw and _position_finite_float(raw[name]) is None:
            raise ValueError(f"tracker policy {name} must be finite numeric")
    for name in ("atr_stop_enabled", "noise_band_enabled"):
        if name in raw and not isinstance(raw[name], bool):
            raise ValueError(f"tracker policy {name} must be boolean")
    for name in ("stale_flat_min_positions", "consecutive_breaches_required"):
        if name in raw:
            number = _position_finite_float(raw[name])
            if number is None or number < 0 or not number.is_integer():
                raise ValueError(f"tracker policy {name} must be a nonnegative integer")
    if "phase2_tiers" in raw:
        raw_tiers = raw["phase2_tiers"]
        if not isinstance(raw_tiers, list):
            raise ValueError("tracker policy phase2_tiers must be a list")
        for tier in raw_tiers:
            if not isinstance(tier, dict):
                raise ValueError("tracker policy tier must be an object")
            if set(tier) != {"pct_above_entry", "retrace_threshold"}:
                raise ValueError("tracker policy tier must have numeric tuple fields")
            for field in ("pct_above_entry", "retrace_threshold"):
                if _position_finite_float(tier[field]) is None:
                    raise ValueError(f"tracker policy tier {field} must be finite numeric")
    if "stale_flat_deep_release" in raw:
        deep_raw = raw["stale_flat_deep_release"]
        if not isinstance(deep_raw, dict):
            raise ValueError("tracker policy stale_flat_deep_release must be an object")
        extra = set(deep_raw) - {"enabled", "depth_pct"}
        if extra:
            raise ValueError("tracker policy stale_flat_deep_release may only carry enabled/depth_pct")
        if "enabled" in deep_raw and not isinstance(deep_raw["enabled"], bool):
            raise ValueError("tracker deep-release enabled must be boolean")
        if "depth_pct" in deep_raw and _position_finite_float(deep_raw["depth_pct"]) is None:
            raise ValueError("tracker deep-release depth_pct must be finite numeric")


def _tracker_from_dict(d: Dict[str, Any]) -> DSLTracker:
    if not isinstance(d, dict):
        raise ValueError("tracker state row must be an object")
    coin = d.get("coin")
    side = d.get("side")
    if not isinstance(coin, str) or not coin or side not in ("long", "short"):
        raise ValueError("tracker coin/side must be a nonempty coin and long/short")
    if "policy" not in d:
        pol_raw: Dict[str, Any] = {}
    else:
        pol_raw = d["policy"]
    if not isinstance(pol_raw, dict):
        raise ValueError("tracker policy must be an object")
    pol_raw = dict(pol_raw)
    # Cull migration (chore/cull-trailing-tp): state files written by older
    # versions carry the trailing-TP fields; drop them so ExitPolicy(...)
    # doesn't choke on the removed kwargs and open positions still rehydrate.
    for _legacy in ("trailing_tp_enabled", "trail_pct_from_peak", "max_tp_pct_from_entry"):
        pol_raw.pop(_legacy, None)
    _validate_raw_policy_fields(pol_raw)
    numeric_fields = (
        "max_loss_pct", "max_loss_roe_pct", "protect_pct", "retrace_threshold",
        "hard_timeout_minutes", "breakeven_trigger_pct", "breakeven_lock_pct",
        "atr_stop_mult", "atr_stop_floor_pct", "atr_stop_ceiling_pct",
        "stale_flat_timeout_minutes", "noise_band_atr_mult", "floor_exit_grace_sec",
    )
    numeric_values = {
        name: (_position_finite_float(pol_raw[name]) if name in pol_raw
                else getattr(ExitPolicy, name))
        for name in numeric_fields
    }
    tiers = []
    raw_tiers = pol_raw.get("phase2_tiers", [])
    if raw_tiers:
        for rt in raw_tiers:
            tiers.append(RetraceTier(
                _position_finite_float(rt["pct_above_entry"]),
                _position_finite_float(rt["retrace_threshold"]),
            ))
    deep_raw = pol_raw["stale_flat_deep_release"] if "stale_flat_deep_release" in pol_raw else {}
    deep = dict(deep_raw)
    if "enabled" in deep:
        deep["enabled"] = deep["enabled"]
    if "depth_pct" in deep:
        deep["depth_pct"] = _position_finite_float(deep["depth_pct"])
    min_positions = int(_position_finite_float(
        pol_raw["stale_flat_min_positions"])) if "stale_flat_min_positions" in pol_raw else 3
    breaches = int(_position_finite_float(
        pol_raw["consecutive_breaches_required"])) \
        if "consecutive_breaches_required" in pol_raw else 1
    policy = ExitPolicy(
        max_loss_pct=numeric_values["max_loss_pct"],
        max_loss_roe_pct=numeric_values["max_loss_roe_pct"],
        protect_pct=numeric_values["protect_pct"],
        retrace_threshold=numeric_values["retrace_threshold"],
        hard_timeout_minutes=numeric_values["hard_timeout_minutes"],
        phase2_tiers=tiers if tiers else ExitPolicy().phase2_tiers,
        consecutive_breaches_required=breaches,
        breakeven_trigger_pct=numeric_values["breakeven_trigger_pct"],
        breakeven_lock_pct=numeric_values["breakeven_lock_pct"],
        atr_stop_enabled=pol_raw["atr_stop_enabled"] if "atr_stop_enabled" in pol_raw \
            else ExitPolicy.atr_stop_enabled,
        stale_flat_timeout_minutes=numeric_values["stale_flat_timeout_minutes"],
        stale_flat_min_positions=min_positions,
        stale_flat_deep_release=deep,
        atr_stop_mult=numeric_values["atr_stop_mult"],
        atr_stop_floor_pct=numeric_values["atr_stop_floor_pct"],
        atr_stop_ceiling_pct=numeric_values["atr_stop_ceiling_pct"],
        noise_band_enabled=pol_raw["noise_band_enabled"] if "noise_band_enabled" in pol_raw \
            else ExitPolicy.noise_band_enabled,
        noise_band_atr_mult=numeric_values["noise_band_atr_mult"],
        floor_exit_grace_sec=numeric_values["floor_exit_grace_sec"],
    )
    entry_px = _position_finite_float(d["entry_px"])
    if entry_px is None or entry_px <= 0:
        raise ValueError("tracker entry_px must be positive and finite")
    raw_entry_time = d.get("entry_time")
    if isinstance(raw_entry_time, bool):
        raise ValueError("tracker entry_time must be numeric")
    if raw_entry_time is None or raw_entry_time == "" or raw_entry_time == 0:
        entry_time = time.time()
    else:
        entry_time = _position_finite_float(raw_entry_time)
        if entry_time is None or entry_time < 0:
            raise ValueError("tracker entry_time must be nonnegative and finite")
    leverage = _position_leverage(d.get("leverage", 1), 1, legacy_zero=True)
    if leverage is None:
        raise ValueError("tracker leverage must be a positive integer or legacy default")
    _validate_tracker_policy(policy)
    entry_atr_pct = _position_finite_float_or_zero(d.get("entry_atr_pct", 0.0))
    if entry_atr_pct is None or entry_atr_pct < 0:
        raise ValueError("tracker entry_atr_pct must be nonnegative and finite")
    t = DSLTracker(coin, side, entry_px, entry_time, policy,
                   leverage=leverage, entry_atr_pct=entry_atr_pct)
    peak_px = _position_finite_float(d.get("peak_px", entry_px))
    if peak_px is None or peak_px <= 0:
        raise ValueError("tracker peak_px must be positive and finite")
    t.peak_px = peak_px
    # Legacy state files predate mark_peak_px — fall back to entry_px (the
    # conservative choice: a pre-existing position reads as never-armed to the
    # ai_close slot-defer guard until the next check() tick re-seeds it).
    mark_peak_px = _position_finite_float(d.get("mark_peak_px", entry_px))
    if mark_peak_px is None or mark_peak_px <= 0:
        raise ValueError("tracker mark_peak_px must be positive and finite")
    t.mark_peak_px = mark_peak_px
    # Legacy state files predate size tracking — 0.0 means "adopt silently on
    # the next rehydrate" (see DSLTracker.size).  Do not coerce booleans,
    # non-finite values, or nonzero underflow into a usable tracker size.
    if "size" in d and (d["size"] is None
                        or (isinstance(d["size"], str) and d["size"] == "")):
        raise ValueError("present tracker size must be numeric, not null/empty")
    size = _position_finite_float_or_zero(d.get("size", 0.0))
    if size is None or size < 0:
        raise ValueError("tracker size must be nonnegative and finite")
    t.size = size
    raw_breaches = d.get("consecutive_breaches", 0)
    breaches = _position_finite_float(raw_breaches)
    if breaches is None or breaches < 0 or not breaches.is_integer():
        raise ValueError("tracker consecutive_breaches must be a nonnegative integer")
    t.consecutive_breaches = int(breaches)
    lf = d.get("last_floor")
    if lf is not None:
        last_floor = _position_finite_float(lf)
        if last_floor is None or last_floor <= 0:
            raise ValueError("tracker last_floor must be positive and finite")
        t._last_floor = last_floor
    else:
        t._last_floor = None
    raw_early = d.get("early_cut_shadow_logged", False)
    raw_paired = d.get("paired_stop_shadow_logged", False)
    if not isinstance(raw_early, bool) or not isinstance(raw_paired, bool):
        raise ValueError("tracker shadow/paired flags must be boolean")
    t._early_cut_shadow_logged = raw_early
    t._paired_stop_shadow_logged = raw_paired
    return t


def _save_state() -> bool:
    """Atomically persist trackers and pending settlement evidence.

    The return value is new: callers that need a durable retry journal can
    refuse to mutate the live registry when the journal write fails.  Existing
    best-effort callers may ignore it.  The file is fsynced before replacement
    so a crash cannot turn a queued reconciliation into a missing event.
    """
    try:
        if _pending_state_invalid:
            logger.warning("[dsl] refusing to persist state with an invalid pending journal")
            return False
        with _registry_lock:
            payload = {
                "version": _STATE_VERSION,
                "saved_at": int(time.time() * 1000),
                "positions": [_tracker_to_dict(t) for t in _active_positions.values()],
                "pending_reconciliations": [
                    dict(rec) for rec in _pending_reconciliations.values()
                ],
            }
            tmp = f"{DSL_STATE_FILE}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, DSL_STATE_FILE)
        return True
    except Exception as e:
        logger.warning(f"[dsl] failed to persist state: {e}")
        return False


def load_state(force: bool = False) -> None:
    """Load persisted trackers into `_active_positions`.

    Idempotent by default (skips after the first call in a process). Pass
    `force=True` from read-only consumers like the web dashboard that need to
    pick up the latest disk state on every request — the trading loop is in a
    different process and writes through the same file.
    """
    global _loaded_from_disk, _pending_state_invalid
    if _loaded_from_disk and not force:
        return
    _loaded_from_disk = True
    with _registry_lock:
        try:
            with open(DSL_STATE_FILE, encoding="utf-8") as f:
                payload = json.load(f)
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"[dsl] state file unreadable, ignoring: {e}")
            return
        if not isinstance(payload, dict):
            logger.warning("[dsl] state payload is not an object; ignoring")
            return
        positions = payload.get("positions", [])
        if not isinstance(positions, list):
            logger.warning("[dsl] state positions are not a list; ignoring")
            return
        if force:
            _active_positions.clear()
            _pending_reconciliations.clear()
            _pending_state_invalid = False
        for d in positions:
            try:
                t = _tracker_from_dict(d)
                _active_positions[f"{t.coin}_{t.side}"] = t
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"[dsl] skipping malformed tracker entry: {e}")
        raw_pending = payload.get("pending_reconciliations", [])
        if not isinstance(raw_pending, list):
            _pending_state_invalid = True
            logger.warning("[dsl] pending reconciliation journal is not a list; preserving state")
            return
        for rec in raw_pending:
            key = _reconciliation_key(rec)
            if key is None:
                _pending_state_invalid = True
                logger.warning("[dsl] malformed pending reconciliation; preserving state")
                continue
            _pending_reconciliations[key] = dict(rec)
        if not force:
            logger.info(f"[dsl] rehydrated {len(_active_positions)} tracker(s) from disk")


def register_position(coin: str, side: str, entry_px: float,
                      entry_time: Optional[float] = None,
                      policy: Optional[ExitPolicy] = None,
                      leverage: int = 1,
                      entry_atr_pct: float = 0.0) -> DSLTracker:
    """Register a new position for DSL tracking."""
    key = f"{coin}_{side}"
    tracker = DSLTracker(coin, side, entry_px, entry_time or time.time(), policy,
                         leverage=leverage, entry_atr_pct=entry_atr_pct)
    with _registry_lock:
        _active_positions[key] = tracker
    _save_state()
    atr_note = ""
    pol = tracker.policy
    if pol.atr_stop_enabled and entry_atr_pct > 0:
        width = min(max(entry_atr_pct * pol.atr_stop_mult, pol.atr_stop_floor_pct),
                    pol.atr_stop_ceiling_pct)
        atr_note = f" atr_stop={width:.2f}% ({pol.atr_stop_mult}x ATR {entry_atr_pct:.2f}%)"
    logger.info(f"[dsl] Registered {key} @ {entry_px} ({leverage}x){atr_note}")
    return tracker


def active_position_coins() -> Dict[str, str]:
    """coin -> side for every coin with an active DSL tracker.

    Restart-safe backstop against re-entry stacking: the DSL registry rehydrates
    from disk on startup, so it knows a position is held even in the window where
    a live account read flakes/returns empty (which would otherwise let the
    re-entry guard fail open and pyramid the position).
    """
    return {t.coin: t.side for t in _active_positions.values()}


def deregister_position(coin: str, side: str) -> bool:
    """Remove a tracker (after a successful close). Returns True if removed."""
    key = f"{coin}_{side}"
    with _registry_lock:
        if key not in _active_positions:
            return False
        del _active_positions[key]
    _save_state()
    logger.info(f"[dsl] Deregistered {key}")
    return True


def _policy_from_config() -> ExitPolicy:
    """Build an ExitPolicy from the live .agent-config.json dsl_exit block.

    Mirrors the executor's entry-time policy construction so a SYNTHESIZED
    tracker (post-blackout reconcile) gets the SAME stops a fresh entry would,
    instead of the looser ExitPolicy() class defaults. Lazy import avoids a
    config_store <-> dsl_exit import cycle. Falls back to class defaults if the
    config can't be read."""
    try:
        from hermes_trader.agents.config_store import read_agent_config
        dsl = read_agent_config().get("dsl_exit", {})
        # Normalize FIRST (before any .get on dsl): numeric strings become
        # floats so the tracker loop never sees a str ROE cap, and
        # atr_stop.enabled must be a real bool. A malformed block raises
        # DslConfigError -> the logged default below; the executor refuses new
        # entries on the same error, so this fallback only covers synthesized
        # trackers for positions that are already open.
        norm = normalize_dsl_config(dsl)
        # Use the normalized block for every field, including nested tiers and
        # flags; reading the raw block here could reintroduce malformed values.
        dsl = norm
        tiers_raw = dsl.get("phase2_tiers")
        tiers = [RetraceTier(**t) for t in tiers_raw] if tiers_raw else None
        noise_cfg = dsl.get("noise_band", {}) or {}
        return ExitPolicy(
            max_loss_pct=norm["max_loss_pct"],
            max_loss_roe_pct=norm["max_loss_roe_pct"],
            protect_pct=dsl.get("protect_pct", ExitPolicy.protect_pct),
            retrace_threshold=dsl.get("retrace_threshold", ExitPolicy.retrace_threshold),
            hard_timeout_minutes=dsl.get("hard_timeout_minutes", ExitPolicy.hard_timeout_minutes),
            breakeven_trigger_pct=dsl.get("breakeven_trigger_pct", ExitPolicy.breakeven_trigger_pct),
            breakeven_lock_pct=dsl.get("breakeven_lock_pct", ExitPolicy.breakeven_lock_pct),
            atr_stop_enabled=norm["atr_stop"]["enabled"],
            atr_stop_mult=norm["atr_stop"]["atr_mult"],
            atr_stop_floor_pct=norm["atr_stop"]["floor_pct"],
            atr_stop_ceiling_pct=norm["atr_stop"]["ceiling_pct"],
            stale_flat_timeout_minutes=float(dsl.get("stale_flat_timeout_minutes", 0.0) or 0.0),
            stale_flat_min_positions=int(dsl.get("stale_flat_min_positions", 3) or 0),
            stale_flat_deep_release=dict(dsl.get("stale_flat_deep_release", {}) or {}),
            consecutive_breaches_required=int(dsl.get("consecutive_breaches_required", 1) or 1),
            noise_band_enabled=bool(noise_cfg.get("enabled", False)),
            noise_band_atr_mult=float(noise_cfg.get("atr_mult", ExitPolicy.noise_band_atr_mult)),
            floor_exit_grace_sec=float(dsl.get("floor_exit_grace_sec", 0.0) or 0.0),
            phase2_tiers=tiers if tiers else ExitPolicy().phase2_tiers,
        )
    except DslConfigError as e:
        logger.warning(f"[dsl] invalid dsl_exit config ({e}) — using class-default "
                       f"ExitPolicy; the executor refuses new entries on this config")
        return ExitPolicy()
    except Exception:
        return ExitPolicy()


def _position_finite_float(value: Any) -> Optional[float]:
    """Parse a position number using the shared strict ASCII/Decimal parser."""
    from hermes_trader import ledger

    return ledger._finite_number_float(value)


def _position_finite_float_or_zero(value: Any) -> Optional[float]:
    """Parse a tracker number, treating only missing/empty legacy values as zero."""
    if isinstance(value, bool):
        return None
    if value is None or (isinstance(value, str) and value == ""):
        return 0.0
    return _position_finite_float(value)


def _position_leverage(value: Any, default_leverage: Any, *,
                       legacy_zero: bool = False) -> Optional[int]:
    """Parse leverage without boolean/float truncation.

    Persisted legacy trackers may use missing, empty, or zero leverage as the
    old default of one.  That compatibility is opt-in: direct exchange and
    settlement records still reject zero rather than laundering it into a
    different position basis.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, dict):
        if "value" not in value:
            raw = None
        else:
            raw = value.get("value")
    else:
        raw = value
    if isinstance(raw, bool):
        return None
    if raw is None or raw == "":
        raw = default_leverage
    elif legacy_zero:
        legacy_number = _position_finite_float(raw)
        if legacy_number == 0:
            raw = default_leverage
    number = _position_finite_float(raw)
    if number is None or number <= 0 or not number.is_integer():
        return None
    return int(number)


def _reconciliation_key(rec: Any) -> Optional[str]:
    """Return a stable identity for a persisted reconciliation record.

    Only validated scalar fields participate in the key.  Normalizing numeric
    values before serialization makes the same event stable across a JSON
    save/load round trip, while booleans, non-finite values, and malformed
    containers cannot become apparently valid journal entries.
    """
    if not isinstance(rec, dict):
        return None
    kind = rec.get("kind", "stale_close")
    coin, side = rec.get("coin"), rec.get("side")
    if kind not in {"stale_close", "scale_out"}:
        return None
    if not isinstance(coin, str) or not coin or side not in {"long", "short"}:
        return None
    entry_px = _position_finite_float(rec.get("entry_px"))
    entry_time = _position_finite_float_or_zero(rec.get("entry_time", 0.0))
    leverage = _position_leverage(rec.get("leverage", 1), 1)
    if (entry_px is None or entry_px <= 0 or entry_time is None
            or entry_time < 0 or leverage is None):
        return None
    identity: Dict[str, Any] = {
        "kind": kind, "coin": coin, "side": side,
        "entry_px": entry_px, "entry_time": entry_time,
        "leverage": leverage,
    }
    if kind == "stale_close":
        size = _position_finite_float_or_zero(rec.get("size", 0.0))
        if size is None or size < 0:
            return None
        identity["size"] = size
    else:
        old_size = _position_finite_float(rec.get("old_size"))
        new_size = _position_finite_float(rec.get("new_size"))
        delta = _position_finite_float(rec.get("size_delta"))
        if (old_size is None or new_size is None or delta is None
                or old_size <= new_size or new_size <= 0 or delta <= 0):
            return None
        shrink = old_size - new_size
        if (not math.isfinite(shrink)
                or not math.isclose(shrink, delta, rel_tol=1e-9, abs_tol=1e-12)):
            return None
        identity.update({"old_size": old_size, "new_size": new_size,
                         "size_delta": delta})
    try:
        return json.dumps(identity, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        return None


def _queue_reconciliation(rec: Dict[str, Any]) -> bool:
    """Durably journal evidence before removing/adopting its live tracker."""
    key = _reconciliation_key(rec)
    if key is None:
        return False
    with _registry_lock:
        if key in _pending_reconciliations:
            return True
        _pending_reconciliations[key] = dict(rec)
        if not _save_state():
            # Keep the live tracker as the retry evidence when the journal
            # could not be written.
            del _pending_reconciliations[key]
            return False
        return True


def _same_stale_tracker(tracker: DSLTracker, rec: Dict[str, Any]) -> bool:
    """Whether a still-registered tracker is the journaled stale position."""
    return (
        tracker.coin == rec.get("coin") and tracker.side == rec.get("side")
        and _position_finite_float(tracker.entry_px)
            == _position_finite_float(rec.get("entry_px"))
        and _position_finite_float_or_zero(tracker.entry_time)
            == _position_finite_float_or_zero(rec.get("entry_time", 0.0))
    )


def acknowledge_reconciliation(rec: Dict[str, Any]) -> bool:
    """Remove journaled evidence after its durable ledger outcome exists.

    A stale tracker is removed only if it still matches the journaled entry;
    a newer/reopened position is never deleted accidentally.  If the state
    write fails, both the journal and any removed tracker are restored in
    memory so the next reconciliation can retry.
    """
    key = _reconciliation_key(rec)
    if key is None:
        return False
    with _registry_lock:
        previous = _pending_reconciliations.get(key)
        if previous is None:
            return True
        tracker_key = f"{rec['coin']}_{rec['side']}"
        removed_tracker: Optional[DSLTracker] = None
        if rec.get("kind", "stale_close") == "stale_close":
            tracker = _active_positions.get(tracker_key)
            if tracker is not None and _same_stale_tracker(tracker, previous):
                removed_tracker = tracker
                del _active_positions[tracker_key]
        del _pending_reconciliations[key]
        if not _save_state():
            _pending_reconciliations[key] = previous
            if removed_tracker is not None:
                _active_positions[tracker_key] = removed_tracker
            return False
        return True


def _validated_exchange_position_rows(asset_positions: Any,
                                      default_leverage: Any) -> Optional[List[Dict[str, Any]]]:
    """Validate a complete exchange response before any registry mutation.

    A malformed row invalidates the whole response.  Valid siblings must not
    resize or close trackers from an otherwise ambiguous response.
    """
    if not isinstance(asset_positions, (list, tuple)):
        return None
    validated: List[Dict[str, Any]] = []
    seen: set = set()
    for wrapper in asset_positions:
        if not isinstance(wrapper, dict):
            return None
        pos = wrapper.get("position")
        if not isinstance(pos, dict):
            return None
        coin = pos.get("coin")
        if not isinstance(coin, str) or not coin:
            return None
        if "szi" not in pos:
            return None
        size = _position_finite_float(pos.get("szi"))
        # Exchange szi is signed (negative means short); size evidence uses its
        # magnitude, but the sign itself must remain finite and well-formed.
        if size is None:
            return None
        raw_entry = pos.get("entryPx", pos.get("entry_px"))
        if size == 0:
            entry = _position_finite_float_or_zero(raw_entry)
        else:
            entry = _position_finite_float(raw_entry)
        if entry is None or (size != 0 and entry <= 0) or entry < 0:
            return None
        raw_lev = pos.get("leverage", default_leverage)
        if isinstance(raw_lev, dict) and "value" not in raw_lev:
            return None
        lev = _position_leverage(raw_lev, default_leverage)
        if lev is None:
            zero_lev = _position_finite_float(raw_lev)
            default_num = _position_finite_float(default_leverage)
            if (size == 0 and zero_lev == 0 and not isinstance(raw_lev, bool)
                    and default_num is not None and default_num > 0
                    and default_num.is_integer()):
                lev = int(default_num)
            else:
                return None
        if coin in seen:
            return None
        seen.add(coin)
        validated.append({"coin": coin, "szi": size, "entry_px": entry,
                          "leverage": lev, "raw": pos})
    return validated


def rehydrate_from_exchange(asset_positions: Iterable[Dict[str, Any]],
                            policy: Optional[ExitPolicy] = None,
                            default_leverage: int = 1,
                            queried_dexes: Optional[set] = None) -> List[Dict[str, Any]]:
    """Reconcile the tracker registry with the exchange's live position list.

    Synthesizes a tracker for any open position without one (entry_time =
    now, since the original is unknown), and drops trackers for coins no
    longer open. When `queried_dexes` is given, a tracker is only dropped
    if its dex *successfully responded* this cycle — protecting trackers
    on timed-out dexes from being reset to fresh state next tick.

    Returns reconciliation records for the caller to settle at detection time
    (empty list normally), each tagged with a ``kind``:

    - ``"stale_close"`` — entry-context of a tracker dropped entirely (the
      position vanished from the exchange without going through
      close_position_market; usually an SL/TP trigger fill). Settled by
      ``settle_stale_closes``.
    - ``"scale_out"`` — a live position whose size SHRANK while the tracker
      stayed alive (exchange-side TP scale-out fill). Carries
      ``size_delta/old_size/new_size`` instead of ``size``. Settled by
      ``settle_scale_outs``.
    """
    load_state()
    # Registry span under `_registry_lock` (RLock → the load_state() above and
    # the _save_state() below re-enter it safely): the read-decide-mutate of
    # `_active_positions` must be atomic against the fast-exit daemon, which
    # snapshots the registry between its own ticks. No network I/O happens in
    # this span, so holding the lock cannot starve the daemon for long.
    # Hierarchy: registry → check (never the reverse), so no deadlock.
    with _registry_lock:
        if _pending_state_invalid:
            logger.warning("[dsl] invalid pending reconciliation journal; preserving all trackers")
            return []
        live_keys = set()
        # A malformed row for a coin is not evidence that its old tracker
        # disappeared.  Remember only those coins; a valid zero-size row is
        # flat evidence and must still allow the stale-close path to run.
        preserve_coins = set()
        preserve_all = False
        added = 0
        _stale_close_records: List[Dict[str, Any]] = []
        if asset_positions is None or isinstance(
                asset_positions, (str, bytes, dict, set)):
            logger.warning("[dsl] malformed exchange position response; preserving trackers")
            return []
        try:
            rows = list(asset_positions)
        except Exception as e:
            logger.warning(f"[dsl] malformed exchange position iterable; preserving trackers: {e}")
            return []
        if _validated_exchange_position_rows(rows, default_leverage) is None:
            logger.warning("[dsl] malformed exchange position response; rejecting whole response")
            return []
        # Validate the whole response before mutating the registry.  A valid
        # prefix must not be reconciled while a later malformed row is ignored:
        # that would be a partial, fail-open account-state read.
        if any(not isinstance(p, dict)
               or not isinstance(p.get("position", {}), dict)
               or not isinstance(p.get("position", {}).get("coin"), str)
               or not p.get("position", {}).get("coin")
               for p in rows):
            logger.warning("[dsl] malformed exchange position row; preserving trackers")
            return []

        # Replay durable evidence left by a failed append or a restart.  New
        # records are appended below only after their journal write succeeds.
        pending_records = [dict(rec) for rec in _pending_reconciliations.values()]
        _stale_close_records.extend(pending_records)
        _pending_record_keys = {
            key for key in _pending_reconciliations
        }

        def _append_reconciliation_record(rec: Dict[str, Any]) -> None:
            key = _reconciliation_key(rec)
            if key is not None and key not in _pending_record_keys:
                _stale_close_records.append(rec)
                _pending_record_keys.add(key)

        for p in rows:
            if not isinstance(p, dict):
                preserve_all = True
                continue
            pos = p.get("position", {})
            if not isinstance(pos, dict):
                preserve_all = True
                continue
            coin = pos.get("coin")
            if not isinstance(coin, str) or not coin:
                preserve_all = True
                continue
            if "szi" not in pos:
                preserve_coins.add(coin)
                continue
            raw_szi = pos["szi"]
            if raw_szi is None or (isinstance(raw_szi, str) and raw_szi == ""):
                preserve_coins.add(coin)
                continue
            if "entryPx" in pos:
                raw_entry = pos["entryPx"]
                if raw_entry is None or (isinstance(raw_entry, str) and raw_entry == ""):
                    preserve_coins.add(coin)
                    continue
            else:
                # A missing entry price is harmless only for an explicit flat
                # row; a nonzero position will be rejected below.
                raw_entry = 0
            szi = _position_finite_float(raw_szi)
            entry = _position_finite_float(raw_entry)
            if szi is None or entry is None or entry < 0:
                preserve_coins.add(coin)
                continue
            if szi == 0:
                # A flat row needs no entry price or leverage.  If leverage is
                # present, however, malformed values still make the row unsafe
                # to use as flat evidence; zero/missing leverage remains the
                # legacy flat-row representation.
                raw_lev = pos.get("leverage", {})
                if isinstance(raw_lev, dict):
                    raw_lev = raw_lev.get("value")
                if raw_lev is not None and not (
                        isinstance(raw_lev, str) and raw_lev == ""):
                    lev_number = _position_finite_float(raw_lev)
                    if (lev_number is None or lev_number < 0
                            or (lev_number > 0 and not lev_number.is_integer())):
                        preserve_coins.add(coin)
                        continue
                continue
            if entry <= 0:
                preserve_coins.add(coin)
                continue
            lev = _position_leverage(pos.get("leverage", {}), default_leverage)
            if lev is None:
                preserve_coins.add(coin)
                continue
            side = "long" if szi > 0 else "short"
            key = f"{coin}_{side}"
            live_keys.add(key)
            if key in _active_positions:
                # Size reconciliation (upstream f94156259ec5): detect position
                # ADDS so the entry basis can be refreshed to the exchange's
                # average. Floors/stops derive from entry_px fresh each tick,
                # so only the basis fields need updating here.
                t = _active_positions[key]
                tracker_size = _position_finite_float_or_zero(getattr(t, "size", 0))
                tracker_entry = _position_finite_float_or_zero(getattr(t, "entry_px", 0))
                tracker_leverage = _position_finite_float_or_zero(getattr(t, "leverage", 0))
                tracker_entry_time = _position_finite_float_or_zero(getattr(t, "entry_time", 0))
                if (tracker_size is None or tracker_size < 0
                        or tracker_entry is None or tracker_entry <= 0
                        or tracker_leverage is None or tracker_leverage <= 0
                        or not tracker_leverage.is_integer()
                        or tracker_entry_time is None or tracker_entry_time < 0):
                    logger.warning(f"[dsl] {key} has invalid tracker numerics; preserving it")
                    continue
                live_sz = abs(szi)
                size_add_threshold = tracker_size * 1.005
                entry_ratio = entry / tracker_entry
                if not math.isfinite(size_add_threshold) or not math.isfinite(entry_ratio):
                    logger.warning(f"[dsl] {key} reconciliation overflow; preserving it")
                    continue
                # Capture shrink evidence before any entry-basis refresh: that
                # refresh also adopts live_sz and would erase the old size needed
                # to book an exchange-side scale-out exactly once.
                shrink = tracker_size > 0 and is_position_shrink(tracker_size, live_sz)
                # Leverage drift. The tracker's leverage is what every ROE-based
                # stop divides by, so a stale value silently rescales the exit:
                # max_loss_roe_pct 15 held against leverage 1 fires at a 15% PRICE
                # move, which on a position actually running 3x is 45% of margin.
                # Observed 2026-09-06 — the operator closed and reopened xyz:BE at
                # 3x by hand and the tracker kept saying 1x, because this function
                # reconciles size and entry basis and never touched leverage.
                if lev and int(getattr(t, "leverage", 0) or 0) != int(lev):
                    old_lev = getattr(t, "leverage", None)
                    t.leverage = int(lev)
                    added += 1
                    logger.warning(
                        f"[dsl] {key} LEVERAGE changed {old_lev}x -> {lev}x "
                        f"(manual adjust or re-open); ROE stops rescaled to match")
                # Entry basis drift on an unchanged size: a close-and-reopen at the
                # same size leaves size equal but the basis wrong, and every floor
                # runs off that basis. Tolerance is 0.1%, well above float noise and
                # well below a real re-entry.
                #
                # Skipped when t.size <= 0, which marks a state file written before
                # size tracking existed. There, size is unknown, so a basis
                # difference cannot be told apart from a legacy record that simply
                # never stored one — and refreshing on that guess would move a live
                # stop on no evidence. That case adopts the size below and leaves
                # the basis alone, which is what test_legacy_unknown_size_adopted_
                # without_entry_refresh exists to hold.
                if (tracker_size > 0 and entry > 0 and tracker_entry > 0
                        and abs(entry_ratio - 1) > 0.001):
                    old_entry = t.entry_px
                    basis_size = tracker_size if shrink else live_sz
                    t.refresh_entry_basis(entry, basis_size)
                    added += 1
                    logger.warning(
                        f"[dsl] {key} entry basis moved {old_entry} -> {entry} at "
                        f"{'pre-shrink size' if shrink else 'unchanged size'} "
                        "(re-open?); floors refreshed")
                if tracker_size <= 0:
                    # legacy tracker predating size tracking — adopt silently;
                    # entry_px came from this same exchange field at registration
                    t.size = live_sz
                    added += 1   # force a state save
                elif live_sz > size_add_threshold:
                    # position ADD (manual or bot) — the tracker's entry basis is
                    # stale; every floor/stop/PnL read is wrong until refreshed
                    old_entry, old_size = t.entry_px, t.size
                    t.refresh_entry_basis(entry, live_sz)
                    added += 1
                    logger.warning(
                        f"[dsl] {key} position ADD detected ({old_size:g} -> {live_sz:g}): "
                        f"entry basis refreshed {old_entry} -> {entry} (exchange avg); "
                        f"floors now run off the true basis")
                elif shrink:
                    # partial close / TP scale-out — capture the delta BEFORE
                    # overwriting so the caller can book the banked half
                    # (exchange-side TP trigger fills run with no bot code;
                    # without this the SCALE_OUT never reaches the ledger and
                    # the final CLOSE books only the remainder —
                    # TAO 2026-09-21: +$0.44 booked, ~+$0.54 invisible).
                    scale_rec = {
                        "kind": "scale_out",
                        "coin": t.coin, "side": t.side,
                        "entry_px": t.entry_px,
                        "size_delta": tracker_size - live_sz,
                        "old_size": tracker_size, "new_size": live_sz,
                        "leverage": int(lev),
                        "entry_time": t.entry_time,
                    }
                    # Persist the old-size evidence before adopting the new
                    # size.  If this write fails, retain the old size so the
                    # next cycle can regenerate the same scale-out record.
                    if not _queue_reconciliation(scale_rec):
                        logger.warning(
                            f"[dsl] {key} could not journal scale-out evidence; "
                            "preserving tracker size")
                        continue
                    _append_reconciliation_record(scale_rec)
                    logger.info(
                        f"[dsl] {key} size shrink {abs(t.size):g} -> {live_sz:g} "
                        f"(partial close / TP scale-out) — booking candidate")
                    t.size = live_sz
                    added += 1
            if key not in _active_positions:
                # Inherit the CURRENT config exit policy, never the bare ExitPolicy()
                # default. A synthesize happens after a blackout-induced drop (the
                # exchange momentarily reported the position gone), and the default
                # is LOOSER (2.5%/50% ROE vs config 2.0%/30%) — re-synthesizing with
                # the default silently widened live stops ("policy drift"). Pull
                # config when the caller didn't pass an explicit policy.
                synth_policy = policy if policy is not None else _policy_from_config()
                _t = DSLTracker(coin, side, entry, time.time(), synth_policy,
                                leverage=lev)
                _t.size = abs(szi)
                _active_positions[key] = _t
                added += 1
                logger.info(f"[dsl] Synthesized tracker for existing {key} @ {entry} ({lev}x)")

        def _key_in_queried_scope(k: str) -> bool:
            """True iff the dex behind this tracker key was queried this cycle.
            Key format `<coin>_<side>`; coin format `BTC` or `xyz:MU`."""
            if queried_dexes is None:
                return True
            coin, _, _ = k.rpartition("_")
            dex = coin.split(":", 1)[0] if ":" in coin else ""
            return dex in queried_dexes

        def _coin_in_preserve_scope(k: str) -> bool:
            return k.rpartition("_")[0] in preserve_coins

        stale = [k for k in _active_positions
                 if not preserve_all and k not in live_keys
                 and not _coin_in_preserve_scope(k) and _key_in_queried_scope(k)]
        for k in stale:
            # Capture the entry context BEFORE deleting: an exchange-side
            # SL/TP fill that the bot never routed through close_position_market
            # arrives here, and without this snapshot nothing downstream can
            # attribute a closing fill to it (no CLOSE row, no loss cooldown —
            # ZETA 2026-09-13). The loop hands these to settle_stale_closes().
            _t = _active_positions[k]
            stale_size = _position_finite_float_or_zero(getattr(_t, "size", 0))
            stale_entry = _position_finite_float_or_zero(getattr(_t, "entry_px", 0))
            stale_lev = _position_finite_float_or_zero(getattr(_t, "leverage", 0))
            stale_entry_time = _position_finite_float_or_zero(getattr(_t, "entry_time", 0))
            if (stale_size is None or stale_size < 0
                    or stale_entry is None or stale_entry <= 0
                    or stale_lev is None or stale_lev <= 0
                    or not stale_lev.is_integer()
                    or stale_entry_time is None or stale_entry_time < 0):
                logger.warning(f"[dsl] {k} has invalid stale-tracker numerics; preserving it")
                continue
            stale_rec = {
                "kind": "stale_close",
                "coin": _t.coin, "side": _t.side,
                "entry_px": stale_entry, "size": stale_size,
                "leverage": int(stale_lev),
                "entry_time": stale_entry_time,
            }
            # Journal the dropped tracker's entry context before deleting it.
            # A failed journal write keeps the active tracker as retry evidence.
            if not _queue_reconciliation(stale_rec):
                logger.warning(
                    f"[dsl] {k} could not journal stale-close evidence; preserving tracker")
                continue
            _append_reconciliation_record(stale_rec)
            del _active_positions[k]
            logger.info(f"[dsl] Dropped stale tracker {k} (no live exchange position)")
        skipped = [k for k in _active_positions
                   if not preserve_all and k not in live_keys
                   and not _coin_in_preserve_scope(k) and not _key_in_queried_scope(k)]
        if skipped:
            logger.warning(
                f"[dsl] Preserving {len(skipped)} tracker(s) whose dex query failed "
                f"this cycle (will retry next tick): {', '.join(skipped[:5])}"
                + (f" +{len(skipped)-5} more" if len(skipped) > 5 else "")
            )

        if added or stale:
            _save_state()
        return _stale_close_records


def check_all_positions(mids: Dict[str, float]) -> List[ExitVerdict]:
    """Check all active positions against current mids. Call each scan tick.

    Returns list of ExitVerdict for positions that should be closed.

    Holds `_check_lock` for the whole pass: the main loop and the fast-exit
    daemon thread both funnel through here, and `check()` mutates per-tracker
    state (peak, floor, consecutive_breaches) in place. Serializing the pass
    makes a floor-breach verdict exclusive — only ONE caller sees a given
    breach and issues the close (the other's reduce-only close is then a
    verified `already_flat` no-op, never a double-spend or side flip).
    """
    exits = []
    with _check_lock:
        for tracker in list(_active_positions.values()):
            mark_px = mids.get(tracker.coin)
            # Handle both str and float values from different sources
            if mark_px is not None:
                try:
                    mark_px = float(mark_px)
                except (ValueError, TypeError):
                    continue
                if mark_px > 0:
                    verdict = tracker.check(mark_px)
                    if verdict.exit:
                        exits.append(verdict)
    return exits
