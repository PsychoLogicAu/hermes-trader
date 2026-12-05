"""CA-10: conservative gap-through exit fills must hold in the replay simulators.

Fill-at-level (stop fills exactly at -cap, floor fills exactly at floor_px) is
optimistic whenever a bar gapped through the level: the real fill is the bar
OPEN, i.e. the worse of the level and the open. These pins cover the shared
helper and the shared DSL simulator (scripts/backtest_logged.py), which feeds
the board's replay-priced rulings.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from hermes_trader.backtest_fill import exit_fill_px, exit_spot_pct  # noqa: E402
from hermes_trader.models.types import Candle  # noqa: E402


def _load_backtest_logged():
    spec = importlib.util.spec_from_file_location(
        "ca10_backtest_logged", REPO / "scripts" / "backtest_logged.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── helper pins ──────────────────────────────────────────────────────────────
def test_long_fill_through_gap_uses_open():
    # long stop at 95; bar opens at 92 (gapped through) -> fill 92, not 95
    assert exit_fill_px(95.0, 92.0, "long") == 92.0
    assert exit_spot_pct(100.0, 95.0, 92.0, "long") == pytest.approx(-8.0)


def test_long_fill_without_gap_stays_at_level():
    assert exit_fill_px(95.0, 96.0, "long") == 95.0
    assert exit_spot_pct(100.0, 95.0, 96.0, "long") == pytest.approx(-5.0)


def test_short_fill_through_gap_uses_open():
    # short stop at 105; bar opens at 109 -> fill 109 (worse), not 105
    assert exit_fill_px(105.0, 109.0, "short") == 109.0
    assert exit_spot_pct(100.0, 105.0, 109.0, "short") == pytest.approx(-9.0)


def test_short_fill_without_gap_stays_at_level():
    assert exit_fill_px(105.0, 104.0, "short") == 105.0


def test_bad_side_raises():
    with pytest.raises(ValueError):
        exit_fill_px(95.0, 92.0, "both")


# ── shared DSL simulator pins ────────────────────────────────────────────────
def _bar(t: int, o: float, h: float, l: float, c: float) -> Candle:
    return Candle(t=t, o=o, h=h, l=l, c=c, v=0.0)


def test_simulated_long_stop_gap_fills_at_open():
    mod = _load_backtest_logged()
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
           "protect_pct": 1.0, "retrace_threshold": 0.25,
           "hard_timeout_minutes": 180}
    # entry 100: stop level 95. Bar opens 92, low 90, closes 93 -> fill 92 => -8% spot
    bars = [_bar(1, 92.0, 93.0, 90.0, 93.0)]
    roe, reason, bars_held, exit_px = mod.simulate_dsl_exit(100.0, "long", 3, bars, dsl)
    assert reason == "max_loss"
    assert exit_px == pytest.approx(92.0)
    assert roe == pytest.approx(-8.0 * 3)


def test_simulated_long_stop_no_gap_fills_at_level():
    mod = _load_backtest_logged()
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
           "protect_pct": 1.0, "retrace_threshold": 0.25,
           "hard_timeout_minutes": 180}
    bars = [_bar(1, 96.5, 97.0, 94.0, 95.2)]
    roe, reason, bars_held, exit_px = mod.simulate_dsl_exit(100.0, "long", 3, bars, dsl)
    assert reason == "max_loss"
    assert exit_px == pytest.approx(95.0)
    assert roe == pytest.approx(-5.0 * 3)


def test_simulated_short_stop_gap_fills_at_open():
    mod = _load_backtest_logged()
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
           "protect_pct": 1.0, "retrace_threshold": 0.25,
           "hard_timeout_minutes": 180}
    bars = [_bar(1, 109.0, 110.0, 108.5, 109.0)]
    roe, reason, bars_held, exit_px = mod.simulate_dsl_exit(100.0, "short", 3, bars, dsl)
    assert reason == "max_loss"
    assert exit_px == pytest.approx(109.0)
    assert roe == pytest.approx(-9.0 * 3)


def test_floor_breach_gap_and_no_gap_fills():
    mod = _load_backtest_logged()
    # protect 1.0, retrace 0.25 -> peak 104 gives floor 103
    dsl = {"max_loss_pct": 10.0, "max_loss_roe_pct": 30.0,
           "protect_pct": 1.0, "retrace_threshold": 0.25,
           "hard_timeout_minutes": 180}
    gap = [
        _bar(1, 102.0, 104.0, 103.2, 103.5),  # peak 104, floor 103 (no breach yet)
        _bar(2, 102.4, 103.2, 102.0, 102.2),  # opens 102.4 below floor 103
    ]
    roe, reason, _, exit_px = mod.simulate_dsl_exit(100.0, "long", 3, gap, dsl)
    assert reason == "floor_breach"
    assert exit_px == pytest.approx(102.4)
    # long spot (102.4-100)/100*100 = +2.4% -> ROE +7.2
    assert roe == pytest.approx(2.4 * 3)

    touched = [
        _bar(1, 102.0, 104.0, 103.2, 103.5),
        _bar(2, 104.0, 104.0, 101.5, 102.0),  # opens above floor, dips through
    ]
    _, reason, _, exit_px = mod.simulate_dsl_exit(100.0, "long", 3, touched, dsl)
    assert reason == "floor_breach"
    assert exit_px == pytest.approx(103.0)


# ── portfolio simulator pin (backtest_portfolio.Position.step) ──────────────
def _load_backtest_portfolio():
    spec = importlib.util.spec_from_file_location(
        "ca10_backtest_portfolio", REPO / "scripts" / "backtest_portfolio.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_portfolio_step_gap_fills_stop_and_floor_at_open():
    mod = _load_backtest_portfolio()
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
           "protect_pct": 1.0, "retrace_threshold": 0.25}
    pos = mod.Position("BTC", "long", 100.0, 3, 100.0, 100.0, dsl, 0.0005)
    # stop level 95; bar opens 92 through the stop -> fill 92, not 95
    px, reason = pos.step(_bar(1, 92.0, 93.0, 90.0, 93.0))
    assert reason == "max_loss"
    assert px == pytest.approx(92.0)

    pos = mod.Position("BTC", "long", 100.0, 3, 100.0, 100.0, dsl, 0.0005)
    # peak 104 -> floor 103; bar opens 102.4 below the floor -> fill 102.4
    assert pos.step(_bar(1, 102.0, 104.0, 103.2, 103.5)) is None
    px, reason = pos.step(_bar(2, 102.4, 103.2, 102.0, 102.2))
    assert reason == "floor_breach"
    assert px == pytest.approx(102.4)
