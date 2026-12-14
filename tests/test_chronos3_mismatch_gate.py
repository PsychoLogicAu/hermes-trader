"""Tests for the version-tagged Chronos-3 mismatch gate.

`chronos3_mismatch_gate` is a SEPARATE gate/result, not an alias of
`chronos_mismatch_gate`: the config block, reason string, result key and
executor log tag all carry the version number (`chronos3_*` / `[chronos-3]`),
and it reads ONLY `ctx.chronos3_median_pct` — never the chronos-2 median.

Verified before the gate existed (2026-12-14): 14/14 of the last 14 live
`chronos_mismatch WOULD HAVE BLOCKED` lines matched the chronos-2 median
(1,431/1,442 corpus-wide at that snapshot; counts drift as logs accrue, 0
chronos-3-priced lines is the invariant) and 0 matched chronos-3, i.e. the only
mismatch gate was pricing the old signal. This gate is the missing 3.x twin,
accrual-first.

Default posture is SHADOW (pass=True + shadow_would_block marker + join vars);
an explicit `shadow_mode:false` makes the same rule block (shadow-CAPABLE).
All data gaps and malformed knobs fail OPEN — never a raise (eval_all_gates
has no per-gate catch).
"""
from __future__ import annotations

import itertools
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from hermes_trader.agents import risk_gates  # noqa: E402
from hermes_trader.agents.risk_gates import (  # noqa: E402
    GateContext,
    chronos3_mismatch_gate,
    eval_all_gates,
)

# The shipped config block (enabled + shadow accrual; the numeric defaults below
# are the code defaults and an empty cfg must reproduce them exactly).
MM3_CFG = {
    "enabled": True,
    "shadow_mode": True,
    "min_abs_median_pct": 0.5,
    "min_conf": 0.90,
    "min_composite": 60.0,
}


def _ctx(
    side: str = "long",
    confidence: float = 0.70,
    composite_score: float = 30.0,
    c3med=None,
    c2med=None,
    coin: str = "TEST3",
) -> GateContext:
    return GateContext(
        confidence=confidence,
        current_positions=[],
        trade_notional_usd=50.0,
        daily_pnl=0.0,
        market_volume_24h_usd=1_000_000_000.0,
        coin=coin,
        trade_side=side,
        has_binary_news_risk=False,
        equity=1000.0,
        total_open_notional=50.0,
        composite_score=composite_score,
        chronos3_median_pct=c3med,
        chronos_median_pct=c2med,
    )


def _cfg(base: Dict[str, Any], **over) -> Dict[str, Any]:
    cfg = dict(base)
    cfg.update(over)
    return cfg


# ===========================================================================
# (a) shape-fire — version-tagged accrual marker + join vars
# ===========================================================================


def test_shadow_fire_long_median_is_version_tagged():
    r = chronos3_mismatch_gate(_ctx(c3med=-1.5), _cfg(MM3_CFG))
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["median_pct"] == -1.5
    assert r["confidence"] == 0.70
    assert r["composite_score"] == 30.0
    assert "chronos3_mismatch" in r["reason"]
    assert "chronos_mismatch (" not in r["reason"]
    assert "long" in r["reason"] and "-1.50" in r["reason"]


def test_shadow_fire_short_median_fires():
    r = chronos3_mismatch_gate(_ctx("short", 0.80, 40.0, c3med=2.1),
                               _cfg(MM3_CFG))
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["median_pct"] == 2.1
    assert "short" in r["reason"]
    assert "chronos3_mismatch" in r["reason"]


def test_fires_on_code_defaults_only():
    """An empty cfg reproduces the shipped defaults (deadband 0.5)."""
    r = chronos3_mismatch_gate(_ctx(c3med=-0.9), {})
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["median_pct"] == -0.9


def test_disabled_never_fires():
    r = chronos3_mismatch_gate(_ctx(c3med=-3.0), _cfg(MM3_CFG, enabled=False))
    assert r == {"pass": True}
    assert "shadow_would_block" not in r


# ===========================================================================
# (b) the gate reads the CHRONOS-3 median, not the chronos-2 one
# ===========================================================================


def test_reads_chronos3_not_chronos2():
    """A chronos-2 mismatch alone must NOT fire this gate (the exact bug the
    gate exists to fix: the old mismatch gate priced only chronos-2)."""
    r = chronos3_mismatch_gate(_ctx(c3med=None, c2med=-1.5), _cfg(MM3_CFG))
    assert r == {"pass": True}
    # And a chronos-3 mismatch fires even when the chronos-2 median AGREES.
    r = chronos3_mismatch_gate(_ctx(c3med=-1.5, c2med=1.5), _cfg(MM3_CFG))
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["median_pct"] == -1.5


# ===========================================================================
# (c) no-shape / data gaps
# ===========================================================================


def test_aligned_median_no_marker():
    r = chronos3_mismatch_gate(_ctx(c3med=1.5), _cfg(MM3_CFG))
    assert r == {"pass": True}


def test_within_deadband_no_marker():
    r = chronos3_mismatch_gate(_ctx(c3med=-0.3), _cfg(MM3_CFG))
    assert r == {"pass": True}


def test_none_median_no_marker_no_raise():
    r = chronos3_mismatch_gate(_ctx(c3med=None), _cfg(MM3_CFG))
    assert r == {"pass": True}


@pytest.mark.parametrize("bad,side", [(float("inf"), "short"),
                                      (float("-inf"), "long")])
def test_non_finite_median_on_blocking_side_fails_open_live(bad, side):
    """The docstring's rationale is only reachable on the BLOCKING side:
    +inf against a short (and -inf against a long) would pass the magnitude
    test AND the direction test, i.e. block live if the guard were absent.
    Pin both, in shadow and armed posture."""
    for cfg in (_cfg(MM3_CFG), _cfg(MM3_CFG, shadow_mode=False)):
        r = chronos3_mismatch_gate(_ctx(c3med=bad, side=side), cfg)
        assert r == {"pass": True}, (bad, side, cfg)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"),
                                 "junk", object()])
def test_non_finite_or_non_numeric_median_fails_open(bad):
    """NaN/inf/garbage degrade to no-opinion in BOTH modes: inf would
    otherwise satisfy the magnitude + direction tests and block live."""
    for cfg in (_cfg(MM3_CFG), _cfg(MM3_CFG, shadow_mode=False)):
        r = chronos3_mismatch_gate(_ctx(c3med=bad), cfg)
        assert r == {"pass": True}, (bad, cfg)


# ===========================================================================
# (d) escape bar (unchanged from chronos_mismatch)
# ===========================================================================


def test_adverse_but_high_conf_no_marker():
    r = chronos3_mismatch_gate(_ctx(confidence=0.90, c3med=-1.5),
                               _cfg(MM3_CFG))
    assert r == {"pass": True}


def test_adverse_but_high_composite_no_marker():
    r = chronos3_mismatch_gate(_ctx(composite_score=60.0, c3med=-1.5),
                               _cfg(MM3_CFG))
    assert r == {"pass": True}


# ===========================================================================
# (d2) LIVE mode — the shadow_mode:false posture switch
# ===========================================================================


def test_live_mode_blocks_on_shape():
    cfg = _cfg(MM3_CFG, shadow_mode=False)
    r = chronos3_mismatch_gate(_ctx(c3med=-1.5), cfg)
    assert r["pass"] is False
    assert "chronos3_mismatch" in r["reason"]
    assert "shadow_would_block" not in r
    assert r["median_pct"] == -1.5 and r["confidence"] == 0.70


def test_live_mode_short_blocks_on_shape():
    cfg = _cfg(MM3_CFG, shadow_mode=False)
    r = chronos3_mismatch_gate(_ctx("short", 0.80, 40.0, c3med=2.1), cfg)
    assert r["pass"] is False
    assert "shadow_would_block" not in r


def test_live_mode_escape_bar_still_passes():
    cfg = _cfg(MM3_CFG, shadow_mode=False)
    assert chronos3_mismatch_gate(
        _ctx(confidence=0.95, c3med=-1.5), cfg)["pass"] is True
    assert chronos3_mismatch_gate(
        _ctx(composite_score=80.0, c3med=-1.5), cfg)["pass"] is True


def test_live_mode_no_shape_and_missing_data_pass():
    cfg = _cfg(MM3_CFG, shadow_mode=False)
    assert chronos3_mismatch_gate(_ctx(c3med=1.5), cfg)["pass"] is True
    assert chronos3_mismatch_gate(_ctx(c3med=-0.3), cfg)["pass"] is True
    assert chronos3_mismatch_gate(_ctx(c3med=None), cfg)["pass"] is True


def test_live_mode_disabled_passes():
    cfg = _cfg(MM3_CFG, shadow_mode=False, enabled=False)
    assert chronos3_mismatch_gate(_ctx(c3med=-3.0), cfg) == {"pass": True}


def test_default_config_stays_shadow():
    for cfg in ({}, dict(MM3_CFG)):
        r = chronos3_mismatch_gate(_ctx(c3med=-1.5), cfg)
        assert r["pass"] is True and r.get("shadow_would_block") is True


def test_live_mode_blocks_only_with_both_conditions():
    cfg = _cfg(MM3_CFG, shadow_mode=False)
    medians = [None, -5.0, -2.0, -0.5, -0.49, 0.0, 0.5, 0.51, 2.0, 5.0]
    confs = [0.0, 0.5, 0.89, 0.90, 0.95, 1.0]
    composites = [0.0, 59.0, 60.0, 80.0]
    for side, med, conf, comp in itertools.product(
            ["long", "short"], medians, confs, composites):
        r = chronos3_mismatch_gate(
            _ctx(side, conf, comp, c3med=med), cfg)
        mismatch = med is not None and (
            (side == "long" and med < 0) or (side == "short" and med > 0))
        should_block = (med is not None and abs(med) >= 0.5 and mismatch
                        and conf < 0.90 and comp < 60.0)
        assert r["pass"] is (not should_block), (side, med, conf, comp, r)
        if r["pass"] is False:
            assert "shadow_would_block" not in r


# ===========================================================================
# (d3) strict knob/posture parsing — fail OPEN, never raise
# ===========================================================================


def test_non_dict_gate_block_fails_open():
    base = {
        "min_ai_confidence": 0.5, "max_concurrent": 5,
        "max_trade_notional_usd": 300, "min_market_volume_usd": 1_000_000,
        "coin_allowlist": [], "coin_blocklist": [], "cooldown_min": 0,
        "max_crypto_long_correlated": 2, "max_total_notional_pct": 1.0,
        "counter_regime_min_conf": 0.0, "block_counter_trend_bypass": False,
    }
    for bad in (1, True, 5.0, "shadow_mode", [1], [True], (1,)):
        ctx = _ctx(c3med=-1.5)
        assert chronos3_mismatch_gate(ctx, bad) == {"pass": True}
        out = eval_all_gates(ctx, dict(base, chronos3_mismatch_gate=bad),
                             last_trade_time=None)
        assert "chronos3_mismatch" not in out["block_reasons"], bad
    r = chronos3_mismatch_gate(_ctx(c3med=-1.5), None)
    assert r["pass"] is True and r.get("shadow_would_block") is True


def test_enabled_strict_matrix():
    armed = _cfg(MM3_CFG, shadow_mode=False)
    for on in ("true", "TRUE", "1", 1, True, None):
        r = chronos3_mismatch_gate(_ctx(c3med=-1.5), dict(armed, enabled=on))
        assert r["pass"] is False, on
    for off in ("false", "FALSE", "no", "off", "0", 0, False):
        r = chronos3_mismatch_gate(_ctx(c3med=-1.5), dict(armed, enabled=off))
        assert r == {"pass": True}, off
    for junk in ([], {}, "maybe"):
        r = chronos3_mismatch_gate(_ctx(c3med=-1.5), dict(armed, enabled=junk))
        assert r == {"pass": True}, junk


def test_deadband_exact_boundary():
    armed = _cfg(MM3_CFG, shadow_mode=False)
    assert chronos3_mismatch_gate(_ctx(c3med=-0.5), armed)["pass"] is False
    assert chronos3_mismatch_gate(_ctx(c3med=-0.5001), armed)["pass"] is False
    assert chronos3_mismatch_gate(_ctx(c3med=-0.4999), armed)["pass"] is True
    assert chronos3_mismatch_gate(_ctx(c3med=+0.5), armed)["pass"] is True


def test_absent_config_defaults_pinned():
    armed = {"enabled": True, "shadow_mode": False}
    assert chronos3_mismatch_gate(_ctx(confidence=0.90, c3med=-1.5),
                                  armed)["pass"] is True
    assert chronos3_mismatch_gate(_ctx(confidence=0.89, c3med=-1.5),
                                  armed)["pass"] is False
    assert chronos3_mismatch_gate(_ctx(composite_score=60.0, c3med=-1.5),
                                  armed)["pass"] is True
    assert chronos3_mismatch_gate(_ctx(composite_score=59.9, c3med=-1.5),
                                  armed)["pass"] is False


def test_shadow_mode_strict_parse_matrix():
    for val in ("true", "TRUE", "yes", "on", "1", 1, True):
        r = chronos3_mismatch_gate(_ctx(c3med=-1.5),
                                   dict(MM3_CFG, shadow_mode=val))
        assert r["pass"] is True and r.get("shadow_would_block") is True, val
    for val in ("false", "FALSE", "no", "off", "0", 0, False):
        r = chronos3_mismatch_gate(_ctx(c3med=-1.5),
                                   dict(MM3_CFG, shadow_mode=val))
        assert r["pass"] is False and "shadow_would_block" not in r, val
    r = chronos3_mismatch_gate(_ctx(c3med=-1.5),
                               dict(MM3_CFG, shadow_mode=None))
    assert r["pass"] is True and r.get("shadow_would_block") is True
    for val in ([], {}, "maybe"):
        r = chronos3_mismatch_gate(_ctx(c3med=-1.5),
                                   dict(MM3_CFG, shadow_mode=val))
        assert r == {"pass": True}, val


def test_knob_parse_fails_open_not_raise():
    base = _cfg(MM3_CFG, shadow_mode=False)
    for key in ("min_abs_median_pct", "min_conf", "min_composite"):
        for bad in ("abc", -1.0, float("inf")):
            r = chronos3_mismatch_gate(_ctx(c3med=-1.5),
                                       dict(base, **{key: bad}))
            assert r == {"pass": True}, (key, bad)
    # Configured 0 is honored, not coerced to the code default.
    assert chronos3_mismatch_gate(
        _ctx(c3med=-0.3), dict(base, min_abs_median_pct=0))["pass"] is False
    assert chronos3_mismatch_gate(
        _ctx(c3med=-1.5), dict(base, min_conf=0))["pass"] is True
    assert chronos3_mismatch_gate(
        _ctx(c3med=-1.5), dict(base, min_composite=0))["pass"] is True


# ===========================================================================
# (e) STRUCTURAL GUARANTEE: accrual posture NEVER returns pass:False
# ===========================================================================


def test_never_returns_pass_false_across_full_grid():
    sides = ["long", "short"]
    medians = [None, -5.0, -2.0, -0.5, -0.49, 0.0, 0.5, 0.51, 2.0, 5.0]
    confs = [0.0, 0.5, 0.89, 0.90, 0.95, 1.0]
    composites = [0.0, 59.0, 60.0, 80.0]
    cfgs = [None, {}, dict(MM3_CFG), _cfg(MM3_CFG, enabled=False),
            _cfg(MM3_CFG, min_abs_median_pct=1.0, min_conf=0.5,
                 min_composite=10)]
    checked = 0
    for side, med, conf, comp in itertools.product(
            sides, medians, confs, composites):
        for cfg in cfgs:
            r = chronos3_mismatch_gate(_ctx(side, conf, comp, c3med=med), cfg)
            assert r["pass"] is True, f"{side} med={med} conf={conf} " \
                                      f"comp={comp} cfg={cfg}"
            checked += 1
    assert checked > 0


# ===========================================================================
# (f) eval_all_gates wiring — versioned result key, shadow does not block
# ===========================================================================


BASE_CFG = {
    "min_ai_confidence": 0.5, "max_concurrent": 5,
    "max_trade_notional_usd": 300, "min_market_volume_usd": 1_000_000,
    "coin_allowlist": [], "coin_blocklist": [], "cooldown_min": 0,
    "max_crypto_long_correlated": 2, "max_total_notional_pct": 1.0,
    "counter_regime_min_conf": 0.0, "block_counter_trend_bypass": False,
}


def test_eval_all_gates_has_versioned_result_key():
    ctx = _ctx(c3med=-1.5, c2med=-1.5)
    out = eval_all_gates(ctx, dict(BASE_CFG), last_trade_time=None)
    res = out["results"]
    assert "chronos3_mismatch" in res
    assert "chronos_mismatch" in res
    gate = res["chronos3_mismatch"]
    assert gate["pass"] is True
    assert gate.get("shadow_would_block") is True
    assert "chronos3_mismatch" in gate["reason"]
    # The two gates carry the SAME signal value here but are separate keys —
    # the 3.x result must never alias the chronos-2 one.
    assert res["chronos_mismatch"]["shadow_would_block"] is True
    assert "chronos3_mismatch" not in res["chronos_mismatch"]["reason"]
    assert "chronos3_mismatch" not in out["block_reasons"]
    assert "chronos_mismatch" not in out["block_reasons"]


def test_eval_all_gates_armed_mismatch_blocks_the_stack():
    ctx = _ctx(c3med=-1.5)
    armed = dict(BASE_CFG, chronos3_mismatch_gate=MM3_CFG)
    armed["chronos3_mismatch_gate"] = dict(MM3_CFG, shadow_mode=False)
    out = eval_all_gates(ctx, armed, last_trade_time=None)
    assert any("chronos3_mismatch" in r for r in out["block_reasons"])
    assert out["results"]["chronos3_mismatch"]["pass"] is False
    shipped = eval_all_gates(ctx, dict(BASE_CFG), last_trade_time=None)
    assert "chronos3_mismatch" not in shipped["block_reasons"]
    assert shipped["results"]["chronos3_mismatch"]["pass"] is True


def test_eval_all_gates_datagap_passes_clean():
    out = eval_all_gates(_ctx(), dict(BASE_CFG), last_trade_time=None)
    assert out["results"]["chronos3_mismatch"] == {"pass": True}


# ===========================================================================
# (g) executor wiring — accrual line end-to-end + armed live blocks
# ===========================================================================


def _install_fake_chronos3(monkeypatch, executor, median_pct):
    class _FakeC3:
        median_pct = -1.5
        spread_pct = 2.0
        q10_path_pct = [-0.5, -1.0, -2.4, -2.5, -2.3, -2.1]
        q90_path_pct = [0.4, 0.9, 1.2, 1.0, 0.8, 0.6]

    fake = _FakeC3()
    fake.median_pct = median_pct
    monkeypatch.setattr(executor, "get_chronos3_signal_sync",
                        lambda coin, side: fake)


def test_maybe_execute_accrues_chronos3_mismatch_shadow_line(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    ex, _captured, _ = _exec_baseline(
        monkeypatch,
        cfg_overrides={
            "chronos3_signal": {"enabled": True},
            "chronos3_mismatch_gate": MM3_CFG,
            "min_ai_confidence": 0.30,
        })
    _install_fake_chronos3(monkeypatch, ex, -1.5)
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda c: 5e7)

    with caplog.at_level(logging.WARNING,
                         logger="hermes_trader.agents.executor"):
        res = ex.maybe_execute(_analysis())

    # Accrual posture: the marker line fires and the trade is NOT blocked.
    assert res["executed"] is True, res
    msgs = [r.getMessage() for r in caplog.records]
    assert any("[gate][SHADOW] [chronos-3] chronos3_mismatch WOULD HAVE BLOCKED"
               in m for m in msgs), caplog.text
    # Version-tagged: the accrued line must never be mistaken for chronos-2.
    assert not any("chronos_mismatch WOULD HAVE BLOCKED" in m and
                   "chronos3_mismatch" not in m for m in msgs), caplog.text


def test_maybe_execute_armed_blocks_and_no_accrual_line(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    ex, _captured, _ = _exec_baseline(
        monkeypatch,
        cfg_overrides={
            "chronos3_signal": {"enabled": True},
            "chronos3_mismatch_gate": dict(MM3_CFG, shadow_mode=False),
            "min_ai_confidence": 0.30,
        })
    _install_fake_chronos3(monkeypatch, ex, -1.5)
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda c: 5e7)

    with caplog.at_level(logging.WARNING,
                         logger="hermes_trader.agents.executor"):
        res = ex.maybe_execute(_analysis())

    assert res["executed"] is False, res
    assert any("chronos3_mismatch" in r for r in res.get("blocked_by") or []), res
    assert not any("chronos3_mismatch WOULD HAVE BLOCKED"
                   in r.getMessage() for r in caplog.records), caplog.text


def test_executor_gate_side_uses_chronos3_median_not_chronos2():
    src = (Path(__file__).parent.parent
           / "hermes_trader/agents/executor.py").read_text()
    assert "chronos3_median_pct=_chronos3_med" in src
    assert "chronos3_mismatch" in src
    assert "[gate][SHADOW] [chronos-3] chronos3_mismatch" in src
    # The 3.x median must never be wired from the chronos-2 read.
    assert "chronos3_median_pct=_chronos_med" not in src


def test_gate_key_and_reason_are_version_tagged_in_source():
    src = (Path(__file__).parent.parent
           / "hermes_trader/agents/risk_gates.py").read_text()
    assert src.count("chronos3_mismatch_gate(") == 2  # def + eval_all_gates site
    assert 'results["chronos3_mismatch"]' in src


# ===========================================================================
# (h) shipped posture: the live config block is an accrual (shadow) block
# ===========================================================================


def test_live_config_ships_mismatch_gate_in_shadow_mode():
    cfg_path = Path(__file__).parent.parent / ".agent-config.json"
    if not cfg_path.exists():
        pytest.skip(".agent-config.json absent (bare CI checkout)")
    data = json.loads(cfg_path.read_text())
    block = data.get("chronos3_mismatch_gate") or {}
    if not block:
        pytest.skip("chronos3_mismatch_gate not yet deployed in live config")
    assert block.get("enabled") is True
    assert block.get("shadow_mode") is True
    assert block.get("min_abs_median_pct") == 0.25
    assert block.get("min_conf") == 0.9
    assert block.get("min_composite") == 60
