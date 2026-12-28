"""P10: TimesFM mirror gates — the timesfm-alone per-forecaster counterfactual
legs (chronos-alone is already live; the AND leg is forecast_agreement_veto).

Two gates, both shadow-posture by default:

  * ``timesfm_mismatch_gate``    — mirror of ``chronos_mismatch_gate`` on the
    TimesFM **median** (``ctx.timesfm_median_pct``). SHADOW-CAPABLE since the
    2026-12-13 scan #13 owner ruling: ``shadow_mode:false`` in config arms it
    (pass:False on mismatch); the default stays accrual (pass True + marker).
  * ``timesfm_tail_trigger_gate`` — mirror of ``chronos_tail_trigger_gate`` on
    the TimesFM **adverse q-path** (min q10 / max q90 over the first
    ``window_steps``). SHADOW-CAPABLE since the 2026-09-17 C.9 promotion:
    ``shadow_mode:false`` in config arms it (pass:False on shape); the default
    stays accrual (pass True + marker).

Accrual configs (no ``shadow_mode`` key) structurally pass and carry
``shadow_would_block`` plus the join variables, which the EXECUTOR logs as the
loud accrual line. ``enabled`` (default True) controls whether a gate runs/accrues.

These tests pin:
  (a) shape-fire   -> pass True + shadow_would_block True + the join vars;
  (b) no-shape     -> pass True, no marker;
  (c) missing/None -> pass True, no marker, NO raise;
  (d) escape bar   -> adverse shape but conf >= 0.90 / composite >= 60 -> no
                      marker;
  (d2) LIVE mode (shadow_mode False) -> pass False on the shape only; escape
      bar and data gaps still pass; absent config stays shadow;
  (e) STRUCTURAL GUARANTEE: across the full input grid, an ACCRUAL (no
      shadow_mode:false) config NEVER returns ``pass: False``;
  (f) ``eval_all_gates`` returns BOTH keys;
  (g) the executor shadow-log line fires via caplog when
      ``shadow_would_block`` is set (driven end-to-end through
      ``maybe_execute`` with a stubbed TimesFM warm-cache read).

Hermetic for the shipped test cases: GateContext is constructed directly;
module-local market and signal fixtures cover the aggregate and executor paths
exercised here. No live LLM / model / network or repo-root config read.
"""
from __future__ import annotations

import itertools
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from hermes_trader.agents import hyperfeed, market_regime  # noqa: E402
from hermes_trader.agents.risk_gates import (  # noqa: E402
    GateContext,
    eval_all_gates,
    timesfm_mismatch_gate,
    timesfm_tail_trigger_gate,
)


@pytest.fixture(autouse=True)
def _stub_market_reads(monkeypatch):
    """Keep the gate pipeline independent of live market data."""
    monkeypatch.setattr(market_regime, "detect_regime",
                        lambda coin, **kwargs: "neutral")
    monkeypatch.setattr(market_regime, "classify_asset", lambda coin: "crypto")
    monkeypatch.setattr(market_regime, "regime_divergence",
                        lambda coin, **kwargs: {})
    monkeypatch.setattr(market_regime, "btc_tape_activity",
                        lambda force=False: None)
    monkeypatch.setattr(market_regime, "btc_tape_history",
                        lambda count=216, force=False: None)
    monkeypatch.setattr(
        hyperfeed, "market_get_funding_regime",
        lambda: {"regime": "NEUTRAL",
                 "regimes_by_class": {"crypto": "NEUTRAL"}})


@pytest.fixture(autouse=True)
def _stub_signal_reads(monkeypatch):
    """Keep executor attach/gate paths off live config and model inference.

    Chronos and Chronos3 are imported by executor at module load; the other
    wrappers are imported locally, so patch both the defining modules and the
    executor's top-level references. Tests that need a real forecast replace
    the TimesFM wrapper explicitly after this fixture runs.
    """
    from types import SimpleNamespace

    from hermes_trader.agents import (
        chronos3_signal, chronos_signal, expert_select, timestral_signal,
        timesfm_signal, tirex2_signal, tirex_signal,
    )
    from hermes_trader.agents import executor

    def _disabled(coin, side):
        return SimpleNamespace(
            median_pct=None, spread_pct=None,
            q10_path_pct=None, q90_path_pct=None, error="disabled",
            selected_model=None, context_last=0.0, horizon=12,
        )

    for module, name in (
        (chronos_signal, "get_chronos_signal_sync"),
        (chronos3_signal, "get_chronos3_signal_sync"),
        (timesfm_signal, "get_timesfm_signal_sync"),
        (tirex_signal, "get_tirex_signal_sync"),
        (tirex2_signal, "get_tirex2_signal_sync"),
        (timestral_signal, "get_timestral_signal_sync"),
    ):
        monkeypatch.setattr(module, name, _disabled)
    monkeypatch.setattr(executor, "get_chronos_signal_sync", _disabled)
    monkeypatch.setattr(executor, "get_chronos3_signal_sync", _disabled)
    monkeypatch.setattr(expert_select, "peek_expert_select", lambda coin: None)


# Code defaults (the shipped config — the .agent-config.json keys are
# deliberately ABSENT; an empty/{} cfg must reproduce exactly these).
MM_CFG = {
    "enabled": True,
    "min_abs_median_pct": 0.5,
    "min_conf": 0.90,
    "min_composite": 60.0,
}
TT_CFG = {
    "enabled": True,
    "window_steps": 12,
    "min_adv_path_pct": 2.0,
    "min_conf": 0.90,
    "min_composite": 60.0,
}

# A deep adverse q10 tail for a LONG (min over the first 12 steps is -3.5%,
# beyond the 2.0 code default). 12 steps so the default window (12) is met.
LONG_Q10_DEEP = [-0.8, -1.4, -2.1, -2.6, -3.0, -3.3, -3.5, -3.4,
                 -3.1, -2.8, -2.5, -2.2]
# A shallow q10 for a LONG (min -1.2%, inside the 2.0 threshold) — no shape.
LONG_Q10_SHALLOW = [-0.2, -0.5, -0.9, -1.2, -1.1, -0.8,
                    -0.5, -0.3, -0.1, 0.1, 0.2, 0.3]
# A deep adverse q90 tail for a SHORT (max over the first 12 steps is +3.4%).
SHORT_Q90_DEEP = [0.6, 1.3, 1.9, 2.3, 2.6, 2.8, 2.9, 3.0,
                  3.2, 3.4, 3.1, 2.8]
# A shallow q90 for a SHORT (max +1.2%, inside threshold) — no shape.
SHORT_Q90_SHALLOW = [0.2, 0.5, 0.9, 1.2, 1.1, 0.8,
                     0.5, 0.3, 0.1, -0.1, -0.2, -0.3]


def _ctx(
    side: str = "long",
    conf: float = 0.70,
    composite: float = 30.0,
    tmed=None,
    tq10=None,
    tq90=None,
    coin: str = "TON",
    entry_class=None,
) -> GateContext:
    return GateContext(
        confidence=conf,
        current_positions=[],
        trade_notional_usd=50.0,
        daily_pnl=0.0,
        market_volume_24h_usd=1_000_000_000.0,
        coin=coin,
        trade_side=side,
        has_binary_news_risk=False,
        equity=1000.0,
        total_open_notional=50.0,
        composite_score=composite,
        timesfm_median_pct=tmed,
        timesfm_q10_path_pct=tq10,
        timesfm_q90_path_pct=tq90,
        entry_class=entry_class,
    )


def _cfg(base: dict, **over) -> dict:
    base = dict(base)
    base.update(over)
    return base


# ===========================================================================
# timesfm_mismatch_gate — (a) shape-fire
# ===========================================================================


def test_mismatch_long_adverse_median_fires():
    r = timesfm_mismatch_gate(_ctx("long", 0.70, 30.0, tmed=-1.5), _cfg(MM_CFG))
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["median_pct"] == -1.5
    assert r["confidence"] == 0.70
    assert r["composite_score"] == 30.0
    assert "timesfm_mismatch" in r["reason"]
    assert "long" in r["reason"] and "-1.50" in r["reason"]


def test_mismatch_short_adverse_median_fires():
    r = timesfm_mismatch_gate(_ctx("short", 0.80, 40.0, tmed=2.1), _cfg(MM_CFG))
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["median_pct"] == 2.1
    assert "short" in r["reason"]


def test_mismatch_fires_on_code_defaults_only():
    """An empty/{} cfg reproduces the shipped defaults (deadband 0.5)."""
    r = timesfm_mismatch_gate(_ctx("long", 0.70, 30.0, tmed=-0.9), {})
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["median_pct"] == -0.9


def test_mismatch_disabled_never_fires():
    r = timesfm_mismatch_gate(_ctx("long", 0.70, 30.0, tmed=-3.0),
                              _cfg(MM_CFG, enabled=False))
    assert r == {"pass": True}
    assert "shadow_would_block" not in r


# ===========================================================================
# timesfm_mismatch_gate — (b) no-shape
# ===========================================================================


def test_mismatch_aligned_median_no_marker():
    """Long with a POSITIVE median (the model agrees) -> no opinion."""
    r = timesfm_mismatch_gate(_ctx("long", 0.70, 30.0, tmed=1.5), _cfg(MM_CFG))
    assert r == {"pass": True}


def test_mismatch_within_deadband_no_marker():
    """|median| < 0.5 is directionally neutral -> no opinion."""
    r = timesfm_mismatch_gate(_ctx("long", 0.70, 30.0, tmed=-0.3), _cfg(MM_CFG))
    assert r == {"pass": True}


# ===========================================================================
# timesfm_mismatch_gate — (c) missing/None signal
# ===========================================================================


def test_mismatch_none_median_no_marker_no_raise():
    r = timesfm_mismatch_gate(_ctx("long", 0.70, 30.0, tmed=None), _cfg(MM_CFG))
    assert r == {"pass": True}


# ===========================================================================
# timesfm_mismatch_gate — (d) escape bar
# ===========================================================================


def test_mismatch_adverse_but_high_conf_no_marker():
    r = timesfm_mismatch_gate(_ctx("long", 0.90, 30.0, tmed=-1.5), _cfg(MM_CFG))
    assert r == {"pass": True}


def test_mismatch_adverse_but_high_composite_no_marker():
    r = timesfm_mismatch_gate(_ctx("long", 0.70, 60.0, tmed=-1.5), _cfg(MM_CFG))
    assert r == {"pass": True}


# ===========================================================================
# timesfm_mismatch_gate — (d2) LIVE mode (shadow_mode False): the 2026-12-13
# scan #13 owner ruling path — one knob, same posture switch as chronos
# ===========================================================================


def test_mismatch_live_mode_blocks_on_shape():
    cfg = dict(MM_CFG, shadow_mode=False)
    r = timesfm_mismatch_gate(_ctx("long", 0.70, 30.0, tmed=-1.5), cfg)
    assert r["pass"] is False
    assert "timesfm_mismatch" in r["reason"]
    assert "shadow_would_block" not in r
    # The join vars ride on the block result too (executor/ledger joinable).
    assert r["median_pct"] == -1.5
    assert r["confidence"] == 0.70


def test_mismatch_live_mode_short_blocks_on_shape():
    cfg = dict(MM_CFG, shadow_mode=False)
    r = timesfm_mismatch_gate(_ctx("short", 0.80, 40.0, tmed=2.1), cfg)
    assert r["pass"] is False
    assert "shadow_would_block" not in r


def test_mismatch_live_mode_escape_bar_still_passes():
    """The conviction escape is untouched: conf >= 0.90 OR composite >= 60."""
    cfg = dict(MM_CFG, shadow_mode=False)
    assert timesfm_mismatch_gate(
        _ctx("long", 0.95, 30.0, tmed=-1.5), cfg)["pass"] is True
    assert timesfm_mismatch_gate(
        _ctx("long", 0.70, 80.0, tmed=-1.5), cfg)["pass"] is True


def test_mismatch_live_mode_no_shape_and_missing_data_pass():
    """Live mode must never block WITHOUT its shape — aligned, deadband and
    missing signals all pass."""
    cfg = dict(MM_CFG, shadow_mode=False)
    assert timesfm_mismatch_gate(
        _ctx("long", 0.70, 30.0, tmed=1.5), cfg)["pass"] is True
    assert timesfm_mismatch_gate(
        _ctx("long", 0.70, 30.0, tmed=-0.3), cfg)["pass"] is True
    assert timesfm_mismatch_gate(
        _ctx("long", 0.70, 30.0, tmed=None), cfg)["pass"] is True


def test_mismatch_live_mode_disabled_passes():
    cfg = dict(MM_CFG, shadow_mode=False, enabled=False)
    assert timesfm_mismatch_gate(
        _ctx("long", 0.70, 30.0, tmed=-3.0), cfg) == {"pass": True}


def test_mismatch_default_config_stays_shadow():
    """No shadow_mode key (the shipped config today) = accrual posture: pass
    True + marker. Only an EXPLICIT shadow_mode:false arms the block."""
    for cfg in ({}, dict(MM_CFG)):
        r = timesfm_mismatch_gate(_ctx("long", 0.70, 30.0, tmed=-1.5), cfg)
        assert r["pass"] is True and r.get("shadow_would_block") is True


def test_mismatch_live_mode_blocks_only_with_both_conditions():
    """Structural grid check on the LIVE posture: pass:False must require a
    directional MISMATCH beyond the deadband AND a below-escape conviction."""
    cfg = dict(MM_CFG, shadow_mode=False)
    medians = [None, -5.0, -2.0, -0.5, -0.49, 0.0, 0.5, 0.51, 2.0, 5.0]
    confs = [0.0, 0.5, 0.89, 0.90, 0.95, 1.0]
    composites = [0.0, 59.0, 60.0, 80.0]
    for side, med, conf, comp in itertools.product(
            ["long", "short"], medians, confs, composites):
        r = timesfm_mismatch_gate(_ctx(side, conf, comp, tmed=med), cfg)
        mismatch = med is not None and (
            (side == "long" and med < 0) or (side == "short" and med > 0))
        should_block = (med is not None and abs(med) >= 0.5 and mismatch
                        and conf < 0.90 and comp < 60.0)
        # BOTH directions (review round 2, 2026-12-14): the old one-sided
        # `if r["pass"] is False:` shape could not fail on under-blocking.
        assert r["pass"] is (not should_block), (side, med, conf, comp, r)
        if r["pass"] is False:
            assert "shadow_would_block" not in r


def test_mismatch_non_dict_gate_block_fails_open():
    """Review round-2 finding I2 (2026-12-14): a truthy non-dict gate block
    must NOT raise AttributeError out of eval_all_gates (no per-gate catch ->
    dropped decision). None (absent key) keeps the accrual-marker posture."""
    base = {
        "min_ai_confidence": 0.5, "max_concurrent": 5,
        "max_trade_notional_usd": 300, "min_market_volume_usd": 1_000_000,
        "coin_allowlist": [], "coin_blocklist": [], "cooldown_min": 0,
        "max_crypto_long_correlated": 2, "max_total_notional_pct": 1.0,
        "counter_regime_min_conf": 0.0, "block_counter_trend_bypass": False,
    }
    for bad in (1, True, 5.0, "shadow_mode", [1], [True], (1,)):
        assert timesfm_mismatch_gate(_ctx(tmed=-1.5), bad) == {"pass": True}
        out = eval_all_gates(_ctx(tmed=-1.5),
                             dict(base, timesfm_mismatch_gate=bad),
                             last_trade_time=None)
        assert "timesfm_mismatch" not in out["block_reasons"], bad
    r = timesfm_mismatch_gate(_ctx(tmed=-1.5), None)
    assert r["pass"] is True and r.get("shadow_would_block") is True


def test_mismatch_enabled_strict_matrix():
    """enabled goes through _as_bool too (review round-2 finding M12): string
    'false' must disable, junk must fail open, absent/None runs."""
    armed = dict(MM_CFG, shadow_mode=False)
    for on in ("true", "TRUE", "1", 1, True, None):
        r = timesfm_mismatch_gate(_ctx(tmed=-1.5), dict(armed, enabled=on))
        assert r["pass"] is False, on
    for off in ("false", "FALSE", "no", "off", "0", 0, False):
        r = timesfm_mismatch_gate(_ctx(tmed=-1.5), dict(armed, enabled=off))
        assert r == {"pass": True}, off
    for junk in ([], {}, "maybe"):
        r = timesfm_mismatch_gate(_ctx(tmed=-1.5), dict(armed, enabled=junk))
        assert r == {"pass": True}, junk


def test_mismatch_deadband_exact_boundary():
    """The deadband operator is `<`, so |median| == 0.5 exactly still blocks
    (review round-2 finding M9; mutation `<` -> `<=` survives the old pins)."""
    armed = dict(MM_CFG, shadow_mode=False)
    assert timesfm_mismatch_gate(_ctx(tmed=-0.5), armed)["pass"] is False
    assert timesfm_mismatch_gate(_ctx(tmed=-0.5001), armed)["pass"] is False
    assert timesfm_mismatch_gate(_ctx(tmed=-0.4999), armed)["pass"] is True
    assert timesfm_mismatch_gate(_ctx(tmed=+0.5), armed)["pass"] is True


def test_mismatch_absent_config_defaults_pinned():
    """Documented code defaults (min_conf 0.90 / composite 60 / deadband 0.5)
    must hold when the numeric keys are ABSENT (review round-2 finding M16:
    loosening the code default to 0.80 survived the old pins)."""
    armed = {"enabled": True, "shadow_mode": False}
    assert timesfm_mismatch_gate(_ctx(conf=0.90, tmed=-1.5), armed)["pass"] is True
    assert timesfm_mismatch_gate(_ctx(conf=0.89, tmed=-1.5), armed)["pass"] is False
    assert timesfm_mismatch_gate(_ctx(composite=60.0, tmed=-1.5),
                                 armed)["pass"] is True
    assert timesfm_mismatch_gate(_ctx(composite=59.9, tmed=-1.5),
                                 armed)["pass"] is False
    assert timesfm_mismatch_gate(_ctx(conf=0.89, composite=60.0, tmed=-1.5),
                                 armed)["pass"] is True


def test_mismatch_shadow_mode_strict_parse_matrix():
    """The posture knob goes through `_as_bool`, not raw truthiness (review
    finding, 2026-12-14): a string 'false'/'no'/'off'/'0' MUST arm live, and
    None/empty containers/junk MUST NOT arm (fail open to shadow)."""
    for val in ("true", "TRUE", "yes", "on", "1", 1, True):
        r = timesfm_mismatch_gate(_ctx(tmed=-1.5), dict(MM_CFG, shadow_mode=val))
        assert r["pass"] is True and r.get("shadow_would_block") is True, val
    for val in ("false", "FALSE", "no", "off", "0", 0, False):
        r = timesfm_mismatch_gate(_ctx(tmed=-1.5), dict(MM_CFG, shadow_mode=val))
        assert r["pass"] is False and "shadow_would_block" not in r, val
    # Explicit None is "absent" -> the documented shadow default + marker.
    r = timesfm_mismatch_gate(_ctx(tmed=-1.5), dict(MM_CFG, shadow_mode=None))
    assert r["pass"] is True and r.get("shadow_would_block") is True
    # Malformed posture values fail OPEN to shadow (plain pass, no marker) —
    # they must never arm the block by accident.
    for val in ([], {}, "maybe"):
        r = timesfm_mismatch_gate(_ctx(tmed=-1.5), dict(MM_CFG, shadow_mode=val))
        assert r == {"pass": True}, val


def test_mismatch_knob_parse_fails_open_not_raise():
    """Malformed/negative numeric knobs return pass WITHOUT raising (the
    pre-existing float() path raised ValueError inside eval_all_gates, which
    has no per-gate catch -> dropped decision). Configured 0 is honored, not
    coerced to the code default."""
    base = dict(MM_CFG, shadow_mode=False)
    for key in ("min_abs_median_pct", "min_conf", "min_composite"):
        for bad in ("abc", -1.0, float("inf")):
            r = timesfm_mismatch_gate(_ctx(tmed=-1.5),
                                      dict(base, **{key: bad}))
            assert r == {"pass": True}, (key, bad)
    # 0 means what the owner wrote: no deadband blocks a -0.3% mismatch;
    # a zero escape bar opens the escape for every entry.
    assert timesfm_mismatch_gate(
        _ctx(tmed=-0.3), dict(base, min_abs_median_pct=0))["pass"] is False
    assert timesfm_mismatch_gate(
        _ctx(tmed=-1.5), dict(base, min_conf=0))["pass"] is True
    assert timesfm_mismatch_gate(
        _ctx(tmed=-1.5), dict(base, min_composite=0))["pass"] is True


def test_maybe_execute_arms_mismatch_live(monkeypatch, caplog):
    """Executor-level armed path (review minor finding): shadow_mode:false
    must actually block the trade (executed False + mismatch in blocked_by)
    and must NOT emit the accrual marker line for the armed leg."""
    from test_cleanup import _analysis, _exec_baseline
    from hermes_trader.agents import executor

    ex, captured, _ = _exec_baseline(
        monkeypatch,
        cfg_overrides={
            "timesfm_signal": {"enabled": True},
            "timesfm_mismatch_gate": {"enabled": True, "shadow_mode": False},
            "min_ai_confidence": 0.30,
        })

    class _FakeTsig:
        median_pct = -1.5
        q10_path_pct = [-0.5, -1.0, -2.4, -2.5, -2.3, -2.1,
                        -1.8, -1.5, -1.2, -0.9, -0.7, -0.5]
        q90_path_pct = None

    monkeypatch.setattr(
        "hermes_trader.agents.timesfm_signal.get_timesfm_signal_sync",
        lambda coin, side: _FakeTsig())
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda c: 5e7)

    with caplog.at_level(logging.WARNING,
                         logger="hermes_trader.agents.executor"):
        res = ex.maybe_execute(_analysis())

    assert res["executed"] is False, res
    assert any("timesfm_mismatch" in r for r in res.get("blocked_by") or []), res
    msgs = [r.getMessage() for r in caplog.records]
    # Armed live -> no shadow accrual line for this leg.
    assert not any("timesfm_mismatch WOULD HAVE BLOCKED" in m for m in msgs), \
        caplog.text
    # The OTHER mirror leg (tail) is still shadow by default and keeps its line.
    assert any("timesfm_tail_trigger WOULD HAVE BLOCKED" in m for m in msgs), \
        caplog.text


# ===========================================================================
# timesfm_tail_trigger_gate — (a) shape-fire
# ===========================================================================


def test_tail_long_deep_q10_fires():
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP), _cfg(TT_CFG))
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    # min of the first 12 steps is -3.5
    assert r["tail_pct"] == pytest.approx(-3.5)
    assert r["window_steps"] == 12
    assert "timesfm_tail_trigger" in r["reason"]
    assert "long entry" in r["reason"] and "min" in r["reason"]


def test_tail_short_deep_q90_fires():
    r = timesfm_tail_trigger_gate(
        _ctx("short", 0.70, 30.0, tq90=SHORT_Q90_DEEP), _cfg(TT_CFG))
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["tail_pct"] == pytest.approx(3.4)
    assert "short entry" in r["reason"] and "max" in r["reason"]


def test_tail_fires_on_code_defaults_window12_x2():
    """An empty cfg uses window_steps 12 / min_adv_path_pct 2.0 (the sweep
    timesfm window — NOT the chronos 6 / 3.0)."""
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP), {})
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert r["window_steps"] == 12


def test_tail_disabled_never_fires():
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP), _cfg(TT_CFG, enabled=False))
    assert r == {"pass": True}
    assert "shadow_would_block" not in r


# ===========================================================================
# timesfm_tail_trigger_gate — (b) no-shape
# ===========================================================================


def test_tail_long_shallow_q10_no_marker():
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_SHALLOW), _cfg(TT_CFG))
    assert r == {"pass": True}


def test_tail_long_ignores_q90_path():
    """A LONG keys off q10 (its downside), not q90 — a climbing q90 is the
    long's friend, not its risk. q10 shallow -> no shape."""
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_SHALLOW, tq90=SHORT_Q90_DEEP),
        _cfg(TT_CFG))
    assert r == {"pass": True}


def test_tail_short_ignores_q10_path():
    """A SHORT keys off q90 (its upside risk), not q10 — a deep q10 dip is the
    short's friend. q90 shallow -> no shape."""
    r = timesfm_tail_trigger_gate(
        _ctx("short", 0.70, 30.0, tq10=LONG_Q10_DEEP, tq90=SHORT_Q90_SHALLOW),
        _cfg(TT_CFG))
    assert r == {"pass": True}


# ===========================================================================
# timesfm_tail_trigger_gate — (c) missing/None / short path
# ===========================================================================


def test_tail_missing_path_no_marker_no_raise():
    r = timesfm_tail_trigger_gate(_ctx("long", 0.70, 30.0), _cfg(TT_CFG))
    assert r == {"pass": True}


def test_tail_short_path_no_marker_no_raise():
    """A path shorter than the 12-step window cannot be evaluated."""
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP[:5]), _cfg(TT_CFG))
    assert r == {"pass": True}


def test_tail_dip_after_window_ignored():
    """A deep dip that only appears AFTER the 12-step window must not arm."""
    shallow12 = [0.2, 0.1, -0.3, -0.5, -0.4, -0.6,
                 -0.5, -0.4, -0.3, -0.2, -0.1, 0.0]
    deep_later = shallow12 + [-4.0, -5.0, -5.5]
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=deep_later), _cfg(TT_CFG))
    assert r == {"pass": True}


# ===========================================================================
# timesfm_tail_trigger_gate — (d) escape bar
# ===========================================================================


def test_tail_adverse_but_high_conf_no_marker():
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.90, 30.0, tq10=LONG_Q10_DEEP), _cfg(TT_CFG))
    assert r == {"pass": True}


def test_tail_adverse_but_high_composite_no_marker():
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 60.0, tq10=LONG_Q10_DEEP), _cfg(TT_CFG))
    assert r == {"pass": True}


# ===========================================================================
# (d2) LIVE mode (shadow_mode False) — the 2026-09-17 C.9 promotion path
# ===========================================================================


def test_tail_live_mode_blocks_on_shape():
    cfg = dict(TT_CFG, shadow_mode=False)
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP), cfg)
    assert r["pass"] is False
    assert "timesfm_tail_trigger" in r["reason"]
    assert "shadow_would_block" not in r


def test_tail_live_mode_short_blocks_on_shape():
    cfg = dict(TT_CFG, shadow_mode=False)
    r = timesfm_tail_trigger_gate(
        _ctx("short", 0.70, 30.0, tq90=SHORT_Q90_DEEP), cfg)
    assert r["pass"] is False


def test_tail_live_mode_escape_bar_still_passes():
    cfg = dict(TT_CFG, shadow_mode=False)
    assert timesfm_tail_trigger_gate(
        _ctx("long", 0.95, 30.0, tq10=LONG_Q10_DEEP), cfg)["pass"] is True
    assert timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 80.0, tq10=LONG_Q10_DEEP), cfg)["pass"] is True


def test_tail_live_mode_no_shape_and_missing_data_pass():
    """Live mode must never block WITHOUT its shape — a data gap passes."""
    cfg = dict(TT_CFG, shadow_mode=False)
    assert timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_SHALLOW), cfg)["pass"] is True
    assert timesfm_tail_trigger_gate(_ctx("long", 0.70, 30.0), cfg)["pass"] is True
    assert timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP[:5]), cfg)["pass"] is True


def test_tail_default_config_stays_shadow():
    """No shadow_mode key (the shipped default) = accrual posture: pass True
    + marker. The gate only blocks when config EXPLICITLY sets it false."""
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP), {})
    assert r["pass"] is True and r.get("shadow_would_block") is True


# ===========================================================================
# (e) THE STRUCTURAL GUARANTEE: pass is NEVER False, anywhere on the grid
# ===========================================================================


def test_never_returns_pass_false_across_full_grid():
    """Accrual-posture INVARIANT: iterate both gates over a grid of sides,
    signal values, conviction extremes, disabled, and None signals — none of
    the grid cfgs sets ``shadow_mode=False`` — and assert ``result['pass'] is
    True`` in EVERY case. Accrual configs can never block; only an explicit
    shadow_mode:false can, and those paths are pinned separately ((d2) for the
    mismatch mirror, (d2/C.9 lane block) for the tail mirror)."""
    sides = ["long", "short"]
    medians = [None, -5.0, -2.0, -0.5, -0.49, 0.0, 0.5, 0.51, 2.0, 5.0]
    confs = [0.0, 0.5, 0.89, 0.90, 0.95, 1.0]
    composites = [0.0, 59.0, 60.0, 80.0]
    # tail paths: missing, short (below window), adverse-deep, shallow
    t10_paths = [None, LONG_Q10_DEEP[:4], LONG_Q10_DEEP, LONG_Q10_SHALLOW,
                 [0.1, 0.2] * 6]
    t90_paths = [None, SHORT_Q90_DEEP[:4], SHORT_Q90_DEEP, SHORT_Q90_SHALLOW,
                 [-0.1, -0.2] * 6]
    enableds = [True, False]
    cfgs = [None, {}, dict(MM_CFG), _cfg(MM_CFG, enabled=False),
            _cfg(MM_CFG, min_abs_median_pct=1.0, min_conf=0.5, min_composite=10)]
    tcfgs = [None, {}, dict(TT_CFG), _cfg(TT_CFG, enabled=False),
             _cfg(TT_CFG, window_steps=1, min_adv_path_pct=0.5)]

    checked = 0
    for side, med, conf, comp, t10, t90, en in itertools.product(
            sides, medians, confs, composites, t10_paths, t90_paths, enableds):
        ctx = _ctx(side, conf, comp, tmed=med, tq10=t10, tq90=t90)
        for cfg in cfgs:
            r = timesfm_mismatch_gate(ctx, cfg)
            assert r["pass"] is True, f"mismatch pass=False: {side} med={med} " \
                                      f"conf={conf} comp={comp} cfg={cfg}"
            checked += 1

    for side, conf, comp, t10, t90, en in itertools.product(
            sides, confs, composites, t10_paths, t90_paths, enableds):
        ctx = _ctx(side, conf, comp, tmed=-3.0, tq10=t10, tq90=t90)
        for cfg in tcfgs:
            r = timesfm_tail_trigger_gate(ctx, cfg)
            assert r["pass"] is True, f"tail pass=False: {side} " \
                                      f"conf={conf} comp={comp} cfg={cfg}"
            checked += 1
    assert checked > 0


# ===========================================================================
# (f) eval_all_gates returns BOTH keys
# ===========================================================================


def test_eval_all_gates_returns_both_timesfm_keys():
    # A ctx where BOTH legs fire (adverse median + adverse deep q10 tail) so
    # the keys carry the shadow marker; config keys ABSENT -> code defaults.
    ctx = _ctx("long", 0.70, 30.0, tmed=-1.5, tq10=LONG_Q10_DEEP)
    cfg = {
        "min_ai_confidence": 0.5, "max_concurrent": 5,
        "max_trade_notional_usd": 300, "min_market_volume_usd": 1_000_000,
        "coin_allowlist": [], "coin_blocklist": [], "cooldown_min": 0,
        "max_crypto_long_correlated": 2, "max_total_notional_pct": 1.0,
        "counter_regime_min_conf": 0.0, "block_counter_trend_bypass": False,
    }
    out = eval_all_gates(ctx, cfg, last_trade_time=None)
    res = out["results"]
    assert "timesfm_mismatch" in res
    assert "timesfm_tail_trigger" in res
    # Both fire (adverse + below the escape bar) and both are in accrual
    # posture (config keys ABSENT -> shadow default): pass True + marker, and
    # they must NOT block the stack.
    assert res["timesfm_mismatch"]["pass"] is True
    assert res["timesfm_mismatch"].get("shadow_would_block") is True
    assert res["timesfm_tail_trigger"]["pass"] is True
    assert res["timesfm_tail_trigger"].get("shadow_would_block") is True
    # Neither may appear as a block reason — the whole point of shadow-only.
    assert "timesfm_mismatch" not in out["block_reasons"]
    assert "timesfm_tail_trigger" not in out["block_reasons"]


def test_eval_all_gates_mismatch_armed_blocks_the_stack():
    """Call-site pin: with the mirror armed (shadow_mode:false) a mismatch
    admit becomes a REAL block reason; with the shipped (absent) config the
    identical entry is not blocked. Pins the wiring, not just the helper."""
    base = {
        "min_ai_confidence": 0.5, "max_concurrent": 5,
        "max_trade_notional_usd": 300, "min_market_volume_usd": 1_000_000,
        "coin_allowlist": [], "coin_blocklist": [], "cooldown_min": 0,
        "max_crypto_long_correlated": 2, "max_total_notional_pct": 1.0,
        "counter_regime_min_conf": 0.0, "block_counter_trend_bypass": False,
    }
    ctx = _ctx("long", 0.70, 30.0, tmed=-1.5)
    armed = dict(base, timesfm_mismatch_gate={"enabled": True,
                                              "shadow_mode": False})
    out = eval_all_gates(ctx, armed, last_trade_time=None)
    # The pin is the mismatch's presence in block_reasons (the live-config
    # counter-trend coupling can block this ctx independently — asserting the
    # aggregate `blocked` flag would couple this test to the seat profile).
    assert any("timesfm_mismatch" in r for r in out["block_reasons"])
    assert out["results"]["timesfm_mismatch"]["pass"] is False

    shipped = eval_all_gates(ctx, dict(base), last_trade_time=None)
    assert "timesfm_mismatch" not in shipped["block_reasons"]
    assert shipped["results"]["timesfm_mismatch"]["pass"] is True


def test_eval_all_gates_timesfm_keys_pass_when_no_signal():
    """Data gap (no median, no paths) -> both keys present and passing clean."""
    ctx = _ctx("long", 0.70, 30.0, tmed=None, tq10=None, tq90=None)
    cfg = {
        "min_ai_confidence": 0.5, "max_concurrent": 5,
        "max_trade_notional_usd": 300, "min_market_volume_usd": 1_000_000,
        "coin_allowlist": [], "coin_blocklist": [], "cooldown_min": 0,
        "max_crypto_long_correlated": 2, "max_total_notional_pct": 1.0,
        "counter_regime_min_conf": 0.0, "block_counter_trend_bypass": False,
    }
    out = eval_all_gates(ctx, cfg, last_trade_time=None)
    assert out["results"]["timesfm_mismatch"] == {"pass": True}
    assert out["results"]["timesfm_tail_trigger"] == {"pass": True}


# ===========================================================================
# (g) executor shadow-log lines fire via caplog (end-to-end through
#     maybe_execute with a stubbed TimesFM warm-cache read)
# ===========================================================================


def test_maybe_execute_accrues_both_timesfm_shadow_lines(monkeypatch, caplog):
    """The ACCRUAL query greps exactly these anchored strings. Drive
    maybe_execute end-to-end with an adverse TimesFM signal (median -1.5% +
    deep early q10 tail) on a low-conviction LONG (conf 0.70 < 0.90,
    composite 30 < 60): both mirror gates fire and the executor logs both
    would-block lines — while the trade itself is NOT blocked (it executes)."""
    from test_cleanup import _analysis, _exec_baseline
    from hermes_trader.agents import executor

    ex, captured, _ = _exec_baseline(
        monkeypatch,
        cfg_overrides={
            "timesfm_signal": {"enabled": True},  # arm the gate-side fetch
            "min_ai_confidence": 0.30,
        })

    class _FakeTsig:
        # Adverse on both legs: median below the 0.5 deadband AND a deep
        # early q10 tail (min of first 12 steps = -2.5 <= -2.0).
        median_pct = -1.5
        q10_path_pct = [-0.5, -1.0, -2.4, -2.5, -2.3, -2.1,
                        -1.8, -1.5, -1.2, -0.9, -0.7, -0.5]
        q90_path_pct = None

    monkeypatch.setattr(
        "hermes_trader.agents.timesfm_signal.get_timesfm_signal_sync",
        lambda coin, side: _FakeTsig())
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda c: 5e7)

    with caplog.at_level(logging.WARNING,
                         logger="hermes_trader.agents.executor"):
        res = ex.maybe_execute(_analysis())

    # Shadow-only: the accruals MUST NOT have blocked the trade.
    assert res["executed"] is True, res
    msgs = [r.getMessage() for r in caplog.records]
    assert any("timesfm_mismatch WOULD HAVE BLOCKED" in m for m in msgs), \
        caplog.text
    assert any("timesfm_tail_trigger WOULD HAVE BLOCKED" in m for m in msgs), \
        caplog.text
    # The anchored signature the counterfactual join greps (both legs).
    assert any("[gate][SHADOW] timesfm_mismatch WOULD HAVE BLOCKED" in m
               for m in msgs), caplog.text
    assert any("[gate][SHADOW] timesfm_tail_trigger WOULD HAVE BLOCKED" in m
               for m in msgs), caplog.text
    assert "NOT blocking (shadow-only)" in [
        m for m in msgs if "timesfm_mismatch WOULD HAVE BLOCKED" in m][0]


def test_maybe_execute_timesfm_aligned_signal_is_silent(monkeypatch, caplog):
    """Control: an ALIGNED TimesFM signal (positive median, shallow q10) on a
    LONG produces NO accrual line — the shape does not fire."""
    from test_cleanup import _analysis, _exec_baseline
    from hermes_trader.agents import executor

    ex, _captured, _ = _exec_baseline(
        monkeypatch,
        cfg_overrides={
            "timesfm_signal": {"enabled": True},
            "min_ai_confidence": 0.30,
        })

    class _AlignedTsig:
        median_pct = 1.5  # model agrees with the long
        q10_path_pct = [-0.2, -0.5, -0.9, -1.2, -1.1, -0.8,
                        -0.5, -0.3, -0.1, 0.1, 0.2, 0.3]
        q90_path_pct = None

    monkeypatch.setattr(
        "hermes_trader.agents.timesfm_signal.get_timesfm_signal_sync",
        lambda coin, side: _AlignedTsig())
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda c: 5e7)

    with caplog.at_level(logging.WARNING,
                         logger="hermes_trader.agents.executor"):
        res = ex.maybe_execute(_analysis())
    assert res["executed"] is True, res
    assert not any("timesfm_mismatch WOULD HAVE BLOCKED" in r.getMessage()
                   for r in caplog.records), caplog.text
    assert not any("timesfm_tail_trigger WOULD HAVE BLOCKED" in r.getMessage()
                   for r in caplog.records), caplog.text


# ===========================================================================
# (d3) LANE-SCOPED promotion (2026-10-27, B.49 owner ruling "both live"):
# `block_late_chase_bypass: true` arms the gate LIVE for late-chase bypass
# admits only (ctx.entry_class == "late_chase", tagged by the runner gate)
# while shadow_mode:true keeps the universal accrual posture for everything
# else. Blocked trades return pass:False — the reason rides in blocked_by.
# ===========================================================================

LANE_CFG = dict(TT_CFG, block_late_chase_bypass=True)


def test_lane_block_blocks_bypass_lane_entry():
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP, entry_class="late_chase"),
        dict(LANE_CFG))
    assert r["pass"] is False
    assert "timesfm_tail_trigger" in r["reason"]
    assert "late-chase bypass lane block (scoped promotion)" in r["reason"]
    assert "shadow_would_block" not in r


def test_lane_block_non_lane_entries_stay_shadow():
    """Same shape, same cfg, but the entry is NOT a bypass admit (no tag /
    some other class) -> universal shadow posture unchanged."""
    for ec in (None, "fresh_impulse", "cohort"):
        r = timesfm_tail_trigger_gate(
            _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP, entry_class=ec),
            dict(LANE_CFG))
        assert r["pass"] is True, f"entry_class={ec}"
        assert r.get("shadow_would_block") is True
        assert "tail_pct" in r


def test_lane_block_respects_escape_bar():
    """The escape bar is untouched: a bypass-lane entry at conf >= 0.90
    still passes (conviction escape, not a lane exemption)."""
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.90, 30.0, tq10=LONG_Q10_DEEP, entry_class="late_chase"),
        dict(LANE_CFG))
    assert r == {"pass": True}
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 60.0, tq10=LONG_Q10_DEEP, entry_class="late_chase"),
        dict(LANE_CFG))
    assert r == {"pass": True}


def test_lane_knob_absent_byte_identical():
    """Knob absent (the shipped config today) -> a tagged bypass entry gets
    the exact pre-feature shadow marker, never a block."""
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP, entry_class="late_chase"),
        dict(TT_CFG))
    assert r["pass"] is True
    assert r.get("shadow_would_block") is True
    assert "late-chase bypass lane block" not in r["reason"]


def test_lane_knob_no_shape_no_block():
    """A tagged entry with NO adverse shape passes regardless of the knob."""
    r = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_SHALLOW, entry_class="late_chase"),
        dict(LANE_CFG))
    assert r == {"pass": True}


def test_global_live_mode_ignores_lane_knob_semantics():
    """shadow_mode:false (the C.9 global-live posture) blocks on shape for
    EVERY entry; the lane suffix only appears for tagged bypass admits."""
    cfg = dict(TT_CFG, shadow_mode=False, block_late_chase_bypass=True)
    r_lane = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP, entry_class="late_chase"),
        dict(cfg))
    assert r_lane["pass"] is False
    assert "late-chase bypass lane block" in r_lane["reason"]
    r_plain = timesfm_tail_trigger_gate(
        _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP), dict(cfg))
    assert r_plain["pass"] is False
    assert "late-chase bypass lane block" not in r_plain["reason"]


def test_lane_block_eval_all_gates_blocks_the_stack():
    """End-to-end through eval_all_gates: a tagged bypass admit with the
    armed lane knob becomes a real block reason; an untagged identical
    entry does not."""
    base = {
        "min_ai_confidence": 0.5, "max_concurrent": 5,
        "max_trade_notional_usd": 300, "min_market_volume_usd": 1_000_000,
        "coin_allowlist": [], "coin_blocklist": [], "cooldown_min": 0,
        "max_crypto_long_correlated": 2, "max_total_notional_pct": 1.0,
        "counter_regime_min_conf": 0.0, "block_counter_trend_bypass": False,
        "timesfm_tail_trigger_gate": dict(LANE_CFG),
    }
    ctx_lane = _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP,
                    entry_class="late_chase")
    out = eval_all_gates(ctx_lane, dict(base), last_trade_time=None)
    assert out["blocked"] is True
    assert any("timesfm_tail_trigger" in r for r in out["block_reasons"])

    ctx_plain = _ctx("long", 0.70, 30.0, tq10=LONG_Q10_DEEP)
    out2 = eval_all_gates(ctx_plain, dict(base), last_trade_time=None)
    assert out2["blocked"] is False
    assert out2["block_reasons"] == []
