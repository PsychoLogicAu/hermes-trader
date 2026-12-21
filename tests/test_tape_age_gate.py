"""Tape-age SHORT quality bar (owner ruling 2026-12-17/18, t_d6f67b77).

Rule: block a SHORT entry whose coin's 24h-low CLOSE bar is younger than
`min_tape_age_h` hours (`tape_age_h < bar`). Evidence (last-week ledger, 137
deduped closes = 103 wins / 34 losers, FULL_NET -34.96 USDC): recovery-short
class n=92 net -20.31; tape_age_h >= 2 kept 61 (48 wins / 13 losers, WR 78.7%,
kept_net +3.32, delta +23.63); full ledger kept 87 (72/15, WR 82.8%,
kept_net +10.67, delta +45.63). QUALITY BAR (entry filter), not a time lock
(D.12 precedent); SHORT-only, LONG untouched.

Two call sites: classic gate `risk_gates.tape_age_gate` via eval_all_gates
(sidestep-bypass entries skip the runner gate) and runner-gate twin
`executor._runner_entry_block_reason` (MUST precede every early-return
admission). Fail-safe: absent block / mode off = zero fetches; data gap /
thin history / non-finite = no opinion (pass); malformed-present threshold
fails CLOSED at 2.0h in live mode, INERT in shadow mode; bool refused.
"""
from __future__ import annotations

import logging as _lg
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402

from hermes_trader.agents import chase_shadow, config_store, executor, risk_gates  # noqa: E402
from hermes_trader.agents.executor import _runner_entry_block_reason  # noqa: E402
from hermes_trader.agents.risk_gates import (  # noqa: E402
    GateContext,
    coin_tape_age_read,
    eval_all_gates,
    tape_age_gate,
)
from hermes_trader.client import hl_client  # noqa: E402

BLOCK = "runner_gate_blocked (tape-age short gate)"
CFG_LIVE = {"mode": "live", "min_tape_age_h": 2.0}
CFG_SHADOW = {"mode": "shadow", "min_tape_age_h": 2.0}


def _ctx(trade_side: str = "short", confidence: float = 0.85,
         cohort_tag: str | None = None, primary_model: str | None = None) -> GateContext:
    return GateContext(
        confidence=confidence,
        current_positions=[],
        trade_notional_usd=10.0,
        daily_pnl=0.0,
        market_volume_24h_usd=1_000_000_000.0,
        coin="TEST",
        trade_side=trade_side,
        has_binary_news_risk=False,
        equity=100.0,
        total_open_notional=0.0,
        composite_score=40.0,
        cohort_tag=cohort_tag,
        primary_model=primary_model,
    )


def _stub_classic_age(monkeypatch, age):
    calls = []

    def _read(coin):
        calls.append(coin)
        return age

    monkeypatch.setattr(risk_gates, "coin_tape_age_read", _read)
    return calls


def _analysis(**over) -> dict:
    a = {
        "coin": "TEST", "side": "short", "confidence": 0.85,
        "composite_score": 50.0, "daily_mover_fired": False,
        "volume_spike_fired": True, "breakout_fired": True,
        "momentum_burst_fired": False, "uptrend_momentum_fired": False,
        "downtrend_momentum_fired": True, "slow_burn_count": 0,
        "whale_signal": False, "reasoning": "",
    }
    a.update(over)
    return a


def _config(mode, min_age=2.0, **gate_over):
    gate = {"enabled": True, "min_confidence": 0.65, "min_composite": 30.0,
            "allow_shorts": True}
    gate.update(gate_over)
    cfg = {"runner_entry_gate": gate}
    if mode is not None:
        cfg["tape_age_gate"] = {"mode": mode, "min_tape_age_h": min_age}
    return cfg


def _stub_runner_age(monkeypatch, age):
    calls = []

    def _read(coin):
        calls.append(coin)
        return age

    monkeypatch.setattr(executor, "_coin_tape_age_read", _read)
    return calls


# ── producer helper: finite / gap / thin-history guards ─────────────────────

def test_helper_returns_age(monkeypatch):
    monkeypatch.setattr(hl_client, "fetch_confirmed_series",
                        lambda coin, interval, count: [{"t": 1, "c": 1.0}])
    monkeypatch.setattr(chase_shadow, "coin_features",
                        lambda bars, tdec_ms: {"tape_age_h": 3.5})
    assert coin_tape_age_read("TEST") == pytest.approx(3.5)


def test_helper_thin_history_none(monkeypatch):
    monkeypatch.setattr(hl_client, "fetch_confirmed_series",
                        lambda coin, interval, count: [])
    monkeypatch.setattr(chase_shadow, "coin_features",
                        lambda bars, tdec_ms: None)
    assert coin_tape_age_read("TEST") is None


def test_helper_nonfinite_age_none(monkeypatch):
    monkeypatch.setattr(hl_client, "fetch_confirmed_series",
                        lambda coin, interval, count: [{"t": 1, "c": 1.0}])
    monkeypatch.setattr(chase_shadow, "coin_features",
                        lambda bars, tdec_ms: {"tape_age_h": float("inf")})
    assert coin_tape_age_read("TEST") is None


def test_helper_huge_int_age_none(monkeypatch):
    monkeypatch.setattr(hl_client, "fetch_confirmed_series",
                        lambda coin, interval, count: [{"t": 1, "c": 1.0}])
    monkeypatch.setattr(chase_shadow, "coin_features",
                        lambda bars, tdec_ms: {"tape_age_h": 10 ** 400})
    assert coin_tape_age_read("TEST") is None


def test_helper_provider_raise_none(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("marketd down")
    monkeypatch.setattr(hl_client, "fetch_confirmed_series", _boom)
    assert coin_tape_age_read("TEST") is None


# ── classic gate: inert paths, zero fetches ─────────────────────────────────

def test_absent_block_inert_zero_fetch(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    assert tape_age_gate(_ctx(), {}) == {"pass": True}
    assert tc == []


def test_mode_off_inert_zero_fetch(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    assert tape_age_gate(_ctx(), {"mode": "off", "min_tape_age_h": 2.0}) == {"pass": True}
    assert tc == []


def test_unknown_mode_inert_zero_fetch(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    assert tape_age_gate(_ctx(), {"mode": "banana", "min_tape_age_h": 2.0}) == {"pass": True}
    assert tc == []


def test_top_level_non_dict_inert_no_raise(monkeypatch, caplog):
    tc = _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        assert tape_age_gate(_ctx(), True) == {"pass": True}  # type: ignore[arg-type]
        assert tape_age_gate(_ctx(), [{"mode": "live"}]) == {"pass": True}  # type: ignore[arg-type]
        assert tape_age_gate(_ctx(), "live") == {"pass": True}  # type: ignore[arg-type]
    assert tc == []
    assert "tape_age_gate malformed" in caplog.text


def test_long_side_zero_fetch(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    assert tape_age_gate(_ctx(trade_side="long"), CFG_LIVE) == {"pass": True}
    assert tc == []


# ── classic gate: shadow / live semantics ───────────────────────────────────

def test_shadow_admits_and_marks(monkeypatch):
    _stub_classic_age(monkeypatch, 1.0)
    r = tape_age_gate(_ctx(), CFG_SHADOW)
    assert r["pass"] is True and r.get("shadow_would_block") is True
    assert "tape_age: SHORT TEST tape_age_h 1.00h < 2.00h" in r["reason"]


def test_shadow_at_bar_no_marker(monkeypatch):
    _stub_classic_age(monkeypatch, 2.0)
    r = tape_age_gate(_ctx(), CFG_SHADOW)
    assert r == {"pass": True}


def test_live_blocks_below_bar(monkeypatch):
    _stub_classic_age(monkeypatch, 1.0)
    r = tape_age_gate(_ctx(), CFG_LIVE)
    assert r["pass"] is False
    assert "tape_age: SHORT TEST tape_age_h 1.00h < 2.00h" in r["reason"]


def test_live_boundary_exact_bar_passes(monkeypatch):
    # Rule is tape_age_h >= 2.0: exactly 2.0 passes, 1.999 blocks.
    _stub_classic_age(monkeypatch, 2.0)
    assert tape_age_gate(_ctx(), CFG_LIVE) == {"pass": True}
    _stub_classic_age(monkeypatch, 1.999)
    assert tape_age_gate(_ctx(), CFG_LIVE)["pass"] is False


def test_live_blocks_high_conf_too(monkeypatch):
    # Mechanical quality bar: no confidence exemption.
    _stub_classic_age(monkeypatch, 1.0)
    assert tape_age_gate(_ctx(confidence=0.95), CFG_LIVE)["pass"] is False


def test_gap_fail_open_in_live(monkeypatch):
    tc = _stub_classic_age(monkeypatch, None)
    assert tape_age_gate(_ctx(), CFG_LIVE) == {"pass": True}
    assert tc == ["TEST"]  # consulted once, no opinion


# ── classic gate: malformed-present threshold polarity ─────────────────────

def test_missing_threshold_inert(monkeypatch, caplog):
    tc = _stub_classic_age(monkeypatch, 1.0)
    cfg = {"mode": "live"}
    with caplog.at_level(_lg.WARNING):
        assert tape_age_gate(_ctx(), cfg) == {"pass": True}
    assert tc == []
    assert "min_tape_age_h absent" in caplog.text


def test_malformed_threshold_live_fails_closed_default(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        r = tape_age_gate(_ctx(), {"mode": "live", "min_tape_age_h": "banana"})
    assert r["pass"] is False and "2.00h" in r["reason"]
    assert "fail-closed at default 2.0h" in caplog.text


def test_malformed_threshold_shadow_inert(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        r = tape_age_gate(_ctx(), {"mode": "shadow", "min_tape_age_h": "banana"})
    assert r == {"pass": True}
    assert "shadow_would_block" not in r
    assert "not a finite number" in caplog.text


def test_bool_threshold_live_fails_closed(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        r = tape_age_gate(_ctx(), {"mode": "live", "min_tape_age_h": True})
    assert r["pass"] is False and "2.00h" in r["reason"]
    assert "boolean" in caplog.text


def test_bool_threshold_shadow_inert(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        r = tape_age_gate(_ctx(), {"mode": "shadow", "min_tape_age_h": True})
    assert r == {"pass": True}
    assert "boolean" in caplog.text


def test_nonfinite_threshold_live_fails_closed(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        for bad in (float("inf"), float("nan"), "1e999", 10 ** 400):
            r = tape_age_gate(_ctx(), {"mode": "live", "min_tape_age_h": bad})
            assert r["pass"] is False and "2.00h" in r["reason"]
    assert "not a finite number" in caplog.text


def test_nonfinite_threshold_shadow_inert(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        for bad in (float("inf"), float("nan"), "1e999", 10 ** 400):
            r = tape_age_gate(_ctx(), {"mode": "shadow", "min_tape_age_h": bad})
            assert r == {"pass": True}
    assert "not a finite number" in caplog.text


@pytest.mark.parametrize("bad", [10 ** 18, 25.0])
def test_finite_huge_threshold_live_uses_default(monkeypatch, caplog, bad):
    tc = _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        r = tape_age_gate(_ctx(), {"mode": "live", "min_tape_age_h": bad})
    assert r["pass"] is False and "2.00h" in r["reason"]
    assert "24h producer window" in caplog.text
    assert tc == ["TEST"]


@pytest.mark.parametrize("bad", [10 ** 18, 25.0])
def test_finite_huge_threshold_shadow_inert_zero_fetch(monkeypatch, caplog, bad):
    tc = _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        r = tape_age_gate(_ctx(), {"mode": "shadow", "min_tape_age_h": bad})
    assert r == {"pass": True}
    assert tc == []
    assert "24h producer window" in caplog.text
    assert "WOULD SKIP" not in caplog.text


def test_nonpositive_threshold_live_fails_closed(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        for bad in (0.0, -1.0, "0"):
            r = tape_age_gate(_ctx(), {"mode": "live", "min_tape_age_h": bad})
            assert r["pass"] is False and "2.00h" in r["reason"]
    assert "must be > 0" in caplog.text


def test_nonpositive_threshold_shadow_inert(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        for bad in (0.0, -1.0, "0"):
            r = tape_age_gate(_ctx(), {"mode": "shadow", "min_tape_age_h": bad})
            assert r == {"pass": True}
    assert "must be > 0" in caplog.text


# ── classic gate dispatcher wiring ──────────────────────────────────────────

def test_eval_all_gates_registers_and_blocks(monkeypatch):
    _stub_classic_age(monkeypatch, 1.0)
    out = eval_all_gates(_ctx(), {"tape_age_gate": dict(CFG_LIVE)})
    assert out["results"]["tape_age"]["pass"] is False
    assert out["blocked"] is True
    assert any("tape_age: SHORT TEST" in r for r in out["block_reasons"])


def test_eval_all_gates_absent_inert_zero_fetch(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    out = eval_all_gates(_ctx(), {})
    assert "tape_age" not in out["results"]
    assert tc == []


def test_eval_all_gates_long_side_zero_fetch(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    out = eval_all_gates(_ctx(trade_side="long"), {"tape_age_gate": dict(CFG_LIVE)})
    assert "tape_age" not in out["results"]
    assert tc == []


def test_eval_all_gates_mode_off_no_key_zero_fetch(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    out = eval_all_gates(_ctx(), {"tape_age_gate": {"mode": "off",
                                                   "min_tape_age_h": 2.0}})
    assert "tape_age" not in out["results"]
    assert tc == []


def test_eval_all_gates_malformed_top_level_warns_inert(monkeypatch, caplog):
    tc = _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        out = eval_all_gates(_ctx(), {"tape_age_gate": True})
    assert out["results"]["tape_age"] == {"pass": True}
    assert tc == []
    assert "tape_age_gate malformed" in caplog.text


def test_eval_all_gates_shadow_marker(monkeypatch):
    _stub_classic_age(monkeypatch, 1.0)
    out = eval_all_gates(_ctx(), {"tape_age_gate": dict(CFG_SHADOW)})
    r = out["results"]["tape_age"]
    assert r["pass"] is True and r.get("shadow_would_block") is True


# ── runner-gate twin (executor) ─────────────────────────────────────────────

def test_runner_absent_zero_fetch(monkeypatch):
    tc = _stub_runner_age(monkeypatch, 1.0)
    assert _runner_entry_block_reason(_analysis(), _config(None)) == ""
    assert tc == []


def test_runner_mode_off_zero_fetch(monkeypatch):
    tc = _stub_runner_age(monkeypatch, 1.0)
    assert _runner_entry_block_reason(_analysis(), _config("off")) == ""
    assert tc == []


def test_runner_long_side_zero_fetch(monkeypatch):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config("live")
    a = _analysis(side="long", uptrend_momentum_fired=True,
                  downtrend_momentum_fired=False)
    assert _runner_entry_block_reason(a, cfg) != BLOCK
    assert tc == []


def test_runner_shadow_admits_and_logs(monkeypatch, caplog):
    _stub_runner_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), _config("shadow")) == ""
    assert "[gate][TAPE-AGE][SHADOW] WOULD SKIP" in caplog.text
    assert "NOT skipping" in caplog.text


def test_runner_live_blocks_below_bar(monkeypatch, caplog):
    _stub_runner_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), _config("live")) == BLOCK
    assert "[gate][TAPE-AGE] SKIP TEST SHORT tape_age_h 1.00h < 2.00h" in caplog.text


def test_runner_live_boundary_exact_bar_passes(monkeypatch):
    _stub_runner_age(monkeypatch, 2.0)
    assert _runner_entry_block_reason(_analysis(), _config("live")) == ""
    _stub_runner_age(monkeypatch, 1.999)
    assert _runner_entry_block_reason(_analysis(), _config("live")) == BLOCK


def test_runner_gap_inert_live(monkeypatch):
    tc = _stub_runner_age(monkeypatch, None)
    assert _runner_entry_block_reason(_analysis(), _config("live")) == ""
    assert tc == ["TEST"]


def test_runner_top_level_non_dict_inert(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = True
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "tape_age_gate malformed" in caplog.text


def test_runner_missing_threshold_inert(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "live"}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "min_tape_age_h absent" in caplog.text


def test_runner_malformed_live_fails_closed(monkeypatch, caplog):
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "live", "min_tape_age_h": "banana"}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == BLOCK
    assert "fail-closed at default 2.0h" in caplog.text


def test_runner_malformed_shadow_inert(monkeypatch, caplog):
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "shadow", "min_tape_age_h": "banana"}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert "not a finite number" in caplog.text


def test_runner_bool_live_fails_closed(monkeypatch, caplog):
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "live", "min_tape_age_h": True}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == BLOCK
    assert "boolean" in caplog.text


def test_runner_nonfinite_live_fails_closed(monkeypatch, caplog):
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "live", "min_tape_age_h": float("inf")}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == BLOCK
    assert "not a finite number" in caplog.text


def test_runner_nonpositive_live_fails_closed(monkeypatch, caplog):
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "live", "min_tape_age_h": 0.0}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == BLOCK
    assert "must be > 0" in caplog.text


# ── placement law: above every early-return admission ───────────────────────

def test_runner_precedes_cohort_admission(monkeypatch):
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config("live", cohort_admissions={"seat-x/fade": 0.40})
    a = _analysis(confidence=0.40, cohort_tag="fade", primary_model="seat-x")
    assert _runner_entry_block_reason(a, cfg) == BLOCK


def test_runner_precedes_seat_bar_admit(monkeypatch):
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config("live", min_short_confidence=0.40)
    a = _analysis(confidence=0.50)
    assert _runner_entry_block_reason(a, cfg) == BLOCK


def test_runner_precedes_state_admission_clause(monkeypatch):
    _stub_runner_age(monkeypatch, 1.0)

    def _prof(model):
        return {"state_admission": {
            "shadow": False,
            "short": {"btc24_min_pct": -2.0, "btc24_max_pct": 0.0,
                      "min_conf": 0.10}}}

    monkeypatch.setattr(executor, "read_model_profile_for_model", _prof)
    a = _analysis(confidence=0.30, btc_drift_24h=-1.3, primary_model="seat-x")
    assert _runner_entry_block_reason(a, _config("live")) == BLOCK


def test_runner_mover_bypass_population_covered(monkeypatch):
    _stub_runner_age(monkeypatch, 1.0)
    a = _analysis(daily_mover_fired=True, volume_spike_fired=True)
    assert _runner_entry_block_reason(a, _config("live")) == BLOCK


# ── maybe_execute wiring pin (consumer, not helper) ─────────────────────────

def test_maybe_execute_live_blocks_with_reason(monkeypatch):
    from test_cleanup import _analysis, _exec_baseline
    ex, _, _ = _exec_baseline(monkeypatch, {
        "runner_entry_gate": {"enabled": True, "min_confidence": 0.65,
                              "min_composite": 30.0, "allow_shorts": True},
        "tape_age_gate": dict(CFG_LIVE),
    })
    monkeypatch.setattr(executor, "_coin_tape_age_read", lambda coin: 1.0)
    a = _analysis(verdict="SHORT", side="short", confidence=0.85,
                  composite_score=50.0, downtrend_momentum_fired=True,
                  volume_spike_fired=True, breakout_fired=True)
    r = ex.maybe_execute(a)
    assert r["executed"] is False
    assert r["reason"] == BLOCK


# ── reviewer round-1 fixes (2026-12-18) ─────────────────────────────────────

def test_helper_producer_shape_and_fetch_args(monkeypatch):
    # Producer-shape pin: real coin_features over 330 confirmed 1h bars, and
    # fetch args (coin, "1h", 330) + tdec now_ms. Catches count/tdec mutations
    # that would silently inert the armed gate (reviewer M126/M127).
    now_ms = 1_700_000_000_000
    bars = [{"t": now_ms - (330 - i) * 3_600_000, "c": 100.0} for i in range(330)]
    bars[-2]["c"] = 50.0  # 24h-low close bar at tdec - 2h -> tape_age_h 2.0
    seen = {}

    def _fetch(coin, interval, count):
        seen["args"] = (coin, interval, count)
        return bars

    monkeypatch.setattr(hl_client, "fetch_confirmed_series", _fetch)
    monkeypatch.setattr(time, "time", lambda: now_ms / 1000.0)
    age = coin_tape_age_read("TEST")
    assert seen["args"] == ("TEST", "1h", 330)
    assert age == pytest.approx(2.0)


def test_nonfinite_close_is_no_opinion_in_runner_and_classic(monkeypatch):
    now_ms = 1_700_000_000_000
    bars = [{"t": now_ms - (31 - i) * 3_600_000, "c": 100.0}
            for i in range(31)]
    bars[-1]["c"] = float("-inf")
    monkeypatch.setattr(hl_client, "fetch_confirmed_series",
                        lambda coin, interval, count: bars)
    monkeypatch.setattr(time, "time", lambda: now_ms / 1000.0)

    assert coin_tape_age_read("TEST") is None
    # Both consumers must treat the producer gap as fail-open, never as a
    # finite age that can veto a SHORT.
    assert tape_age_gate(_ctx(), CFG_LIVE) == {"pass": True}
    assert _runner_entry_block_reason(_analysis(), _config("live")) == ""


def test_helper_bool_age_none(monkeypatch):
    monkeypatch.setattr(hl_client, "fetch_confirmed_series",
                        lambda coin, interval, count: [{"t": 1, "c": 1.0}])
    monkeypatch.setattr(chase_shadow, "coin_features",
                        lambda bars, tdec_ms: {"tape_age_h": True})
    assert coin_tape_age_read("TEST") is None


def test_classic_helper_raise_fail_open(monkeypatch):
    def _boom(coin):
        raise RuntimeError("helper boom")
    monkeypatch.setattr(risk_gates, "coin_tape_age_read", _boom)
    assert tape_age_gate(_ctx(), CFG_LIVE) == {"pass": True}


def test_classic_cached_none_skips_helper(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    ctx = _ctx()
    ctx.tape_age_h_loaded = True
    ctx.tape_age_h = None  # runner observed a data gap, not an unread context
    assert tape_age_gate(ctx, CFG_LIVE) == {"pass": True}
    assert tc == []


def test_classic_custom_threshold_blocks_at_configured_bar(monkeypatch):
    _stub_classic_age(monkeypatch, 2.5)
    cfg = {"mode": "live", "min_tape_age_h": 3.0}
    assert tape_age_gate(_ctx(), cfg)["pass"] is False
    _stub_classic_age(monkeypatch, 3.0)
    assert tape_age_gate(_ctx(), cfg) == {"pass": True}


def test_runner_custom_threshold_blocks_at_configured_bar(monkeypatch):
    _stub_runner_age(monkeypatch, 2.5)
    assert _runner_entry_block_reason(_analysis(), _config("live", min_age=3.0)) == BLOCK
    _stub_runner_age(monkeypatch, 3.0)
    assert _runner_entry_block_reason(_analysis(), _config("live", min_age=3.0)) == ""


def test_runner_unknown_mode_inert_zero_fetch(monkeypatch):
    tc = _stub_runner_age(monkeypatch, 1.0)
    assert _runner_entry_block_reason(_analysis(), _config("banana")) == ""
    assert tc == []


def test_runner_shadow_malformed_inert_zero_fetch(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "shadow", "min_tape_age_h": "banana"}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "WOULD SKIP" not in caplog.text
    assert "not a finite number" in caplog.text


def test_runner_shadow_bool_inert_zero_fetch(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "shadow", "min_tape_age_h": True}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "WOULD SKIP" not in caplog.text
    assert "boolean" in caplog.text


def test_runner_shadow_nonfinite_inert_zero_fetch(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "shadow", "min_tape_age_h": float("inf")}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "WOULD SKIP" not in caplog.text
    assert "not a finite number" in caplog.text


def test_runner_shadow_nonpositive_inert_zero_fetch(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "shadow", "min_tape_age_h": 0.0}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "WOULD SKIP" not in caplog.text
    assert "must be > 0" in caplog.text


def test_runner_shadow_missing_threshold_inert_zero_fetch(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "shadow"}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "WOULD SKIP" not in caplog.text
    assert "min_tape_age_h absent" in caplog.text


def test_lane_gate_policy_cannot_exempt_tape_age(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.0)
    ctx = _ctx(cohort_tag="aligned_short_live")
    cfg = {"tape_age_gate": dict(CFG_LIVE),
           "lane_gate_policy": {"aligned_short_live": {"tape_age": False}}}
    with caplog.at_level(_lg.WARNING):
        out = eval_all_gates(ctx, cfg)
    r = out["results"]["tape_age"]
    assert r["pass"] is False
    assert r.get("via") != "lane_gate_policy"
    assert out["blocked"] is True
    assert "[gate][LANE-POLICY]" in caplog.text
    assert "not lane-exemptable" in caplog.text


def test_profile_gate_bars_cannot_override_tape_age(monkeypatch, caplog):
    _stub_classic_age(monkeypatch, 1.5)
    monkeypatch.setattr(config_store, "read_model_profile_for_model",
                        lambda name: {"gate_bars": {
                            "tape_age_gate": {"mode": "live",
                                              "min_tape_age_h": 1.0}}})
    ctx = _ctx(primary_model="seat-x")
    with caplog.at_level(_lg.WARNING):
        out = eval_all_gates(ctx, {"tape_age_gate": dict(CFG_LIVE)})
    assert out["results"]["tape_age"]["pass"] is False
    assert out["blocked"] is True
    assert "[config] seat gate_bars tape_age_gate ignored" in caplog.text


def test_apply_seat_gate_bars_preserves_top_level_tape_age(monkeypatch, caplog):
    monkeypatch.setattr(config_store, "read_model_profile_for_model",
                        lambda name: {"gate_bars": {
                            "tape_age_gate": {"mode": "live",
                                              "min_tape_age_h": 1.0}}})
    cfg = {"tape_age_gate": dict(CFG_LIVE)}
    with caplog.at_level(_lg.WARNING):
        merged = config_store.apply_seat_gate_bars(cfg, "seat-x")
    assert merged["tape_age_gate"]["mode"] == "live"
    assert merged["tape_age_gate"]["min_tape_age_h"] == 2.0
    assert "[config] seat gate_bars tape_age_gate ignored" in caplog.text


def test_maybe_execute_shadow_logs_classic_marker(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline
    ex, _, _ = _exec_baseline(monkeypatch, {
        "runner_entry_gate": {"enabled": True, "min_confidence": 0.65,
                              "min_composite": 30.0, "allow_shorts": True},
        "tape_age_gate": dict(CFG_SHADOW),
    })
    calls = []

    def _read(coin):
        calls.append(coin)
        return 1.0

    monkeypatch.setattr(executor, "_coin_tape_age_read", _read)
    monkeypatch.setattr(risk_gates, "coin_tape_age_read", _read)
    a = _analysis(verdict="SHORT", side="short", confidence=0.85,
                  composite_score=50.0, downtrend_momentum_fired=True,
                  volume_spike_fired=True, breakout_fired=True,
                  market_volume_24h_usd=1_000_000_000.0)
    with caplog.at_level(_lg.WARNING):
        r = ex.maybe_execute(a)
    assert r["executed"] is True
    assert calls == [a["coin"]]  # runner + classic share one per-decision read
    assert "_tape_age_cache" not in a  # no private handoff in later snapshots
    assert "[gate][SHADOW] tape_age WOULD HAVE BLOCKED" in caplog.text
    assert "[gate][TAPE-AGE][SHADOW] WOULD SKIP" in caplog.text
    assert caplog.text.count("[gate][SHADOW] tape_age WOULD HAVE BLOCKED") == 1
    assert caplog.text.count("[gate][TAPE-AGE][SHADOW] WOULD SKIP") == 1


def test_maybe_execute_sidestep_lane_policy_cannot_exempt_tape_age(monkeypatch):
    from test_cleanup import _analysis, _exec_baseline
    ex, _, _ = _exec_baseline(monkeypatch, {
        "runner_entry_gate": {"enabled": True, "min_confidence": 0.65,
                              "min_composite": 30.0, "allow_shorts": True,
                              "bypass_sidestep_overrides": True},
        "tape_age_gate": dict(CFG_LIVE),
        "lane_gate_policy": {"aligned_short_live": {"tape_age": False}},
    })
    monkeypatch.setattr(executor, "_coin_tape_age_read", lambda coin: 1.0)
    monkeypatch.setattr(risk_gates, "coin_tape_age_read", lambda coin: 1.0)
    a = _analysis(verdict="SHORT", side="short", confidence=0.85,
                  composite_score=50.0, downtrend_momentum_fired=True,
                  volume_spike_fired=True, breakout_fired=True,
                  market_volume_24h_usd=1_000_000_000.0,
                  sidestep_override=True, cohort_tag="aligned_short_live")
    r = ex.maybe_execute(a)
    assert r["executed"] is False
    assert any("tape_age: SHORT" in x for x in r.get("blocked_by", []))


def test_maybe_execute_profile_gate_bars_cannot_loosen_tape_age(monkeypatch):
    from test_cleanup import _analysis, _exec_baseline
    ex, _, _ = _exec_baseline(monkeypatch, {
        "runner_entry_gate": {"enabled": False},
        "tape_age_gate": dict(CFG_LIVE),
    })
    monkeypatch.setattr(config_store, "read_model_profile_for_model",
                        lambda name: {"gate_bars": {
                            "tape_age_gate": {"mode": "live",
                                              "min_tape_age_h": 1.0}}})
    monkeypatch.setattr(executor, "_coin_tape_age_read", lambda coin: 1.5)
    monkeypatch.setattr(risk_gates, "coin_tape_age_read", lambda coin: 1.5)
    a = _analysis(verdict="SHORT", side="short", confidence=0.85,
                  composite_score=50.0, downtrend_momentum_fired=True,
                  volume_spike_fired=True, breakout_fired=True,
                  market_volume_24h_usd=1_000_000_000.0,
                  primary_model="seat-x")
    r = ex.maybe_execute(a)
    assert r["executed"] is False
    assert any("tape_age: SHORT" in x for x in r.get("blocked_by", []))


# ── reviewer round-2 fixes (2026-12-18) ─────────────────────────────────────

def test_executor_wrapper_uses_imported_helper(monkeypatch):
    # Alias wiring + central-helper reuse pin: wrapper must call the imported
    # risk_gates helper, not an inline duplicate. Catches alias removal (D36)
    # and inline duplicate (D9).
    assert hasattr(executor, "coin_tape_age_read")
    monkeypatch.setattr(executor, "coin_tape_age_read", lambda coin: 7.0)
    assert executor._coin_tape_age_read("TEST") == pytest.approx(7.0)


def test_executor_wrapper_try_except_fail_open(monkeypatch):
    # Wrapper try/except pin: helper raise must degrade to None, never escape
    # into the decision path (D8).
    def _boom(coin):
        raise RuntimeError("helper boom")
    monkeypatch.setattr(executor, "coin_tape_age_read", _boom)
    assert executor._coin_tape_age_read("TEST") is None


def test_helper_empty_bars_does_not_call_coin_features(monkeypatch):
    # bars-else-None guard pin: empty fetch must not call coin_features even
    # if a stubbed producer returns a dict (D40).
    called = []
    monkeypatch.setattr(hl_client, "fetch_confirmed_series",
                        lambda coin, interval, count: [])
    monkeypatch.setattr(chase_shadow, "coin_features",
                        lambda bars, tdec_ms: called.append(1) or {"tape_age_h": 2.0})
    assert coin_tape_age_read("TEST") is None
    assert called == []


def test_helper_tdec_is_int(monkeypatch):
    # int(tdec) cast pin (D41): float wall-clock must be cast to int ms.
    seen = {}
    bars = [{"t": 1, "c": 1.0}]
    monkeypatch.setattr(hl_client, "fetch_confirmed_series",
                        lambda coin, interval, count: bars)
    def _cf(bars, tdec_ms):
        seen["tdec"] = tdec_ms
        return {"tape_age_h": 2.0}
    monkeypatch.setattr(chase_shadow, "coin_features", _cf)
    monkeypatch.setattr(time, "time", lambda: 1700000000.75)
    assert coin_tape_age_read("TEST") == pytest.approx(2.0)
    assert isinstance(seen["tdec"], int)
    assert seen["tdec"] == 1_700_000_000_750


def test_runner_huge_int_threshold_live_fails_closed(monkeypatch, caplog):
    # Runner OverflowError catch pin (D10): 10**400 must fall to default 2.0h,
    # never raise OverflowError out of _sd_finite.
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "live", "min_tape_age_h": 10 ** 400}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == BLOCK
    assert "not a finite number" in caplog.text
    assert "fail-closed at default 2.0h" in caplog.text


def test_runner_huge_int_threshold_shadow_inert(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "shadow", "min_tape_age_h": 10 ** 400}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "WOULD SKIP" not in caplog.text
    assert "not a finite number" in caplog.text


@pytest.mark.parametrize("bad", [10 ** 18, 25.0])
def test_runner_finite_huge_threshold_live_uses_default(monkeypatch, caplog, bad):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "live", "min_tape_age_h": bad}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == BLOCK
    assert "24h producer window" in caplog.text
    assert "fail-closed at default 2.0h" in caplog.text
    assert tc == ["TEST"]


@pytest.mark.parametrize("bad", [10 ** 18, 25.0])
def test_runner_finite_huge_threshold_shadow_inert_zero_fetch(monkeypatch, caplog, bad):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "shadow", "min_tape_age_h": bad}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "24h producer window" in caplog.text
    assert "WOULD SKIP" not in caplog.text


def test_runner_explicit_false_master_off_byte_identity(monkeypatch, caplog):
    tc = _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = False
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == ""
    assert tc == []
    assert "tape_age_gate malformed" not in caplog.text


def test_eval_all_gates_explicit_false_master_off_no_key(monkeypatch, caplog):
    tc = _stub_classic_age(monkeypatch, 1.0)
    with caplog.at_level(_lg.WARNING):
        out = eval_all_gates(_ctx(), {"tape_age_gate": False})
    assert "tape_age" not in out["results"]
    assert tc == []
    assert "tape_age_gate malformed" not in caplog.text


def test_runner_uppercase_mode_normalized(monkeypatch, caplog):
    # Uppercase mode normalization pin (D13): "LIVE" must block, not inert.
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "LIVE", "min_tape_age_h": 2.0}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(), cfg) == BLOCK
    assert "[gate][TAPE-AGE] SKIP" in caplog.text


def test_runner_uppercase_side_normalized(monkeypatch, caplog):
    # Uppercase side normalization pin: "SHORT" must block, not inert.
    _stub_runner_age(monkeypatch, 1.0)
    a = _analysis(side="SHORT")
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(a, _config("live")) == BLOCK
    assert "[gate][TAPE-AGE] SKIP" in caplog.text


def test_runner_uppercase_shadow_mode_marks(monkeypatch, caplog):
    _stub_runner_age(monkeypatch, 1.0)
    cfg = _config(None)
    cfg["tape_age_gate"] = {"mode": "SHADOW", "min_tape_age_h": 2.0}
    with caplog.at_level(_lg.WARNING):
        assert _runner_entry_block_reason(_analysis(side="SHORT"), cfg) == ""
    assert "[gate][TAPE-AGE][SHADOW] WOULD SKIP" in caplog.text


def test_classic_uppercase_mode_normalized(monkeypatch):
    _stub_classic_age(monkeypatch, 1.0)
    cfg = {"mode": "LIVE", "min_tape_age_h": 2.0}
    assert tape_age_gate(_ctx(), cfg)["pass"] is False


def test_classic_uppercase_side_normalized(monkeypatch):
    _stub_classic_age(monkeypatch, 1.0)
    assert tape_age_gate(_ctx(trade_side="SHORT"), CFG_LIVE)["pass"] is False


def test_eval_all_gates_uppercase_mode_normalized(monkeypatch):
    _stub_classic_age(monkeypatch, 1.0)
    cfg = {"tape_age_gate": {"mode": "LIVE", "min_tape_age_h": 2.0}}
    out = eval_all_gates(_ctx(), cfg)
    assert out["results"]["tape_age"]["pass"] is False
    assert out["blocked"] is True


def test_eval_all_gates_uppercase_side_normalized(monkeypatch):
    _stub_classic_age(monkeypatch, 1.0)
    out = eval_all_gates(_ctx(trade_side="SHORT"), {"tape_age_gate": dict(CFG_LIVE)})
    assert out["results"]["tape_age"]["pass"] is False
    assert out["blocked"] is True


def test_maybe_execute_live_blocked_classic_no_marker(monkeypatch, caplog):
    # Classic marker guard pin (D34): live-blocked entry must not emit WOULD
    # HAVE BLOCKED marker.
    from test_cleanup import _analysis, _exec_baseline
    ex, _, _ = _exec_baseline(monkeypatch, {
        "runner_entry_gate": {"enabled": False},
        "tape_age_gate": dict(CFG_LIVE),
    })
    monkeypatch.setattr(executor, "_coin_tape_age_read", lambda coin: 1.0)
    monkeypatch.setattr(risk_gates, "coin_tape_age_read", lambda coin: 1.0)
    a = _analysis(verdict="SHORT", side="short", confidence=0.85,
                  composite_score=50.0, downtrend_momentum_fired=True,
                  volume_spike_fired=True, breakout_fired=True,
                  market_volume_24h_usd=1_000_000_000.0)
    with caplog.at_level(_lg.WARNING):
        r = ex.maybe_execute(a)
    assert r["executed"] is False
    assert any("tape_age: SHORT" in x for x in r.get("blocked_by", []))
    assert "[gate][SHADOW] tape_age WOULD HAVE BLOCKED" not in caplog.text


@pytest.mark.parametrize("runner_enabled", [True, False])
@pytest.mark.parametrize("empty", [False, True])
def test_maybe_execute_shares_coin_330_observation(monkeypatch, runner_enabled, empty):
    """Runner, chase, and classic must not each fetch the same coin series."""
    from test_cleanup import _analysis, _exec_baseline
    ex, _, _ = _exec_baseline(monkeypatch, {
        "runner_entry_gate": {"enabled": runner_enabled, "min_confidence": 0.65,
                              "min_composite": 30.0, "allow_shorts": True},
        "tape_age_gate": dict(CFG_SHADOW),
        "chase_shadow": {"enabled": True},
    })
    now_ms = int(time.time() * 1000)

    def _bars(count):
        return [{"t": now_ms - (count - i) * 3_600_000,
                 "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.0, "v": 1.0}
                for i in range(count)]

    calls = []

    def _fetch(coin, interval, count):
        calls.append((coin, interval, count))
        if empty and count == 330:
            return []
        return _bars(count)

    monkeypatch.setattr(hl_client, "fetch_confirmed_series", _fetch)
    a = _analysis(verdict="SHORT", side="short", confidence=0.85,
                  composite_score=50.0, downtrend_momentum_fired=True,
                  volume_spike_fired=True, breakout_fired=True,
                  market_volume_24h_usd=1_000_000_000.0)
    r = ex.maybe_execute(a)
    assert r["executed"] is True
    assert calls.count(("BTC", "1h", 330)) == 1
    assert calls.count(("BTC", "1h", 60)) == 1


def test_maybe_execute_cached_none_skips_classic_helper(monkeypatch):
    """A runner data gap is loaded=None, not an unread classic context."""
    from test_cleanup import _analysis, _exec_baseline
    ex, _, _ = _exec_baseline(monkeypatch, {
        "runner_entry_gate": {"enabled": True, "min_confidence": 0.65,
                              "min_composite": 30.0, "allow_shorts": True},
        "tape_age_gate": dict(CFG_SHADOW),
        "chase_shadow": {"enabled": False},
    })
    runner_calls, classic_calls = [], []

    def _runner_read(coin):
        runner_calls.append(coin)
        return None

    def _classic_read(coin):
        classic_calls.append(coin)
        return None

    monkeypatch.setattr(executor, "_coin_tape_age_read", _runner_read)
    monkeypatch.setattr(risk_gates, "coin_tape_age_read", _classic_read)
    monkeypatch.setattr(executor, "log_chase_shadow", lambda *args, **kwargs: None)
    a = _analysis(verdict="SHORT", side="short", confidence=0.85,
                  composite_score=50.0, downtrend_momentum_fired=True,
                  volume_spike_fired=True, breakout_fired=True,
                  market_volume_24h_usd=1_000_000_000.0)
    r = ex.maybe_execute(a)
    assert r["executed"] is True
    assert runner_calls == [a["coin"]]
    assert classic_calls == []
    assert "_tape_age_cache" not in a
