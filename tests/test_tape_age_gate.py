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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402

from hermes_trader.agents import chase_shadow, executor, risk_gates  # noqa: E402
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


def _ctx(trade_side: str = "short", confidence: float = 0.85) -> GateContext:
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
    assert out["results"]["tape_age"] == {"pass": True}
    assert tc == []


def test_eval_all_gates_long_side_zero_fetch(monkeypatch):
    tc = _stub_classic_age(monkeypatch, 1.0)
    out = eval_all_gates(_ctx(trade_side="long"), {"tape_age_gate": dict(CFG_LIVE)})
    assert out["results"]["tape_age"] == {"pass": True}
    assert tc == []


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
