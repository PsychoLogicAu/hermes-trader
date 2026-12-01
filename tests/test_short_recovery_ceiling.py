"""t_4a4ccea1 (2026-12-01): net6h RECOVERY ceiling on tape-band short admits.

Evidence: every live SHORT door keys the BTC trail-24h drift ANCHOR, which
lags a V-bottom by up to a day. Dec-1 cohort: 6/6 OPEN shorts admitted with
drift -0.1..-0.7% (band [-2,0) still "kept") while BTC net6h ran
+2.5..+3.6% and the coins themselves were +0.6..+15.7% over 24h. The XRP
close at -12.45% ROE (spot -2.44%) priced the class.

Rule: when ``net6h_recovery_max_pct`` is set, a tape-band short admit is
REFUSED once the injected BTC 6h net read climbs STRICTLY above the ceiling
(equal passes — same boundary convention as tape_eval.depth_exceeded).
Key lives with the band it protects: state_admission.short carries its own
copy; the executor structure-clause admit reads the SHARED
tape_recovery_short_veto_gate block (one clock family, no knob misalignment;
the veto itself ignores the key).

Polarity = observation (gate-knob §5): a protective skip must NEVER fire off
a data gap. Key absent / read missing / bool / malformed / non-finite =
inert, byte-identical prior behavior. Follows the clause's own tri-state
mode: live = refuse (standard block applies), shadow = WOULD-SKIP accrual,
admit stands. Rollback = delete the key (hot, no restart).
"""
from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from hermes_trader.agents import executor, market_regime, risk_gates  # noqa: E402

# shared harness from the structure-clause suite (same tape-band admit)
from test_short_tape_structure import (  # noqa: E402
    STRUCT_BLOCK, FRESH, STALE, _analysis, _config, _hist, _series,
)


# ── pure helper: risk_gates.state_admission ─────────────────────────────────

def _a(**over) -> dict:
    a = {
        "coin": "TEST", "side": "short", "confidence": 0.40,
        "btc_drift_24h": -1.5,          # in band -> admit unless ceiling trips
        "btc_net_6h": 3.6,              # recovery already printed
    }
    a.update(over)
    return a


def _clause(ceiling=2.0, **short_over):
    short = {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0}
    if ceiling is not None:
        short["net6h_recovery_max_pct"] = ceiling
    short.update(short_over)
    return {"shadow": False, "short": short}


def test_ceiling_trips_live():
    admit, why, shadow = risk_gates.state_admission(_a(), _clause(), True)
    assert (admit, shadow) == (False, False)
    assert why.startswith("RECOVERY-SKIP")
    assert "6h net +3.60%" in why and "recovery ceiling +2.00%" in why


def test_ceiling_boundary_equal_admits():
    admit, why, _ = risk_gates.state_admission(
        _a(btc_net_6h=2.0), _clause(), True)
    assert admit, why


def test_key_absent_admits_byte_identical():
    admit, why, _ = risk_gates.state_admission(
        _a(btc_net_6h=9.9), _clause(ceiling=None), True)
    assert admit and "RECOVERY" not in why, why


def test_read_gap_inert():
    # protective skip must never fire off a missing read (gate-knob §5)
    for leg in (None, ""):
        admit, why, _ = risk_gates.state_admission(
            _a(btc_net_6h=leg), _clause(), True)
        assert admit, f"gap leg {leg!r} tripped: {why}"


def test_bool_and_nonfinite_ceiling_inert():
    # bool True would float-cast to 1.0 and silently arm -> refused;
    # "Infinity"/"1e999" poison comparisons -> inert (never trips)
    for bad in (True, False, "Infinity", "1e999", "banana"):
        admit, why, _ = risk_gates.state_admission(
            _a(btc_net_6h=9.9), _clause(ceiling=bad), True)
        assert admit, f"bad ceiling {bad!r} tripped: {why}"


def test_negative_leg_never_trips():
    # an ongoing dump (net6h deep negative) must sail through any ceiling
    admit, why, _ = risk_gates.state_admission(
        _a(btc_net_6h=-6.0), _clause(ceiling=-2.0), True)
    assert admit, why


def test_negative_ceiling_boundary():
    # ceiling -2.0: a 6h net of -1.0 is a stalling dump -> tripped
    admit, why, _ = risk_gates.state_admission(
        _a(btc_net_6h=-1.0), _clause(ceiling=-2.0), True)
    assert not admit and why.startswith("RECOVERY-SKIP")


def test_shadow_mode_accrues_refusal():
    # owner default shadow=True: refusal accrues in the why string, the
    # trade still proceeds (clause returns shadow=True)
    clause = {"shadow": True,
              "short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
                        "net6h_recovery_max_pct": 2.0}}
    admit, why, shadow = risk_gates.state_admission(_a(), clause, True)
    assert (admit, shadow) == (False, True)
    assert why.startswith("RECOVERY-SKIP")


def test_why_carries_tape_stamp():
    clause = _clause(tape_state={"deep_arm_pct": -3.0, "deep_arm_clock_h": 48,
                                 "shallow_arm_pct": -2.0,
                                 "shallow_arm_clock_h": 12})
    series = _series(120, [(120 - 8, -2.4), (120 - 3, -1.8)])
    admit, why, _ = risk_gates.state_admission(
        _a(btc_history_1h=_hist(series)), clause, True)
    assert not admit and why.startswith("RECOVERY-SKIP")
    assert "tape [" in why  # clock stamp appended


def test_long_side_unaffected():
    clause = {"shadow": False, "long": {"btc24_max_pct": -3.0},
              "short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
                        "net6h_recovery_max_pct": 2.0}}
    a = _a(side="long", btc_drift_24h=-4.0, btc_net_6h=9.9,
           daily_move_pct=2.0, daily_mover_fired=False)
    admit, why, _ = risk_gates.state_admission(a, clause, True)
    assert admit and "RECOVERY" not in why, why


# ── wiring pins: the injection must exist at BOTH conf-gate call sites ─────

def test_net6h_injected_at_executor_state_admit_site():
    src = inspect.getsource(executor)
    assert '_ca["btc_net_6h"]' in src


def test_net6h_injected_at_classic_conf_gate_site():
    src = inspect.getsource(risk_gates)
    assert '"btc_net_6h": _sa_net6h' in src


# ── executor STATE-ADMIT site (sub-bar rescue path) ────────────────────────

def _gate(**over):
    g = {"enabled": True, "min_confidence": 0.65, "min_composite": 30.0,
         "allow_shorts": True}
    g.update(over)
    return {"runner_entry_gate": g}


def _short_a(**over):
    a = {"coin": "TEST", "side": "short", "confidence": 0.47,
         "composite_score": 10.0, "daily_move_pct": -1.0,
         "daily_mover_fired": False, "primary_model": "test-model"}
    a.update(over)
    return a


def _stub_executor_profile(monkeypatch, clause):
    monkeypatch.setattr(
        executor, "read_model_profile_for_model",
        lambda name: {"state_admission": clause} if clause is not None else {})


def _stub_executor_tape(monkeypatch, drift=-1.5, net6h=3.6):
    t = {"vol": 2.9, "drift": drift}
    if net6h is not None:
        t["net6h"] = net6h
    monkeypatch.setattr(executor, "_late_chase_tape_read", lambda: t)


def test_state_admit_site_recovery_skip_blocks(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.executor")
    _stub_executor_profile(monkeypatch, _clause())
    _stub_executor_tape(monkeypatch)
    reason = executor._runner_entry_block_reason(_short_a(), _gate())
    assert reason == "runner_gate_blocked (confidence 0.47 < 0.65)"
    assert "RECOVERY-SKIP" in caplog.text


def test_state_admit_site_control_admits(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.executor")
    _stub_executor_profile(monkeypatch, _clause(ceiling=None))
    _stub_executor_tape(monkeypatch)
    assert executor._runner_entry_block_reason(_short_a(), _gate()) == ""
    assert "ADMIT" in caplog.text


def test_state_admit_site_leg_gap_admits(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.executor")
    _stub_executor_profile(monkeypatch, _clause())
    _stub_executor_tape(monkeypatch, net6h=None)  # tape gap -> inert
    assert executor._runner_entry_block_reason(_short_a(), _gate()) == ""
    assert "RECOVERY" not in caplog.text


# ── classic conf-gate site (risk_gates._state_conf_admission) ──────────────

_CFG = {"runner_entry_gate": {"allow_shorts": True}, "min_ai_confidence": 0.65}


def _ctx(**over):
    kw = dict(
        confidence=0.47, current_positions=[], trade_notional_usd=100.0,
        daily_pnl=0.0, market_volume_24h_usd=50_000_000.0, coin="TEST",
        trade_side="short", has_binary_news_risk=False, equity=1000.0,
        total_open_notional=0.0, primary_model="test-model",
        daily_move_pct=-1.0, daily_mover_fired=False)
    kw.update(over)
    return risk_gates.GateContext(**kw)


def test_classic_gate_site_recovery_skip(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.risk_gates")
    monkeypatch.setattr(
        risk_gates, "read_model_profile_for_model",
        lambda name: {"state_admission": _clause()})
    monkeypatch.setattr(market_regime, "btc_tape_activity",
                        lambda *a, **k: {"vol": 2.9, "drift": -1.5,
                                         "net6h": 3.6})
    res = risk_gates._state_conf_admission(
        _ctx(), _CFG, risk_gates.confidence_gate(_ctx(), 0.65), 0.65)
    assert not res.get("pass")
    assert "RECOVERY-SKIP" in caplog.text


def test_classic_gate_site_control_admits(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.risk_gates")
    monkeypatch.setattr(
        risk_gates, "read_model_profile_for_model",
        lambda name: {"state_admission": _clause(ceiling=None)})
    monkeypatch.setattr(market_regime, "btc_tape_activity",
                        lambda *a, **k: {"vol": 2.9, "drift": -1.5,
                                         "net6h": 3.6})
    res = risk_gates._state_conf_admission(
        _ctx(), _CFG, risk_gates.confidence_gate(_ctx(), 0.65), 0.65)
    assert res.get("pass") and res.get("via") == "state_admission"


# ── executor structure-clause admit (SHORT-TAPE-STRUCTURE) ─────────────────

def _stubs6(monkeypatch, drift, net6h, hist):
    t = {"vol": 2.9, "drift": drift}
    if net6h is not None:
        t["net6h"] = net6h
    monkeypatch.setattr(executor, "_late_chase_tape_read", lambda: t)
    monkeypatch.setattr(executor, "_tape_history_read", lambda: hist)


def _cfg_ceiling(mode, ceiling=2.0):
    cfg = _config(mode)
    if ceiling is not None:
        cfg["tape_recovery_short_veto_gate"]["net6h_recovery_max_pct"] = ceiling
    return cfg


def test_structure_recovery_skip_live(monkeypatch, caplog):
    _stubs6(monkeypatch, -1.8, 3.6, _hist(FRESH))
    with caplog.at_level("WARNING"):
        got = executor._runner_entry_block_reason(
            _analysis(), _cfg_ceiling("live"))
    assert got == STRUCT_BLOCK  # admit refused -> standard block applies
    assert "[SHORT-TAPE-STRUCTURE][RECOVERY] SKIP" in caplog.text
    assert "SHORT-TAPE-STRUCTURE] ADMIT" not in caplog.text


def test_structure_recovery_shadow_accrues(monkeypatch, caplog):
    _stubs6(monkeypatch, -1.8, 3.6, _hist(FRESH))
    with caplog.at_level("INFO"):  # WOULD-ADMIT accrual line is INFO
        got = executor._runner_entry_block_reason(
            _analysis(), _cfg_ceiling("shadow"))
    # shadow clause mode keeps its own WOULD-ADMIT accrual behavior
    # (block stands either way); the ceiling adds a WOULD-SKIP line
    # without changing anything
    assert got == STRUCT_BLOCK
    assert "[SHORT-TAPE-STRUCTURE][RECOVERY][SHADOW] WOULD SKIP" in caplog.text
    assert "admit still granted (shadow lever)" in caplog.text
    assert "WOULD ADMIT" in caplog.text


def test_structure_key_absent_admits(monkeypatch, caplog):
    _stubs6(monkeypatch, -1.8, 3.6, _hist(FRESH))
    with caplog.at_level("INFO"):
        got = executor._runner_entry_block_reason(
            _analysis(), _cfg_ceiling("live", ceiling=None))
    assert got == ""
    assert "SHORT-TAPE-STRUCTURE] ADMIT" in caplog.text
    assert "RECOVERY" not in caplog.text


def test_structure_leg_gap_admits(monkeypatch, caplog):
    _stubs6(monkeypatch, -1.8, None, _hist(FRESH))  # tape has no net6h
    with caplog.at_level("WARNING"):
        got = executor._runner_entry_block_reason(
            _analysis(), _cfg_ceiling("live"))
    assert got == ""  # protective skip never fires off a gap
    assert "RECOVERY" not in caplog.text


def test_structure_below_ceiling_admits(monkeypatch, caplog):
    _stubs6(monkeypatch, -1.8, 1.4, _hist(FRESH))  # real dump continuation
    with caplog.at_level("INFO"):
        got = executor._runner_entry_block_reason(
            _analysis(), _cfg_ceiling("live"))
    assert got == ""
    assert "SHORT-TAPE-STRUCTURE] ADMIT" in caplog.text


# ── review follow-up pins (deleg_c4f2c272 F1/F2/F3, 2026-12-01) ───────────

def test_structure_ceiling_equal_admits(monkeypatch, caplog):
    # M2 kill: boundary is strict on the executor copy too
    _stubs6(monkeypatch, -1.8, 2.0, _hist(FRESH))
    with caplog.at_level("INFO"):
        got = executor._runner_entry_block_reason(
            _analysis(), _cfg_ceiling("live"))
    assert got == ""
    assert "RECOVERY" not in caplog.text
    assert "SHORT-TAPE-STRUCTURE] ADMIT" in caplog.text


def test_structure_bool_or_nonfinite_ceiling_inert(monkeypatch, caplog):
    # M4 kill: bool True must not float-cast to a 1.0 ceiling here either
    for bad in (True, False, "Infinity", "1e999"):
        _stubs6(monkeypatch, -1.8, 3.6, _hist(FRESH))
        with caplog.at_level("WARNING"):
            got = executor._runner_entry_block_reason(
                _analysis(), _cfg_ceiling("live", ceiling=bad))
        assert got == "", f"bad ceiling {bad!r} armed the skip"
        assert "RECOVERY" not in caplog.text


def test_state_admit_site_drift_prestamped_still_reads_net6h(monkeypatch,
                                                             caplog):
    # F2: if an upstream producer ever pre-stamps btc_drift_24h, the
    # ceiling injection must still run (the two conf gates may not
    # disagree on the ceiling).
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.executor")
    _stub_executor_profile(monkeypatch, _clause())
    _stub_executor_tape(monkeypatch)  # drift -1.5, net6h +3.6
    reason = executor._runner_entry_block_reason(
        _short_a(btc_drift_24h=-1.5), _gate())
    assert reason == "runner_gate_blocked (confidence 0.47 < 0.65)"
    assert "RECOVERY-SKIP" in caplog.text


def test_classic_gate_site_bool_leg_read_inert(monkeypatch, caplog):
    # F3: a bool net6h at the classic site must not float-cast to 1.0 and
    # trip a +0.5 ceiling; inert (admit) is the observation polarity.
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.risk_gates")
    monkeypatch.setattr(
        risk_gates, "read_model_profile_for_model",
        lambda name: {"state_admission": _clause(ceiling=0.5)})
    monkeypatch.setattr(market_regime, "btc_tape_activity",
                        lambda *a, **k: {"vol": 2.9, "drift": -1.5,
                                         "net6h": True})
    res = risk_gates._state_conf_admission(
        _ctx(), _CFG, risk_gates.confidence_gate(_ctx(), 0.65), 0.65)
    assert res.get("pass") and res.get("via") == "state_admission"
