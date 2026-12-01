"""Tests for the recovery-leg guard (t_4a4ccea1 B).

The guard appends a RECOVERY-quadrant clause to the SHORT direction
criterion ONLY on qual rows: 4h EMA8 above EMA21 (the intraday leg has
flipped bullish) AND daily_move_pct >= +2.0. Everything off-qual or
off-knob stays byte-identical — emission scope is the safety story
(momentum-doctrine campaign lesson). The clause composes AFTER the
momentum-doctrine short rewrite. Text pins quote the measured replay
arm's exact bytes; integration pins mirror tests/test_momentum_doctrine
(monkeypatched call_systemone captures the request; no network).
"""
import copy
import json

import pytest

from hermes_trader.agents import decision_voice as dv


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    import hermes_trader.agents.config_store as cs
    from pathlib import Path
    Path(cs.CONFIG_PATH).unlink(missing_ok=True)
    monkeypatch.setenv("HERMES_DV_FILE", str(tmp_path / "dv.jsonl"))


def _perc(**over):
    p = {"id": "pid-rg-1", "coin": "AAVE", "mid": 97.4,
         "composite_score": 29.7, "daily_move_pct": 5.04, "triggers": []}
    p.update(over)
    return p


def _tf4(bull, e8=None, e21=1.0):
    # PRODUCER shape (research._compute_indicators): NO ema8_above_ema21 key —
    # that flag exists only in rendered state. Fixtures must match production.
    if e8 is None:
        e8 = 1.05 if bull else 0.95
    return {"ema8": e8, "ema21": e21, "slope_up": bull, "rsi14": 64.5,
            "atr14": 0.01, "adx14": 16.8, "last_close": 97.4, "last_time": 0}


# ── qual predicate ────────────────────────────────────────────────────────

def test_qual_bullish_4h_and_daily_move():
    assert dv.recovery_guard_eval(_perc(daily_move_pct=5.04), _tf4(True)) is True

def test_qual_equal_boundary():
    assert dv.recovery_guard_eval(_perc(daily_move_pct=2.0), _tf4(True)) is True

def test_inert_4h_not_bullish():
    assert dv.recovery_guard_eval(_perc(daily_move_pct=9.0), _tf4(False)) is False

def test_inert_daily_move_below_bar():
    assert dv.recovery_guard_eval(_perc(daily_move_pct=1.99), _tf4(True)) is False

def test_inert_missing_or_malformed_fields():
    assert dv.recovery_guard_eval(_perc(daily_move_pct=None), _tf4(True)) is False
    assert dv.recovery_guard_eval(_perc(daily_move_pct="bogus"), _tf4(True)) is False
    assert dv.recovery_guard_eval({}, _tf4(True)) is False
    assert dv.recovery_guard_eval(_perc(), {}) is False
    assert dv.recovery_guard_eval(_perc(), None) is False  # malformed producer


# ── text exactness (must equal the measured replay arm's strings) ─────────

_EXPECT_RG = ("Clean bearish 4h/1d EMA alignment; a 1h bounce in a "
              "downtrend is a short, not a dip-buy"
              " \u2014 but only while the 4h is still bearish: when the 4h "
              "EMA8 sits ABOVE its EMA21 and the coin is up >=2% over "
              "24h, the downtrend is reversing into a recovery leg; "
              "shorting a recovery is a chase unless the 1h EMA8 has "
              "crossed back below its EMA21.")

def test_guard_exact_text():
    q = dv.build_questions(False, recovery_guard=True)
    assert q["direction"]["criteria"]["short"] == _EXPECT_RG
    assert q["direction"]["criteria"]["long"] == dv.DIRECTION_QUESTION["criteria"]["long"]
    assert q["direction"]["criteria"]["none"] == dv.DIRECTION_QUESTION["criteria"]["none"]
    assert q["direction"]["instructions"] == dv.DIRECTION_QUESTION["instructions"]
    assert q["conviction"] == dv.CONVICTION_QUESTION and q["trap"] == dv.TRAP_QUESTION

def test_off_is_byte_identical():
    assert json.dumps(dv.build_questions(False)) == json.dumps(
        {"direction": dv.DIRECTION_QUESTION, "conviction": dv.CONVICTION_QUESTION,
         "trap": dv.TRAP_QUESTION})
    assert json.dumps(dv.build_questions(True, news_live=True)) == json.dumps(
        dv.build_questions(True, news_live=True, recovery_guard=False))

def test_guard_composes_after_momentum_doctrine():
    q = dv.build_questions(False, doctrine={"side": "short"}, recovery_guard=True)
    s = q["direction"]["criteria"]["short"]
    assert s.startswith("Clean bearish 4h/1d EMA alignment, or a fired downtrendMomentum")
    assert dv._MOM_SHORT_BAND in s and s.endswith(dv._RG_SHORT_SUFFIX)
    ql = dv.build_questions(False, doctrine={"side": "long"}, recovery_guard=True)
    assert ql["direction"]["criteria"]["long"].startswith(dv._MOM_LONG_CRIT_NEW)
    assert ql["direction"]["criteria"]["short"] == _EXPECT_RG

def test_shared_constant_not_mutated():
    dv.build_questions(False, recovery_guard=True)
    dv.build_questions(False, doctrine={"side": "short"}, recovery_guard=True)
    assert json.dumps(dv.build_questions(False)) == json.dumps(
        {"direction": dv.DIRECTION_QUESTION, "conviction": dv.CONVICTION_QUESTION,
         "trap": dv.TRAP_QUESTION})


# ── primary-seat integration ──────────────────────────────────────────────

def _cfg(**over):
    c = {"engine": "systemone", "model": "bison-1", "api_key": "",
         "base_url": "http://x", "timeout_s": 5, "max_state_chars": 12000,
         "fade_fields": False, "composite_score": True, "vwap_fields": True,
         "breakout_side_label": True, "crowded_mover_label": True,
         "setup_shadow": True, "conf_multiplier": 1.0}
    c.update(over)
    return c


def _run(monkeypatch, cfg, perc, tf4h):
    box = {}
    def fake(base_url, api_key, model, state, questions, timeout_s=None):
        box["state"] = copy.deepcopy(state)
        box["questions"] = copy.deepcopy(questions)
        return None, 10, 5
    monkeypatch.setattr(dv, "call_systemone", fake)
    out = dv.systemone_primary_verdict(
        "AAVE", perc, {}, tf4h, {}, "0.0013%/hr", "no news", [],
        0.5, 10, cfg)
    assert out is None
    return box


def test_knob_off_request_byte_identical(monkeypatch):
    box = _run(monkeypatch, _cfg(), _perc(), _tf4(True))
    assert box["questions"]["direction"]["criteria"]["short"] == \
        dv.DIRECTION_QUESTION["criteria"]["short"]

def test_knob_on_qual_emits(monkeypatch):
    box = _run(monkeypatch, _cfg(recovery_leg_guard=True), _perc(), _tf4(True))
    assert box["questions"]["direction"]["criteria"]["short"] == _EXPECT_RG

def test_knob_on_nonqual_byte_identical(monkeypatch):
    for perc, tf in ((_perc(daily_move_pct=1.9), _tf4(True)),
                     (_perc(), _tf4(False)),
                     (_perc(daily_move_pct=None), _tf4(True))):
        box = _run(monkeypatch, _cfg(recovery_leg_guard=True), perc, tf)
        assert box["questions"]["direction"]["criteria"]["short"] == \
            dv.DIRECTION_QUESTION["criteria"]["short"]

def test_observer_never_sees_guard(monkeypatch):
    # dv_observe path builds questions with the default signature only
    q = dv.build_questions(held=True, news_live=True)
    assert q["direction"]["criteria"]["short"] == dv.DIRECTION_QUESTION["criteria"]["short"]


# ── audit fix round pins (deleg_51876656): producer-shape wiring, log count,
#    finite dm, strict bool parse. Written RED first against 4d56ffd4. ──────

def test_dm_nonfinite_inert():
    assert dv.recovery_guard_eval(_perc(daily_move_pct=float("inf")), _tf4(True)) is False
    assert dv.recovery_guard_eval(_perc(daily_move_pct=float("-inf")), _tf4(True)) is False
    assert dv.recovery_guard_eval(_perc(daily_move_pct=float("nan")), _tf4(True)) is False

def test_numeric_predicate_not_flag_truthiness():
    # producer dict carries NO ema8_above_ema21; a stale flag must not drive it
    assert dv.recovery_guard_eval(_perc(), {"ema8": 1.05, "ema21": 1.0,
                                            "ema8_above_ema21": False}) is True
    assert dv.recovery_guard_eval(_perc(), {"ema8": "bogus", "ema21": 1.0}) is False
    assert dv.recovery_guard_eval(_perc(), {"ema8": None, "ema21": None}) is False


def test_prodshape_qual_emits_through_verdict(monkeypatch):
    box = _run(monkeypatch, _cfg(recovery_leg_guard=True), _perc(daily_move_pct=5.04), _tf4(True))
    assert box["questions"]["direction"]["criteria"]["short"] == _EXPECT_RG

def test_prodshape_bearish_inert_through_verdict(monkeypatch):
    box = _run(monkeypatch, _cfg(recovery_leg_guard=True), _perc(daily_move_pct=5.04), _tf4(False))
    assert box["questions"]["direction"]["criteria"]["short"] == \
        dv.DIRECTION_QUESTION["criteria"]["short"]

def test_log_exactly_one_per_qual(caplog, monkeypatch):
    import logging
    with caplog.at_level(logging.INFO, logger="hermes_trader.agents.decision_voice"):
        _run(monkeypatch, _cfg(recovery_leg_guard=True), _perc(), _tf4(True))
    assert sum(1 for r in caplog.records if "[rec-guard]" in r.getMessage()) == 1

def test_log_zero_on_nonqual(caplog, monkeypatch):
    import logging
    with caplog.at_level(logging.INFO, logger="hermes_trader.agents.decision_voice"):
        _run(monkeypatch, _cfg(recovery_leg_guard=True), _perc(), _tf4(False))
    assert sum(1 for r in caplog.records if "[rec-guard]" in r.getMessage()) == 0


def _knob_resolved(tmp_path, monkeypatch, value):
    import hermes_trader.agents.config_store as config_store
    cfg = tmp_path / "root.json"
    cfg.write_text(json.dumps({"llm": {"primary_engine": {
        "engine": "systemone", "model_profile": "rg"}}}))
    models = tmp_path / "config-models"
    models.mkdir(exist_ok=True)
    (models / "rg.json").write_text(json.dumps(
        {"model": "rg-1", "base_url": "http://x", "recovery_leg_guard": value}))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(cfg))
    monkeypatch.setattr(config_store, "MODEL_CONFIG_DIR", str(models))
    return dv.primary_engine_config().get("recovery_leg_guard")

def test_knob_parse_off_matrix(tmp_path, monkeypatch):
    for v in (False, None, "", 0.0, 0, [], {}, "no", "none", "false", "False", "0", "off", "OFF"):
        assert _knob_resolved(tmp_path, monkeypatch, v) is False, repr(v)

def test_knob_parse_on_matrix(tmp_path, monkeypatch):
    for v in (True, "true", "True", "TRUE", "on", "ON", "1", 1):
        assert _knob_resolved(tmp_path, monkeypatch, v) is True, repr(v)

def test_knob_absent_defaults_off(tmp_path, monkeypatch):
    import hermes_trader.agents.config_store as config_store
    cfg = tmp_path / "root2.json"
    cfg.write_text(json.dumps({"llm": {"primary_engine": {
        "engine": "systemone", "model_profile": "rg"}}}))
    models = tmp_path / "config-models"
    models.mkdir()
    (models / "rg.json").write_text(json.dumps({"model": "rg-1", "base_url": "http://x"}))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(cfg))
    monkeypatch.setattr(config_store, "MODEL_CONFIG_DIR", str(models))
    assert dv.primary_engine_config().get("recovery_leg_guard") is False
