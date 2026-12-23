"""Log-only counter-regime rescue probes and their executor wiring.

The live market_regime verdict is the fixture's source of truth.  These tests
pin the sole-blocker/short-scope preconditions, the two measured confidence
cells, malformed-knob inertness, and the read-only executor log path.
"""
import copy
import inspect
import logging

import pytest

from hermes_trader.agents import executor, risk_gates
from hermes_trader.agents.risk_gates import GateContext


TAG = "[gate][COUNTER-REGIME-SHADOW][SHADOW] WOULD ADMIT"


def _ctx(confidence=0.60, trade_side="short"):
    return GateContext(
        confidence=confidence, current_positions=[], trade_notional_usd=30.0,
        daily_pnl=0.0, market_volume_24h_usd=1e8, coin="DOGE",
        trade_side=trade_side, has_binary_news_risk=False, equity=1000.0,
        total_open_notional=0.0, composite_score=10.0)


def _results(funding="NEUTRAL", via="blocked", counter_trend=True,
             against_funding=False, regime="up"):
    return {
        "market_regime": {
            "pass": False, "via": via, "regime": regime, "funding": funding,
            "against_funding": against_funding,
            "counter_trend": counter_trend, "reason": "counter-regime block",
        },
        "news": {"pass": True},
    }


def _config(**overrides):
    config = {
        "counter_regime_min_conf": 0.85,
        "counter_regime_shadow_admission": {
            "enabled": True,
            "conf_0_5": True,
            "neutral_low_conf": True,
            "conf_bar": 0.50,
            "neutral_low_conf_max": 0.50,
        },
    }
    config.update(overrides)
    return config


def _marker(lane="conf_0_5", confidence=0.60, actual=0.85, candidate=0.50,
            op=">="):
    return {
        "lane": lane, "candidate_op": op, "confidence": confidence,
        "actual_bar": actual, "candidate_bar": candidate,
        "regime": "up", "funding": "NEUTRAL", "trade_side": "short",
    }


def test_absent_shadow_block_is_byte_inert():
    results = _results()
    before = copy.deepcopy(results)
    assert risk_gates.counter_regime_shadow_admission(_ctx(), {}, results) == []
    risk_gates._attach_counter_regime_shadow_admission(_ctx(), {}, results)
    assert results == before


def test_conf_lane_marks_only_the_sole_short_counter_regime_block():
    results = _results()
    risk_gates._attach_counter_regime_shadow_admission(
        _ctx(confidence=0.60), _config(), results)
    markers = results["market_regime"]["shadow_would_admit"]
    assert len(markers) == 1
    assert markers[0]["lane"] == "conf_0_5"
    assert markers[0]["candidate_op"] == ">="
    assert markers[0]["confidence"] == 0.60
    assert markers[0]["actual_bar"] == 0.85
    assert markers[0]["candidate_bar"] == 0.50
    assert results["market_regime"]["pass"] is False
    assert results["news"] == {"pass": True}


def test_neutral_lowconf_marks_the_measured_neutral_cell():
    results = _results(funding="NEUTRAL")
    risk_gates._attach_counter_regime_shadow_admission(
        _ctx(confidence=0.40), _config(), results)
    markers = results["market_regime"]["shadow_would_admit"]
    assert len(markers) == 1
    assert markers[0]["lane"] == "neutral_lowconf"
    assert markers[0]["candidate_op"] == "<"
    assert markers[0]["funding"] == "NEUTRAL"
    assert markers[0]["candidate_bar"] == 0.50


@pytest.mark.parametrize("confidence,expected", [
    (0.40, ["neutral_lowconf"]),
    (0.60, ["conf_0_5"]),
    (0.85, []),  # the live bar already cleared; not a rescue
])
def test_default_lanes_are_disjoint_and_rescue_only(confidence, expected):
    results = _results()
    risk_gates._attach_counter_regime_shadow_admission(
        _ctx(confidence=confidence), _config(), results)
    markers = results["market_regime"].get("shadow_would_admit", [])
    assert [m["lane"] for m in markers] == expected


def test_co_blocked_decision_is_inert():
    results = _results()
    results["liquidity"] = {"pass": False, "reason": "another block"}
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []
    before = copy.deepcopy(results)
    risk_gates._attach_counter_regime_shadow_admission(
        _ctx(), _config(), results)
    assert results == before


@pytest.mark.parametrize("side,via,counter_trend", [
    ("long", "blocked", True),
    ("short", "crowded_squeeze", False),
    ("short", "blocked", False),
])
def test_long_and_non_counter_refusal_paths_are_inert(side, via, counter_trend):
    results = _results(via=via, counter_trend=counter_trend)
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(trade_side=side), _config(), results) == []


def test_candidate_bar_is_tunable_but_cannot_create_a_new_block():
    results = _results()
    strict = _config()
    strict["counter_regime_shadow_admission"]["conf_bar"] = 0.70
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(confidence=0.60), strict, results) == []
    rescued = _config()
    rescued["counter_regime_shadow_admission"]["conf_bar"] = 0.55
    markers = risk_gates.counter_regime_shadow_admission(
        _ctx(confidence=0.60), rescued, results)
    assert [m["lane"] for m in markers] == ["conf_0_5"]


def test_against_funding_preserves_the_elevated_candidate_floor():
    results = _results(funding="LONG_CROWDED", against_funding=True)
    config = _config(counter_regime_min_conf=0.90)
    markers = risk_gates.counter_regime_shadow_admission(
        _ctx(confidence=0.87), config, results)
    assert len(markers) == 1
    assert markers[0]["lane"] == "conf_0_5"
    assert markers[0]["actual_bar"] == 0.90
    assert markers[0]["candidate_bar"] == 0.85


@pytest.mark.parametrize("shadow_cfg", [
    True,
    "enabled",
    {"enabled": "maybe"},
    {"enabled": True, "conf_0_5": True, "conf_bar": "bad"},
    {"enabled": True, "conf_0_5": True, "conf_bar": True},
    {"enabled": True, "neutral_low_conf": True,
     "neutral_low_conf_max": float("nan")},
])
def test_malformed_shadow_shapes_are_inert(shadow_cfg):
    results = _results()
    config = {"counter_regime_min_conf": 0.85,
              "counter_regime_shadow_admission": shadow_cfg}
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), config, results) == []


def test_missing_metadata_is_inert():
    results = _results()
    del results["market_regime"]["funding"]
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []


def test_probe_does_not_fetch_regime_or_funding(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("shadow probe attempted a fetch")

    # The helper deliberately reads only GateResult metadata.  Patching the
    # producer modules proves that even an accidental import/fetch is inert.
    from hermes_trader.agents import hyperfeed, market_regime
    monkeypatch.setattr(market_regime, "detect_regime", _fail)
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", _fail)
    markers = risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), _results())
    assert [m["lane"] for m in markers] == ["conf_0_5"]


def test_eval_all_gates_attaches_marker_after_full_stack(monkeypatch):
    config = _config(
        min_ai_confidence=0.0, max_concurrent=5,
        max_trade_notional_usd=300, min_market_volume_usd=5e6,
        max_total_notional_pct=1.0, cooldown_min=0)
    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: copy.deepcopy(_results()["market_regime"]))
    output = risk_gates.eval_all_gates(_ctx(confidence=0.60), config)
    assert output["blocked"] is True
    assert output["results"]["market_regime"]["pass"] is False
    markers = output["results"]["market_regime"]["shadow_would_admit"]
    assert [m["lane"] for m in markers] == ["conf_0_5"]
    assert output["block_reasons"] == ["counter-regime block"]


def test_executor_logs_each_marker_without_mutating_gate_output(caplog):
    output = {
        "blocked": True,
        "results": {"market_regime": {
            "pass": False,
            "shadow_would_admit": [
                _marker("conf_0_5"),
                _marker("neutral_lowconf", confidence=0.40, op="<"),
            ],
        }},
    }
    before = copy.deepcopy(output)
    analysis = {"coin": "DOGE", "id": "a1", "ts": 123456}
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        executor._log_counter_regime_shadow_admissions(
            analysis, "short", output)
    assert output == before
    lines = [r.getMessage() for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 2
    assert "DOGE SHORT lane=conf_0_5 analysis_id=a1 ts=123456" in lines[0]
    assert "conf=0.6000 actual_bar=0.8500" in lines[0]
    assert "candidate_op=>= candidate_bar=0.5000" in lines[0]
    assert "lane=neutral_lowconf" in lines[1]
    assert all("other_gates=pass — NOT admitting (shadow-only)" in line
               for line in lines)


def test_executor_skips_a_malformed_marker_and_keeps_valid_sibling(caplog):
    output = {"blocked": True, "results": {"market_regime": {"shadow_would_admit": [
        {"lane": "conf_0_5", "confidence": "bad"},
        _marker("neutral_lowconf", confidence=0.40, op="<"),
    ]}}}
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        executor._log_counter_regime_shadow_admissions(
            {"coin": "DOGE", "id": "a2", "ts": 123457}, "short", output)
    lines = [r.getMessage() for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 1
    assert "lane=neutral_lowconf" in lines[0]


def test_executor_has_one_accrual_emission_site():
    assert inspect.getsource(executor).count(TAG) == 1
