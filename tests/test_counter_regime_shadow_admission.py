"""Log-only counter-regime rescue probes and their executor wiring.

The live market_regime verdict is the fixture's source of truth.  These tests
pin the sole-blocker/short-scope preconditions, the two measured confidence
cells, malformed-knob inertness, and the read-only executor log path.
"""
import copy
import inspect
import json
import logging
from typing import Any, Dict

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


_FULL_GATE_KEYS = (
    "confidence", "max_concurrent", "notional_cap", "daily_loss",
    "daily_giveback", "liquidity", "short_liquidity", "coin_filter",
    "no_pyramid", "cooldown", "correlation", "equity_risk",
    "market_regime", "news", "chronos_mismatch", "chronos_tail_trigger",
    "chronos3_tail_trigger", "chronos3_mismatch", "tail_spread_cmp",
    "band_counter_breach", "breakout_direction", "crowded_mover",
    "mild_tape_long", "overextension", "duelist_veto", "abstention_veto",
    "forecast_agreement_veto", "timesfm_mismatch", "timesfm_tail_trigger",
    "tirex_tail_trigger", "timestral_tail_trigger", "quiet_tape",
)


def _results(funding="NEUTRAL", via="blocked", counter_trend=True,
             against_funding=False, regime="up") -> Dict[str, Any]:
    results: Dict[str, Any] = {key: {"pass": True} for key in _FULL_GATE_KEYS}
    # tape_age is conditional in the real dispatcher; include it here so the
    # fixture exercises the complete-plus-optional shape.
    results["tape_age"] = {"pass": True}
    results["market_regime"] = {
        "pass": False, "via": via, "regime": regime, "funding": funding,
        "against_funding": against_funding,
        "counter_trend": counter_trend, "reason": "counter-regime block",
    }
    results["news"] = {"pass": True}
    return results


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


def _eval_blocked_market(monkeypatch, config, confidence=0.60):
    """Drive the real dispatcher with a producer-shaped sole blocker."""
    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: copy.deepcopy(_results()["market_regime"]))
    return risk_gates.eval_all_gates(_ctx(confidence=confidence), config)


def _eval_config():
    return _config(
        min_ai_confidence=0.0, max_concurrent=5,
        max_trade_notional_usd=300, min_market_volume_usd=5e6,
        max_total_notional_pct=1.0, cooldown_min=0)


def _marker(lane="conf_0_5", confidence=0.60, actual=0.85, candidate=0.50,
            op=">="):
    return {
        "lane": lane, "candidate_op": op, "confidence": confidence,
        "actual_bar": actual, "candidate_bar": candidate,
        "regime": "up", "funding": "NEUTRAL", "trade_side": "short",
    }


def _gate_output(markers, extra_results=None):
    """Build the full gate-result shape consumed by the executor."""
    results = _results()
    results["market_regime"]["shadow_would_admit"] = markers
    results.update(extra_results or {})
    return {
        "blocked": True, "block_reasons": ["counter-regime block"],
        "results": results,
    }


def _log(analysis, side, output, config=None):
    """Drive the real consumer with an explicit effective config."""
    return executor._log_counter_regime_shadow_admissions(
        analysis, side, output, _config() if config is None else config)


def _assert_no_shadow_markers(value):
    """Reject telemetry markers anywhere in a complete gate result."""
    if isinstance(value, dict):
        assert "shadow_would_admit" not in value
        for child in value.values():
            _assert_no_shadow_markers(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_shadow_markers(child)


def _real_executor_for_shadow(monkeypatch):
    """Patch the executor's I/O surface for an integrated telemetry probe."""
    from test_cleanup import _analysis, _exec_baseline
    from hermes_trader.agents import hyperfeed, market_regime

    ex, _captured, config = _exec_baseline(monkeypatch)
    config["counter_regime_min_conf"] = 0.85
    config["counter_regime_shadow_admission"] = {
        "enabled": True, "conf_0_5": True, "neutral_low_conf": True,
        "conf_bar": 0.50, "neutral_low_conf_max": 0.50,
    }
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda coin: 5e7)
    for key in ("timesfm_signal", "tirex_signal", "timestral_signal",
                "chronos3_signal", "fav_tail_shadow"):
        config[key] = dict(config.get(key) or {})
        config[key]["enabled"] = False
    monkeypatch.setattr(ex, "get_chronos_signal_sync", lambda *args: None)
    monkeypatch.setattr(ex, "get_chronos3_signal_sync", lambda *args: None)
    monkeypatch.setattr(ex, "log_chase_shadow", lambda *args: None)
    monkeypatch.setattr(ex, "fetch_hl_candles", lambda *args, **kwargs: [])
    monkeypatch.setattr(ex, "_late_chase_volume_accrual", lambda *args: None)
    monkeypatch.setattr(
        "hermes_trader.agents.shadow_signals.enforce_signals",
        lambda *args: None)
    monkeypatch.setattr(
        "hermes_trader.client.hl_client.fetch_hl_candles",
        lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "hermes_trader.client.hl_client.fetch_confirmed_series",
        lambda *args, **kwargs: [])
    monkeypatch.setattr(market_regime, "detect_regime", lambda coin: "up")
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr(market_regime, "classify_asset", lambda coin: "crypto")
    monkeypatch.setattr(
        hyperfeed, "market_get_funding_regime",
        lambda: {"regime": "NEUTRAL", "regimes_by_class": {}})

    writes = []

    def forbidden(name):
        def fail(*args, **kwargs):
            writes.append(name)
            raise AssertionError("forbidden write: " + name)
        return fail

    for name in ("place_hl_order", "place_hl_trigger_order", "set_leverage",
                 "record_open", "record_close", "register_position",
                 "deregister_position", "close_position_market"):
        monkeypatch.setattr(ex, name, forbidden(name))

    gate_outputs = []
    original_eval = ex.eval_all_gates

    def capture_eval(*args, **kwargs):
        output = original_eval(*args, **kwargs)
        gate_outputs.append(output)
        return output

    monkeypatch.setattr(ex, "eval_all_gates", capture_eval)
    return ex, _analysis, config, writes, gate_outputs


def _run_real_shadow(ex, analysis_factory, confidence, raw_score):
    analysis = analysis_factory(
        id="real-shadow-" + repr(raw_score), coin="DOGE", verdict="SHORT",
        side="short", confidence=confidence, composite_score=raw_score,
        created_at=123456)
    analysis.pop("ts", None)
    return ex.maybe_execute(analysis)


def test_absent_shadow_block_is_byte_inert():
    results = _results()
    before = copy.deepcopy(results)
    assert risk_gates.counter_regime_shadow_admission(_ctx(), {}, results) == []
    risk_gates._attach_counter_regime_shadow_admission(_ctx(), {}, results)
    assert results == before


@pytest.mark.parametrize("config", [
    {},
    {"counter_regime_shadow_admission": {"enabled": False}},
    {"counter_regime_shadow_admission": True},
    {"counter_regime_shadow_admission": {"enabled": "yes"}},
])
def test_attach_off_state_preserves_preexisting_marker(config):
    results = _results()
    results["market_regime"]["shadow_would_admit"] = [_marker()]
    before = copy.deepcopy(results)
    risk_gates._attach_counter_regime_shadow_admission(_ctx(), config, results)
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


@pytest.mark.parametrize("shadow_cfg", [
    {"enabled": True, "conf_0_5": True, "neutral_low_conf": True,
     "conf_bar": "bad"},
    {"enabled": True, "conf_0_5": True, "neutral_low_conf": True,
     "conf_bar": True},
    {"enabled": True, "conf_0_5": True, "neutral_low_conf": True,
     "neutral_low_conf_max": float("nan")},
    {"enabled": True, "conf_0_5": 1, "neutral_low_conf": True},
    {"enabled": True, "conf_0_5": True, "neutral_low_conf": "yes"},
])
def test_malformed_nested_config_cannot_emit_sibling_or_cleanup(shadow_cfg):
    results = _results()
    results["market_regime"]["shadow_would_admit"] = [_marker()]
    before = copy.deepcopy(results)
    config = {"counter_regime_min_conf": 0.85,
              "counter_regime_shadow_admission": shadow_cfg}
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(confidence=0.40), config, results) == []
    risk_gates._attach_counter_regime_shadow_admission(
        _ctx(confidence=0.40), config, results)
    assert results == before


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
    config = _config()
    config["counter_regime_shadow_admission"]["conf_bar"] = 0.30
    output = _gate_output([
        _marker("conf_0_5", confidence=0.40, candidate=0.30),
        _marker("neutral_lowconf", confidence=0.40, candidate=0.50, op="<"),
    ])
    before = copy.deepcopy(output)
    analysis = {"coin": "DOGE", "id": "a1", "ts": 123456,
                "confidence": 0.40}
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(analysis, "short", output, config)
    assert output == before
    lines = [r.getMessage() for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 2
    assert "DOGE SHORT lane=conf_0_5 analysis_id=a1 ts=123456" in lines[0]
    assert "conf=0.4000 actual_bar=0.8500" in lines[0]
    assert "candidate_op=>= candidate_bar=0.3000" in lines[0]
    assert "lane=neutral_lowconf" in lines[1]
    assert all("other_gates=pass — NOT admitting (shadow-only)" in line
               for line in lines)


def test_executor_skips_a_malformed_marker_and_keeps_valid_sibling(caplog):
    output = _gate_output([
        {"lane": "conf_0_5", "confidence": "bad"},
        _marker("neutral_lowconf", confidence=0.40, op="<"),
    ])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "a2", "ts": 123457,
             "confidence": 0.40}, "short", output)
    lines = [r.getMessage() for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 1
    assert "lane=neutral_lowconf" in lines[0]


def test_executor_has_one_accrual_emission_site():
    assert inspect.getsource(executor).count(TAG) == 1


@pytest.mark.parametrize("enabled", [
    False, "maybe", float("nan"), float("inf"), 10**1000, 2,
    1, 1.0, "1", "true",
])
def test_eval_master_switch_disabled_or_malformed_is_inert(monkeypatch, enabled):
    config = _eval_config()
    config["counter_regime_shadow_admission"].update({
        "enabled": enabled, "conf_0_5": True, "neutral_low_conf": True,
    })
    output = _eval_blocked_market(monkeypatch, config)
    assert "shadow_would_admit" not in output["results"]["market_regime"]


@pytest.mark.parametrize("flag,value", [
    ("conf_0_5", float("nan")),
    ("conf_0_5", float("inf")),
    ("conf_0_5", 1),
    ("conf_0_5", "true"),
    ("neutral_low_conf", float("nan")),
    ("neutral_low_conf", 10**1000),
    ("neutral_low_conf", 1.0),
    ("neutral_low_conf", "1"),
])
def test_eval_malformed_lane_flag_is_inert(monkeypatch, flag, value):
    config = _eval_config()
    shadow = config["counter_regime_shadow_admission"]
    shadow.update({"enabled": True, "conf_0_5": False, "neutral_low_conf": False})
    shadow[flag] = value
    confidence = 0.60 if flag == "conf_0_5" else 0.40
    output = _eval_blocked_market(monkeypatch, config, confidence=confidence)
    assert "shadow_would_admit" not in output["results"]["market_regime"]


@pytest.mark.parametrize("pass_value", [None, 0, [], {}])
def test_non_boolean_market_pass_is_inert(pass_value):
    results = _results()
    results["market_regime"]["pass"] = pass_value
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []


def test_non_dict_sibling_gate_result_is_inert():
    results = _results()
    results["broken"] = "not-a-gate-result"
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []


@pytest.mark.parametrize("field,value", [
    ("regime", "up\nFORGED"),
    ("regime", "sideways"),
    ("funding", "NEUTRAL\nFORGED"),
    ("funding", "CROWDED"),
])
def test_unknown_or_unsafe_metadata_is_inert(field, value):
    results = _results()
    results["market_regime"][field] = value
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []


@pytest.mark.parametrize("field,value", [
    ("regime", "up\nFORGED"),
    ("funding", "NEUTRAL\nFORGED"),
])
def test_executor_rejects_unsafe_marker_metadata(caplog, field, value):
    marker = _marker()
    marker[field] = value
    output = _gate_output([marker])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "a3", "ts": 123458,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_executor_sanitizes_free_form_log_fields(caplog):
    output = _gate_output([_marker()])
    analysis = {"coin": "DOGE\nFORGED", "id": "a\r\nb", "created_at": 123459,
                "confidence": 0.60}
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(analysis, "short", output)
    lines = [r.getMessage() for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 1
    assert "\n" not in lines[0] and "\r" not in lines[0]
    assert "DOGE FORGED" in lines[0]


def test_executor_uses_live_created_at_without_wall_clock_fallback(
        caplog, monkeypatch):
    output = _gate_output([_marker()])

    def fail_wall_clock():
        raise AssertionError("shadow accrual used wall-clock time")

    monkeypatch.setattr(executor.time, "time", fail_wall_clock)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "live", "created_at": 123456,
             "confidence": 0.60},
            "short", output)
    lines = [r.getMessage() for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 1
    assert "analysis_id=live ts=123456" in lines[0]


def test_executor_skips_missing_decision_timestamp(caplog):
    output = _gate_output([_marker()])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "no-ts", "confidence": 0.60},
            "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("timestamp", [
    "123456", 123456.9, -1, 10**100,
])
def test_executor_skips_malformed_decision_timestamp(caplog, timestamp):
    output = _gate_output([_marker()])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "bad-ts", "created_at": timestamp,
             "confidence": 0.60},
            "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_maybe_execute_emits_one_accrual_without_order_or_ledger_writes(
        monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    ex, _captured, cfg = _exec_baseline(monkeypatch)
    cfg["counter_regime_min_conf"] = 0.85
    cfg["counter_regime_shadow_admission"] = {
        "enabled": True, "conf_0_5": True, "neutral_low_conf": False,
        "conf_bar": 0.50, "neutral_low_conf_max": 0.50,
    }
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda coin: 5e7)
    for key in ("timesfm_signal", "tirex_signal", "timestral_signal",
                "chronos3_signal", "fav_tail_shadow"):
        cfg[key] = dict(cfg.get(key) or {})
        cfg[key]["enabled"] = False
    monkeypatch.setattr(ex, "get_chronos_signal_sync", lambda *args: None)
    monkeypatch.setattr(ex, "get_chronos3_signal_sync", lambda *args: None)
    monkeypatch.setattr(ex, "log_chase_shadow", lambda *args: None)
    monkeypatch.setattr(ex, "fetch_hl_candles", lambda *args, **kwargs: [])
    monkeypatch.setattr(ex, "_late_chase_volume_accrual", lambda *args: None)
    monkeypatch.setattr(
        "hermes_trader.agents.shadow_signals.enforce_signals", lambda *args: None)
    monkeypatch.setattr(
        "hermes_trader.client.hl_client.fetch_hl_candles",
        lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "hermes_trader.client.hl_client.fetch_confirmed_series",
        lambda *args, **kwargs: [])

    calls = []

    def forbidden(name):
        def call(*args, **kwargs):
            calls.append(name)
            raise AssertionError("shadow telemetry attempted " + name)
        return call

    for name in ("place_hl_order", "place_hl_trigger_order", "set_leverage",
                 "record_open", "record_close", "register_position",
                 "deregister_position", "close_position_market"):
        monkeypatch.setattr(ex, name, forbidden(name))

    marker = _marker()

    def blocked_gates(ctx, config, last_trade_time=None):
        return _gate_output([marker])

    monkeypatch.setattr(ex, "eval_all_gates", blocked_gates)
    analysis = _analysis(
        id="real-consumer", coin="DOGE", verdict="SHORT", side="short",
        confidence=0.60, created_at=123456)
    analysis.pop("ts", None)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(analysis)

    assert result["executed"] is False
    assert result.get("blocked_by") == ["counter-regime block"]
    assert calls == []
    lines = [r.getMessage() for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 1
    assert "analysis_id=real-consumer ts=123456" in lines[0]


@pytest.mark.parametrize("regime,funding,against", [
    ("down", "NEUTRAL", False),
    ("up", "SHORT_CROWDED", False),
    ("neutral", "SHORT_CROWDED", False),
    ("up", "LONG_CROWDED", False),
])
def test_aligned_with_crowd_and_inconsistent_funding_are_inert(
        regime, funding, against):
    results = _results(regime=regime, funding=funding, against_funding=against)
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []


def test_real_with_crowd_producer_never_accrues(monkeypatch, caplog):
    from hermes_trader.agents import hyperfeed, market_regime

    monkeypatch.setattr(market_regime, "detect_regime", lambda coin: "up")
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr(market_regime, "classify_asset", lambda coin: "crypto")
    monkeypatch.setattr(
        hyperfeed, "market_get_funding_regime", lambda: {
            "regime": "NEUTRAL", "regimes_by_class": {"crypto": "SHORT_CROWDED"},
        })
    config = _eval_config()
    config["counter_regime_shadow_admission"].update({
        "enabled": True, "conf_0_5": True, "neutral_low_conf": False,
    })
    output = risk_gates.eval_all_gates(_ctx(confidence=0.60), config)
    assert output["results"]["market_regime"]["pass"] is False
    assert "shadow_would_admit" not in output["results"]["market_regime"]
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "with-crowd", "created_at": 123456,
             "confidence": 0.60},
            "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_missing_sibling_pass_is_inert():
    results = _results()
    results["news"] = {"reason": "malformed sibling missing pass"}
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []


@pytest.mark.parametrize("sibling", [
    {"pass": 1}, {"pass": "false"}, {"pass": None},
    {"pass": []}, {"pass": {}},
])
def test_eval_and_producer_reject_non_boolean_siblings(monkeypatch, sibling):
    results = _results()
    results["news"] = sibling
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []

    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: copy.deepcopy(_results()["market_regime"]))
    monkeypatch.setattr(
        risk_gates, "news_blackout_gate",
        lambda *args, **kwargs: copy.deepcopy(sibling))
    output = risk_gates.eval_all_gates(_ctx(confidence=0.60), _eval_config())
    assert "shadow_would_admit" not in output["results"]["market_regime"]


def test_eval_and_executor_reject_missing_sibling_pass(monkeypatch, caplog):
    config = _eval_config()
    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: copy.deepcopy(_results()["market_regime"]))
    monkeypatch.setattr(
        risk_gates, "news_blackout_gate",
        lambda *args, **kwargs: {"reason": "malformed sibling missing pass"})
    output = risk_gates.eval_all_gates(_ctx(confidence=0.60), config)
    assert "shadow_would_admit" not in output["results"]["market_regime"]
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "missing-sibling", "created_at": 123456,
             "confidence": 0.60},
            "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("sibling", [
    {"pass": False, "reason": "co-block"},
    {"reason": "malformed missing pass"},
])
def test_executor_rejects_co_blocking_or_malformed_sibling(caplog, sibling):
    output = _gate_output([_marker()], {"news": sibling})
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "bad-sibling", "created_at": 123456,
             "confidence": 0.60},
            "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_executor_rejects_partial_gate_results(caplog):
    market = copy.deepcopy(_results()["market_regime"])
    market["shadow_would_admit"] = [_marker()]
    output = {"blocked": True, "results": {"market_regime": market}}
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "partial", "created_at": 123456,
             "confidence": 0.60},
            "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_underflow_and_unicode_bars_are_inert_at_real_eval(monkeypatch, caplog):
    from hermes_trader.agents.config_store import parse_json_float

    underflow = json.loads('{"bar": 1e-999}', parse_float=parse_json_float)["bar"]
    config = _eval_config()
    config["counter_regime_shadow_admission"]["neutral_low_conf"] = False
    for bad_bar, confidence in [
            (underflow, 0.0), ("1e-999", 0.0),
            ("０.５", 0.60), ("\u00a00.5\u00a0", 0.60)]:
        config["counter_regime_shadow_admission"]["conf_bar"] = bad_bar
        output = _eval_blocked_market(monkeypatch, config, confidence=confidence)
        assert "shadow_would_admit" not in output["results"]["market_regime"]
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
            _log(
                {"coin": "DOGE", "id": "bad-bar", "created_at": 123456,
                 "confidence": 0.60},
                "short", output)
        assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_ascii_string_bar_remains_valid(monkeypatch):
    config = _eval_config()
    config["counter_regime_shadow_admission"]["conf_bar"] = "0.50"
    output = _eval_blocked_market(monkeypatch, config, confidence=0.60)
    markers = output["results"]["market_regime"]["shadow_would_admit"]
    assert len(markers) == 1
    assert markers[0]["candidate_bar"] == 0.50


def test_producer_rejects_incomplete_gate_map():
    results = _results()
    del results["quiet_tape"]
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []


def test_optional_tape_age_key_is_not_required():
    results = _results()
    del results["tape_age"]
    markers = risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results)
    assert [m["lane"] for m in markers] == ["conf_0_5"]


def test_producer_rejects_ascii_whitespace_bar():
    config = _config()
    config["counter_regime_shadow_admission"].update({
        "neutral_low_conf": False, "conf_bar": " 0.5 ",
    })
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), config, _results()) == []


@pytest.mark.parametrize("confidence", [
    " 0.60 ", "\t0.60\n", "０.６", "1e-999", True, None,
])
def test_producer_rejects_malformed_confidence(confidence):
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(confidence=confidence), _config(), _results()) == []


def test_executor_rejects_two_entry_partial_gate_results(caplog):
    full = _results()
    partial = {key: copy.deepcopy(full[key])
               for key in ("market_regime", "news")}
    partial["market_regime"]["shadow_would_admit"] = [_marker()]
    output = {"blocked": True, "block_reasons": ["counter-regime block"],
              "results": partial}
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "partial-two", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("market_changes,marker_changes", [
    ({"via": "crowded_squeeze"}, {}),
    ({"counter_trend": False}, {}),
    ({"regime": "down"}, {}),
    ({"funding": "SHORT_CROWDED"}, {}),
    ({"funding": "LONG_CROWDED", "against_funding": False},
     {"funding": "LONG_CROWDED"}),
    ({}, {"regime": "down"}),
    ({}, {"funding": "SHORT_CROWDED"}),
])
def test_executor_rejects_inconsistent_market_or_marker(
        caplog, market_changes, marker_changes):
    marker = _marker()
    marker.update(marker_changes)
    output = _gate_output([marker])
    output["results"]["market_regime"].update(market_changes)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "inconsistent", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_executor_rejects_marker_confidence_mismatch(caplog):
    output = _gate_output([_marker(confidence=0.99)])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "conf-mismatch", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("field,value", [
    ("candidate_bar", "０.５"),
    ("candidate_bar", "1e-999"),
    ("candidate_bar", " 0.5 "),
    ("actual_bar", "\t0.85\n"),
    ("confidence", "０.６"),
    ("confidence", True),
])
def test_executor_rejects_malformed_marker_numbers(caplog, field, value):
    marker = _marker()
    marker[field] = value
    output = _gate_output([marker])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "bad-number", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("confidence", [
    None, True, "0.60", "０.６", "1e-999",
])
def test_executor_requires_valid_analysis_confidence(caplog, confidence):
    output = _gate_output([_marker()])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "bad-analysis-conf", "created_at": 123456,
             "confidence": confidence}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("sibling", [
    {"pass": 1}, {"pass": "false"}, {"pass": None},
    {"pass": []}, {"pass": {}},
])
def test_executor_rejects_non_boolean_siblings(caplog, sibling):
    output = _gate_output([_marker()], {"news": sibling})
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "bad-sibling-type", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("analysis", [
    {"created_at": True, "ts": 123456},
    {"created_at": False, "ts": 123456},
    {"created_at": None, "ts": 123456},
    {"created_at": "bad", "ts": 123456},
])
def test_executor_timestamp_does_not_coerce_or_fall_through(caplog, analysis):
    output = _gate_output([_marker()])
    analysis.update({"coin": "DOGE", "id": "bad-ts-precedence",
                     "confidence": 0.60})
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            analysis, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_executor_accepts_exact_ascii_string_bar(caplog):
    output = _gate_output([_marker(candidate="0.50")])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "ascii-bar", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    lines = [r for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 1
    assert "candidate_bar=0.5000" in lines[0].getMessage()


def test_eval_marker_not_attached_when_late_gate_co_blocks(monkeypatch):
    config = _eval_config()
    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: copy.deepcopy(_results()["market_regime"]))
    monkeypatch.setattr(
        risk_gates, "chronos_mismatch_gate",
        lambda *args, **kwargs: {"pass": False, "reason": "late co-block"})
    output = risk_gates.eval_all_gates(_ctx(confidence=0.60), config)
    assert output["results"]["chronos_mismatch"]["pass"] is False
    assert "shadow_would_admit" not in output["results"]["market_regime"]


@pytest.mark.parametrize("block_reasons", [None, [], ["news co-block"]])
def test_executor_requires_exact_sole_block_attribution(caplog, block_reasons):
    output = _gate_output([_marker()])
    if block_reasons is None:
        output.pop("block_reasons")
    else:
        output["block_reasons"] = block_reasons
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "bad-attribution", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("composite", [
    True, None, [], {}, " 10 ", "１０", "1e-999", "bad",
    float("nan"), float("inf"),
])
def test_executor_rejects_malformed_composite_score(caplog, composite):
    output = _gate_output([_marker()])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "bad-composite", "created_at": 123456,
             "confidence": 0.60, "composite_score": composite},
            "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("reason,block_reasons", [
    (None, [None]),
    (["forged"], [["forged"]]),
])
def test_executor_rejects_malformed_market_reason(caplog, reason, block_reasons):
    output = _gate_output([_marker()])
    output["results"]["market_regime"]["reason"] = reason
    output["block_reasons"] = block_reasons
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "bad-reason", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_executor_requires_exact_lowercase_short_side(caplog):
    output = _gate_output([_marker()])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "uppercase-side", "created_at": 123456,
             "confidence": 0.60}, "SHORT", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("marker_changes", [
    {"actual_bar": 0.61},
    {"candidate_bar": 0.40},
])
def test_executor_rejects_marker_bars_not_matching_config(caplog, marker_changes):
    marker = _marker()
    marker.update(marker_changes)
    output = _gate_output([marker])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "forged-bar", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


def test_executor_requires_explicit_candidate_operator(caplog):
    marker = _marker()
    del marker["candidate_op"]
    output = _gate_output([marker])
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        _log(
            {"coin": "DOGE", "id": "missing-op", "created_at": 123456,
             "confidence": 0.60}, "short", output)
    assert not [r for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("ctx_changes,config_overrides", [
    ({"momentum_burst_fired": True}, {}),
    ({"slow_burn_fired": True}, {}),
    ({"whale_signal_fired": True}, {}),
    ({"composite_score": 100.0}, {"counter_regime_no_composite_escape": False}),
])
def test_producer_rejects_synthetic_escape_results(ctx_changes, config_overrides):
    ctx = _ctx()
    for key, value in ctx_changes.items():
        setattr(ctx, key, value)
    config = _config(**config_overrides)
    assert risk_gates.counter_regime_shadow_admission(
        ctx, config, _results()) == []


@pytest.mark.parametrize("composite", [
    True, None, [], {}, " 10 ", "１０", "1e-999", "bad",
    float("nan"), float("inf"),
])
def test_producer_rejects_malformed_composite_score(composite):
    ctx = _ctx()
    ctx.composite_score = composite
    assert risk_gates.counter_regime_shadow_admission(
        ctx, _config(), _results()) == []


def test_producer_requires_via_to_match_bypass_setting():
    config = _config()
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), config, _results(via="blocked_bypass")) == []
    config["block_counter_trend_bypass"] = True
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), config, _results(via="blocked")) == []


def test_producer_rejects_neutral_early_pass_result():
    results = _results(regime="neutral", funding="NEUTRAL", against_funding=False)
    assert risk_gates.counter_regime_shadow_admission(
        _ctx(), _config(), results) == []


def test_attach_removes_stale_marker_when_market_is_released():
    results = _results()
    results["market_regime"]["pass"] = True
    results["market_regime"]["shadow_would_admit"] = [_marker()]
    risk_gates._attach_counter_regime_shadow_admission(
        _ctx(), _config(), results)
    assert "shadow_would_admit" not in results["market_regime"]


def test_eval_removes_marker_when_lane_policy_releases_market(monkeypatch):
    config = _eval_config()
    config["lane_gate_policy"] = {
        "mechanical/aligned_short_live": {"market_regime": False},
    }
    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: copy.deepcopy(_results()["market_regime"]))
    ctx = _ctx(confidence=0.60)
    ctx.cohort_tag = "aligned_short_live"
    ctx.primary_model = "mechanical"
    output = risk_gates.eval_all_gates(ctx, config)
    market = output["results"]["market_regime"]
    assert market["pass"] is True
    assert market["via"] == "lane_gate_policy"
    _assert_no_shadow_markers(output)


def test_eval_removes_preexisting_nested_marker_on_lane_release(monkeypatch):
    config = _eval_config()
    config["lane_gate_policy"] = {
        "mechanical/aligned_short_live": {"market_regime": False},
    }
    market = copy.deepcopy(_results()["market_regime"])
    market["shadow_would_admit"] = [_marker()]
    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: copy.deepcopy(market))
    ctx = _ctx(confidence=0.60)
    ctx.cohort_tag = "aligned_short_live"
    ctx.primary_model = "mechanical"
    output = risk_gates.eval_all_gates(ctx, config)
    assert output["results"]["market_regime"]["pass"] is True
    assert output["results"]["market_regime"]["via"] == "lane_gate_policy"
    _assert_no_shadow_markers(output)


def test_marker_attachment_is_not_visible_inside_lane_policy(monkeypatch):
    config = _eval_config()
    config["lane_gate_policy"] = {
        "mechanical/aligned_short_live": {"market_regime": False},
    }
    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: copy.deepcopy(_results()["market_regime"]))
    original_policy = risk_gates._apply_lane_gate_policy

    def observe_policy(ctx, effective_config, results):
        # This observes the ordering itself, rather than relying on final
        # cleanup to erase an incorrectly early-attached marker.
        _assert_no_shadow_markers(results)
        return original_policy(ctx, effective_config, results)

    monkeypatch.setattr(
        risk_gates, "_apply_lane_gate_policy", observe_policy)
    ctx = _ctx(confidence=0.60)
    ctx.cohort_tag = "aligned_short_live"
    ctx.primary_model = "mechanical"
    output = risk_gates.eval_all_gates(ctx, config)
    assert output["results"]["market_regime"]["pass"] is True
    _assert_no_shadow_markers(output)


@pytest.mark.parametrize("config", [
    {},
    {"counter_regime_shadow_admission": {"enabled": False}},
    {"counter_regime_shadow_admission": {
        "enabled": True, "conf_bar": "bad", "conf_0_5": True,
        "neutral_low_conf": True}},
])
def test_inactive_or_malformed_config_preserves_nested_marker(config):
    results = _results()
    market = results["market_regime"]
    market.update({
        "pass": True, "via": "lane_gate_policy",
        "shadow_would_admit": [_marker()],
        "prior": {"shadow_would_admit": [_marker()]},
    })
    before = copy.deepcopy(results)
    risk_gates._attach_counter_regime_shadow_admission(
        _ctx(confidence=0.60), config, results)
    assert results == before


def test_executor_applies_seat_overlay_before_recomputing_markers(
        monkeypatch, caplog):
    raw_config = _config()
    output = _gate_output([
        _marker(confidence=0.75, candidate=0.70),
    ])

    def overlay(config, model):
        assert model == "seat-a"
        effective = copy.deepcopy(config)
        effective["counter_regime_shadow_admission"]["conf_bar"] = 0.70
        return effective

    monkeypatch.setattr(executor, "apply_seat_gate_bars", overlay)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        executor._log_counter_regime_shadow_admissions(
            {"coin": "DOGE", "id": "seat-overlay", "created_at": 123456,
             "confidence": 0.75}, "short", output, raw_config, "seat-a")
    lines = [r.getMessage() for r in caplog.records if TAG in r.getMessage()]
    assert len(lines) == 1
    assert "conf=0.7500" in lines[0]
    assert "candidate_op=>= candidate_bar=0.7000" in lines[0]


def test_real_maybe_execute_rejects_malformed_raw_composite(monkeypatch, caplog):
    ex, analysis_factory, _config, writes, gate_outputs = (
        _real_executor_for_shadow(monkeypatch))
    with caplog.at_level(logging.WARNING, logger=ex.__name__):
        # A valid control must still accrue through the integrated path.
        result = _run_real_shadow(ex, analysis_factory, 0.60, 10)
        assert result["executed"] is False
        assert writes == []
        assert len([
            record for record in caplog.records if TAG in record.getMessage()
        ]) == 1
        assert sum(
            len(output.get("results", {}).get("market_regime", {}).get(
                "shadow_would_admit", []))
            for output in gate_outputs) == 1

        for raw_score in (True, None, [], {}, " 10 ", "１０", "1e-999",
                          float("nan")):
            caplog.clear()
            writes.clear()
            gate_outputs.clear()
            result = _run_real_shadow(ex, analysis_factory, 0.60, raw_score)
            assert result["executed"] is False
            assert result.get("blocked_by")
            assert any("counter-regime" in reason
                       for reason in result["blocked_by"])
            assert writes == []
            assert not [
                record for record in caplog.records if TAG in record.getMessage()
            ]
            _assert_no_shadow_markers(gate_outputs)


def test_real_maybe_execute_malformed_nested_config_is_inert(
        monkeypatch, caplog):
    ex, analysis_factory, config, writes, gate_outputs = (
        _real_executor_for_shadow(monkeypatch))
    config["counter_regime_shadow_admission"]["conf_bar"] = "bad"
    with caplog.at_level(logging.WARNING, logger=ex.__name__):
        result = _run_real_shadow(ex, analysis_factory, 0.40, 10)
    assert result["executed"] is False
    assert result.get("blocked_by")
    assert any("counter-regime" in reason
               for reason in result["blocked_by"])
    assert writes == []
    assert not [
        record for record in caplog.records if TAG in record.getMessage()
    ]
    _assert_no_shadow_markers(gate_outputs)
