"""Regression pins for strict snapshot normalization and raw cache validation."""
from __future__ import annotations

import copy
import time
from decimal import Decimal
from types import SimpleNamespace

import pytest

from hermes_trader.agents import risk_gates
from hermes_trader.client.hl_client import (
    SnapshotOnlyMarketError, _read_only_candle_scope,
)

H = 3_600_000
T0 = 1_700_000_000_000


def _ramp(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def _drift_hist(dvals):
    closes = [100.0] * 24
    for i, d in enumerate(dvals):
        closes.append(closes[i] * (1.0 + d / 100.0))
    return [(T0 + i * H, c) for i, c in enumerate(closes)]


FRESH = [0.0] * 40 + _ramp(0.0, -8.0, 24) + _ramp(-8.0, -1.0, 8)
VALID = _drift_hist(FRESH)
ONE_DRIFT = ([0.0] * 40 + _ramp(0.0, -6.0, 20)
             + _ramp(-6.0, -1.0, 20) + [0.8] + [-1.2] * 7)
ONE_HIST = _drift_hist(ONE_DRIFT)


def _huge_timestamp_history():
    hist = list(VALID)
    hist.append((T0 + 96 * H, VALID[72][1] * 0.96))
    hist.append((T0 + 97 * H, VALID[73][1] * 0.99))
    huge = 10**400
    hist.append((huge, hist[-1][1] * 0.1))
    hist.append((huge + H, hist[-1][1] * 0.05))
    return hist


TAPE = {
    "deep_arm_pct": -3.0,
    "deep_arm_clock_h": 48.0,
    "shallow_arm_pct": -2.0,
    "shallow_arm_clock_h": 12.0,
    "require_arm": True,
}
CLAUSE = {"shadow": False, "short": {
    "btc24_min_pct": -2.0, "btc24_max_pct": 0.0, "min_conf": 0.0,
    "tape_state": dict(TAPE),
}}


def _direct(history, clause=CLAUSE, *, drift=-1.0, net6h=None):
    analysis = {"side": "short", "confidence": 0.30,
                "btc_drift_24h": drift, "btc_history_1h": history}
    if net6h is not None:
        analysis["btc_net_6h"] = net6h
    return risk_gates.state_admission(
        analysis, clause, True, strict_snapshot=True)


def _ctx(clause):
    ctx = risk_gates.GateContext(
        confidence=0.30, current_positions=[], trade_notional_usd=100.0,
        daily_pnl=0.0, market_volume_24h_usd=50_000_000.0, coin="TEST",
        trade_side="short", has_binary_news_risk=False, equity=1000.0,
        total_open_notional=0.0, primary_model="seat", daily_move_pct=3.0,
        daily_mover_fired=False,
    )
    ctx.require_config_snapshot = True
    ctx.decision_profile_snapshot = {
        "primary_profile": {"state_admission": clause},
    }
    ctx.decision_signal_snapshot = {}
    return ctx


def _real(history, clause=CLAUSE, *, tape=None):
    ctx = _ctx(clause)
    if tape is None:
        tape = {"drift": -1.0, "net6h": 0.0}
    snapshot = {
        "tape_cache": (tape, time.time()),
        "tape_hist_cache": (history, time.time()),
    }
    with _read_only_candle_scope(snapshot=snapshot, ledger_open={}):
        return risk_gates._state_conf_admission(
            ctx, {"runner_entry_gate": {"allow_shorts": True}},
            {"pass": False, "reason": "original block"}, 0.65)


def _disarm_clause(raw):
    clause = copy.deepcopy(CLAUSE)
    clause["short"]["tape_state"].update(
        disarm_above_pct=0.5, disarm_hard_above_pct=2.0,
        disarm_confirm_bars=raw)
    return clause


@pytest.mark.parametrize("raw", [
    "2.0", "2.0000000000000001", Decimal("2.0000000000000001"),
])
def test_strict_disarm_integer_parsing_is_consistent(raw):
    clause = _disarm_clause(raw)
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(ONE_HIST, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(ONE_HIST, clause)


def test_strict_disarm_integer_normalization_matches_stamp():
    for raw in (2, 2.0, "2"):
        clause = _disarm_clause(raw)
        admit, why, _ = _direct(ONE_HIST, clause)
        assert admit and "deep=15.0h+" in why and "shallow=11.0h+" in why
        assert _real(ONE_HIST, clause)["pass"] is True


@pytest.mark.parametrize("key,bad", [
    ("disarm_above_pct", float("nan")),
    ("disarm_hard_above_pct", float("nan")),
    ("deep_arm_pct", True),
    ("deep_arm_clock_h", float("inf")),
])
def test_direct_strict_arms_validates_config(key, bad):
    cfg = dict(TAPE)
    cfg[key] = bad
    with pytest.raises(SnapshotOnlyMarketError):
        risk_gates.tape_state_arms(
            VALID, cfg, band_max=0.0, strict=True)


@pytest.mark.parametrize("history", [
    123, 1.5, True, {bar: None for bar in VALID}, set(VALID),
])
def test_raw_history_containers_are_rejected_before_list_conversion(history):
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(history)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(history)


@pytest.mark.parametrize("stamp", [
    str(VALID[-1][0]) + ".0000001",
    Decimal(str(VALID[-1][0]) + ".0000001"),
])
def test_fractional_history_timestamps_are_rejected(stamp):
    hist = list(VALID)
    hist[-1] = (stamp, hist[-1][1])
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(hist)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(hist)


@pytest.mark.parametrize("close", [
    1e308, float.fromhex("0x1.fffffffffffffp+1023"),
])
def test_derived_tape_drift_overflow_is_rejected(close):
    hist = VALID + [(VALID[-1][0] + H, close)]
    clause = copy.deepcopy(CLAUSE)
    clause["short"]["tape_state"]["disarm_above_pct"] = None
    clause["short"]["tape_state"]["disarm_hard_above_pct"] = None
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(hist, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(hist, clause)


def _stamp_clause(require_arm=False):
    clause = _disarm_clause(1)
    tape = clause["short"]["tape_state"]
    tape["require_arm"] = require_arm
    tape["disarm_above_pct"] = None
    tape["disarm_hard_above_pct"] = None
    return clause


@pytest.mark.parametrize("history", [
    {bar: None for bar in VALID}, set(VALID), "not-a-history",
])
def test_stamp_only_rejects_malformed_history_containers(history):
    clause = _stamp_clause()
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(history, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(history, clause)


@pytest.mark.parametrize("close", [
    True, float("nan"), float("inf"), "banana", 1e308, 0.0, -1.0,
])
@pytest.mark.parametrize("require_arm", [False, True])
def test_strict_history_rejects_malformed_or_nonpositive_closes(close, require_arm):
    hist = VALID + [(VALID[-1][0] + H, close)]
    clause = _stamp_clause(require_arm)
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(hist, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(hist, clause)


@pytest.mark.parametrize("history", [None, [], VALID[:10]])
def test_strict_stamp_only_gaps_remain_inert(history):
    clause = _stamp_clause()
    admit, why, _ = _direct(history, clause)
    assert admit and "no-history" in why
    result = _real(history, clause)
    assert result["pass"] is True and "no-history" in result["clause_why"]


def _recovery_clause():
    return {"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
        "net6h_recovery_max_pct": 2.0,
    }}


@pytest.mark.parametrize("clause,drift", [
    (_recovery_clause(), 1.0),
    ({"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
    }}, -1.5),
])
def test_present_malformed_net6h_is_aligned(clause, drift):
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(VALID, clause, drift=drift, net6h=True)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(VALID, clause, tape={"drift": drift, "net6h": True})


def test_missing_net6h_remains_inert():
    clause = _recovery_clause()
    assert _direct(VALID, clause, drift=-1.5)[0] is True
    assert _real(VALID, clause, tape={"drift": -1.5})["pass"] is True


_MISSING = object()


def _quality_real(window_steps=6, *, tail_cfg=_MISSING, chronos_path=_MISSING):
    clause = {"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
        "quality": {"max_chronos_tail_pct": 500.0},
    }}
    ctx = _ctx(clause)
    if chronos_path is _MISSING:
        chronos_path = [1.0] * 6
    ctx.decision_signal_snapshot = {
        "chronos": SimpleNamespace(error=None, q90_path_pct=chronos_path),
    }
    if tail_cfg is _MISSING:
        tail_cfg = {"window_steps": window_steps}
    config = {
        "runner_entry_gate": {"allow_shorts": True},
        "chronos_signal": {"enabled": True},
        "chronos_tail_trigger_gate": tail_cfg,
    }
    snapshot = {"tape_cache": ({"drift": -1.5, "net6h": 0.0}, time.time())}
    with _read_only_candle_scope(snapshot=snapshot, ledger_open={}):
        return risk_gates._state_conf_admission(
            ctx, config, {"pass": False, "reason": "original block"}, 0.65)


@pytest.mark.parametrize("raw", [
    "6.0000000000000001", Decimal("6.0000000000000001"), 1.5, True,
])
def test_chronos_window_steps_require_exact_integers(raw):
    with pytest.raises(SnapshotOnlyMarketError):
        _quality_real(raw)


def test_chronos_window_integer_string_remains_valid():
    assert _quality_real("6")["pass"] is True


@pytest.mark.parametrize("raw", [[], False, 0, "", None])
def test_falsy_chronos_tail_config_is_rejected(raw):
    with pytest.raises(SnapshotOnlyMarketError):
        _quality_real(tail_cfg=raw)


@pytest.mark.parametrize("path", [
    [1.0] * 6 + ["bad"], [1.0] * 6 + [None], [1.0, "bad"], [1.0, True],
])
def test_chronos_validates_all_present_path_items(path):
    with pytest.raises(SnapshotOnlyMarketError):
        _quality_real(chronos_path=path)


def test_chronos_valid_extra_item_does_not_expand_window():
    assert _quality_real(
        chronos_path=[1.0] * 6 + [100.0])["pass"] is True


@pytest.mark.parametrize("require_arm", [False, True])
def test_strict_huge_timestamp_arithmetic_is_error(require_arm):
    hist = _huge_timestamp_history()
    clause = _stamp_clause(require_arm)
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(hist, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(hist, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        risk_gates.tape_state_arms(
            hist, clause["short"]["tape_state"], band_max=0.0, strict=True)
    # The legacy non-strict result remains the old malformed annotation.
    assert risk_gates.tape_state_arms(
        hist, clause["short"]["tape_state"], band_max=0.0) == "malformed"


@pytest.mark.parametrize("key", ["deep_arm_pct", "shallow_arm_clock_h"])
def test_present_null_arm_threshold_is_rejected(key):
    clause = _stamp_clause()
    clause["short"]["tape_state"][key] = None
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(VALID, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(VALID, clause)


def test_present_null_chronos_window_steps_is_rejected():
    with pytest.raises(SnapshotOnlyMarketError):
        _quality_real(window_steps=None)


def test_absent_chronos_window_steps_uses_default():
    assert _quality_real(tail_cfg={})["pass"] is True


def test_present_null_recovery_ceiling_is_rejected():
    clause = _recovery_clause()
    clause["short"]["net6h_recovery_max_pct"] = None
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(VALID, clause, drift=-1.5, net6h=9.9)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(VALID, clause, tape={"drift": -1.5, "net6h": 9.9})


def test_absent_recovery_ceiling_remains_inert():
    clause = _recovery_clause()
    clause["short"].pop("net6h_recovery_max_pct")
    assert _direct(VALID, clause, drift=-1.5, net6h=9.9)[0] is True
    assert _real(VALID, clause,
                 tape={"drift": -1.5, "net6h": 9.9})["pass"] is True


def test_present_null_min_conf_is_rejected():
    clause = _stamp_clause()
    clause["short"]["min_conf"] = None
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(VALID, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(VALID, clause)


def test_present_null_quality_limit_is_rejected():
    clause = _recovery_clause()
    clause["short"]["quality"] = {"max_expert_spread_pct": None}
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(VALID, clause, drift=-1.5)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(VALID, clause, tape={"drift": -1.5, "net6h": 0.0})


@pytest.mark.parametrize("key", ["tape_state", "quality"])
@pytest.mark.parametrize("value", [None, [], "bad", 0, False])
def test_strict_rejects_malformed_nested_config_containers(key, value):
    clause = _stamp_clause()
    clause["short"][key] = value
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(VALID, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(VALID, clause)


@pytest.mark.parametrize("value", [None, "false", 0, 1])
def test_strict_rejects_nonboolean_require_arm(value):
    clause = _stamp_clause()
    clause["short"]["tape_state"]["require_arm"] = value
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(VALID, clause)
    with pytest.raises(SnapshotOnlyMarketError):
        _real(VALID, clause)


def test_ordinary_null_config_behavior_is_unchanged():
    clause = _stamp_clause()
    clause["short"]["min_conf"] = None
    clause["short"]["quality"] = {"max_expert_spread_pct": None}
    clause["short"]["tape_state"] = None
    analysis = {"side": "short", "confidence": 0.30,
                "btc_drift_24h": -1.0, "btc_history_1h": VALID}
    admit, _, _ = risk_gates.state_admission(
        analysis, clause, True, strict_snapshot=False)
    assert admit is True


@pytest.mark.parametrize("config", [
    {"counter_regime_shadow_admission": {"conf_bar": "1e-999"}},
    {"counter_regime_shadow_admission": {"neutral_low_conf_max": "1e-999"}},
    {"runner_entry_gate": {"cohort_admissions": []}},
    {"chronos3_mismatch_gate": {"min_conf": None}},
    {"counter_regime_min_conf": True},
])
def test_strict_nested_confidence_config_rejects_malformed_bars(config):
    with pytest.raises(SnapshotOnlyMarketError):
        risk_gates._normalize_strict_nested_confidence_config(config)


@pytest.mark.parametrize("raw", [0, 0.0, "0", "-0.0", "0e-999"])
def test_strict_nested_confidence_zero_controls_remain_valid(raw):
    normalized = risk_gates._normalize_strict_nested_confidence_config({
        "counter_regime_min_conf": raw,
        "crowded_with_min_conf": raw,
        "chronos3_mismatch_gate": {"min_conf": raw},
    })
    assert normalized["counter_regime_min_conf"] == 0.0
    assert normalized["crowded_with_min_conf"] == 0.0
    assert normalized["chronos3_mismatch_gate"]["min_conf"] == 0.0


def test_strict_confidence_aliases_are_canonicalized():
    from hermes_trader.agents.risk_gates import (
        _normalize_strict_nested_confidence_config,
    )

    normalized = _normalize_strict_nested_confidence_config({
        "counterRegimeMinConf": 0.91,
        "crowdedWithMinConf": 0.92,
        "chronos3_mismatch_gate": {"minConf": 0.93},
        "runner_entry_gate": {"bypassLowVolumeMinConf": 0.94},
        "counter_regime_shadow_admission": {
            "confBar": 0.95, "neutralLowConfMax": 0.96,
        },
        "abstention_veto_gate": {"escapeMinConf": 0.97},
    })
    assert normalized["counter_regime_min_conf"] == 0.91
    assert normalized["crowded_with_min_conf"] == 0.92
    assert normalized["chronos3_mismatch_gate"]["min_conf"] == 0.93
    assert normalized["runner_entry_gate"][
        "bypass_low_volume_min_conf"] == 0.94
    assert normalized["counter_regime_shadow_admission"]["conf_bar"] == 0.95
    assert normalized["counter_regime_shadow_admission"][
        "neutral_low_conf_max"] == 0.96
    assert normalized["abstention_veto_gate"]["escape_min_conf"] == 0.97
    assert "counterRegimeMinConf" not in normalized
    assert "minConf" not in normalized["chronos3_mismatch_gate"]


def test_conflicting_strict_confidence_aliases_fail_closed():
    from hermes_trader.agents.risk_gates import (
        _normalize_strict_nested_confidence_config,
    )

    with pytest.raises(SnapshotOnlyMarketError, match="alias conflict"):
        _normalize_strict_nested_confidence_config({
            "min_conf": 0.95, "minConf": 0.40,
        })


def test_strict_nested_confidence_valid_numeric_string_is_normalized():
    normalized = risk_gates._normalize_strict_nested_confidence_config({
        "counter_regime_min_conf": "0.65",
        "chronos3_mismatch_gate": {"min_conf": "0.90"},
    })
    assert normalized["counter_regime_min_conf"] == 0.65
    assert normalized["chronos3_mismatch_gate"]["min_conf"] == 0.90


@pytest.mark.parametrize("raw", [
    "0e-9999999999999999999",
    "0e+9999999999999999999",
    "-0e-9999999999999999999",
])
def test_extreme_mathematical_zero_confidence_lexemes(raw):
    from hermes_trader.agents import config_store

    assert config_store.parse_confidence_floor(
        raw, strict_snapshot=True) == 0.0
    assert config_store.parse_confidence_floor(
        raw, allow_zero=False, strict_snapshot=True) is None
    # Ordinary resolver/profile parsing retains its legacy fallback.
    assert config_store.parse_confidence_floor(raw) is None


@pytest.mark.parametrize("raw", [
    "1e-9999999999999999999",
    "-1e-9999999999999999999",
])
def test_extreme_nonzero_underflow_confidence_lexemes_are_rejected(raw):
    from hermes_trader.agents import config_store

    assert config_store.parse_confidence_floor(raw) is None


@pytest.mark.parametrize("raw", [
    " 0.4 ", "+0.4", ".4", "01", "０.４", "1e-999",
])
def test_strict_state_admission_min_conf_rejects_non_json_lexemes(raw):
    clause = {"shadow": False, "short": {
        "btc24_min_pct": -2.0, "btc24_max_pct": 0.0, "min_conf": raw,
    }}
    with pytest.raises(SnapshotOnlyMarketError):
        _direct(VALID, clause)


def test_strict_state_admission_min_conf_accepts_valid_zero_and_strings():
    for raw in ("0.4", "0", "0.0", "-0.0", "0e-9999999999999999999"):
        clause = {"shadow": False, "short": {
            "btc24_min_pct": -2.0, "btc24_max_pct": 0.0, "min_conf": raw,
        }}
        _direct(VALID, clause)


def test_non_strict_state_admission_retains_legacy_lexeme_coercion():
    clause = {"shadow": False, "short": {
        "btc24_min_pct": -2.0, "btc24_max_pct": 0.0, "min_conf": "+0.4",
    }}
    analysis = {"side": "short", "confidence": 0.30,
                "btc_drift_24h": -1.0, "btc_history_1h": VALID}
    admit, _, _ = risk_gates.state_admission(
        analysis, clause, True, strict_snapshot=False)
    assert admit is False


@pytest.mark.parametrize("raw", [
    " 0.4 ", "+0.4", ".4", "01", "０.４", "1e-999",
])
def test_real_strict_state_admission_min_conf_rejects_non_json_lexemes(raw):
    clause = {"shadow": False, "short": {
        "btc24_min_pct": -2.0, "btc24_max_pct": 0.0, "min_conf": raw,
    }}
    with pytest.raises(SnapshotOnlyMarketError):
        _real(VALID, clause)


def test_real_strict_state_admission_extreme_zero_is_valid():
    clause = {"shadow": False, "short": {
        "btc24_min_pct": -2.0, "btc24_max_pct": 0.0,
        "min_conf": "0e-9999999999999999999",
    }}
    assert _real(VALID, clause)["pass"] is True


def test_strict_state_admission_applies_camel_min_conf():
    clause = {"shadow": False, "short": {
        "btc24_min_pct": -2.0, "btc24_max_pct": 0.0, "minConf": 0.95,
    }}
    admit, why, _ = _direct(VALID, clause)
    assert admit is False
    assert "0.95" in why
    assert _real(VALID, clause)["pass"] is False


def test_strict_state_admission_rejects_conflicting_min_conf_aliases():
    clause = {"shadow": False, "short": {
        "btc24_min_pct": -2.0, "btc24_max_pct": 0.0,
        "min_conf": 0.0, "minConf": 0.95,
    }}
    with pytest.raises(SnapshotOnlyMarketError, match="alias conflict"):
        _direct(VALID, clause)
    with pytest.raises(SnapshotOnlyMarketError, match="alias conflict"):
        _real(VALID, clause)
