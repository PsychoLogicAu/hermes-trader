"""Independent-review follow-up (deleg_7b772f90): a malformed dsl_exit block must
fail CLOSED before any order is placed — never via bool()/float() truthiness and
never as an unwrapped post-order exception.

The review's config matrix, driven through maybe_execute itself:
  * atr_stop.enabled as string/int/null  -> the blocker: bool("false") was True,
    so a configured 0.5% cap was replaced by a 3% ATR stop ($1060 -> $176.67).
  * non-dict dsl_exit / atr_stop blocks  -> used to order-then-crash in
    select_exit_params before the backup SL or DSL registration happened.
  * present-null / NaN / inf numeric caps -> used to raise TypeError out of
    maybe_execute; null now means "absent" (class default), non-finite refuses.
  * numeric strings                      -> accepted but coerced to float in the
    ONE normalizer, so sizing and the policy/tracker readers agree.
  * max_loss_pct 0 with atr_stop on      -> used to be superseded by the ATR stop
    and execute at 3%; a 0 cap now always means "no loss allowed".
"""

import logging

import pytest

from hermes_trader.agents.dsl_exit import (
    DslConfigError,
    ExitPolicy,
    effective_max_loss_from_config,
    normalize_dsl_config,
)

MID = 100.0            # get_hl_price baseline in _exec_baseline
ATR = 2.0              # get_hl_atr baseline -> entry ATR = 2.0% of mid
ENTRY_ATR_PCT = ATR / MID * 100.0
EQUITY = 1000.0
RISK_PCT = 0.0053

ATR_STOP = {"enabled": True, "atr_mult": 1.5, "floor_pct": 1.0, "ceiling_pct": 4.0}


def _cfg(dsl_exit, leverage=5, **extra):
    cfg = {
        "leverage": leverage,
        "liq_safety_frac": 0,         # isolate sizing from the pre-sizing liq clamp
        # 0 would mean "cap total notional at 0% of equity" (a hard block), not
        # "off" — use a huge pct to take the book-room cap out of the matrix.
        "max_total_notional_pct": 1000.0,
        "dsl_exit": dsl_exit,
        "atr_risk_sizing": {
            "enabled": True, "risk_per_trade_pct": RISK_PCT,
            "sizing_basis": "primary_stop",
        },
    }
    cfg.update(extra)
    return cfg


def _run(monkeypatch, caplog, dsl_exit, leverage=5, extra=None):
    from test_cleanup import _analysis, _exec_baseline

    ex, captured, _ = _exec_baseline(
        monkeypatch, _cfg(dsl_exit, leverage, **(extra or {})))
    monkeypatch.setattr(ex, "get_hl_atr", lambda *a, **k: ATR)
    caplog.set_level(logging.INFO)
    result = ex.maybe_execute(_analysis())
    return result, captured


def _refused(result, captured, marker="dsl_config_invalid"):
    assert result["executed"] is False, result
    assert marker in result["reason"], result
    assert "size" not in captured, captured  # NO order was placed


@pytest.mark.parametrize("bad", ["false", "true", "not-a-bool", 1, 0, None])
def test_atr_enabled_must_be_a_real_boolean(monkeypatch, caplog, bad):
    dsl = {"max_loss_pct": 0.5, "max_loss_roe_pct": 30.0,
           "atr_stop": {"enabled": bad}}
    with pytest.raises(DslConfigError):
        normalize_dsl_config(dsl)
    result, captured = _run(monkeypatch, caplog, dsl)
    _refused(result, captured)
    assert "atr_stop.enabled" in result["reason"]


@pytest.mark.parametrize("enabled,expected_stop_pct", [(False, 0.5), (True, 3.0)])
def test_real_booleans_keep_their_meaning(monkeypatch, caplog, enabled,
                                          expected_stop_pct):
    # The valid half of the matrix: False -> the configured 0.5% cap ($1060),
    # True -> 1.5 x 2% ATR = 3% ($176.67). Both readers must agree.
    dsl = {"max_loss_pct": 0.5, "max_loss_roe_pct": 30.0,
           "atr_stop": {"enabled": enabled, "atr_mult": 1.5,
                        "floor_pct": 1.0, "ceiling_pct": 4.0}}
    result, captured = _run(monkeypatch, caplog, dsl)
    assert result["executed"] is True, result
    stop = effective_max_loss_from_config(dsl, 5, ENTRY_ATR_PCT)
    assert stop == pytest.approx(expected_stop_pct)
    expected_notional = RISK_PCT * EQUITY / (stop / 100.0)
    assert abs(captured["size"] * MID - expected_notional) < 1e-6


@pytest.mark.parametrize("bad", [False, 0, "", [], "x", 42])
def test_non_dict_dsl_exit_is_refused_before_any_order(monkeypatch, caplog, bad):
    result, captured = _run(monkeypatch, caplog, bad)
    _refused(result, captured)
    assert "dsl_exit must be a mapping" in result["reason"]


def test_null_dsl_exit_means_absent_and_cannot_crash_exit_selection(monkeypatch,
                                                                    caplog):
    # Present-null used to place the order and then crash in select_exit_params
    # (None.get). Now it is treated as absent: class-default policy, and
    # select_exit_params receives {} through the `or {}` normalization.
    result, captured = _run(monkeypatch, caplog, None)
    assert result["executed"] is True, result
    # defaults 2.5 / 50 at 5x -> min(2.5, 10) = 2.5% -> $212
    assert abs(captured["size"] * MID - 212.0) < 1e-6


@pytest.mark.parametrize("dsl,expected_stop_pct,expected_notional", [
    ({"max_loss_pct": None, "max_loss_roe_pct": 30.0}, 2.5, 212.0),
    ({"max_loss_pct": 5.0, "max_loss_roe_pct": None}, 5.0, 106.0),
])
def test_present_null_numeric_caps_fall_back_to_defaults(monkeypatch, caplog, dsl,
                                                         expected_stop_pct,
                                                         expected_notional):
    # Used to raise TypeError: float() argument must be a string or a real
    # number, not NoneType — escaping maybe_execute. Null now means "absent".
    result, captured = _run(monkeypatch, caplog, dsl)
    assert result["executed"] is True, result
    stop = effective_max_loss_from_config(dsl, 5, ENTRY_ATR_PCT)
    assert stop == pytest.approx(expected_stop_pct)
    assert abs(captured["size"] * MID - expected_notional) < 1e-6


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_caps_are_refused(monkeypatch, caplog, bad):
    dsl = {"max_loss_pct": bad, "max_loss_roe_pct": 30.0}
    with pytest.raises(DslConfigError):
        normalize_dsl_config(dsl)
    result, captured = _run(monkeypatch, caplog, dsl)
    _refused(result, captured)
    assert "finite" in result["reason"]


def test_numeric_strings_are_coerced_for_every_reader(monkeypatch, caplog):
    # Numeric strings are accepted but coerced to float in the ONE normalizer,
    # so sizing and _policy_from_config / DSLTracker agree instead of the loop
    # receiving a str and raising TypeError (review finding: tracker check()).
    dsl = {"max_loss_pct": "5.0", "max_loss_roe_pct": "30.0"}
    norm = normalize_dsl_config(dsl)
    assert norm["max_loss_pct"] == 5.0 and isinstance(norm["max_loss_pct"], float)
    assert norm["max_loss_roe_pct"] == 30.0
    assert effective_max_loss_from_config(dsl, 5, ENTRY_ATR_PCT) == pytest.approx(5.0)
    result, captured = _run(monkeypatch, caplog, dsl)
    assert result["executed"] is True, result
    assert abs(captured["size"] * MID - 106.0) < 1e-6


@pytest.mark.parametrize("bad", ["x", [], 0, False])
def test_non_dict_atr_stop_block_is_refused(monkeypatch, caplog, bad):
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0, "atr_stop": bad}
    with pytest.raises(DslConfigError):
        normalize_dsl_config(dsl)
    result, captured = _run(monkeypatch, caplog, dsl)
    _refused(result, captured)
    assert "atr_stop must be a mapping" in result["reason"]


def test_null_atr_stop_block_means_absent(monkeypatch, caplog):
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0, "atr_stop": None}
    result, captured = _run(monkeypatch, caplog, dsl)
    assert result["executed"] is True, result
    assert abs(captured["size"] * MID - 106.0) < 1e-6   # fixed 5% stop, ATR off


def test_zero_max_loss_fails_closed_even_with_atr_stop_on(monkeypatch, caplog):
    # Review C3: with atr_stop enabled, max_loss_pct 0 used to be superseded by
    # the ATR stop and the entry executed at 3% ($176.67). A 0 cap now always
    # means "no loss allowed" -> refuse before any order.
    dsl = {"max_loss_pct": 0.0, "max_loss_roe_pct": 30.0, "atr_stop": ATR_STOP}
    result, captured = _run(monkeypatch, caplog, dsl)
    _refused(result, captured, marker="primary_stop_sizing_zero")
    assert "max_loss_pct is 0" in result["reason"]


def test_normalizer_defaults_and_boolean_rejection():
    with pytest.raises(DslConfigError):
        normalize_dsl_config({"max_loss_pct": True})
    with pytest.raises(DslConfigError):
        normalize_dsl_config({"max_loss_roe_pct": False})
    for cfg in ({}, None):
        norm = normalize_dsl_config(cfg)
        assert norm["max_loss_pct"] == ExitPolicy.max_loss_pct
        assert norm["max_loss_roe_pct"] == ExitPolicy.max_loss_roe_pct
        assert norm["atr_stop"]["enabled"] is False
        assert norm["atr_stop"]["atr_mult"] == ExitPolicy.atr_stop_mult


@pytest.mark.parametrize("bad", [
    "bad",
    [1],
    [{"pct_above_entry": 8.0}],
    [{"pct_above_entry": 8.0, "retrace_threshold": 0.35, "extra": 1}],
    [{"pct_above_entry": 10 ** 1000, "retrace_threshold": 0.35}],
])
def test_malformed_phase2_tiers_refused_before_any_order(monkeypatch, caplog, bad):
    dsl = {"max_loss_pct": 5.0, "phase2_tiers": bad}
    with pytest.raises(DslConfigError):
        normalize_dsl_config(dsl)
    result, captured = _run(monkeypatch, caplog, dsl)
    _refused(result, captured)
    assert "phase2_tiers" in result["reason"]


@pytest.mark.parametrize("dsl", [
    {"noise_band": []},
    {"stale_flat_deep_release": []},
    {"regime_aware": {"enabled": "false"}},
    {"regime_aware": {"enabled": True, "trend_ride": {"phase2_tiers": "bad"}}},
])
def test_malformed_nested_dsl_blocks_refused_before_any_order(monkeypatch, caplog, dsl):
    with pytest.raises(DslConfigError):
        normalize_dsl_config(dsl)
    result, captured = _run(monkeypatch, caplog, dsl)
    _refused(result, captured)
    assert "dsl_exit" in result["reason"]


def test_huge_json_integer_is_a_dsl_config_error(monkeypatch, caplog):
    dsl = {"max_loss_pct": 10 ** 1000}
    with pytest.raises(DslConfigError):
        normalize_dsl_config(dsl)
    result, captured = _run(monkeypatch, caplog, dsl)
    _refused(result, captured)


def test_numeric_string_tiers_are_normalized_to_floats():
    norm = normalize_dsl_config({
        "phase2_tiers": [{"pct_above_entry": "8.0", "retrace_threshold": "0.35"}]
    })
    assert norm["phase2_tiers"] == [
        {"pct_above_entry": 8.0, "retrace_threshold": 0.35}
    ]


def test_stale_flat_min_positions_preserves_legacy_string_fallback():
    # int(raw or 0) rejects fractional numeric strings, while integer strings
    # and actual numeric floats retain their legacy behavior.
    for raw in ("1.5", "7.0"):
        assert normalize_dsl_config(
            {"stale_flat_min_positions": raw}
        )["stale_flat_min_positions"] == 3
    assert normalize_dsl_config(
        {"stale_flat_min_positions": "7"}
    )["stale_flat_min_positions"] == 7
    assert normalize_dsl_config(
        {"stale_flat_min_positions": 1.5}
    )["stale_flat_min_positions"] == 1


@pytest.mark.parametrize("field", ["atr_mult", "floor_pct", "ceiling_pct"])
def test_nested_atr_underflow_is_refused_before_entry(monkeypatch, caplog, field):
    atr_stop = {"enabled": True, "atr_mult": 1.5, "floor_pct": 1.0, "ceiling_pct": 4.0}
    atr_stop[field] = "1e-999"
    dsl = {"max_loss_pct": 5.0, "atr_stop": atr_stop}
    with pytest.raises(DslConfigError):
        normalize_dsl_config(dsl)
    result, captured = _run(monkeypatch, caplog, dsl)
    _refused(result, captured)
    assert field in result["reason"]
