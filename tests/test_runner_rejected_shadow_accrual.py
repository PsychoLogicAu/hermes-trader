"""Runner-rejected shadow full-gate accrual: read-only regression tests."""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from test_cleanup import _analysis as _cleanup_analysis, _exec_baseline


TAG = "FULL-GATE ACCRUAL"
RUNNER_REASON = "runner_gate_blocked (fixture)"


def _analysis(**kw):
    """Add the decision-local market inputs required by the nested probe."""
    analysis = _cleanup_analysis(**kw)
    analysis.setdefault("market_snapshot", {
        "mid_price": analysis.get("entry_px") or 100.0,
        "atr_4h": 2.0,
        "max_leverage": 10,
        "sz_decimals": 3,
        "px_decimals": 2,
        "market_volume_24h_usd": 5_000_000.0,
    })
    return analysis


def _complete_gate_results(**overrides):
    """Build the dispatcher's complete shape with strict boolean pass fields."""
    from hermes_trader.agents.risk_gates import (
        _COUNTER_REGIME_SHADOW_REQUIRED_RESULT_KEYS,
    )
    results = {key: {"pass": True}
               for key in _COUNTER_REGIME_SHADOW_REQUIRED_RESULT_KEYS}
    results.update(overrides)
    return results


def _quiet_signal_paths(monkeypatch, ex):
    """Keep the hermetic tests away from optional signal/network helpers."""
    for name in (
        "_attach_chronos_to_result", "_attach_chronos3_to_result",
        "_attach_timesfm_to_result", "_attach_tirex_to_result",
        "_attach_tirex2_to_result", "_attach_timestral_to_result",
        "_attach_expert_select_to_result",
        "get_chronos_signal_sync", "get_chronos3_signal_sync",
    ):
        monkeypatch.setattr(ex, name, lambda *args, **kwargs: None)
    from hermes_trader.agents import (
        expert_select, timesfm_signal, tirex2_signal, tirex_signal,
        timestral_signal,
    )
    monkeypatch.setattr(timesfm_signal, "get_timesfm_signal_sync", lambda *args: None)
    monkeypatch.setattr(tirex_signal, "get_tirex_signal_sync", lambda *args: None)
    monkeypatch.setattr(tirex2_signal, "get_tirex2_signal_sync", lambda *args: None)
    monkeypatch.setattr(timestral_signal, "get_timestral_signal_sync", lambda *args: None)
    monkeypatch.setattr(expert_select, "peek_expert_select", lambda *args: None)


def _block_runner(monkeypatch, ex, reason=RUNNER_REASON):
    monkeypatch.setattr(ex, "_runner_entry_block_reason", lambda *args: reason)


def _forbidden_spies(monkeypatch, ex):
    """Return a list which must remain empty after any probe admission."""
    calls = []

    def forbidden(name):
        def fn(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"forbidden live action in probe: {name}")
        return fn

    for name in (
        "place_hl_order", "place_hl_trigger_order", "set_leverage",
        "close_position_market", "register_position", "deregister_position",
        "record_open", "record_close",
    ):
        monkeypatch.setattr(ex, name, forbidden(name))
    for name in (
        "track_daily_pnl", "arm_daily_halt", "clear_daily_halt",
        "record_trade", "record_entry_context", "set_loss_cooldown", "flush",
    ):
        monkeypatch.setattr(ex.memory, name, forbidden(name))
    return calls


def _runner_cfg(accrual):
    return {
        "mode": "LIVE",
        "runner_entry_gate": {
            "enabled": True, "min_confidence": 0.90, "min_composite": 30.0,
        },
        "runner_rejected_shadow_accrual": accrual,
    }


def _warm_real_reader_snapshots(monkeypatch, tmp_path):
    """Populate only the real caches consumed by the snapshot-backed readers."""
    from hermes_trader.agents import hyperfeed, market_regime
    from hermes_trader.client import exchange, hl_client, universe
    from hermes_trader.client.hl_client import Candle

    now = time.time()
    monkeypatch.setattr(exchange, "_META_CACHE", {"": (now, [{
        "name": "BTC", "maxLeverage": 40, "szDecimals": 5,
        "pxDecimals": 4, "type": "perp",
    }])})

    cache_dir = tmp_path / "universe"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(universe, "_CACHE_DIR", cache_dir)
    monkeypatch.setattr(universe, "_UNIVERSE_CACHE_PATH", cache_dir / "meta.json")
    monkeypatch.setattr(universe, "_SPOT_CACHE_PATH", cache_dir / "spot_meta.json")
    monkeypatch.setattr(universe, "_PERP_DEXS_CACHE_PATH", cache_dir / "perp_dexs.json")
    meta = {"BTC": {
        "name": "BTC", "maxLeverage": 40, "szDecimals": 5,
        "pxDecimals": 4, "type": "perp",
    }}
    ctx = {"BTC": {
        "dayNtlVlm": 5_000_000.0, "dayBaseVlm": 100.0,
        "openInterest": 1000.0, "funding": 0.0,
    }}
    (cache_dir / "meta.json").write_text(json.dumps([meta, ctx]))
    (cache_dir / "spot_meta.json").write_text(json.dumps([{}, {}]))
    (cache_dir / "perp_dexs.json").write_text(json.dumps(["xyz"]))

    intervals = {
        "1m": 60_000, "5m": 300_000, "15m": 900_000,
        "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
    }
    monkeypatch.setattr(hl_client, "_CANDLE_WINDOWS", {})
    with hl_client._CANDLE_WINDOWS_LOCK:
        for interval, ms in intervals.items():
            bars = []
            for i in range(500):
                t = int(now * 1000) - ms * (500 - i)
                bars.append(Candle(
                    t=t, o=100.0 + i * 0.01, h=101.0 + i * 0.01,
                    l=99.0 + i * 0.01, c=100.5 + i * 0.01, v=1.0))
            hl_client._CANDLE_WINDOWS[f"BTC|{interval}"] = (now, bars)

    monkeypatch.setattr(market_regime, "_regime_cache", {"BTC": ("down", now)})
    monkeypatch.setattr(market_regime, "_own_trend_shadow_cache", {"BTC": ("down", now)})
    monkeypatch.setattr(market_regime, "_tape_cache", ({"vol": 1.0, "drift": 0.0}, now))
    monkeypatch.setattr(market_regime, "_alt_basket_cache", ({"vol": 1.0, "drift": 0.0}, now))
    monkeypatch.setattr(
        market_regime, "_alt_basket_cache_provenance", (8, 10_000_000.0, ()))
    monkeypatch.setattr(market_regime, "_alt_basket_regime_cache", ("neutral", now))
    monkeypatch.setattr(
        hyperfeed, "_funding_regime_cache",
        ({"regime": "NEUTRAL", "regimes_by_class": {}}, now))
    return now


def _dedicated_lines(caplog):
    return [r.getMessage() for r in caplog.records if TAG in r.getMessage()]


@pytest.mark.parametrize("accrual", [None, False, {"enabled": False}])
def test_absent_or_off_preserves_runner_result_without_probe(monkeypatch, caplog, accrual):
    overrides = _runner_cfg(accrual)
    if accrual is None:
        overrides.pop("runner_rejected_shadow_accrual")
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)
    gate_calls = []

    def gate(*args, **kwargs):
        gate_calls.append(args)
        return {"blocked": False, "block_reasons": [], "results": {}}

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result == {
        "executed": False, "mode": "LIVE", "analysis_id": "a1",
        "reason": RUNNER_REASON,
    }
    assert gate_calls == []
    assert forbidden == []
    assert captured == {}
    assert _dedicated_lines(caplog) == []


@pytest.mark.parametrize("accrual", [
    "not-a-dict",
    {"mode": "shadow"},
    {"enabled": True, "mode": "live"},
    {"enabled": True, "mode": "off"},
    {"enabled": "yes", "mode": "shadow"},
    {"enabled": None, "mode": "shadow"},
    {"enabled": 0, "mode": "shadow"},
    {"enabled": 0.0, "mode": "shadow"},
    {"enabled": 1, "mode": "shadow"},
    {"enabled": [], "mode": "shadow"},
    {"enabled": {}, "mode": "shadow"},
])
def test_malformed_or_non_shadow_accrual_warns_and_is_inert(monkeypatch, caplog, accrual):
    ex, captured, _ = _exec_baseline(monkeypatch, _runner_cfg(accrual))
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)
    gate_calls = []
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: gate_calls.append(args) or {
            "blocked": False, "block_reasons": [], "results": {},
        },
    )

    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert "runner_rejected_shadow_accrual" not in result
    assert gate_calls == []
    assert forbidden == []
    assert captured == {}
    warnings = [r.getMessage() for r in caplog.records
                if "runner_rejected_shadow_accrual" in r.getMessage()]
    assert warnings and any("INERT" in message for message in warnings)
    assert _dedicated_lines(caplog) == []


def test_invalid_outer_mode_never_installs_accrual_snapshot(monkeypatch, caplog):
    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["mode"] = "BOGUS"
    overrides["composite_force_execute"] = True
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid outer mode resolved accrual state")

    monkeypatch.setattr(ex, "read_model_profile_for_model", forbidden)
    monkeypatch.setattr(ex, "_resolve_decision_snapshot", forbidden)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis(
            verdict="PASS", composite_score=50, slow_burn_count=2,
            primary_model="seat"))

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert "runner_rejected_shadow_accrual" not in result
    assert captured == {}


def test_gate_pass_probe_preserves_rejection_and_never_executes(monkeypatch, caplog):
    accrual_cfg = {"enabled": True, "mode": "shadow"}
    overrides = _runner_cfg(accrual_cfg)
    overrides["capital_rotation"] = {
        "enabled": True, "shadow_mode": False,
        "min_candidate_composite": 20.0, "min_hold_minutes": 0.0,
    }
    overrides["shadow_signals"] = {"enabled": True}
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)
    from hermes_trader.agents import shadow_signals
    dispatch_calls = []
    enforcement_calls = []
    cooldown_calls = []
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args, **kwargs: dispatch_calls.append(args),
    )
    monkeypatch.setattr(
        shadow_signals, "enforce_signals",
        lambda *args, **kwargs: enforcement_calls.append(args) or SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""),
    )
    monkeypatch.setattr(
        ex.memory, "loss_cooldown_remaining_min",
        lambda coin: cooldown_calls.append(coin) or 0.0,
    )
    gate_calls = []

    def gate(ctx, config, last_trade_time=None):
        gate_calls.append((ctx, config))
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["analysis_id"] == "a1"
    assert record["runner_reason"] == RUNNER_REASON
    assert record["mode"] == "SHADOW"
    assert record["status"] == "gate_pass"
    assert record["gate_evaluated"] is True
    assert set(record["gate_results"]) == set(_complete_gate_results())
    assert record["occupancy"]["position_count"] == 0
    assert record["sizing"]["trade_notional_usd"] > 0
    assert record["daily"]["daily_pnl"] == 0.0
    assert len(gate_calls) == 1
    # A runner-blocked accrual must not launch even the outer shadow worker.
    assert dispatch_calls == []
    assert len(enforcement_calls) == 1
    assert len(cooldown_calls) == 1
    assert forbidden == []
    assert captured == {}
    lines = _dedicated_lines(caplog)
    assert len(lines) == 1
    assert "analysis_id=a1" in lines[0]
    assert f"runner={RUNNER_REASON}" in lines[0]
    assert "NOT executing" in lines[0]


def test_gate_block_reports_telemetry_and_pure_rotation_without_writes(monkeypatch, caplog):
    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides.update({
        "capital_rotation": {
            "enabled": True, "shadow_mode": False,
            "min_candidate_composite": 20.0, "min_hold_minutes": 0.0,
            "protect_winner_roe_pct": 3.0,
        },
        "daily_kill_pct_of_equity": 0.10,
        "daily_kill_cap_usd": 1000.0,
        "daily_kill_min_usd": 1.0,
        "daily_loss_halt": {"halt_min": 60.0, "release_band_pct": 0.5},
    })
    state = {
        "equity": 1000.0, "available": 500.0, "total_ntl": 400.0,
        "asset_positions": [{"position": {
            "coin": "OLD", "szi": "1", "returnOnEquity": "-0.05",
        }}],
    }
    ex, captured, _ = _exec_baseline(monkeypatch, overrides, state)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)

    # Detached daily arithmetic must start from these scalar inputs without
    # advancing or flushing the real singleton.
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    day_start = int(datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0).timestamp())
    halt_until = int((time.time() + 3600) * 1000)
    for name, value in {
        "_start_of_day_equity": 1100.0,
        "_day_start_ts": day_start,
        "_daily_pnl": -100.0,
        "_peak_daily_pnl": 50.0,
        "_last_eq_reading": 1000.0,
        "_last_eq_reading_ts": time.time(),
        "_suspect_reading": 0.0,
        "_suspect_first_ts": 0.0,
        "_last_read_suspect": False,
        "_daily_halt_until": halt_until,
        "_daily_halt_day": today,
    }.items():
        monkeypatch.setattr(ex.memory, name, value, raising=False)
    monkeypatch.setattr(ex.memory, "latest_trade_ts_by_coin", lambda *args: {})
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda *args, **kwargs: {})
    real_before = (ex.memory._daily_pnl, ex.memory._daily_halt_until,
                   ex.memory._daily_halt_day)
    seen = {}
    gate_results = _complete_gate_results(
        max_concurrent={"pass": False, "reason": "max positions reached (1/1)"})

    def gate(ctx, config, last_trade_time=None):
        seen["daily_pnl"] = ctx.daily_pnl
        seen["peak_daily_pnl"] = ctx.peak_daily_pnl
        seen["halt_remaining_min"] = ctx.daily_halt_remaining_min
        return {
            "blocked": True, "block_reasons": ["max positions reached (1/1)"],
            "results": gate_results,
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "gate_blocked"
    assert record["blocked_by"] == ["max positions reached (1/1)"]
    assert record["gate_results"] == gate_results
    assert record["occupancy"]["position_count"] == 1
    assert record["occupancy"]["total_open_notional_usd"] == 400.0
    assert record["occupancy"]["aggregate_equity_usd"] == 1000.0
    assert record["sizing"]["trade_notional_usd"] > 0
    assert record["sizing"]["leverage"] == 10
    assert record["replacement"]["should_rotate"] is True
    assert record["replacement"]["evict_coin"] == "OLD"
    assert record["daily"]["daily_pnl"] == pytest.approx(-100.0)
    assert record["daily"]["peak_daily_pnl"] == pytest.approx(50.0)
    assert record["daily"]["halt_remaining_min"] > 0
    assert record["daily"]["kill_threshold_usd"] == pytest.approx(100.0)
    assert seen["daily_pnl"] == pytest.approx(-100.0)
    assert seen["peak_daily_pnl"] == pytest.approx(50.0)
    assert seen["halt_remaining_min"] > 0
    assert real_before == (ex.memory._daily_pnl, ex.memory._daily_halt_until,
                           ex.memory._daily_halt_day)
    assert forbidden == []
    assert captured == {}
    assert len(_dedicated_lines(caplog)) == 1


def test_tape_age_config_and_account_reads_are_reused(monkeypatch, caplog):
    overrides = {
        "mode": "LIVE",
        "runner_entry_gate": {
            "enabled": True, "allow_shorts": True,
            "min_confidence": 0.70, "min_composite": 30.0,
        },
        "tape_age_gate": {"mode": "live", "min_tape_age_h": 2.0},
        "runner_rejected_shadow_accrual": {"enabled": True, "mode": "shadow"},
    }
    ex, captured, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)
    tape_reads = []
    config_reads = []
    account_reads = []
    original_config_read = ex.read_agent_config
    original_account_read = ex.fetch_account_state

    def tape_read(coin):
        tape_reads.append(coin)
        return 1.0

    def config_read():
        config_reads.append(True)
        return original_config_read()

    def account_read(*args, **kwargs):
        account_reads.append(True)
        return original_account_read(*args, **kwargs)

    monkeypatch.setattr(ex, "_coin_tape_age_read", tape_read)
    monkeypatch.setattr(ex, "read_agent_config", config_read)
    monkeypatch.setattr(ex, "fetch_account_state", account_read)
    mutated = {}
    original_runner = ex._runner_entry_block_reason

    def runner_and_mutate(analysis, config):
        reason = original_runner(analysis, config)
        cache = analysis.get("_tape_age_cache")
        if isinstance(cache, dict):
            cache["value"] = 5.0
            cache["loaded"] = False
            cache["observed_at"] = 999
            mutated["cache"] = cache
        return reason

    monkeypatch.setattr(ex, "_runner_entry_block_reason", runner_and_mutate)
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        seen["tape_age_h"] = ctx.tape_age_h
        seen["tape_age_h_loaded"] = ctx.tape_age_h_loaded
        seen["config"] = config
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    analysis = _analysis(
        side="short", confidence=0.90, composite_score=60,
        downtrend_momentum_fired=True,
    )
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(analysis)

    assert result["executed"] is False
    assert result["reason"] == "runner_gate_blocked (tape-age short gate)"
    assert tape_reads == ["BTC"]
    assert len(config_reads) == 1
    assert len(account_reads) == 1
    assert seen["tape_age_h"] == 1.0
    assert seen["tape_age_h_loaded"] is True
    assert mutated["cache"]["value"] == 5.0
    assert mutated["cache"]["loaded"] is False
    assert mutated["cache"]["observed_at"] == 999
    assert seen["config"]["tape_age_gate"] == overrides["tape_age_gate"]
    assert result["runner_rejected_shadow_accrual"]["status"] == "gate_pass"
    assert forbidden == []
    assert captured == {}
    assert len(_dedicated_lines(caplog)) == 1


def test_probe_exception_preserves_authoritative_runner_rejection(monkeypatch, caplog):
    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)

    def broken_gate(*args, **kwargs):
        raise RuntimeError("probe boom")

    monkeypatch.setattr(ex, "eval_all_gates", broken_gate)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "RuntimeError" in record["error"]
    assert "probe boom" in record["error"]
    assert forbidden == []
    assert captured == {}
    lines = _dedicated_lines(caplog)
    assert len(lines) == 1
    assert "status=error" in lines[0]


def test_snapshot_resolution_failure_never_fresh_reads_signals(monkeypatch, caplog):
    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)

    def resolve_failure(*args, **kwargs):
        raise RuntimeError("profile snapshot boom")

    monkeypatch.setattr(ex, "_resolve_decision_snapshot", resolve_failure)
    signal_calls = []

    def forbidden_signal(*args, **kwargs):
        signal_calls.append(args)
        raise AssertionError("fresh signal read after snapshot failure")

    monkeypatch.setattr(ex, "get_chronos_signal_sync", forbidden_signal)
    monkeypatch.setattr(ex, "get_chronos3_signal_sync", forbidden_signal)
    from hermes_trader.agents import (
        expert_select, timesfm_signal, tirex2_signal, tirex_signal,
        timestral_signal,
    )
    monkeypatch.setattr(timesfm_signal, "get_timesfm_signal_sync", forbidden_signal)
    monkeypatch.setattr(tirex_signal, "get_tirex_signal_sync", forbidden_signal)
    monkeypatch.setattr(tirex2_signal, "get_tirex2_signal_sync", forbidden_signal)
    monkeypatch.setattr(timestral_signal, "get_timestral_signal_sync", forbidden_signal)
    monkeypatch.setattr(expert_select, "peek_expert_select", forbidden_signal)

    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "profile snapshot boom" in record["error"]
    assert signal_calls == []
    assert forbidden == []
    assert captured == {}
    assert len(_dedicated_lines(caplog)) == 1


def test_probe_setup_exception_preserves_runner_rejection(monkeypatch, caplog):
    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)

    def setup_failure(*args, **kwargs):
        raise RuntimeError("cache handoff boom")

    monkeypatch.setattr(ex, "_cache_only_decision_snapshot", setup_failure)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "cache handoff boom" in record["error"]
    assert forbidden == []
    assert captured == {}
    assert len(_dedicated_lines(caplog)) == 1


def test_pre_gate_refusal_is_not_reported_as_complete_gate_verdict(monkeypatch, caplog):
    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)
    monkeypatch.setattr(
        ex, "fetch_account_state",
        lambda *args, **kwargs: {"aggregate_invalid": True, "equity": 0.0},
    )
    gate_calls = []
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: gate_calls.append(args) or {
            "blocked": False, "block_reasons": [], "results": {},
        },
    )

    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "pre_gate_blocked"
    assert record["gate_evaluated"] is False
    assert "equity_unavailable" in record["reason"]
    assert gate_calls == []
    assert forbidden == []
    assert captured == {}
    assert len(_dedicated_lines(caplog)) == 1


def test_runner_pass_uses_legacy_signal_reads_for_blocked_result(monkeypatch):
    """A runner admission returns to the legacy ordinary signal path."""
    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["chronos_signal"] = {"enabled": True}
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    monkeypatch.setattr(ex, "_runner_entry_block_reason", lambda *args: "")
    chronos_reads = []

    def chronos_error(*args):
        chronos_reads.append(args)
        raise RuntimeError("cached chronos failure")

    monkeypatch.setattr(ex, "get_chronos_signal_sync", chronos_error)
    monkeypatch.setattr(ex, "get_chronos3_signal_sync", lambda *args: None)
    from hermes_trader.agents import (
        expert_select, timesfm_signal, tirex_signal, tirex2_signal,
        timestral_signal,
    )
    monkeypatch.setattr(timesfm_signal, "get_timesfm_signal_sync", lambda *args: None)
    monkeypatch.setattr(tirex_signal, "get_tirex_signal_sync", lambda *args: None)
    monkeypatch.setattr(tirex2_signal, "get_tirex2_signal_sync", lambda *args: None)
    monkeypatch.setattr(timestral_signal, "get_timestral_signal_sync", lambda *args: None)
    monkeypatch.setattr(expert_select, "peek_expert_select", lambda *args: None)

    def gate(ctx, config, last_trade_time=None):
        assert getattr(ctx, "decision_signal_snapshot", None) is None
        return {
            "blocked": True, "block_reasons": ["downstream block"],
            "results": _complete_gate_results(
                confidence={"pass": False, "reason": "downstream block"}),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["blocked_by"] == ["downstream block"]
    assert len(chronos_reads) == 2
    assert "cached chronos failure" in result["chronos_error"]
    assert captured == {}
    assert "runner_rejected_shadow_accrual" not in result


def test_snapshot_attachment_failures_do_not_escape(monkeypatch):
    ex, _, _ = _exec_baseline(monkeypatch, {})
    for name in (
        "_attach_chronos_to_result", "_attach_chronos3_to_result",
        "_attach_tirex_to_result", "_attach_tirex2_to_result",
        "_attach_timestral_to_result", "_attach_expert_select_to_result",
    ):
        monkeypatch.setattr(ex, name, lambda *args, **kwargs: None)

    def broken_attachment(*args, **kwargs):
        raise RuntimeError("optional attachment failed")

    monkeypatch.setattr(ex, "_attach_timesfm_to_result", broken_attachment)
    snapshot = {key: None for key in (
        "chronos", "chronos3", "timesfm", "tirex", "tirex2",
        "timestral", "expert",
    )}
    # The helper must contain the attachment exception just as the legacy
    # per-signal wrappers do.
    ex._attach_result_signals({}, "BTC", "long", {}, snapshot)


@pytest.mark.parametrize("status", [[], {}, 1, None])
def test_authoritative_accrual_rejects_malformed_status(monkeypatch, status):
    ex, _, _ = _exec_baseline(monkeypatch, {})
    record = {
        "status": status, "gate_evaluated": False,
        "gate_results": {}, "blocked_by": [], "mode": "SHADOW",
    }
    result = ex._authoritative_runner_shadow_accrual(
        record, {"id": "a1"}, RUNNER_REASON, False)
    assert result["status"] == "error"
    assert result["analysis_id"] == "a1"
    assert result["runner_reason"] == RUNNER_REASON
    assert "invalid_status" in result["error"]


@pytest.mark.parametrize("status", ["pre_gate_blocked", "incomplete"])
def test_authoritative_accrual_rejects_non_verdict_with_evaluation(monkeypatch, status):
    ex, _, _ = _exec_baseline(monkeypatch, {})
    record = {
        "status": status, "gate_evaluated": True,
        "gate_results": _complete_gate_results(), "blocked_by": [],
        "mode": "SHADOW",
    }
    result = ex._authoritative_runner_shadow_accrual(
        record, {"id": "a1"}, RUNNER_REASON, False)
    assert result["status"] == "error"
    assert result["gate_evaluated"] is False
    assert "non_verdict_status_with_gate_evaluation" in result["error"]


def test_decision_snapshot_reuses_shared_profile_file(monkeypatch):
    ex, _, _ = _exec_baseline(monkeypatch, {})
    profile = {
        "model": "shared-model",
        "entry_min_confidence": 0.65,
        "trap_veto": {"mode": "live", "threshold": 0.4},
    }
    file_reads = []
    model_reads = []

    def read_profile(filename):
        file_reads.append(filename)
        return profile

    def read_profile_for_model(model):
        model_reads.append(model)
        return profile

    monkeypatch.setattr(ex, "read_model_profile", read_profile)
    monkeypatch.setattr(ex, "read_model_profile_for_model", read_profile_for_model)
    config = {
        "decision_voice_gate": {"enabled": True},
        "llm": {"decision_voice": {
            "model_profile": "shared-file",
            "trap_veto": {"mode": "shadow", "threshold": 0.5},
        }},
    }
    analysis = _analysis(
        primary_model="shared-model",
        duelist_at_entry={"model": "shared-model"},
    )
    snapshot = ex._resolve_decision_snapshot(analysis, config)

    assert file_reads == ["shared-file"]
    assert model_reads == []
    assert snapshot["primary_profile"] == profile
    assert snapshot["duelist_profile"] == profile
    assert snapshot["decision_voice_slot"]["trap_veto"] == {
        "mode": "shadow", "threshold": 0.5,
    }
    assert "model_profile" not in snapshot["decision_voice_slot"]


def test_structural_override_reuses_primary_profile_for_later_snapshot(monkeypatch):
    """The early LONG floor and later snapshot share one primary profile read."""
    from hermes_trader.agents import shadow_signals

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["whale_force_execute"] = True
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    # Keep this test on the outer runner-result path; snapshot resolution is
    # still exercised, but no nested probe is needed.
    monkeypatch.setattr(
        ex, "_runner_shadow_accrual_enabled", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals",
        lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""),
    )
    profile = {
        "entry_min_confidence": 0.65,
        "entry_min_short_confidence": 0.55,
    }
    profile_reads = []

    def read_profile_for_model(model):
        profile_reads.append(model)
        return profile

    monkeypatch.setattr(ex, "read_model_profile_for_model", read_profile_for_model)
    real_resolve = ex._resolve_decision_snapshot
    snapshots = []
    resolve_kwargs = []

    def resolve(analysis, config, **kwargs):
        resolve_kwargs.append(kwargs)
        snapshot = real_resolve(analysis, config, **kwargs)
        snapshots.append(snapshot)
        return snapshot

    monkeypatch.setattr(ex, "_resolve_decision_snapshot", resolve)
    result = ex.maybe_execute(_analysis(
        verdict="PASS", side="long", confidence=0.50,
        whale_signal=True, primary_model="seat-model",
    ))

    assert result["reason"] == RUNNER_REASON
    assert profile_reads == ["seat-model"]
    assert len(snapshots) == 1
    assert resolve_kwargs[0]["cached_primary_profile"] is profile
    # The override changes side to LONG; the later full snapshot must use the
    # LONG profile bar, not the SHORT bar or a second live profile read.
    assert snapshots[0]["confidence_floor"] == 0.65
    assert captured == {}


def test_nested_snapshot_validator_rejects_incomplete_handoffs():
    from hermes_trader.agents.risk_gates import _validate_decision_profile_snapshot

    base = {
        "primary_profile": {}, "duelist_profile": {},
        "confidence_floor": 0.8,
    }
    assert _validate_decision_profile_snapshot({**base, "config": {}}) == (
        "decision_profile_snapshot_config_invalid")
    assert _validate_decision_profile_snapshot({
        **base,
        "config": {"decision_voice_gate": {"enabled": True}},
        "decision_voice_slot": None,
    }) == "decision_profile_snapshot_decision_voice_slot_invalid"
    assert _validate_decision_profile_snapshot({
        **base,
        "config": {"decision_voice_gate": {"enabled": True}},
        "decision_voice_slot": {"model": "dv"},
    }) is None


@pytest.mark.parametrize("floor", [
    -1.0, 1.0001, 10**400, float("nan"), float("inf"), True, "0.8",
])
def test_nested_snapshot_validator_rejects_invalid_confidence_floor(floor):
    from hermes_trader.agents.risk_gates import _validate_decision_profile_snapshot
    snapshot = {
        "config": {"mode": "shadow"}, "primary_profile": {},
        "duelist_profile": {}, "confidence_floor": floor,
    }
    assert _validate_decision_profile_snapshot(snapshot) == (
        "decision_profile_snapshot_confidence_floor_invalid")


@pytest.mark.parametrize("floor", [0.0, 0.65, 1.0])
def test_nested_snapshot_validator_accepts_valid_confidence_floor(floor):
    from hermes_trader.agents.risk_gates import _validate_decision_profile_snapshot
    snapshot = {
        "config": {"mode": "shadow"}, "primary_profile": {},
        "duelist_profile": {}, "confidence_floor": floor,
    }
    assert _validate_decision_profile_snapshot(snapshot) is None


def test_nested_snapshot_validator_rejects_underflow_sentinel():
    from hermes_trader.agents.config_store import JsonUnderflowFloat
    from hermes_trader.agents.risk_gates import _validate_decision_profile_snapshot
    snapshot = {
        "config": {"mode": "shadow"}, "primary_profile": {},
        "duelist_profile": {},
        "confidence_floor": JsonUnderflowFloat("1e-999"),
    }
    assert _validate_decision_profile_snapshot(snapshot) == (
        "decision_profile_snapshot_confidence_floor_invalid")


@pytest.mark.parametrize("raw", [False, True, float("nan"), 10**400])
def test_resolver_malformed_confidence_floor_cannot_bypass_nested_gate(
        monkeypatch, raw):
    from hermes_trader.agents import executor, hyperfeed, market_regime, risk_gates

    monkeypatch.setattr(risk_gates, "_preflight_snapshot_market", lambda *args: None)
    monkeypatch.setattr(market_regime, "detect_regime", lambda coin: "neutral")
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr(market_regime, "classify_asset", lambda coin: "crypto")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {})
    analysis = {
        "side": "long", "primary_model": "seat", "duelist_at_entry": {},
    }
    snapshot = executor._resolve_decision_snapshot(
        analysis, {"mode": "shadow", "min_ai_confidence": raw},
        cached_primary_profile={})
    assert snapshot["confidence_floor"] == 0.8
    ctx = _snapshot_state_ctx({}, confidence=0.70)
    ctx.decision_profile_snapshot = snapshot
    ctx.decision_signal_snapshot = {}
    result = risk_gates.eval_all_gates(ctx, snapshot["config"])
    assert result["results"]["confidence"]["pass"] is False
    assert result["blocked"] is True


def test_resolver_numeric_zero_confidence_floor_preserves_gate_off(monkeypatch):
    from hermes_trader.agents import executor, hyperfeed, market_regime, risk_gates

    monkeypatch.setattr(risk_gates, "_preflight_snapshot_market", lambda *args: None)
    monkeypatch.setattr(market_regime, "detect_regime", lambda coin: "neutral")
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr(market_regime, "classify_asset", lambda coin: "crypto")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {})
    analysis = {
        "side": "long", "primary_model": "seat", "duelist_at_entry": {},
    }
    snapshot = executor._resolve_decision_snapshot(
        analysis, {"mode": "shadow", "min_ai_confidence": 0.0},
        cached_primary_profile={})
    assert snapshot["confidence_floor"] == 0.0
    ctx = _snapshot_state_ctx({}, confidence=0.70)
    ctx.decision_profile_snapshot = snapshot
    ctx.decision_signal_snapshot = {}
    result = risk_gates.eval_all_gates(ctx, snapshot["config"])
    assert result["results"]["confidence"]["pass"] is True


def test_underflow_config_cannot_disable_nested_confidence_gate(
        tmp_path, monkeypatch):
    from hermes_trader.agents import (
        config_store, executor, hyperfeed, market_regime, risk_gates,
    )

    config_path = tmp_path / "agent.json"
    config_path.write_text('{"mode":"shadow","min_ai_confidence":1e-999}')
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    config = config_store.read_agent_config()
    assert isinstance(config["min_ai_confidence"], config_store.JsonUnderflowFloat)
    snapshot = executor._resolve_decision_snapshot(
        {"side": "long", "primary_model": "seat", "duelist_at_entry": {}},
        config, cached_primary_profile={})
    assert snapshot["confidence_floor"] == 0.8

    monkeypatch.setattr(risk_gates, "_preflight_snapshot_market", lambda *args: None)
    monkeypatch.setattr(market_regime, "detect_regime", lambda coin: "neutral")
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr(market_regime, "classify_asset", lambda coin: "crypto")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {})
    ctx = _snapshot_state_ctx({}, confidence=0.70)
    ctx.decision_profile_snapshot = snapshot
    ctx.decision_signal_snapshot = {}
    result = risk_gates.eval_all_gates(ctx, snapshot["config"])
    assert result["results"]["confidence"]["pass"] is False
    assert result["blocked"] is True


def test_config_write_read_underflow_cannot_disable_nested_confidence_gate(
        tmp_path, monkeypatch):
    from hermes_trader.agents import (
        config_store, executor, hyperfeed, market_regime, risk_gates,
    )

    config_path = tmp_path / "agent.json"
    raw = json.loads(
        '{"mode":"shadow","min_ai_confidence":1e-999}',
        parse_float=config_store.parse_json_float,
    )
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    config_store.write_agent_config(raw)
    config = config_store.read_agent_config()
    snapshot = executor._resolve_decision_snapshot(
        {"side": "long", "primary_model": "seat", "duelist_at_entry": {}},
        config, cached_primary_profile={})
    assert snapshot["confidence_floor"] == 0.8

    monkeypatch.setattr(risk_gates, "_preflight_snapshot_market", lambda *args: None)
    monkeypatch.setattr(market_regime, "detect_regime", lambda coin: "neutral")
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr(market_regime, "classify_asset", lambda coin: "crypto")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {})
    ctx = _snapshot_state_ctx({}, confidence=0.70)
    ctx.decision_profile_snapshot = snapshot
    ctx.decision_signal_snapshot = {}
    result = risk_gates.eval_all_gates(ctx, snapshot["config"])
    assert result["results"]["confidence"]["pass"] is False
    assert result["blocked"] is True


def test_config_write_read_aligned_underflow_rejects_nested_eval(tmp_path, monkeypatch):
    from hermes_trader.agents import config_store

    raw = json.loads(
        '{"mode":"shadow","min_ai_confidence":0.8,'
        '"aligned_min_conf":1e-999}',
        parse_float=config_store.parse_json_float,
    )
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(tmp_path / "agent.json"))
    config_store.write_agent_config(raw)
    config = config_store.read_agent_config()
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.70)
    with pytest.raises(ValueError, match="aligned_min_conf_invalid"):
        _run_snapshot_eval_without_state_preparation(
            monkeypatch, ctx, config, regime="up", floor=0.80)


@pytest.mark.parametrize("floor", [-1.0, 10**400])
def test_nested_gate_rejects_invalid_confidence_floor_before_evaluation(
        monkeypatch, floor):
    ctx = _snapshot_state_ctx(
        {"long": {"btc24_max_pct": -3.0}}, confidence=0.70)
    with pytest.raises(ValueError, match="confidence_floor_invalid"):
        _run_snapshot_eval_without_state_preparation(
            monkeypatch, ctx, {"mode": "shadow"}, floor=floor)


def test_nested_gate_rejects_missing_signal_snapshot():
    from hermes_trader.agents import risk_gates

    ctx = risk_gates.GateContext(
        confidence=0.70, current_positions=[], trade_notional_usd=100.0,
        daily_pnl=0.0, market_volume_24h_usd=1_000_000.0, coin="BTC",
        trade_side="long", has_binary_news_risk=False, equity=1000.0,
        total_open_notional=0.0,
    )
    ctx.require_config_snapshot = True
    ctx.decision_profile_snapshot = {
        "config": {"mode": "shadow"}, "primary_profile": {},
        "duelist_profile": {}, "confidence_floor": 0.8,
    }
    with pytest.raises(ValueError, match="decision signal snapshot"):
        risk_gates.eval_all_gates(ctx, ctx.decision_profile_snapshot["config"])


def test_lazy_signal_cache_reads_once_and_caches_errors(monkeypatch):
    ex, _, _ = _exec_baseline(monkeypatch, {})
    snapshot = {}
    reads = []

    def fail(coin, side):
        reads.append((coin, side))
        raise RuntimeError("signal boom")

    value, error = ex._decision_signal_read(
        snapshot, "chronos", fail, "BTC", "long", allow_read=True)
    assert value is None
    assert "signal boom" in error
    assert snapshot["chronos"] is None
    assert "signal boom" in snapshot["_chronos_error"]
    assert ex._decision_signal_read(
        snapshot, "chronos", fail, "BTC", "long", allow_read=True
    ) == (None, error)
    assert len(reads) == 1

    # A read-only cache miss is not a completed read and must not become a
    # permanent error sentinel which blocks the outer lazy attachment.
    miss = {}
    assert ex._decision_signal_read(
        miss, "timesfm", fail, "BTC", "long", allow_read=False
    ) == (None, "not_cached_in_decision")
    assert miss == {}


def _fixture_signal(value):
    return SimpleNamespace(
        median_pct=value, spread_pct=10.0,
        q10_path_pct=[value - 1.0] * 6,
        q90_path_pct=[value + 1.0] * 6,
        error=None, selected_model="fixture",
    )


def test_outer_probe_cache_only_signals_are_value_equivalent_with_gate_and_attachments(monkeypatch):
    """Warm decision caches are reused without nested compute or aliasing."""
    from hermes_trader.agents import (
        chronos3_signal, chronos_signal, expert_select, risk_gates, shadow_signals,
        timesfm_signal, tirex_signal, tirex2_signal, timestral_signal,
    )

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    for key in (
        "chronos_signal", "chronos3_signal", "timesfm_signal", "tirex_signal",
        "tirex2_signal", "timestral_signal", "expert_select",
    ):
        overrides[key] = {"enabled": True}
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals",
        lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""),
    )
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    forbidden = _forbidden_spies(monkeypatch, ex)

    keys = ("chronos", "chronos3", "timesfm", "tirex", "tirex2",
            "timestral", "expert")
    counts = {key: 0 for key in keys}
    signals = {}

    def getter(key, value):
        def read(coin, side=None):
            counts[key] += 1
            sig = _fixture_signal(value)
            signals[key] = sig
            return sig
        return read

    values = {
        "chronos": 1.0, "chronos3": 2.0, "timesfm": 3.0,
        "tirex": 4.0, "tirex2": 7.0, "timestral": 5.0, "expert": 6.0,
    }
    signals = {key: _fixture_signal(value) for key, value in values.items()}
    getters = {key: getter(key, value) for key, value in values.items()}
    monkeypatch.setattr(ex, "get_chronos_signal_sync", getters["chronos"])
    monkeypatch.setattr(chronos_signal, "get_chronos_signal_sync", getters["chronos"])
    monkeypatch.setattr(ex, "get_chronos3_signal_sync", getters["chronos3"])
    monkeypatch.setattr(timesfm_signal, "get_timesfm_signal_sync", getters["timesfm"])
    monkeypatch.setattr(tirex_signal, "get_tirex_signal_sync", getters["tirex"])
    monkeypatch.setattr(tirex2_signal, "get_tirex2_signal_sync", getters["tirex2"])
    monkeypatch.setattr(timestral_signal, "get_timestral_signal_sync", getters["timestral"])
    monkeypatch.setattr(expert_select, "peek_expert_select", getters["expert"])
    modules = {
        "chronos": chronos_signal, "chronos3": chronos3_signal,
        "timesfm": timesfm_signal, "tirex": tirex_signal,
        "tirex2": tirex2_signal, "timestral": timestral_signal,
        "expert": expert_select,
    }
    for key, module in modules.items():
        monkeypatch.setattr(module, "_cache", {
            "BTC": {"signal": signals[key], "ts": time.time()},
        })

    counts_at_gate = {}

    def gate(ctx, config, last_trade_time=None):
        snapshot = ctx.decision_signal_snapshot
        assert ctx.chronos_median_pct == 1.0
        assert ctx.chronos3_median_pct == 2.0
        assert ctx.timesfm_median_pct == 3.0
        assert ctx.timestral_q10_path_pct == [4.0] * 6
        for key in keys:
            assert snapshot[key] == signals[key]
            assert snapshot[key] is not signals[key]

        # Exercise the real state-quality reader with the same nested handoff.
        quality = risk_gates.inject_state_quality(
            {
                "_decision_signal_snapshot": snapshot,
                "_require_decision_signal_snapshot": True,
            }, "BTC", "long", config)
        assert quality["expert_spread_pct"] == 10.0
        assert quality["tirex_median_pct"] == 4.0
        assert snapshot["expert"] == signals["expert"]
        assert snapshot["expert"] is not signals["expert"]
        counts_at_gate.update(counts)
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    expected = {key: 0 for key in keys}
    assert counts_at_gate == expected
    assert counts == counts_at_gate  # outer attachments add no reads
    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert result["chronos_median_pct"] == 1.0
    assert result["timesfm_median_pct"] == 3.0
    assert result["expert_selected_model"] == "fixture"
    assert result["runner_rejected_shadow_accrual"]["status"] == "gate_pass"
    assert forbidden == []
    assert captured == {}


def test_outer_probe_cold_cache_is_honest_and_not_retried(monkeypatch):
    """An enabled cold cache cannot become a no-opinion gate pass."""
    from hermes_trader.agents import (
        chronos_signal, expert_select, shadow_signals, timesfm_signal,
        tirex_signal, tirex2_signal, timestral_signal,
    )

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    for key in (
        "chronos_signal", "chronos3_signal", "timesfm_signal", "tirex_signal",
        "tirex2_signal", "timestral_signal", "expert_select",
    ):
        overrides[key] = {"enabled": True}
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    monkeypatch.setattr(chronos_signal, "_cache", {})
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals",
        lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""),
    )
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    forbidden = _forbidden_spies(monkeypatch, ex)

    counts = {key: 0 for key in (
        "chronos", "chronos3", "timesfm", "tirex", "tirex2",
        "timestral", "expert",
    )}

    def failing_chronos(coin, side):
        counts["chronos"] += 1
        raise RuntimeError("chronos boom")

    def quiet(key):
        def read(coin, side=None):
            counts[key] += 1
            return _fixture_signal(1.0)
        return read

    monkeypatch.setattr(ex, "get_chronos_signal_sync", failing_chronos)
    monkeypatch.setattr(chronos_signal, "get_chronos_signal_sync", failing_chronos)
    monkeypatch.setattr(ex, "get_chronos3_signal_sync", quiet("chronos3"))
    monkeypatch.setattr(timesfm_signal, "get_timesfm_signal_sync", quiet("timesfm"))
    monkeypatch.setattr(tirex_signal, "get_tirex_signal_sync", quiet("tirex"))
    monkeypatch.setattr(tirex2_signal, "get_tirex2_signal_sync", quiet("tirex2"))
    monkeypatch.setattr(timestral_signal, "get_timestral_signal_sync", quiet("timestral"))
    monkeypatch.setattr(expert_select, "peek_expert_select", quiet("expert"))
    gate_calls = []
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: gate_calls.append(args) or {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        },
    )

    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert all(counts[key] == 0 for key in counts)
    assert gate_calls == []
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "not_cached_in_decision" in record["error"]
    assert "not_cached_in_decision" in result["chronos_error"]
    assert forbidden == []
    assert captured == {}


def test_outer_probe_real_threaded_cold_signal_never_writes(monkeypatch):
    """A real Chronos worker cannot be started by the nested probe."""
    from hermes_trader.agents import chronos_signal, shadow_signals
    from hermes_trader.client import candlestore, hl_client

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["chronos_signal"] = {
        "enabled": True, "cache_ttl_seconds": 300, "timeout_seconds": 5,
        "context_length": 2, "forecast_horizon": 2,
    }
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals",
        lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""),
    )
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    forbidden = _forbidden_spies(monkeypatch, ex)

    monkeypatch.setattr(
        chronos_signal, "_get_chronos_config",
        lambda: overrides["chronos_signal"])
    monkeypatch.setattr(chronos_signal, "_cache", {})
    monkeypatch.setattr(
        chronos_signal, "_forecast_from_candles",
        lambda coin, side, candles, cfg: chronos_signal.ChronosSignal(
            coin=coin, side=side, context_last=1.0, median=1.0,
            q_low=0.9, q_high=1.1, median_pct=0.0, spread_pct=20.0,
            horizon=2, model_id="stub", inference_ms=0,
        ))
    monkeypatch.setattr(hl_client, "_CANDLE_WINDOWS", {})
    account_http = hl_client._http_post

    def http(path, payload, **kwargs):
        if payload.get("type") == "candleSnapshot":
            return [{
                "t": 1_700_000_000_000, "o": 1.0, "h": 1.1,
                "l": 0.9, "c": 1.0, "v": 10.0,
            }]
        return account_http(path, payload)

    monkeypatch.setattr(hl_client, "_http_post", http)
    harvested = []
    monkeypatch.setattr(
        candlestore, "harvest",
        lambda coin, interval, candles: harvested.append((coin, interval)))

    real_get = ex.get_chronos_signal_sync
    getter_calls = []

    def counted_real_get(coin, side):
        getter_calls.append((coin, side))
        return real_get(coin, side)

    monkeypatch.setattr(ex, "get_chronos_signal_sync", counted_real_get)
    gate_calls = []
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: gate_calls.append(args) or {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        },
    )

    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert getter_calls == []
    assert gate_calls == []
    assert harvested == []
    assert hl_client._CANDLE_WINDOWS == {}
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "not_cached_in_decision" in record["error"]
    assert forbidden == []
    assert captured == {}


def test_outer_state_quality_cold_cache_is_honest(monkeypatch):
    """State-quality cache misses use the same honest nested boundary."""
    from hermes_trader.agents import (
        chronos_signal, expert_select, risk_gates, shadow_signals,
        timesfm_signal, tirex_signal, tirex2_signal, timestral_signal,
    )

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["expert_select"] = {"enabled": True, "cache_ttl_seconds": 300}
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    monkeypatch.setattr(expert_select, "_cache", {})
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals",
        lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""),
    )
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    forbidden = _forbidden_spies(monkeypatch, ex)

    counts = {key: 0 for key in (
        "chronos", "chronos3", "timesfm", "tirex", "tirex2",
        "timestral", "expert",
    )}

    def quiet(key):
        def read(coin, side=None):
            counts[key] += 1
            return _fixture_signal(1.0)
        return read

    def failing_expert(coin):
        counts["expert"] += 1
        raise RuntimeError("expert boom")

    monkeypatch.setattr(ex, "get_chronos_signal_sync", quiet("chronos"))
    monkeypatch.setattr(chronos_signal, "get_chronos_signal_sync", quiet("chronos"))
    monkeypatch.setattr(ex, "get_chronos3_signal_sync", quiet("chronos3"))
    monkeypatch.setattr(timesfm_signal, "get_timesfm_signal_sync", quiet("timesfm"))
    monkeypatch.setattr(tirex_signal, "get_tirex_signal_sync", quiet("tirex"))
    monkeypatch.setattr(tirex2_signal, "get_tirex2_signal_sync", quiet("tirex2"))
    monkeypatch.setattr(timestral_signal, "get_timestral_signal_sync", quiet("timestral"))
    monkeypatch.setattr(expert_select, "peek_expert_select", failing_expert)

    def gate(ctx, config, last_trade_time=None):
        risk_gates.inject_state_quality(
            {
                "_decision_signal_snapshot": ctx.decision_signal_snapshot,
                "_require_decision_signal_snapshot": True,
            }, "BTC", "long", config)
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert all(counts[key] == 0 for key in counts)
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "not_cached_in_decision" in record["error"]
    assert "not_cached_in_decision" in result["expert_error"]
    assert forbidden == []
    assert captured == {}


def test_nested_candle_scope_is_snapshot_only_without_writes(monkeypatch):
    """Fresh cached bars hit; cold/stale/short windows fail without I/O."""
    from hermes_trader.client import candlestore, hl_client
    from hermes_trader.models.types import Candle

    now = time.time()
    bar = Candle(t=1_700_000_000_000, o=1.0, h=1.1, l=0.9, c=1.0, v=10.0)
    windows = {"PROBE|5m": (now, [bar])}
    monkeypatch.setattr(hl_client, "_CANDLE_WINDOWS", windows)
    http_calls = []

    def http(path, payload, **kwargs):
        http_calls.append((path, payload))
        return [{
            "t": 1_700_000_000_000, "o": 1.0, "h": 1.1,
            "l": 0.9, "c": 1.0, "v": 10.0,
        }]

    monkeypatch.setattr(
        hl_client, "_http_post", http)
    harvested = []
    monkeypatch.setattr(
        candlestore, "harvest",
        lambda coin, interval, candles: harvested.append((coin, interval)))

    with hl_client._read_only_candle_scope():
        assert hl_client.fetch_hl_candles(
            "PROBE", interval="5m", count=1) == [bar]
        with pytest.raises(hl_client.SnapshotOnlyMarketError, match="missing"):
            hl_client.fetch_hl_candles("COLD", interval="5m", count=1)
        with pytest.raises(hl_client.SnapshotOnlyMarketError, match="incomplete"):
            hl_client.fetch_hl_candles("PROBE", interval="5m", count=2)
    assert http_calls == []
    assert harvested == []
    assert hl_client._CANDLE_WINDOWS is windows

    windows["STALE|5m"] = (now - 31.0, [bar])
    with hl_client._read_only_candle_scope():
        with pytest.raises(hl_client.SnapshotOnlyMarketError, match="stale"):
            hl_client.fetch_hl_candles("STALE", interval="5m", count=1)
    assert http_calls == []
    assert harvested == []

    hl_client.fetch_hl_candles("LIVE", interval="5m", count=1)
    assert len(http_calls) == 1
    assert harvested == [("LIVE", "5m")]
    assert "LIVE|5m" in hl_client._CANDLE_WINDOWS


def test_account_snapshot_scope_prevents_aggregation(monkeypatch):
    from hermes_trader.client import hl_client

    state = {"equity": 1000.0, "available": 500.0, "asset_positions": []}
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("account aggregation escaped snapshot scope")

    monkeypatch.setattr(hl_client, "_http_post", forbidden)
    with hl_client._read_only_candle_scope(account_state=state):
        result = hl_client.fetch_account_state("user", include_hip3=True)
        assert result == state
        assert result is not state
    assert calls == []


@pytest.mark.parametrize("cached", [None, []], ids=("missing", "empty"))
def test_account_capture_never_refreshes_dex_metadata(monkeypatch, cached):
    from hermes_trader.client import hl_client, universe

    requests = []
    saves = []

    def account_http(path, payload, **kwargs):
        requests.append(payload.get("type"))
        if payload.get("type") == "clearinghouseState":
            return {"marginSummary": {
                "accountValue": "1000", "totalNtlPos": "0",
                "totalMarginUsed": "0",
            }, "assetPositions": []}
        if payload.get("type") == "spotClearinghouseState":
            return {"balances": []}
        raise AssertionError("fresh universe metadata read during account capture")

    monkeypatch.setattr(hl_client, "_http_post", account_http)
    monkeypatch.setattr(universe, "_http_post", account_http)
    monkeypatch.setattr(universe, "_load_json_cached", lambda *args: cached)
    monkeypatch.setattr(
        universe, "_save_json_cached",
        lambda *args: saves.append(args))

    with hl_client._decision_account_capture_scope():
        with pytest.raises(hl_client.SnapshotOnlyMarketError,
                           match="dex metadata snapshot"):
            hl_client.fetch_account_state("user", include_hip3=True)

    assert requests == ["clearinghouseState", "spotClearinghouseState"]
    assert saves == []


def test_outer_probe_uses_snapshot_after_live_mutation(monkeypatch):
    """The nested admission cannot re-read mutated live seat state."""
    import copy
    from hermes_trader.agents import shadow_signals

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["shadow_signals"] = {"enabled": True}
    ex, captured, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    live_config = copy.deepcopy(cfg)
    live_profile = {
        "gate_bars": {"runner_entry_gate": {"min_confidence": 0.61}},
        "entry_min_confidence": 0.62,
    }
    config_reads = []
    profile_reads = []

    def config_read():
        config_reads.append(True)
        return copy.deepcopy(live_config)

    def profile_read(name):
        profile_reads.append(name)
        return copy.deepcopy(live_profile)

    monkeypatch.setattr(ex, "read_agent_config", config_read)
    monkeypatch.setattr(ex, "read_model_profile_for_model", profile_read)

    def runner(*args):
        # These mutations happen after the outer snapshot was resolved.
        live_config["runner_entry_gate"]["min_confidence"] = 0.99
        live_profile["gate_bars"]["runner_entry_gate"]["min_confidence"] = 0.99
        live_profile["entry_min_confidence"] = 0.99
        return RUNNER_REASON

    monkeypatch.setattr(ex, "_runner_entry_block_reason", runner)
    shadow_calls = []
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args: shadow_calls.append("run"))
    monkeypatch.setattr(
        shadow_signals, "enforce_signals",
        lambda *args, **kwargs: shadow_calls.append("enforce") or SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    cooldown_reads = []
    floor_reads = []
    monkeypatch.setattr(
        ex.memory, "loss_cooldown_remaining_min",
        lambda coin: cooldown_reads.append(coin) or 0.0)
    monkeypatch.setattr(
        ex.memory, "cooldown_floor_ts_by_coin",
        lambda: floor_reads.append(True) or {})
    forbidden = _forbidden_spies(monkeypatch, ex)
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        seen["config"] = config
        seen["snapshot"] = ctx.decision_profile_snapshot
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis(
        primary_model="seat", duelist_at_entry={"model": "duelist"}))

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert result["runner_rejected_shadow_accrual"]["status"] == "gate_pass"
    assert seen["config"]["runner_entry_gate"]["min_confidence"] == 0.61
    assert seen["snapshot"]["primary_profile"]["gate_bars"][
        "runner_entry_gate"]["min_confidence"] == 0.61
    assert len(config_reads) == 1
    assert len(profile_reads) == 2
    assert cooldown_reads == ["BTC"]
    assert len(floor_reads) == 1
    assert shadow_calls.count("run") == 0
    assert shadow_calls.count("enforce") == 1
    assert forbidden == []
    assert captured == {}


def test_runner_pass_does_not_apply_probe_profile_snapshot(monkeypatch):
    """A probe-only config handoff must not rewrite an ordinary admission."""
    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    ex, captured, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    monkeypatch.setattr(ex, "_runner_entry_block_reason", lambda *args: "")
    nested_snapshot = {
        "config": {"mode": "SHADOW", "probe_only": True},
        "primary_profile": {},
        "duelist_profile": {},
        "confidence_floor": 0.65,
    }
    monkeypatch.setattr(
        ex, "_resolve_decision_snapshot",
        lambda *args, **kwargs: nested_snapshot)
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        seen["config"] = config
        seen["profile"] = getattr(ctx, "decision_profile_snapshot", None)
        return {
            "blocked": True, "block_reasons": ["ordinary downstream block"],
            "results": _complete_gate_results(
                confidence={"pass": False, "reason": "ordinary downstream block"}),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis(primary_model="seat"))

    assert result["executed"] is False
    assert "runner_rejected_shadow_accrual" not in result
    assert seen["config"]["mode"] == "LIVE"
    assert "probe_only" not in seen["config"]
    assert seen["profile"] is None
    assert captured == {}


def test_outer_probe_uses_cached_band_candles_without_fetch_or_writes(monkeypatch):
    """A fresh cached band window is reused; no HTTP or store write occurs."""
    from hermes_trader.agents import shadow_signals
    from hermes_trader.agents.risk_gates import band_counter_breach_gate
    from hermes_trader.client import candlestore, hl_client
    from hermes_trader.models.types import Candle

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["band_counter_breach_gate"] = {"enabled": True}
    overrides["band_snapback"] = {
        "enabled": True, "interval": "1h", "band_span": 2,
        "drift_ref_span": 2, "max_drift_pct": 1.5,
    }
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    now = time.time()
    candles = [
        Candle(
            t=1_700_000_000_000 + i * 3_600_000,
            o=1.0 + i * 0.01, h=1.02 + i * 0.01,
            l=0.99 + i * 0.01, c=1.0 + i * 0.01, v=10.0,
        ) for i in range(32)
    ]
    windows = {"BTC|1h": (now, candles)}
    monkeypatch.setattr(hl_client, "_CANDLE_WINDOWS", windows)
    http_calls = []

    def http(path, payload, **kwargs):
        http_calls.append((path, payload))
        raise AssertionError("nested probe attempted a candle HTTP fetch")

    monkeypatch.setattr(hl_client, "_http_post", http)
    harvested = []
    monkeypatch.setattr(
        candlestore, "harvest",
        lambda coin, interval, candles: harvested.append((coin, interval)))
    forbidden = _forbidden_spies(monkeypatch, ex)

    def gate(ctx, config, last_trade_time=None):
        band_counter_breach_gate(
            ctx, config.get("band_counter_breach_gate") or {})
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "gate_pass"
    assert record["gate_evaluated"] is True
    assert "error" not in record
    assert http_calls == []
    assert harvested == []
    assert hl_client._CANDLE_WINDOWS is windows
    assert forbidden == []
    assert captured == {}


def test_outer_band_config_read_exception_is_accrual_error(monkeypatch):
    """A band config read exception becomes an honest accrual error."""
    from hermes_trader.agents import risk_gates, shadow_signals

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["band_counter_breach_gate"] = {"enabled": True}
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    forbidden = _forbidden_spies(monkeypatch, ex)

    def failed_band(ctx, gate_cfg):
        assert getattr(ctx, "require_config_snapshot", False)
        raise RuntimeError("band config read failed")

    monkeypatch.setattr(risk_gates, "band_counter_breach_gate", failed_band)

    def gate(ctx, config, last_trade_time=None):
        risk_gates.band_counter_breach_gate(
            ctx, config.get("band_counter_breach_gate") or {})
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "band config read failed" in record["error"]
    assert forbidden == []
    assert captured == {}


def test_outer_band_absent_snapback_is_no_opinion(monkeypatch):
    """An absent optional band trigger remains the legacy no-opinion path."""
    from hermes_trader.agents import shadow_signals
    from hermes_trader.agents.risk_gates import band_counter_breach_gate

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["band_counter_breach_gate"] = {"enabled": True}
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    forbidden = _forbidden_spies(monkeypatch, ex)

    def gate(ctx, config, last_trade_time=None):
        # Use the real band gate with the nested snapshot context.  The resolved
        # config deliberately has no band_snapback block.
        band_counter_breach_gate(
            ctx, config.get("band_counter_breach_gate") or {})
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "gate_pass"
    assert record["gate_evaluated"] is True
    assert "error" not in record
    assert forbidden == []
    assert captured == {}


def test_outer_band_invalid_present_snapback_is_accrual_error(monkeypatch):
    """A malformed present band handoff is an honest probe error."""
    from hermes_trader.agents import shadow_signals
    from hermes_trader.agents.risk_gates import band_counter_breach_gate

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["band_counter_breach_gate"] = {"enabled": True}
    overrides["band_snapback"] = "malformed"
    ex, captured, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    forbidden = _forbidden_spies(monkeypatch, ex)

    def gate(ctx, config, last_trade_time=None):
        band_counter_breach_gate(
            ctx, config.get("band_counter_breach_gate") or {})
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "band_snapback snapshot is not an object" in record["error"]
    assert forbidden == []
    assert captured == {}


@pytest.mark.parametrize("gate_output, expected", [
    ({"blocked": False, "block_reasons": [], "results": {}},
     "incomplete_gate_result_map"),
    ({"blocked": "no", "block_reasons": [], "results": _complete_gate_results()},
     "gate_blocked_not_boolean"),
    ({"blocked": True, "block_reasons": [], "results": _complete_gate_results()},
     "gate_blocked_disagrees_with_results"),
    ({"blocked": False, "block_reasons": ["unexpected"], "results": _complete_gate_results()},
     "gate_block_reasons_disagree_with_results"),
])
def test_gate_output_validation_rejects_contradictory_shapes(gate_output, expected):
    from hermes_trader.agents.executor import _runner_gate_output_error

    assert _runner_gate_output_error(gate_output) == expected


def test_authoritative_accrual_overwrites_outer_identity_fields(monkeypatch):
    ex, _, _ = _exec_baseline(monkeypatch, {})
    record = {
        "status": "gate_pass", "gate_evaluated": True,
        "gate_results": _complete_gate_results(), "blocked_by": [],
        "mode": "LIVE", "analysis_id": "probe-id", "runner_reason": "wrong",
        "rotation_retry": True,
    }
    result = ex._authoritative_runner_shadow_accrual(
        record, {"id": "outer-id"}, RUNNER_REASON, False)
    assert result["analysis_id"] == "outer-id"
    assert result["runner_reason"] == RUNNER_REASON
    assert result["rotation_retry"] is False
    assert result["mode"] == "SHADOW"


def test_incomplete_probe_map_is_not_a_complete_verdict(monkeypatch):
    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: {
            "blocked": False, "block_reasons": [], "results": {},
        },
    )
    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] in {"error", "incomplete"}
    assert record["gate_evaluated"] is False
    assert captured == {}


def _snapshot_state_ctx(clause, *, side="long", confidence=0.50,
                        primary_model="seat", **attrs):
    from hermes_trader.agents import risk_gates

    ctx = risk_gates.GateContext(
        confidence=confidence, current_positions=[], trade_notional_usd=100.0,
        daily_pnl=0.0, market_volume_24h_usd=50_000_000.0, coin="TEST",
        trade_side=side, has_binary_news_risk=False, equity=1000.0,
        total_open_notional=0.0, primary_model=primary_model,
        daily_move_pct=3.0, daily_mover_fired=False,
    )
    ctx.require_config_snapshot = True
    ctx.decision_profile_snapshot = {
        "primary_profile": {"state_admission": clause},
    }
    ctx.decision_signal_snapshot = {}
    for key, value in attrs.items():
        setattr(ctx, key, value)
    return ctx


def _call_snapshot_state(ctx, *, allow_shorts=True):
    from hermes_trader.agents import risk_gates

    original = {"pass": False, "reason": "original confidence block"}
    result = risk_gates._state_conf_admission(
        ctx, {"runner_entry_gate": {"allow_shorts": allow_shorts}},
        original, 0.65)
    return result, original


def _forbid_clause_reads(monkeypatch):
    from hermes_trader.agents import market_regime, risk_gates

    def forbidden(*args, **kwargs):
        raise AssertionError("inert clause attempted a snapshot read")

    monkeypatch.setattr(market_regime, "btc_tape_activity", forbidden)
    monkeypatch.setattr(market_regime, "btc_tape_history", forbidden)
    monkeypatch.setattr(risk_gates, "_decision_signal_read", forbidden)


@pytest.mark.parametrize("clause,side,attrs,allow_shorts", [
    ({}, "long", {}, True),
    ({"long": {"btc24_max_pct": -3.0}}, "short", {}, True),
    ({"short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0}},
     "short", {}, False),
    ({"long": {"btc24_max_pct": -3.0}}, "long",
     {"daily_mover_fired": True}, True),
    ({"short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
                "min_conf": 0.60}}, "short", {}, True),
    ({"short": {"btc24_min_pct": -3.0}}, "short", {}, True),
    ({"short": {"btc24_min_pct": "bad", "btc24_max_pct": 0.0}},
     "short", {}, True),
    ({"short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
                "min_conf": "bad"}}, "short", {}, True),
], ids=("empty", "missing-side", "shorts-disabled", "mover-long",
        "below-clause-floor", "missing-tape-key", "malformed-tape-key",
        "malformed-floor"))
def test_inert_state_clause_has_zero_snapshot_reads(
        monkeypatch, clause, side, attrs, allow_shorts):
    _forbid_clause_reads(monkeypatch)
    ctx = _snapshot_state_ctx(clause, side=side, **attrs)
    result, original = _call_snapshot_state(ctx, allow_shorts=allow_shorts)
    assert result is original


def test_no_primary_model_has_zero_state_clause_reads(monkeypatch):
    _forbid_clause_reads(monkeypatch)
    ctx = _snapshot_state_ctx(
        {"long": {"btc24_max_pct": -3.0}}, primary_model=None)
    result, original = _call_snapshot_state(ctx)
    assert result is original


def test_out_of_band_short_reads_no_history_or_quality(monkeypatch):
    from hermes_trader.agents import market_regime, risk_gates

    clause = {
        "shadow": False,
        "short": {
            "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
            "net6h_recovery_max_pct": 1.0,
            "tape_state": {"require_arm": True},
            "quality": {"max_expert_spread_pct": 2.0},
        },
    }
    tape_calls = []
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: tape_calls.append(True) or {"drift": 2.0, "net6h": 0.0})

    def forbidden(*args, **kwargs):
        raise AssertionError("unreachable downstream read")

    monkeypatch.setattr(market_regime, "btc_tape_history", forbidden)
    monkeypatch.setattr(risk_gates, "_decision_signal_read", forbidden)
    ctx = _snapshot_state_ctx(clause, side="short")
    result, original = _call_snapshot_state(ctx)
    assert result is original
    assert tape_calls == [True]


def test_recovery_refusal_reads_history_but_not_quality(monkeypatch):
    from hermes_trader.agents import market_regime, risk_gates

    clause = {
        "shadow": False,
        "short": {
            "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
            "net6h_recovery_max_pct": 1.0,
            "tape_state": {"require_arm": False},
            "quality": {"max_expert_spread_pct": 2.0},
        },
    }
    history_calls = []
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -2.0, "net6h": 5.0})
    monkeypatch.setattr(
        market_regime, "btc_tape_history",
        lambda *args, **kwargs: history_calls.append(True) or None)

    def forbidden(*args, **kwargs):
        raise AssertionError("quality read after recovery refusal")

    monkeypatch.setattr(risk_gates, "_decision_signal_read", forbidden)
    result, original = _call_snapshot_state(
        _snapshot_state_ctx(clause, side="short"))
    assert result is original
    assert history_calls == [True]


def test_inactive_arm_precedes_recovery_refusal(monkeypatch, caplog):
    from hermes_trader.agents import market_regime

    clause = {
        "shadow": False,
        "short": {
            "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
            "net6h_recovery_max_pct": 1.0,
            "tape_state": {"require_arm": True},
            "quality": {"max_expert_spread_pct": 2.0},
        },
    }
    history = [(1_700_000_000_000 + i * 3_600_000, 100.0)
               for i in range(30)]
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -2.0, "net6h": 5.0})
    monkeypatch.setattr(market_regime, "btc_tape_history",
                        lambda *args, **kwargs: history)
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.risk_gates")
    result, original = _call_snapshot_state(
        _snapshot_state_ctx(clause, side="short"))
    assert result is original
    assert "ARM-SKIP" in caplog.text
    assert "RECOVERY-SKIP" not in caplog.text


def test_long_does_not_read_short_quality_or_history(monkeypatch):
    from hermes_trader.agents import market_regime

    clause = {
        "shadow": False,
        "long": {"btc24_max_pct": -3.0},
        "short": {
            "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
            "tape_state": {"require_arm": True},
            "quality": {"max_expert_spread_pct": 2.0},
        },
    }
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -4.0, "net6h": 0.0})

    def forbidden(*args, **kwargs):
        raise AssertionError("LONG read a short-only input")

    monkeypatch.setattr(market_regime, "btc_tape_history", forbidden)
    from hermes_trader.agents import risk_gates
    monkeypatch.setattr(risk_gates, "_decision_signal_read", forbidden)
    result, _ = _call_snapshot_state(
        _snapshot_state_ctx(clause, side="long"))
    assert result["pass"] is True and result["via"] == "state_admission"


def test_empty_quality_block_needs_no_signal_read(monkeypatch):
    from hermes_trader.agents import market_regime, risk_gates

    clause = {
        "shadow": False,
        "short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
                  "quality": {}},
    }
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -2.0, "net6h": 0.0})
    monkeypatch.setattr(
        risk_gates, "_decision_signal_read",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("empty quality read a signal")))
    result, _ = _call_snapshot_state(
        _snapshot_state_ctx(clause, side="short"))
    assert result["pass"] is True


@pytest.mark.parametrize("limit", ["banana", 10 ** 400])
def test_malformed_quality_limit_is_inert_before_signal_read(monkeypatch, limit):
    from hermes_trader.agents import market_regime, risk_gates

    clause = {
        "shadow": False,
        "short": {
            "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
            "quality": {"max_expert_spread_pct": limit},
        },
    }
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -2.0, "net6h": 0.0})

    def forbidden(*args, **kwargs):
        raise AssertionError("malformed quality limit read a signal")

    monkeypatch.setattr(risk_gates, "_decision_signal_read", forbidden)
    result, original = _call_snapshot_state(
        _snapshot_state_ctx(clause, side="short"))
    assert result is original


def test_one_leg_quality_reads_only_that_signal(monkeypatch):
    from hermes_trader.agents import market_regime, risk_gates

    clause = {
        "shadow": False,
        "short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
                  "quality": {"max_expert_spread_pct": 5.0}},
    }
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -2.0, "net6h": 0.0})
    ctx = _snapshot_state_ctx(clause, side="short")
    ctx.decision_signal_snapshot = {
        "expert": SimpleNamespace(spread_pct=2.0),
    }
    original_read = risk_gates._decision_signal_read
    keys = []

    def read(snapshot, key, *args, **kwargs):
        keys.append(key)
        return original_read(snapshot, key, *args, **kwargs)

    monkeypatch.setattr(risk_gates, "_decision_signal_read", read)
    result, _ = _call_snapshot_state(ctx)
    assert result["pass"] is True
    assert keys == ["expert"]


@pytest.mark.parametrize("require_arm", [False, True])
def test_tape_state_history_gap_is_log_only_unless_arm_required(
        monkeypatch, require_arm):
    from hermes_trader.agents import market_regime
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    clause = {
        "shadow": False,
        "short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
                  "tape_state": {"require_arm": require_arm}},
    }
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -2.0, "net6h": 0.0})
    monkeypatch.setattr(market_regime, "btc_tape_history",
                        lambda *args, **kwargs: None)
    ctx = _snapshot_state_ctx(clause, side="short")
    if require_arm:
        with pytest.raises(SnapshotOnlyMarketError):
            _call_snapshot_state(ctx)
    else:
        result, _ = _call_snapshot_state(ctx)
        assert result["pass"] is True
        assert "no-history" in result["clause_why"]


def test_log_only_tape_state_preserves_cached_history_annotation(monkeypatch):
    from hermes_trader.agents import market_regime

    clause = {
        "shadow": False,
        "short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
                  "tape_state": {"require_arm": False}},
    }
    history = [(1_700_000_000_000 + i * 3_600_000, 100.0 + i * 0.1)
               for i in range(30)]
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -2.0, "net6h": 0.0})
    monkeypatch.setattr(market_regime, "btc_tape_history",
                        lambda *args, **kwargs: history)
    result, _ = _call_snapshot_state(
        _snapshot_state_ctx(clause, side="short"))
    assert result["pass"] is True
    assert "no-history" not in result["clause_why"]
    assert "deep=" in result["clause_why"]


@pytest.mark.parametrize("sub,config", [
    ({"max_clause_slots": 0}, {}),
    ({"max_clause_slots": -2}, {}),
    ({"max_clause_slots": "lots"},
     {"dsl_exit": {"stale_flat_min_positions": 0}}),
], ids=("zero", "negative", "malformed-zero-floor"))
def test_nonpositive_clause_budget_does_not_require_occupancy(sub, config):
    from hermes_trader.agents import risk_gates
    from hermes_trader.client.hl_client import _read_only_candle_scope

    with _read_only_candle_scope(ledger_open={}):
        budget = risk_gates.clause_slot_budget_check(
            {"short": sub}, "short", config)
    assert budget["limit"] <= 0
    assert budget["used"] == 0


def test_positive_clause_budget_still_requires_occupancy():
    from hermes_trader.agents import risk_gates
    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError, _read_only_candle_scope,
    )

    with _read_only_candle_scope(ledger_open={}):
        with pytest.raises(SnapshotOnlyMarketError):
            risk_gates.clause_slot_budget_check(
                {"short": {"max_clause_slots": 2}}, "short", {})


def test_alt_basket_snapshot_provenance_matches_request(monkeypatch):
    from hermes_trader.agents import market_regime
    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError, _read_only_candle_scope,
    )

    cached = ({"vol": 1.0, "drift": 2.0}, time.time())
    monkeypatch.setattr(market_regime, "_alt_basket_cache", cached)
    monkeypatch.setattr(
        market_regime, "_alt_basket_cache_provenance",
        (8, 10_000_000.0, ()))
    with _read_only_candle_scope(ledger_open={}):
        assert market_regime.alt_basket_tape_activity() == cached[0]
        with pytest.raises(SnapshotOnlyMarketError):
            market_regime.alt_basket_tape_activity(basket_size=4)
        with pytest.raises(SnapshotOnlyMarketError):
            market_regime.alt_basket_tape_activity(blocklist=("BTC",))


def test_snapshot_classification_rejects_unproven_namespaced_fallback(monkeypatch):
    from hermes_trader.agents import market_regime
    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError, _read_only_candle_scope,
    )

    monkeypatch.setattr(market_regime, "_crypto_tickers_cache", frozenset())
    with _read_only_candle_scope(ledger_open={}):
        assert market_regime.classify_asset("randomcoin42") == "crypto"
        with pytest.raises(SnapshotOnlyMarketError):
            market_regime.classify_asset("xyz:SNDK")

    monkeypatch.setattr(market_regime, "_crypto_tickers_cache", None)
    with _read_only_candle_scope(ledger_open={}):
        assert market_regime.classify_asset("randomcoin42") == "crypto"
        with pytest.raises(SnapshotOnlyMarketError):
            market_regime.classify_asset("xyz:SNDK")


def test_first_quality_veto_does_not_read_later_legs(monkeypatch, caplog):
    from hermes_trader.agents import market_regime, risk_gates

    clause = {
        "shadow": False,
        "short": {
            "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
            "quality": {"max_expert_spread_pct": 1.0,
                        "max_chronos_tail_pct": 5.0},
        },
    }
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -2.0, "net6h": 0.0})
    ctx = _snapshot_state_ctx(clause, side="short")
    ctx.decision_signal_snapshot = {
        "expert": SimpleNamespace(spread_pct=2.0),
        # Deliberately no chronos entry: the expert veto must stop here.
    }
    original_read = risk_gates._decision_signal_read
    keys = []

    def read(snapshot, key, *args, **kwargs):
        keys.append(key)
        return original_read(snapshot, key, *args, **kwargs)

    monkeypatch.setattr(risk_gates, "_decision_signal_read", read)
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.risk_gates")
    result, original = _call_snapshot_state(ctx)
    assert result is original
    assert keys == ["expert"]
    assert "QUALITY-SKIP" in caplog.text


@pytest.mark.parametrize("bound,tape_drift", [
    (True, 0.0),
    (float("inf"), 0.0),
    (float("nan"), 0.0),
], ids=("bool", "infinity", "nan"))
def test_snapshot_long_bounds_reject_nonfinite_or_boolean(
        monkeypatch, bound, tape_drift):
    from hermes_trader.agents import market_regime
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    clause = {"shadow": False, "long": {"btc24_max_pct": bound}}
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": tape_drift, "net6h": 0.0})
    with pytest.raises(SnapshotOnlyMarketError):
        _call_snapshot_state(
            _snapshot_state_ctx(clause, side="long"))


def _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config, *, regime="neutral", floor=0.65,
        funding=None):
    from hermes_trader.agents import hyperfeed, market_regime, risk_gates

    ctx.decision_profile_snapshot = {
        "config": config,
        "primary_profile": ctx.decision_profile_snapshot["primary_profile"],
        "duelist_profile": {},
        "confidence_floor": floor,
    }
    monkeypatch.setattr(
        risk_gates, "_preflight_snapshot_market", lambda *args: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("state preparation ran after confidence admission")

    monkeypatch.setattr(
        risk_gates, "_prepare_state_admission_snapshot", forbidden)
    monkeypatch.setattr(market_regime, "detect_regime", lambda coin: regime)
    monkeypatch.setattr(
        market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr(market_regime, "classify_asset", lambda coin: "crypto")
    monkeypatch.setattr(
        hyperfeed, "market_get_funding_regime",
        lambda: {} if funding is None else funding)
    return risk_gates.eval_all_gates(ctx, config)


def test_camel_case_restrictive_confidence_bars_are_applied_in_strict_eval(
        tmp_path, monkeypatch):
    text = (
        '{"mode":"shadow","min_ai_confidence":0.8,'
        '"min_market_volume_usd":100000000,'
        '"runner_entry_gate":{"allow_shorts":true,"bypass_low_volume":true,'
        '"bypassLowVolumeMinConf":0.95},'
        '"chronos3_mismatch_gate":{"enabled":true,"shadow_mode":false,'
        '"minConf":0.95,"min_composite":60,"min_abs_median_pct":0.5},'
        '"abstention_veto_gate":{"enabled":true,"shadow_mode":false,'
        '"escapeMinConf":0.95,"escape_min_composite":60,"max_confidence":0.55}}'
    )
    config = _roundtrip_confidence_config(tmp_path, monkeypatch, text)
    ctx = _snapshot_state_ctx(
        {}, primary_model=None, confidence=0.90,
        market_volume_24h_usd=0.0, chronos3_median_pct=-2.0,
        duelist_verdict="PASS", duelist_confidence=0.20,
    )
    result = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config, regime="neutral", floor=0.80)
    assert result["blocked"] is True
    assert result["results"]["liquidity"]["pass"] is False
    assert result["results"]["chronos3_mismatch"]["pass"] is False
    assert result["results"]["abstention_veto"]["pass"] is False


@pytest.mark.parametrize("raw", [
    False, True, -1.0, float("-inf"), float("nan"), 10**400, "1e-999",
    "１e-999", "١e-999", "０.５", " 0.65 ", "+0.65", ".65", "01",
])
def test_nested_aligned_confidence_override_rejects_malformed(monkeypatch, raw):
    config = {
        "runner_entry_gate": {"allow_shorts": True},
        "aligned_min_conf": raw,
    }
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.70)
    with pytest.raises(ValueError, match="aligned_min_conf_invalid"):
        _run_snapshot_eval_without_state_preparation(
            monkeypatch, ctx, config, regime="up", floor=0.80)


@pytest.mark.parametrize("raw,expected_pass", [
    (0.0, True), (0.65, True), ("0.65", True),
    ("0", True), ("0.0", True), ("-0.0", True), ("0e-999", True),
    (1.0, False), (None, False),
])
def test_nested_aligned_confidence_override_preserves_valid_controls(
        monkeypatch, raw, expected_pass):
    config = {
        "runner_entry_gate": {"allow_shorts": True},
        "aligned_min_conf": raw,
    }
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.70)
    results = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config, regime="up", floor=0.80)
    assert results["results"]["confidence"]["pass"] is expected_pass


def _roundtrip_confidence_config(tmp_path, monkeypatch, text, name="agent.json"):
    from hermes_trader.agents import config_store

    path = tmp_path / name
    raw = json.loads(text, parse_float=config_store.parse_json_float)
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(path))
    config_store.write_agent_config(raw)
    return config_store.read_agent_config()


def test_roundtrip_counter_regime_underflow_rejects_nested_eval(
        tmp_path, monkeypatch):
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    config = _roundtrip_confidence_config(
        tmp_path, monkeypatch,
        '{"mode":"shadow","min_ai_confidence":0.8,'
        '"counter_regime_min_conf":1e-999,'
        '"runner_entry_gate":{"allow_shorts":true}}')
    assert config["counter_regime_min_conf"] == "1e-999"
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.85)
    with pytest.raises(SnapshotOnlyMarketError, match="counter_regime_min_conf"):
        _run_snapshot_eval_without_state_preparation(
            monkeypatch, ctx, config, regime="down", floor=0.8)


def test_roundtrip_crowded_underflow_rejects_nested_eval(tmp_path, monkeypatch):
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    config = _roundtrip_confidence_config(
        tmp_path, monkeypatch,
        '{"mode":"shadow","min_ai_confidence":0.8,'
        '"counter_regime_min_conf":0.8,"crowded_with_min_conf":1e-999,'
        '"runner_entry_gate":{"allow_shorts":true}}')
    assert config["crowded_with_min_conf"] == "1e-999"
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.85)
    with pytest.raises(SnapshotOnlyMarketError, match="crowded_with_min_conf"):
        _run_snapshot_eval_without_state_preparation(
            monkeypatch, ctx, config, regime="up", floor=0.8,
            funding={"regime": "LONG_CROWDED"})


def test_roundtrip_crowded_valid_control_still_blocks(tmp_path, monkeypatch):
    config = _roundtrip_confidence_config(
        tmp_path, monkeypatch,
        '{"mode":"shadow","min_ai_confidence":0.8,'
        '"counter_regime_min_conf":0.8,"crowded_with_min_conf":0.9,'
        '"runner_entry_gate":{"allow_shorts":true}}')
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.85)
    result = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config, regime="up", floor=0.8,
        funding={"regime": "LONG_CROWDED"})
    assert result["results"]["market_regime"]["pass"] is False
    assert result["blocked"] is True


@pytest.mark.parametrize("token,invalid", [("1e-999", True), ("0.9", False)])
def test_roundtrip_chronos3_min_conf_fails_closed_or_blocks(
        tmp_path, monkeypatch, token, invalid):
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    text = (
        '{"mode":"shadow","min_ai_confidence":0.8,'
        '"chronos3_mismatch_gate":{"enabled":true,"shadow_mode":false,'
        '"min_conf":' + token +
        ',"min_composite":60,"min_abs_median_pct":0.5}}'
    )
    config = _roundtrip_confidence_config(tmp_path, monkeypatch, text)
    ctx = _snapshot_state_ctx(
        {}, primary_model=None, confidence=0.85, chronos3_median_pct=-2.0)
    if invalid:
        with pytest.raises(SnapshotOnlyMarketError, match="min_conf"):
            _run_snapshot_eval_without_state_preparation(
                monkeypatch, ctx, config, floor=0.8)
    else:
        result = _run_snapshot_eval_without_state_preparation(
            monkeypatch, ctx, config, floor=0.8)
        assert result["results"]["chronos3_mismatch"]["pass"] is False
        assert result["blocked"] is True


@pytest.mark.parametrize("token,invalid", [("1e-999", True), ("0.40", False)])
def test_roundtrip_cohort_floor_cannot_bypass_confidence(
        tmp_path, monkeypatch, token, invalid):
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    text = (
        '{"mode":"shadow","min_ai_confidence":0.8,'
        '"runner_entry_gate":{"allow_shorts":true,'
        '"cohort_admissions":{"seat/aligned":' + token + '}}}'
    )
    config = _roundtrip_confidence_config(tmp_path, monkeypatch, text)
    admissions = config["runner_entry_gate"]["cohort_admissions"]
    if invalid:
        assert admissions["seat/aligned"] == "1e-999"
    ctx = _snapshot_state_ctx(
        {}, primary_model="seat", confidence=0.50, cohort_tag="aligned")
    if invalid:
        with pytest.raises(SnapshotOnlyMarketError, match="cohort_admissions"):
            _run_snapshot_eval_without_state_preparation(
                monkeypatch, ctx, config, floor=0.8)
    else:
        result = _run_snapshot_eval_without_state_preparation(
            monkeypatch, ctx, config, floor=0.8)
        assert result["results"]["confidence"]["pass"] is True
        assert result["results"]["confidence"]["via"] == (
            "cohort_admission:seat/aligned")


def test_roundtrip_low_volume_underflow_rejects_nested_eval(
        tmp_path, monkeypatch):
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    text = (
        '{"mode":"shadow","min_ai_confidence":0.5,'
        '"min_market_volume_usd":100000000,'
        '"runner_entry_gate":{"allow_shorts":true,"bypass_low_volume":true,'
        '"bypass_low_volume_min_conf":1e-999}}'
    )
    config = _roundtrip_confidence_config(tmp_path, monkeypatch, text)
    assert config["runner_entry_gate"]["bypass_low_volume_min_conf"] == "1e-999"
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.50)
    with pytest.raises(SnapshotOnlyMarketError, match="bypass_low_volume_min_conf"):
        _run_snapshot_eval_without_state_preparation(
            monkeypatch, ctx, config, floor=0.50)


def test_roundtrip_low_volume_valid_string_still_blocks(tmp_path, monkeypatch):
    text = (
        '{"mode":"shadow","min_ai_confidence":0.5,'
        '"min_market_volume_usd":100000000,'
        '"runner_entry_gate":{"allow_shorts":true,"bypass_low_volume":true,'
        '"bypass_low_volume_min_conf":"0.85"}}'
    )
    config = _roundtrip_confidence_config(tmp_path, monkeypatch, text)
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.50)
    result = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config, floor=0.50)
    assert result["results"]["liquidity"]["pass"] is False
    assert result["blocked"] is True


def test_extreme_zero_low_volume_bypass_remains_accepted(tmp_path, monkeypatch):
    text = (
        '{"mode":"shadow","min_ai_confidence":0.5,'
        '"min_market_volume_usd":100000000,'
        '"runner_entry_gate":{"allow_shorts":true,"bypass_low_volume":true,'
        '"bypass_low_volume_min_conf":"0e-9999999999999999999"}}'
    )
    config = _roundtrip_confidence_config(tmp_path, monkeypatch, text)
    ctx = _snapshot_state_ctx({}, primary_model=None, confidence=0.50)
    result = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config, floor=0.50)
    assert result["results"]["liquidity"]["pass"] is True
    assert result["results"]["liquidity"]["via"] == "bypass_low_volume"


def test_extreme_zero_chronos3_min_conf_remains_accepted(tmp_path, monkeypatch):
    text = (
        '{"mode":"shadow","min_ai_confidence":0.8,'
        '"chronos3_mismatch_gate":{"enabled":true,"shadow_mode":false,'
        '"min_conf":"0e-9999999999999999999","min_composite":60,'
        '"min_abs_median_pct":0.5}}'
    )
    config = _roundtrip_confidence_config(tmp_path, monkeypatch, text)
    ctx = _snapshot_state_ctx(
        {}, primary_model=None, confidence=0.85, chronos3_median_pct=-2.0)
    result = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config, floor=0.8)
    assert result["results"]["chronos3_mismatch"]["pass"] is True


def test_aligned_confidence_pass_never_prepares_state_clause(monkeypatch):
    config = {"runner_entry_gate": {"allow_shorts": True},
              "aligned_min_conf": 0.60}
    ctx = _snapshot_state_ctx(
        {"long": {"btc24_max_pct": -3.0}}, confidence=0.70)
    results = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config, regime="up", floor=0.80)
    assert results["results"]["confidence"]["pass"] is True


def test_cohort_confidence_pass_never_prepares_state_clause(monkeypatch):
    config = {"runner_entry_gate": {
        "allow_shorts": True,
        "cohort_admissions": {"seat/aligned": 0.40},
    }}
    ctx = _snapshot_state_ctx(
        {"short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0}},
        side="short", confidence=0.50, cohort_tag="aligned")
    results = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config)
    assert results["results"]["confidence"]["pass"] is True
    assert results["results"]["confidence"]["via"] == "cohort_admission:seat/aligned"


@pytest.mark.parametrize("confidence,cohort_tag", [
    (0.70, None),
    (0.50, "aligned"),
], ids=("high-confidence", "cohort-admission"))
def test_nested_short_kill_switch_blocks_otherwise_passing_confidence(
        monkeypatch, confidence, cohort_tag):
    config = {"runner_entry_gate": {
        "allow_shorts": False,
        "cohort_admissions": {"seat/aligned": 0.40},
    }}
    ctx = _snapshot_state_ctx(
        {"short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0}},
        side="short", confidence=confidence, cohort_tag=cohort_tag)
    results = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config)

    assert results["results"]["confidence"]["pass"] is True
    assert results["blocked"] is True
    assert "runner_gate_blocked (shorts disabled)" in results["block_reasons"]
    assert results["results"]["runner_entry_gate"]["pass"] is False
    from hermes_trader.agents.executor import _runner_gate_output_error
    assert _runner_gate_output_error(results) == "incomplete_gate_result_map"
    assert _runner_gate_output_error(
        results, allow_runner_entry_gate=True) is None


def test_nested_short_kill_switch_suppresses_rescue_marker(monkeypatch):
    from test_counter_regime_shadow_admission import _config, _results
    from hermes_trader.agents import risk_gates

    config = _config(runner_entry_gate={"allow_shorts": False})
    ctx = _snapshot_state_ctx(
        {"short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0}},
        side="short", confidence=0.70)
    monkeypatch.setattr(
        risk_gates, "market_regime_gate",
        lambda *args, **kwargs: _results()["market_regime"])
    results = _run_snapshot_eval_without_state_preparation(
        monkeypatch, ctx, config)

    assert results["results"]["runner_entry_gate"]["pass"] is False
    assert "shadow_would_admit" not in results["results"]["market_regime"]


def test_snapshot_disarm_accrual_preserves_coin_identity(monkeypatch, caplog):
    from test_state_admission_disarm_cf import HIST, _clause
    from hermes_trader.agents import market_regime

    clause = _clause({"disarm_cf": {
        "tag": "nohard", "hard_above_pct": None, "confirm_bars": 6,
    }}, shadow=False)
    monkeypatch.setattr(
        market_regime, "btc_tape_activity",
        lambda: {"drift": -1.2, "net6h": 0.0})
    monkeypatch.setattr(
        market_regime, "btc_tape_history", lambda *args, **kwargs: HIST)
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.risk_gates")

    result, original = _call_snapshot_state(
        _snapshot_state_ctx(clause, side="short", confidence=0.30))

    assert result is original
    lines = [record.getMessage() for record in caplog.records
             if "SHADOW-DISARM" in record.getMessage()]
    assert lines
    assert all("WOULD ADMIT TEST SHORT" in line for line in lines)
    assert all("unknown" not in line for line in lines)


@pytest.mark.parametrize("side,drift,expected_admit", [
    ("long", float("nan"), True),
    ("long", float("-inf"), True),
    ("long", float("inf"), False),
    ("short", float("nan"), False),
    ("short", float("-inf"), False),
    ("short", float("inf"), False),
], ids=("long-nan", "long-negative-infinity", "long-positive-infinity",
        "short-nan", "short-negative-infinity", "short-positive-infinity"))
def test_state_admission_nonfinite_drift_matches_legacy_float(
        side, drift, expected_admit):
    from hermes_trader.agents import risk_gates

    clause = {
        "long": {"btc24_max_pct": 0.0},
        "short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0},
    }
    admit, why, _ = risk_gates.state_admission(
        {"side": side, "confidence": 0.50, "btc_drift_24h": drift},
        clause, True)
    assert admit is expected_admit
    if expected_admit:
        assert "rescue tape" in why
    else:
        assert "TAPE-SKIP" in why


@pytest.mark.parametrize("require_snapshot", [False, True])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("drift", [float("nan"), float("-inf")])
def test_state_admission_tape_ingestion_nonfinite_by_mode(
        monkeypatch, caplog, require_snapshot, side, drift):
    from hermes_trader.agents import market_regime, risk_gates
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    clause = {
        "shadow": False,
        "long": {"btc24_max_pct": 0.0},
        "short": {"btc24_min_pct": -3.0, "btc24_max_pct": 0.0},
    }
    ctx = _snapshot_state_ctx(clause, side=side)
    ctx.require_config_snapshot = require_snapshot
    if not require_snapshot:
        monkeypatch.setattr(
            risk_gates, "read_model_profile_for_model",
            lambda model: {"state_admission": clause})
    monkeypatch.setattr(
        market_regime, "btc_tape_activity", lambda: {"drift": drift})
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.risk_gates")

    if require_snapshot:
        with pytest.raises(SnapshotOnlyMarketError):
            _call_snapshot_state(ctx)
        return

    result, original = _call_snapshot_state(ctx)
    if side == "long":
        assert result["pass"] is True
        assert result["via"] == "state_admission"
        assert str(drift) in result["clause_why"]
    else:
        assert result is original
        assert "TAPE-SKIP" in caplog.text


def test_nested_signal_error_objects_and_none_are_honest(monkeypatch):
    from hermes_trader.agents import risk_gates

    ex, _, _ = _exec_baseline(monkeypatch, {})
    error_sig = SimpleNamespace(
        error="inference failed", median_pct=None, spread_pct=None,
        q10_path_pct=None, q90_path_pct=None, selected_model=None)
    disabled_sig = SimpleNamespace(
        error="disabled", median_pct=None, spread_pct=None,
        q10_path_pct=None, q90_path_pct=None, selected_model=None)

    def forbidden(*args, **kwargs):
        raise AssertionError("cache-only read attempted a fresh signal compute")

    for read in (ex._decision_signal_read, risk_gates._decision_signal_read):
        snapshot = {"chronos": error_sig}
        value, error = read(
            snapshot, "chronos", forbidden, "BTC", "short",
            allow_read=False, enabled=True)
        assert value is error_sig
        assert error == "inference failed"
        assert snapshot["_chronos_error"] == "inference failed"

        snapshot = {"timesfm": None}
        assert read(
            snapshot, "timesfm", forbidden, "BTC", "short",
            allow_read=False, enabled=True) == (None, "signal_returned_none")

        snapshot = {"chronos3": disabled_sig}
        assert read(
            snapshot, "chronos3", forbidden, "BTC", "short",
            allow_read=False, enabled=False) == (disabled_sig, None)
        assert read(
            snapshot, "chronos3", forbidden, "BTC", "short",
            allow_read=False, enabled=True) == (disabled_sig, "disabled")


def test_state_quality_rejects_returned_signal_error(monkeypatch):
    from hermes_trader.agents import risk_gates

    error_sig = SimpleNamespace(
        error="inference failed", median_pct=None, spread_pct=None,
        q10_path_pct=None, q90_path_pct=None, selected_model=None)
    snapshot = {
        "expert": _fixture_signal(1.0),
        "chronos": error_sig,
        "tirex": _fixture_signal(1.0),
    }
    analysis = {
        "_decision_signal_snapshot": snapshot,
        "_require_decision_signal_snapshot": True,
    }
    config = {
        "expert_select": {"enabled": True},
        "chronos_signal": {"enabled": True},
        "tirex_signal": {"enabled": True},
    }
    with pytest.raises(ValueError, match="inference failed"):
        risk_gates.inject_state_quality(analysis, "BTC", "short", config)


def test_state_quality_uses_resolved_profile_tail_window(monkeypatch):
    from hermes_trader.agents import risk_gates

    chronos = SimpleNamespace(
        error=None, median_pct=1.0, spread_pct=2.0,
        q10_path_pct=[1.0, 2.0, 100.0],
        q90_path_pct=[1.0, 2.0, 100.0], selected_model="fixture")
    snapshot = {
        "expert": _fixture_signal(1.0),
        "chronos": chronos,
        "tirex": _fixture_signal(1.0),
    }
    config = {
        "expert_select": {"enabled": True},
        "chronos_signal": {"enabled": True},
        "tirex_signal": {"enabled": True},
        "chronos_tail_trigger_gate": {"window_steps": 2},
    }
    analysis = {
        "_decision_signal_snapshot": snapshot,
        "_require_decision_signal_snapshot": True,
        "_decision_profile_snapshot": {"config": config},
    }
    result = risk_gates.inject_state_quality(analysis, "BTC", "short")
    assert result["chronos_tail_pct"] == 2.0


def test_pre_run_account_snapshot_precedes_runner_and_is_reused(monkeypatch):
    """The authoritative runner cannot precede the account observation."""
    ex, _, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    events = []

    def runner(*args):
        events.append("runner")
        return RUNNER_REASON

    monkeypatch.setattr(ex, "_runner_entry_block_reason", runner)

    def account(user, **kwargs):
        events.append("account")
        return {
            "equity": 777.0, "available": 500.0, "total_ntl": 0.0,
            "asset_positions": [],
        }

    monkeypatch.setattr(ex, "fetch_account_state", account)
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        seen["equity"] = ctx.equity
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert events == ["account", "runner"]
    assert seen["equity"] == 777.0
    assert result["reason"] == RUNNER_REASON
    assert result["runner_rejected_shadow_accrual"]["status"] == "gate_pass"


def test_pre_run_regime_snapshot_ignores_runner_mutation(monkeypatch):
    """A runner cache mutation cannot change the nested preflight input."""
    from hermes_trader.agents import market_regime, shadow_signals

    real_detect = market_regime.detect_regime
    ex, _, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async", lambda *args: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    now = time.time()
    monkeypatch.setattr(market_regime, "_regime_cache", {"BTC": ("down", now)})
    seen = []

    def detect(coin, *args, **kwargs):
        value = real_detect(coin, *args, **kwargs)
        seen.append((coin, value))
        return value

    monkeypatch.setattr(market_regime, "detect_regime", detect)

    def runner_and_mutate(*args):
        market_regime._regime_cache["BTC"] = ("up", now)
        return RUNNER_REASON

    monkeypatch.setattr(ex, "_runner_entry_block_reason", runner_and_mutate)

    def gate(ctx, config, last_trade_time=None):
        market_regime.detect_regime(ctx.coin)
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert ("BTC", "down") in seen
    assert ("BTC", "up") not in seen
    assert result["runner_rejected_shadow_accrual"]["status"] == "gate_pass"


def test_blocked_accrual_never_launches_shadow_worker(monkeypatch):
    """The outer worker spy must remain untouched on a blocked accrual."""
    from hermes_trader.agents import market_regime, shadow_signals

    real_detect = market_regime.detect_regime
    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["shadow_signals"] = {"enabled": True}
    ex, _, _ = _exec_baseline(monkeypatch, overrides)
    monkeypatch.setattr(market_regime, "detect_regime", real_detect)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    now = time.time()
    monkeypatch.setattr(market_regime, "_regime_cache", {"BTC": ("down", now)})
    dispatch_calls = []

    def dispatch_shadow(*args):
        dispatch_calls.append(args)
        market_regime._regime_cache.__setitem__("BTC", ("up", now))

    monkeypatch.setattr(shadow_signals, "run_shadow_async", dispatch_shadow)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    fresh_reads = []

    def forbidden_fetch(*args, **kwargs):
        fresh_reads.append(args)
        raise AssertionError("nested probe attempted a fresh regime read")

    monkeypatch.setattr(market_regime, "_detect_for_proxy", forbidden_fetch)
    seen = []

    def gate(ctx, config, last_trade_time=None):
        seen.append(market_regime.detect_regime(ctx.coin))
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert dispatch_calls == []
    assert market_regime._regime_cache["BTC"][0] == "down"
    assert seen == ["down"]
    assert fresh_reads == []
    assert result["runner_rejected_shadow_accrual"]["status"] == "gate_pass"


def test_deferred_model_workers_discarded_on_block_and_restored_once_after_pass(monkeypatch):
    from hermes_trader.agents import (
        expert_select, shadow_signals, timestral_signal, tirex2_signal,
        tirex_signal,
    )

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    for key in ("expert_select", "tirex_signal", "timestral_signal", "tirex2_signal"):
        overrides[key] = {"enabled": True}
    overrides["shadow_signals"] = {"enabled": True}
    ex, _, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    calls = []
    events = []

    def record(label):
        calls.append(label)
        events.append(label)

    for module, function_name, label in (
        (expert_select, "get_expert_select_async", "expert"),
        (tirex_signal, "get_tirex_signal_async", "tirex"),
        (timestral_signal, "get_timestral_signal_async", "timestral"),
        (tirex2_signal, "get_tirex2_signal_async", "tirex2"),
    ):
        monkeypatch.setattr(
            module, function_name,
            lambda *args, _label=label, **kwargs: record(_label))
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args, **kwargs: record("shadow"))

    blocked_analysis = _analysis()
    blocked_analysis["_deferred_model_signal_warmup"] = {
        "config": cfg, "startup_config": {},
    }
    def blocked_runner(*args):
        events.append("runner:block")
        return RUNNER_REASON

    monkeypatch.setattr(ex, "_runner_entry_block_reason", blocked_runner)
    blocked = ex.maybe_execute(blocked_analysis)
    assert calls == []
    assert events == ["runner:block"]
    assert "_deferred_model_signal_warmup" not in blocked_analysis
    assert blocked["runner_rejected_shadow_accrual"]["status"] in {
        "gate_pass", "gate_blocked", "pre_gate_blocked", "error", "incomplete"
    }

    events.clear()

    def passing_runner(*args):
        events.append("runner:pass")
        return ""

    monkeypatch.setattr(ex, "_runner_entry_block_reason", passing_runner)
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: {
            "blocked": True, "block_reasons": ["ordinary block"],
            "results": _complete_gate_results(),
        })
    calls.clear()
    passed_analysis = _analysis()
    passed_analysis["_deferred_model_signal_warmup"] = {
        "config": cfg, "startup_config": {},
    }
    passed = ex.maybe_execute(passed_analysis)
    assert calls == ["expert", "tirex", "timestral", "tirex2", "shadow"]
    assert events == [
        "runner:pass", "expert", "tirex", "timestral", "tirex2", "shadow",
    ]
    assert "_deferred_model_signal_warmup" not in passed_analysis
    assert "runner_rejected_shadow_accrual" not in passed


def test_direct_shadow_worker_launches_once_after_runner_pass(monkeypatch):
    from hermes_trader.agents import shadow_signals

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["shadow_signals"] = {"enabled": True}
    ex, _, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    events = []
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args, **kwargs: events.append("shadow"))
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})

    def runner(*args):
        events.append("runner")
        return ""

    monkeypatch.setattr(ex, "_runner_entry_block_reason", runner)
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: {
            "blocked": True, "block_reasons": ["ordinary block"],
            "results": _complete_gate_results(),
        })

    result = ex.maybe_execute(_analysis())

    assert events == ["runner", "shadow"]
    assert result["executed"] is False
    assert "runner_rejected_shadow_accrual" not in result


def test_deferred_shadow_uses_runtime_enablement_only(monkeypatch):
    from hermes_trader.agents import shadow_signals

    ex, _, _ = _exec_baseline(monkeypatch, {})
    calls = []
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args, **kwargs: calls.append(args),
    )
    analysis = {
        "coin": "BTC", "side": "long",
        "_deferred_model_signal_warmup": {
            # The merged model-warmup config contains startup-only shadow
            # enablement; the runtime config explicitly disables it.
            "config": {"shadow_signals": {"enabled": True}},
            "startup_config": {"shadow_signals": {"enabled": True}},
            "runtime_config": {"shadow_signals": {"enabled": False}},
        },
    }
    ex._resume_deferred_model_signal_warmup(analysis)
    assert calls == []
    assert "_deferred_model_signal_warmup" not in analysis

    runtime_cfg = {"shadow_signals": {"enabled": True, "tag": "runtime"}}
    analysis["_deferred_model_signal_warmup"] = {
        "config": {"shadow_signals": {"enabled": False}},
        "startup_config": {},
        "runtime_config": runtime_cfg,
    }
    ex._resume_deferred_model_signal_warmup(analysis)
    assert len(calls) == 1
    assert calls[0][2] is runtime_cfg["shadow_signals"]


def test_runner_pass_restores_legacy_account_and_leverage_reads(monkeypatch):
    """A runner pass must not retain pre-run observations in ordinary sizing."""
    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["atr_risk_sizing"] = {"enabled": True}
    ex, _, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    monkeypatch.setattr(ex, "_runner_entry_block_reason", lambda *args: "")
    account_calls = []

    def account(user, **kwargs):
        account_calls.append(user)
        equity = 777.0 if len(account_calls) == 1 else 888.0
        return {
            "equity": equity, "available": 500.0, "total_ntl": 0.0,
            "asset_positions": [],
        }

    monkeypatch.setattr(ex, "fetch_account_state", account)
    leverage_calls = []
    monkeypatch.setattr(
        ex, "get_max_leverage",
        lambda coin: leverage_calls.append(coin) or 40,
    )
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        seen["equity"] = ctx.equity
        return {
            "blocked": True, "block_reasons": ["ordinary downstream block"],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert len(account_calls) == 2
    assert seen["equity"] == 888.0
    assert len(leverage_calls) == 2


def test_authoritative_runner_never_sees_probe_markers(monkeypatch):
    """The outer runner keeps its legacy runtime config and lazy read path."""
    ex, _, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    analysis = _analysis()
    analysis["_decision_profile_snapshot"] = {"config": {"mode": "PROBE"}}
    analysis["_decision_signal_snapshot"] = {"chronos": None}
    seen = {}

    def runner(run_analysis, config):
        seen["profile_marker"] = run_analysis.get("_decision_profile_snapshot")
        seen["signal_marker"] = run_analysis.get("_decision_signal_snapshot")
        seen["config_mode"] = config.get("mode")
        return RUNNER_REASON

    monkeypatch.setattr(ex, "_runner_entry_block_reason", runner)
    result = ex.maybe_execute(analysis)

    assert result["reason"] == RUNNER_REASON
    assert seen["profile_marker"] is None
    assert seen["signal_marker"] is None
    assert seen["config_mode"] == "LIVE"


def test_loop_deferral_uses_runtime_config_authority(monkeypatch):
    """Startup-only accrual must not defer workers; runtime accrual must."""
    from test_cooldown_research_skip import (
        CFG_MOMENTUM_OFF, _FakeMemory, _new_env, _run_coin,
    )
    from hermes_trader.agents import expert_select

    calls = []
    monkeypatch.setattr(
        expert_select, "get_expert_select_async",
        lambda *args, **kwargs: calls.append("expert"),
    )

    def run(startup, runtime):
        ns, _ = _new_env(_FakeMemory())
        config_reads = []
        ns["startup_agent_config"] = startup

        def read_config():
            config_reads.append(True)
            return runtime

        ns["read_agent_config"] = read_config
        ns["research"] = lambda coin, perception: {
            "id": "loop-analysis", "coin": coin, "verdict": "LONG",
            "side": "long", "confidence": 0.5, "reasoning": "stub",
            "entry_px": 100.0, "stop_px": 95.0, "tp_px": 110.0,
        }
        seen = {}

        def route(analysis, **kwargs):
            seen["marker"] = analysis.get("_deferred_model_signal_warmup")
            return {"action": "none", "verdict": "LONG", "result": {}}

        ns["route_verdict"] = route
        _run_coin(ns, {"coin": "BTC", "composite_score": 40, "mid": 100.0,
                       "triggers": [], "whale_signal": None}, CFG_MOMENTUM_OFF)
        return seen, config_reads

    startup_only = {
        "expert_select": {"enabled": True},
        "runner_rejected_shadow_accrual": {"enabled": True, "mode": "shadow"},
    }
    runtime_off = {"mode": "LIVE", "expert_select": {"enabled": False}}
    seen, config_reads = run(startup_only, runtime_off)
    assert seen["marker"] is None
    assert calls == ["expert"]
    # HEAD short-circuits expert_select from startup, then independently
    # hot-reads the three startup-disabled workers.
    assert len(config_reads) == 4

    calls.clear()
    runtime_on = {
        "mode": "LIVE", "expert_select": {"enabled": True},
        "runner_rejected_shadow_accrual": {"enabled": True, "mode": "shadow"},
    }
    seen, config_reads = run({}, runtime_on)
    assert seen["marker"]["runtime_config"] == runtime_on
    assert calls == ["expert"]  # resumed once after the route
    # One authority read plus the four legacy per-key enablement reads.
    assert len(config_reads) == 5


def test_loop_read_failure_defers_instead_of_leaking_workers(monkeypatch):
    from test_cooldown_research_skip import (
        CFG_MOMENTUM_OFF, _FakeMemory, _new_env, _run_coin,
    )
    from hermes_trader.agents import expert_select

    calls = []
    monkeypatch.setattr(
        expert_select, "get_expert_select_async",
        lambda *args, **kwargs: calls.append("expert"),
    )
    ns, _ = _new_env(_FakeMemory())
    ns["startup_agent_config"] = {"expert_select": {"enabled": True}}
    ns["read_agent_config"] = lambda: (_ for _ in ()).throw(RuntimeError("config down"))
    ns["research"] = lambda coin, perception: {
        "id": "loop-analysis", "coin": coin, "verdict": "LONG",
        "side": "long", "confidence": 0.5, "reasoning": "stub",
        "entry_px": 100.0, "stop_px": 95.0, "tp_px": 110.0,
    }
    seen = {}

    def route(analysis, **kwargs):
        seen["marker"] = analysis.get("_deferred_model_signal_warmup")
        seen["calls_at_route"] = list(calls)
        return {"action": "none", "verdict": "LONG", "result": {}}

    ns["route_verdict"] = route
    _run_coin(ns, {"coin": "BTC", "composite_score": 40, "mid": 100.0,
                   "triggers": [], "whale_signal": None}, CFG_MOMENTUM_OFF)

    assert seen["calls_at_route"] == []
    assert seen["marker"]["authority_read_failed"] is True
    assert seen["marker"]["model_enabled"]["expert_select"] is True
    assert calls == ["expert"]  # safe deferred resume after routing


def test_transient_loop_failure_refreshes_enablement_after_runner_pass(monkeypatch):
    from hermes_trader.agents import expert_select, shadow_signals

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["expert_select"] = {"enabled": True}
    ex, _, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    events = []
    monkeypatch.setattr(
        expert_select, "get_expert_select_async",
        lambda *args, **kwargs: events.append("expert"))
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args, **kwargs: events.append("shadow"))
    monkeypatch.setattr(
        shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
            veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min", lambda coin: 0.0)
    monkeypatch.setattr(ex.memory, "cooldown_floor_ts_by_coin", lambda: {})
    analysis = _analysis()
    analysis["_deferred_model_signal_warmup"] = {
        # The loop failed before it could observe runtime enablement.
        "config": {"expert_select": {"enabled": False}},
        "runtime_config": {},
        "startup_config": {},
        "model_enabled": {"expert_select": False},
        "authority_read_failed": True,
        "shadow_reachable": False,
    }

    def runner(*args):
        events.append("runner")
        return ""

    monkeypatch.setattr(ex, "_runner_entry_block_reason", runner)
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: {
            "blocked": True, "block_reasons": ["ordinary block"],
            "results": _complete_gate_results(),
        })

    result = ex.maybe_execute(analysis)

    assert events == ["runner", "expert"]
    assert result["executed"] is False
    assert "_deferred_model_signal_warmup" not in analysis


def test_accrual_early_return_never_launches_workers(monkeypatch):
    from hermes_trader.agents import expert_select, shadow_signals

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["shadow_signals"] = {"enabled": True}
    ex, _, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    calls = []
    monkeypatch.setattr(
        expert_select, "get_expert_select_async",
        lambda *args, **kwargs: calls.append("expert"),
    )
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args, **kwargs: calls.append("shadow"),
    )

    direct = _analysis(verdict="VETO")
    assert ex.maybe_execute(direct)["reason"].startswith("ai_veto")
    assert calls == []

    deferred = _analysis(verdict="VETO")
    deferred["_deferred_model_signal_warmup"] = {
        "config": cfg,
        "runtime_config": cfg,
        "startup_config": {},
        "model_enabled": {"expert_select": True},
        "shadow_reachable": False,
    }
    assert ex.maybe_execute(deferred)["reason"].startswith("ai_veto")
    assert calls == []
    assert "_deferred_model_signal_warmup" not in deferred


def test_accrual_markers_discarded_when_config_read_fails(monkeypatch):
    from hermes_trader.agents import expert_select, shadow_signals

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["shadow_signals"] = {"enabled": True}
    ex, _, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    calls = []
    monkeypatch.setattr(
        expert_select, "get_expert_select_async",
        lambda *args, **kwargs: calls.append("expert"))
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args, **kwargs: calls.append("shadow"))
    analysis = _analysis()
    analysis["_deferred_model_signal_warmup"] = {
        "config": cfg, "runtime_config": cfg, "startup_config": {},
        "model_enabled": {"expert_select": True},
    }
    monkeypatch.setattr(
        ex, "read_agent_config",
        lambda: (_ for _ in ()).throw(RuntimeError("config down")))

    with pytest.raises(RuntimeError, match="config down"):
        ex.maybe_execute(analysis)

    assert calls == []
    assert "_deferred_model_signal_warmup" not in analysis
    assert "_deferred_shadow_warmup" not in analysis


def test_executor_config_flip_off_reconciles_deferred_shadow(monkeypatch):
    from hermes_trader.agents import expert_select, shadow_signals

    ex, _, cfg = _exec_baseline(monkeypatch, {})
    _quiet_signal_paths(monkeypatch, ex)
    calls = []
    monkeypatch.setattr(
        expert_select, "get_expert_select_async",
        lambda *args, **kwargs: calls.append("expert"),
    )
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async",
        lambda *args, **kwargs: calls.append("shadow"),
    )
    analysis = _analysis()
    analysis["_deferred_model_signal_warmup"] = {
        "config": cfg,
        # Stale loop-side ON must not survive the executor's OFF read.
        "runtime_config": {"shadow_signals": {"enabled": True}},
        "startup_config": {},
        "model_enabled": {"expert_select": True},
        "shadow_reachable": False,
    }
    _block_runner(monkeypatch, ex)
    result = ex.maybe_execute(analysis)

    assert result["reason"] == RUNNER_REASON
    assert calls == ["expert"]
    assert "_deferred_model_signal_warmup" not in analysis


def test_already_launched_workers_guard_refuses_nested_probe(monkeypatch):
    ex, _, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    monkeypatch.setattr(ex, "_attach_runner_rejected_signals", lambda *args: None)
    analysis = _analysis()
    analysis["_runner_shadow_model_workers_launched"] = True
    _block_runner(monkeypatch, ex)
    gate_calls = []
    monkeypatch.setattr(
        ex, "eval_all_gates", lambda *args, **kwargs: gate_calls.append(args))

    result = ex.maybe_execute(analysis)

    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert "model_workers_already_launched" in record["error"]
    assert gate_calls == []
    assert "_runner_shadow_model_workers_launched" not in analysis


def test_post_shadow_early_return_does_not_capture_account_handoff(monkeypatch):
    from hermes_trader.agents import shadow_signals

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["shadow_signals"] = {"enabled": True}
    overrides["composite_force_execute"] = True
    ex, _, _ = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    account_calls = []
    monkeypatch.setattr(
        ex, "fetch_account_state",
        lambda *args, **kwargs: account_calls.append(args) or {
            "equity": 1000.0, "available": 500.0, "total_ntl": 0.0,
            "asset_positions": [],
        })
    monkeypatch.setattr(
        shadow_signals, "run_shadow_async", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        shadow_signals, "enforce_signals",
        lambda *args, **kwargs: SimpleNamespace(
            veto=True, boost=False, veto_reason="stop", boost_reason=""))

    result = ex.maybe_execute(_analysis(
        verdict="PASS", composite_score=100, confidence=0.5))

    assert result["reason"].startswith("signal_veto")
    assert account_calls == []
    assert "runner_rejected_shadow_accrual" not in result


def _run_nonexecutor_route_warmup(monkeypatch, verdict="VETO", *,
                                  accrual=True, decision_voice_close=False):
    """Run the real loop route/finally sequence with hermetic signal spies."""
    from test_cooldown_research_skip import (
        CFG_MOMENTUM_OFF, _FakeMemory, _new_env, _run_coin,
    )
    from hermes_trader.agents import chronos_signal, expert_select
    from hermes_trader.agents import executor as ex

    events = []
    seen = {}
    runtime = {"mode": "LIVE", "expert_select": {"enabled": False}}
    if accrual:
        runtime["runner_rejected_shadow_accrual"] = {
            "enabled": True, "mode": "shadow",
        }
    startup = {"expert_select": {"enabled": True}} if accrual else {}
    monkeypatch.setattr(ex, "read_agent_config", lambda: runtime)
    monkeypatch.setattr(ex, "_ai_close_slot_defer_check", lambda coin: None)
    monkeypatch.setattr(ex, "_attach_llm_context_to_result", lambda *args: None)
    _quiet_signal_paths(monkeypatch, ex)
    monkeypatch.setattr(
        expert_select, "get_expert_select_async",
        lambda *args, **kwargs: events.append("worker"),
    )

    def read_chronos(*args):
        events.append("signal")
        return SimpleNamespace(median_pct=0.1, error=None)

    monkeypatch.setattr(
        chronos_signal, "get_chronos_signal_sync", read_chronos)

    def research(coin, perception):
        analysis = _analysis(verdict=verdict, coin=coin, side="long")
        seen["analysis"] = analysis
        if not accrual:
            # A stale merged config may contain startup-only accrual, but the
            # explicit runtime snapshot remains OFF and must retain legacy order.
            analysis["_deferred_model_signal_warmup"] = {
                "config": {
                    "expert_select": {"enabled": True},
                    "runner_rejected_shadow_accrual": {
                        "enabled": True, "mode": "shadow",
                    },
                },
                "runtime_config": runtime,
                "startup_config": startup,
                "model_enabled": {"expert_select": True},
                "shadow_reachable": False,
            }
        if decision_voice_close:
            analysis["dv_close_fire"] = {
                "close_now": 1.0, "threshold": 0.5, "age": 100,
                "spot": 0.0, "peak": 0.0, "entry": 100.0, "mark": 100.0,
                "model": "seat",
            }
        return analysis

    ns, _ = _new_env(_FakeMemory())
    ns["startup_agent_config"] = startup
    ns["read_agent_config"] = lambda: runtime
    ns["research"] = research

    def route(analysis, **kwargs):
        seen["marker_at_route"] = analysis.get("_deferred_model_signal_warmup")
        kwargs["close_fn"] = (
            lambda *args: events.append("close") or {"ok": True})
        return ex.route_verdict(analysis, **kwargs)

    ns["route_verdict"] = route
    _run_coin(ns, {"coin": "BTC", "composite_score": 40, "mid": 100.0,
                   "triggers": [], "whale_signal": None}, CFG_MOMENTUM_OFF)
    return events, seen


@pytest.mark.parametrize("verdict", ["PASS", "VETO"])
def test_nonexecutor_route_warms_accrual_marker_before_signal_once(
        monkeypatch, verdict):
    events, seen = _run_nonexecutor_route_warmup(monkeypatch, verdict)

    assert seen["marker_at_route"] is not None
    assert events == ["worker", "signal"]
    assert "_deferred_model_signal_warmup" not in seen["analysis"]


def test_nonexecutor_route_non_armed_marker_keeps_legacy_flush_order(monkeypatch):
    events, seen = _run_nonexecutor_route_warmup(monkeypatch, accrual=False)

    assert seen["marker_at_route"] is not None
    assert events == ["signal", "worker"]
    assert "_deferred_model_signal_warmup" not in seen["analysis"]


def test_close_route_warms_accrual_marker_before_close_once(monkeypatch):
    events, seen = _run_nonexecutor_route_warmup(monkeypatch, "CLOSE")

    assert seen["marker_at_route"] is not None
    assert events == ["worker", "close"]
    assert "_deferred_model_signal_warmup" not in seen["analysis"]


@pytest.mark.parametrize("verdict", ["PASS", "VETO"])
def test_decision_voice_early_close_warms_accrual_marker_once(
        monkeypatch, verdict):
    events, seen = _run_nonexecutor_route_warmup(
        monkeypatch, verdict, decision_voice_close=True)

    assert seen["marker_at_route"] is not None
    assert events == ["worker", "close"]
    assert "_deferred_model_signal_warmup" not in seen["analysis"]


def test_cold_producer_market_snapshot_is_honest_error_without_io(
        monkeypatch, caplog, tmp_path):
    """Cold producer input cannot trigger live readers or fabricated defaults."""
    from hermes_trader.client import exchange, hl_client, universe

    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)
    http_events = []
    cache_writes = []

    def live_forbidden(*args, **kwargs):
        http_events.append(args)
        raise AssertionError("live market I/O in accrual snapshot")

    def write_forbidden(*args, **kwargs):
        cache_writes.append(args)
        raise AssertionError("persistent cache write in accrual snapshot")

    for name in (
        "get_max_leverage", "get_coin_index", "_get_market_volume_24h",
        "get_hl_atr", "get_hl_price",
    ):
        monkeypatch.setattr(ex, name, live_forbidden)
    monkeypatch.setattr(hl_client, "_http_post", live_forbidden)
    monkeypatch.setattr(exchange, "_http_post", live_forbidden)
    monkeypatch.setattr(universe, "_http_post", live_forbidden)
    monkeypatch.setattr(universe, "_save_json_cached", write_forbidden)
    monkeypatch.setattr(exchange, "_META_CACHE", {})
    monkeypatch.setattr(hl_client, "_CANDLE_WINDOWS", {})
    monkeypatch.setattr(universe, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(universe, "_UNIVERSE_CACHE_PATH", tmp_path / "meta.json")
    monkeypatch.setattr(universe, "_SPOT_CACHE_PATH", tmp_path / "spot_meta.json")
    monkeypatch.setattr(universe, "_PERP_DEXS_CACHE_PATH", tmp_path / "perp_dexs.json")
    gate_calls = []
    monkeypatch.setattr(
        ex, "eval_all_gates",
        lambda *args, **kwargs: gate_calls.append(args) or {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        })

    analysis = _cleanup_analysis()
    assert "market" not in analysis and "market_snapshot" not in analysis
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(analysis)

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "SnapshotOnlyMarketError" in record["error"]
    assert gate_calls == []
    assert http_events == []
    assert cache_writes == []
    assert forbidden == []
    assert captured == {}
    assert len(_dedicated_lines(caplog)) == 1


def test_unmodified_producer_warm_snapshots_reach_real_full_gate(
        monkeypatch, caplog, tmp_path):
    """An unmodified producer reaches every real gate from warm snapshots."""
    from hermes_trader.agents import executor as ex_module
    from hermes_trader.agents import hyperfeed, market_regime, risk_gates
    from hermes_trader.client import exchange, hl_client, universe

    original_detect = market_regime.detect_regime
    original_funding = hyperfeed.market_get_funding_regime
    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)
    _warm_real_reader_snapshots(monkeypatch, tmp_path)
    monkeypatch.setattr(ex, "eval_all_gates", risk_gates.eval_all_gates)
    monkeypatch.setattr(market_regime, "detect_regime", original_detect)
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", original_funding)

    http_events = []
    cache_writes = []

    def live_forbidden(*args, **kwargs):
        http_events.append(args)
        raise AssertionError("live market I/O in warm accrual snapshot")

    def write_forbidden(*args, **kwargs):
        cache_writes.append(args)
        raise AssertionError("persistent cache write in warm accrual snapshot")

    for name in (
        "get_max_leverage", "get_coin_index", "_get_market_volume_24h",
        "get_hl_atr", "get_hl_price",
    ):
        monkeypatch.setattr(ex, name, live_forbidden)
    monkeypatch.setattr(hl_client, "_http_post", live_forbidden)
    monkeypatch.setattr(exchange, "_http_post", live_forbidden)
    monkeypatch.setattr(universe, "_http_post", live_forbidden)
    monkeypatch.setattr(universe, "_save_json_cached", write_forbidden)

    analysis = _cleanup_analysis()
    assert "market" not in analysis and "market_snapshot" not in analysis
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(analysis)

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    record = result["runner_rejected_shadow_accrual"]
    assert record["status"] == "gate_pass"
    assert record["gate_evaluated"] is True
    gate_results = record.get("gate_results") or record.get("gate_result") or {}
    required = risk_gates._COUNTER_REGIME_SHADOW_REQUIRED_RESULT_KEYS
    assert required.issubset(gate_results.keys())
    assert len(gate_results) >= 30
    assert record["sizing"]["trade_notional_usd"] > 0
    assert http_events == []
    assert cache_writes == []
    assert forbidden == []
    assert captured == {}
    assert len(_dedicated_lines(caplog)) == 1


def test_runner_mutation_cannot_change_pre_run_snapshot(monkeypatch, caplog):
    """Runner-side ledger/cooldown/trade mutations are not probe inputs."""
    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    forbidden = _forbidden_spies(monkeypatch, ex)
    floor = {"BTC": 111}
    recent = [{"analysis_id": "other", "size_usd": 1.0}]
    latest = {"BTC": 111}
    events = []
    runner_done = False

    monkeypatch.setattr(
        ex.memory, "cooldown_floor_ts_by_coin",
        lambda: events.append("cooldown_floor_read") or floor)
    monkeypatch.setattr(
        ex.memory, "get_recent_trades",
        lambda n=10: events.append("recent_trades_read") or recent)
    monkeypatch.setattr(
        ex.memory, "latest_trade_ts_by_coin",
        lambda n=50: events.append("latest_trade_ts_read") or latest)

    from hermes_trader import ledger

    def ledger_read(tag):
        if runner_done:
            raise AssertionError("post-runner ledger read in nested probe")
        return 0

    monkeypatch.setattr(ledger, "count_open_with_lane", ledger_read)

    def runner(*args, **kwargs):
        nonlocal runner_done
        events.append("runner")
        runner_done = True
        floor["BTC"] = 222
        recent.append({"analysis_id": "a1", "size_usd": 100.0})
        latest["BTC"] = 222
        from hermes_trader.client.hl_client import _record_decision_occupancy
        _record_decision_occupancy("state_admission", 2)
        return RUNNER_REASON

    monkeypatch.setattr(ex, "_runner_entry_block_reason", runner)
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        from hermes_trader.agents.risk_gates import clause_slot_budget_check
        seen["last_trade_time"] = last_trade_time
        seen["budget"] = clause_slot_budget_check(
            {"long": {"max_clause_slots": 1}}, "long", config)
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        result = ex.maybe_execute(_analysis())

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert result["runner_rejected_shadow_accrual"]["status"] == "gate_pass"
    assert seen["last_trade_time"] == 111
    assert seen["budget"]["used"] == 0
    assert events == [
        "cooldown_floor_read", "recent_trades_read", "latest_trade_ts_read",
        "runner",
    ]
    assert forbidden == []
    assert captured == {}
    assert len(_dedicated_lines(caplog)) == 1


@pytest.mark.parametrize("missing", [
    "maxLeverage", "szDecimals", "pxDecimals", "dayNtlVlm",
])
def test_incomplete_market_snapshots_never_use_legacy_defaults(
        monkeypatch, tmp_path, missing):
    from hermes_trader.agents import executor as ex
    from hermes_trader.client import exchange, universe
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    entry = {
        "name": "BTC", "maxLeverage": 40, "szDecimals": 5,
        "pxDecimals": 4, "type": "perp",
    }
    entry.pop(missing, None)
    meta = {"BTC": entry}
    ctx = {"BTC": {}} if missing == "dayNtlVlm" else {
        "BTC": {"dayNtlVlm": 5_000_000.0},
    }
    monkeypatch.setattr(exchange, "_META_CACHE", {"": (time.time(), [entry])})
    monkeypatch.setattr(universe, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(universe, "_UNIVERSE_CACHE_PATH", tmp_path / "meta.json")
    monkeypatch.setattr(universe, "_SPOT_CACHE_PATH", tmp_path / "spot_meta.json")
    monkeypatch.setattr(universe, "_PERP_DEXS_CACHE_PATH", tmp_path / "perp_dexs.json")
    (tmp_path / "meta.json").write_text(json.dumps([meta, ctx]))

    with pytest.raises(SnapshotOnlyMarketError):
        ex._capture_outer_market_handoff({"coin": "BTC", "entry_px": 100.0})


def test_universe_snapshot_scope_blocks_every_fetch_and_write(
        monkeypatch, tmp_path):
    from hermes_trader.client import hl_client, universe, candlestore, exchange
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    monkeypatch.setattr(universe, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(universe, "_UNIVERSE_CACHE_PATH", tmp_path / "meta.json")
    monkeypatch.setattr(universe, "_SPOT_CACHE_PATH", tmp_path / "spot_meta.json")
    monkeypatch.setattr(universe, "_PERP_DEXS_CACHE_PATH", tmp_path / "perp_dexs.json")

    def no_session(*args, **kwargs):
        pytest.fail("live session used inside a snapshot scope")

    monkeypatch.setattr(hl_client, "_get_session", no_session)
    monkeypatch.setattr(hl_client, "_get_session_no_retry", no_session)
    write_path = tmp_path / "forbidden.json"
    with hl_client._decision_snapshot_capture_scope():
        for fetch in (
            universe.get_universe,
            universe._fetch_perp_meta,
            universe._fetch_spot_meta,
            lambda: universe._fetch_hip3_meta("xyz"),
            universe.list_hip3_dexes,
        ):
            with pytest.raises(SnapshotOnlyMarketError):
                fetch()
        with pytest.raises(SnapshotOnlyMarketError):
            universe._save_json_cached(write_path, {})
        with pytest.raises(SnapshotOnlyMarketError):
            hl_client._http_post("/info", {"type": "meta"})
        with pytest.raises(SnapshotOnlyMarketError):
            hl_client.fetch_hl_candles("BTC", "4h")
        with pytest.raises(SnapshotOnlyMarketError):
            candlestore.get_store()
        with pytest.raises(SnapshotOnlyMarketError):
            candlestore.harvest("BTC", "4h", [])
        with pytest.raises(SnapshotOnlyMarketError):
            exchange._get_info()
        with pytest.raises(SnapshotOnlyMarketError):
            exchange._cached_universe()
        with pytest.raises(SnapshotOnlyMarketError):
            exchange._make_exchange()
    assert not write_path.exists()


def test_decision_barrier_is_shared_with_existing_worker_threads(monkeypatch):
    from hermes_trader.client import hl_client
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    started = threading.Event()
    release = threading.Event()
    done = threading.Event()
    seen = []

    def no_session(*args, **kwargs):
        pytest.fail("worker reached a live session inside the decision barrier")

    monkeypatch.setattr(hl_client, "_get_session", no_session)
    monkeypatch.setattr(hl_client, "_get_session_no_retry", no_session)

    def worker():
        started.set()
        assert release.wait(5)
        try:
            hl_client.fetch_hl_candles("BTC", "4h", fresh=True)
        except SnapshotOnlyMarketError as exc:
            seen.append({
                "read_only": hl_client._candle_read_only(),
                "error": str(exc),
            })
        else:
            seen.append({"read_only": False, "error": "fetch returned"})
        finally:
            done.set()

    thread = threading.Thread(target=worker, name="accrual-scope-worker")
    thread.start()
    assert started.wait(5)
    with hl_client._read_only_candle_scope(snapshot={}):
        release.set()
        assert done.wait(5)
        thread.join(5)
        assert not thread.is_alive()
        assert seen == [{
            "read_only": True,
            "error": "candle_windows snapshot is not active",
        }]
    assert hl_client._candle_read_only() is False


def test_decision_scope_blocks_persistent_memory_mutation(tmp_path, monkeypatch):
    from hermes_trader.agents import memory as memory_module
    from hermes_trader.client import hl_client
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    memory_file = tmp_path / "agent-memory.json"
    monkeypatch.setattr(memory_module, "MEMORY_FILE", str(memory_file))
    mem = memory_module.AgentMemory.__new__(memory_module.AgentMemory)
    mem._initialized = True
    mem._entry_ctx = {}

    with hl_client._read_only_candle_scope(snapshot={}):
        with pytest.raises(SnapshotOnlyMarketError):
            mem.record_entry_context("BTC", "long", {"entry": 1})

    assert mem._entry_ctx == {}
    assert not memory_file.exists()
    assert not tmp_path.joinpath(memory_file.name + ".tmp").exists()


def test_inflight_http_request_blocks_decision_scope_entry():
    from hermes_trader.client import hl_client
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    started = threading.Event()
    release = threading.Event()
    done = threading.Event()
    errors = []

    @hl_client._decision_side_effect_operation("http")
    def request():
        started.set()
        release.wait(5)

    def worker():
        try:
            request()
        except Exception as exc:  # pragma: no cover - failure path assertion below
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=worker, name="accrual-http-race-worker")
    thread.start()
    assert started.wait(5)
    try:
        with pytest.raises(SnapshotOnlyMarketError):
            with hl_client._read_only_candle_scope(snapshot={}):
                pytest.fail("decision scope entered while HTTP was in flight")
    finally:
        release.set()
        assert done.wait(5)
        thread.join(5)

    assert not thread.is_alive()
    assert errors == []
    assert not hl_client._decision_side_effect_active_unlocked("http")
    assert hl_client._candle_read_only() is False


def test_malformed_enforcement_is_error_without_gate_evaluation(monkeypatch):
    from hermes_trader.agents import shadow_signals
    from hermes_trader import ledger

    ex, captured, _ = _exec_baseline(
        monkeypatch, _runner_cfg({"enabled": True, "mode": "shadow"}))
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    monkeypatch.setattr(ledger, "count_open_with_lane", lambda *args, **kwargs: 0)
    monkeypatch.setattr(
        ex.memory, "loss_cooldown_remaining_min", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(
        ex.memory, "cooldown_floor_ts_by_coin", lambda *args, **kwargs: {})

    def broken_enforcement(*args, **kwargs):
        raise ValueError("bad enforcement")

    monkeypatch.setattr(shadow_signals, "enforce_signals", broken_enforcement)
    gate_calls = []

    def gate(*args, **kwargs):
        gate_calls.append(args)
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    analysis = _cleanup_analysis()
    analysis["market_snapshot"] = {
        "mid_price": 100.0, "max_leverage": 40, "sz_decimals": 5,
        "px_decimals": 4, "market_volume_24h_usd": 5_000_000.0,
        "atr_4h": 2.0,
    }
    result = ex.maybe_execute(analysis)
    record = result.get("runner_rejected_shadow_accrual") or {}

    assert result["executed"] is False
    assert result["reason"] == RUNNER_REASON
    assert record["status"] == "error"
    assert record["gate_evaluated"] is False
    assert "signal_enforcement" in record["error"]
    assert gate_calls == []
    assert captured == {}


def test_strict_state_admission_requires_confidence():
    from hermes_trader.agents import risk_gates
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    with pytest.raises(SnapshotOnlyMarketError):
        risk_gates.state_admission(
            {"side": "long", "btc_drift_24h": 1.0},
            {"shadow": False, "long": {"btc24_max_pct": 2.0}},
            True, strict_snapshot=True)


def test_incomplete_snapshot_context_requires_confidence():
    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError, _read_only_candle_scope,
    )

    ctx = _snapshot_state_ctx(
        {"shadow": False, "long": {"btc24_max_pct": 2.0}}, side="long")
    del ctx.confidence
    snapshot = {"tape_cache": ({"drift": 1.0, "net6h": 0.0}, time.time())}
    with _read_only_candle_scope(snapshot=snapshot, ledger_open={}):
        with pytest.raises(SnapshotOnlyMarketError):
            _call_snapshot_state(ctx)


@pytest.mark.parametrize("clause,side,tape", [
    ({"shadow": False, "long": {"btc24_max_pct": 2.0}}, "long",
     {"drift": True, "net6h": 0.0}),
    ({"shadow": False, "long": {"btc24_max_pct": 2.0}}, "long",
     {"drift": "banana", "net6h": 0.0}),
    ({"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
        "net6h_recovery_max_pct": 2.0}}, "short",
     {"drift": -1.5, "net6h": True}),
    ({"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
        "net6h_recovery_max_pct": 2.0}}, "short",
     {"drift": -1.5, "net6h": "banana"}),
    ({"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
        "net6h_recovery_max_pct": 2.0}}, "short",
     {"drift": -1.5, "net6h": float("nan")}),
])
def test_snapshot_ingestion_rejects_invalid_present_values(clause, side, tape):
    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError, _read_only_candle_scope,
    )

    ctx = _snapshot_state_ctx(clause, side=side)
    snapshot = {"tape_cache": (tape, time.time())}
    with _read_only_candle_scope(snapshot=snapshot, ledger_open={}):
        with pytest.raises(SnapshotOnlyMarketError):
            _call_snapshot_state(ctx)


def test_snapshot_missing_recovery_leg_remains_inert():
    from hermes_trader.client.hl_client import _read_only_candle_scope

    clause = {"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
        "net6h_recovery_max_pct": 2.0,
    }}
    ctx = _snapshot_state_ctx(clause, side="short")
    snapshot = {"tape_cache": ({"drift": -1.5}, time.time())}
    with _read_only_candle_scope(snapshot=snapshot, ledger_open={}):
        result, _ = _call_snapshot_state(ctx)
    assert result["pass"] is True


@pytest.mark.parametrize("bad", [True, float("nan"), "banana"])
def test_snapshot_quality_rejects_invalid_signal_values(bad):
    from hermes_trader.agents import risk_gates
    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError, _read_only_candle_scope,
    )

    clause = {"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
        "quality": {"max_expert_spread_pct": 5.0},
    }}
    ctx = _snapshot_state_ctx(clause, side="short")
    ctx.decision_signal_snapshot = {
        "expert": SimpleNamespace(spread_pct=bad, error=None),
    }
    config = {"runner_entry_gate": {"allow_shorts": True},
              "expert_select": {"enabled": True}}
    original = {"pass": False, "reason": "original confidence block"}
    snapshot = {"tape_cache": ({"drift": -1.5, "net6h": 0.0}, time.time())}
    with _read_only_candle_scope(snapshot=snapshot, ledger_open={}):
        with pytest.raises(SnapshotOnlyMarketError):
            risk_gates._state_conf_admission(ctx, config, original, 0.65)


@pytest.mark.parametrize("analysis", [
    {"side": "long", "confidence": "banana", "btc_drift_24h": 1.0},
    {"side": "long", "confidence": 0.5, "btc_drift_24h": "banana"},
])
def test_strict_state_admission_rejects_malformed_producer_values(analysis):
    from hermes_trader.agents import risk_gates
    from hermes_trader.client.hl_client import SnapshotOnlyMarketError

    with pytest.raises(SnapshotOnlyMarketError):
        risk_gates.state_admission(
            analysis, {"shadow": False, "long": {"btc24_max_pct": 2.0}},
            True, strict_snapshot=True)


@pytest.mark.parametrize("signal_key,bad", [
    ("chronos", "012345"),
    ("chronos", b"012345"),
    ("chronos", {"0": 1}),
    ("chronos", 123),
    ("chronos", [1e308] * 6),
    ("tirex", 1e308),
])
def test_snapshot_quality_rejects_invalid_containers_and_derived_overflow(
        signal_key, bad):
    from hermes_trader.agents import risk_gates
    from hermes_trader.client.hl_client import (
        SnapshotOnlyMarketError, _read_only_candle_scope,
    )

    if signal_key == "chronos":
        signal = SimpleNamespace(error=None, q90_path_pct=bad)
        quality_key = "max_chronos_tail_pct"
        family_config = {
            "chronos_signal": {"enabled": True},
            "chronos_tail_trigger_gate": {"window_steps": 6},
        }
    else:
        signal = SimpleNamespace(error=None, median_pct=bad)
        quality_key = "max_tirex_median_pct"
        family_config = {"tirex_signal": {"enabled": True}}
    clause = {"shadow": False, "short": {
        "btc24_min_pct": -3.0, "btc24_max_pct": 0.0,
        "quality": {quality_key: 5.0},
    }}
    ctx = _snapshot_state_ctx(clause, side="short")
    ctx.decision_signal_snapshot = {signal_key: signal}
    config = {"runner_entry_gate": {"allow_shorts": True}, **family_config}
    original = {"pass": False, "reason": "original confidence block"}
    snapshot = {"tape_cache": ({"drift": -1.5, "net6h": 0.0}, time.time())}
    with _read_only_candle_scope(snapshot=snapshot, ledger_open={}):
        with pytest.raises(SnapshotOnlyMarketError):
            risk_gates._state_conf_admission(ctx, config, original, 0.65)


def test_maybe_execute_preserves_raw_neutral_provenance_through_probe(
        monkeypatch, tmp_path):
    from hermes_trader.agents import (
        config_store, executor as ex, risk_gates as rg, shadow_signals,
    )

    config_path = tmp_path / "agent.json"
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "seat.json").write_text(json.dumps({
        "model": "seat", "gate_bars": {},
    }))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    monkeypatch.setattr(config_store, "MODEL_CONFIG_DIR", str(profiles))

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["capital_rotation"] = {
        "enabled": True, "shadow_mode": False,
        "min_candidate_composite": 20.0, "min_hold_minutes": 0.0,
    }
    overrides["shadow_signals"] = {"enabled": True}
    ex, _captured, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden_calls = _forbidden_spies(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
        veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min",
                        lambda coin: 0.0)

    cfg.update({
        "neutral_crowded_with_shadow": True,
        "neutralCrowdedWithShadow": None,
    })
    config_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(ex, "read_agent_config", config_store.read_agent_config)

    class PreflightReached(Exception):
        pass

    def preflight_reached(*args, **kwargs):
        raise PreflightReached("PREFLIGHT_REACHED")

    monkeypatch.setattr(rg, "_preflight_snapshot_market", preflight_reached)
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        snapshot_config = ctx.decision_profile_snapshot["config"]
        seen["snapshot_type"] = type(snapshot_config).__name__
        seen["snapshot_raw"] = getattr(snapshot_config, "_raw_neutral", None)
        seen["local_config_type"] = type(config).__name__
        seen["local_config_raw"] = getattr(config, "_raw_neutral", None)
        try:
            rg.eval_all_gates(ctx, config=config)
        except Exception as exc:
            seen["eval_error"] = (type(exc).__name__, str(exc))
        else:
            seen["eval_error"] = ("RETURNED", "")
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis())

    assert seen["snapshot_type"] == "_RawNeutralConfig"
    assert seen["local_config_type"] == "_RawNeutralConfig"
    assert seen["local_config_raw"] == seen["snapshot_raw"]
    assert seen["eval_error"][0] == "SnapshotOnlyMarketError"
    assert "neutralCrowdedWithShadow" in seen["eval_error"][1]
    assert result["runner_rejected_shadow_accrual"]["status"] == "error"
    assert not forbidden_calls


def test_maybe_execute_preserves_decision_voice_profile_provenance(
        monkeypatch, tmp_path):
    from hermes_trader.agents import (
        config_store, executor as ex, risk_gates as rg, shadow_signals,
    )

    config_path = tmp_path / "agent.json"
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "seat.json").write_text(json.dumps({
        "model": "seat", "gate_bars": {},
    }))
    (profiles / "dv.json").write_text(json.dumps({
        "model": "dv", "neutral_crowded_with_shadow": True,
        "neutralCrowdedWithShadow": None,
    }))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    monkeypatch.setattr(config_store, "MODEL_CONFIG_DIR", str(profiles))

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["capital_rotation"] = {
        "enabled": True, "shadow_mode": False,
        "min_candidate_composite": 20.0, "min_hold_minutes": 0.0,
    }
    overrides["shadow_signals"] = {"enabled": True}
    overrides["decision_voice_gate"] = {"enabled": True}
    overrides["llm"] = {"decision_voice": {"model_profile": "dv"}}
    ex, _captured, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden_calls = _forbidden_spies(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
        veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min",
                        lambda coin: 0.0)
    cfg["neutral_crowded_with_min_conf"] = 0.5
    config_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(ex, "read_agent_config", config_store.read_agent_config)

    class PreflightReached(Exception):
        pass

    def preflight_reached(*args, **kwargs):
        raise PreflightReached("PREFLIGHT_REACHED")

    monkeypatch.setattr(rg, "_preflight_snapshot_market", preflight_reached)
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        snapshot = ctx.decision_profile_snapshot
        voice = snapshot.get("decision_voice_slot")
        seen["voice_type"] = type(voice).__name__
        seen["voice_raw"] = getattr(voice, "_raw_neutral", None)
        try:
            rg.eval_all_gates(ctx, config=config)
        except Exception as exc:
            seen["eval_error"] = (type(exc).__name__, str(exc))
            raise
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis(primary_model="seat"))

    assert seen["voice_type"] == "_RawNeutralConfig"
    assert seen["voice_raw"]["neutralCrowdedWithShadow"] is None
    assert seen["eval_error"][0] == "SnapshotOnlyMarketError"
    assert "neutralCrowdedWithShadow" in seen["eval_error"][1]
    assert result["runner_rejected_shadow_accrual"]["status"] == "error"
    assert not forbidden_calls


def test_resolver_profile_only_neutral_overlay_reaches_preflight(
        monkeypatch, tmp_path):
    from hermes_trader.agents import (
        config_store, executor as ex, risk_gates as rg,
    )

    config_path = tmp_path / "agent.json"
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "seat.json").write_text(json.dumps({
        "model": "seat",
        "gate_bars": {
            "neutral_crowded_with_min_conf": 0.72,
            "neutral_crowded_with_shadow": False,
        },
    }))
    config_path.write_text(json.dumps({
        "mode": "shadow", "min_ai_confidence": 0.8,
    }))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    monkeypatch.setattr(config_store, "MODEL_CONFIG_DIR", str(profiles))

    snapshot = ex._resolve_decision_snapshot(
        {"side": "long", "primary_model": "seat", "duelist_at_entry": {}},
        config_store.read_agent_config(),
    )
    assert snapshot["config"]["neutral_crowded_with_min_conf"] == 0.72
    assert snapshot["config"]["neutral_crowded_with_shadow"] is False
    assert snapshot["config"]._raw_neutral == {
        "neutral_crowded_with_min_conf": 0.72,
        "neutral_crowded_with_shadow": False,
    }

    class PreflightReached(Exception):
        pass

    def preflight_reached(*args, **kwargs):
        raise PreflightReached("PREFLIGHT_REACHED")

    monkeypatch.setattr(rg, "_preflight_snapshot_market", preflight_reached)
    ctx = _snapshot_state_ctx({}, confidence=0.70)
    ctx.decision_profile_snapshot = snapshot
    ctx.decision_signal_snapshot = {}
    with pytest.raises(PreflightReached, match="PREFLIGHT_REACHED"):
        rg.eval_all_gates(ctx, config=snapshot["config"])


def test_maybe_execute_allows_valid_cross_alias_inline_override(
        monkeypatch, tmp_path):
    from hermes_trader.agents import (
        config_store, executor as ex, risk_gates as rg, shadow_signals,
    )

    config_path = tmp_path / "agent.json"
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "seat.json").write_text(json.dumps({
        "model": "seat", "gate_bars": {},
    }))
    (profiles / "dv.json").write_text(json.dumps({
        "model": "dv", "neutral_crowded_with_shadow": None,
    }))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    monkeypatch.setattr(config_store, "MODEL_CONFIG_DIR", str(profiles))

    overrides = _runner_cfg({"enabled": True, "mode": "shadow"})
    overrides["capital_rotation"] = {
        "enabled": True, "shadow_mode": False,
        "min_candidate_composite": 20.0, "min_hold_minutes": 0.0,
    }
    overrides["shadow_signals"] = {"enabled": True}
    overrides["decision_voice_gate"] = {"enabled": True}
    overrides["llm"] = {"decision_voice": {
        "model_profile": "dv", "neutralCrowdedWithShadow": True,
    }}
    ex, _captured, cfg = _exec_baseline(monkeypatch, overrides)
    _quiet_signal_paths(monkeypatch, ex)
    _block_runner(monkeypatch, ex)
    forbidden_calls = _forbidden_spies(monkeypatch, ex)
    monkeypatch.setattr(shadow_signals, "run_shadow_async",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(shadow_signals, "enforce_signals", lambda *args, **kwargs: SimpleNamespace(
        veto=False, boost=False, veto_reason="", boost_reason=""))
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min",
                        lambda coin: 0.0)
    cfg["neutral_crowded_with_min_conf"] = 0.5
    config_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(ex, "read_agent_config", config_store.read_agent_config)

    class PreflightReached(Exception):
        pass

    def preflight_reached(*args, **kwargs):
        raise PreflightReached("PREFLIGHT_REACHED")

    monkeypatch.setattr(rg, "_preflight_snapshot_market", preflight_reached)
    seen = {}

    def gate(ctx, config, last_trade_time=None):
        voice = ctx.decision_profile_snapshot.get("decision_voice_slot")
        seen["voice"] = dict(voice)
        seen["voice_raw"] = getattr(voice, "_raw_neutral", None)
        try:
            rg.eval_all_gates(ctx, config=config)
        except Exception as exc:
            seen["eval_error"] = (type(exc).__name__, str(exc))
            raise
        return {
            "blocked": False, "block_reasons": [],
            "results": _complete_gate_results(),
        }

    monkeypatch.setattr(ex, "eval_all_gates", gate)
    result = ex.maybe_execute(_analysis(primary_model="seat"))

    assert seen["voice"]["neutralCrowdedWithShadow"] is True
    assert "neutral_crowded_with_shadow" not in seen["voice"]
    assert seen["voice_raw"] == {"neutralCrowdedWithShadow": True}
    assert seen["eval_error"][0] == "PreflightReached"
    assert result["runner_rejected_shadow_accrual"]["status"] == "error"
    assert not forbidden_calls
