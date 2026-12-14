"""Tests for the version-tagged Chronos-3 shadow tail gate.

`chronos3_tail_trigger_gate` is a SEPARATE gate/result, not an alias of
`chronos_tail_trigger`: the config block, reason string, result key and
signal log tag all carry the version number (`chronos3` / `[chronos-3]`).
It reads only `chronos3_q10_path_pct` / `chronos3_q90_path_pct`. Default
posture is SHADOW (pass=true + shadow_would_block marker); flipping
`shadow_mode:false` makes the same shape rule block. All paths fail open.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from hermes_trader.agents import risk_gates  # noqa: E402


TAIL_CFG = {
    "enabled": True,
    "shadow_mode": True,
    "window_steps": 6,
    "min_adv_path_pct": 3.0,
    "min_conf": 0.9,
    "min_composite": 60.0,
    "no_composite_escape_on_impulse": True,
    "impulse_min_triggers": 2,
    "band": [-5.0, -2.0],
}


def _pair(cfg):
    """eval_all_gates expects the gate block nested under its config key."""
    return {"chronos3_tail_trigger_gate": cfg}


def _ctx(
    coin="TEST3",
    side="long",
    confidence=0.65,
    trade_notional_usd=1_000_000,
    market_volume_24h_usd=10.0,
    primary_model="",
    composite_score=0.0,
    volume_spike_fired=False,
    breakout_fired=False,
    momentum_burst_fired=False,
    chronos3_q10_path_pct=None,
    chronos3_q90_path_pct=None,
    chronos3_median_pct=None,
    chronos3_spread_pct=None,
) -> risk_gates.GateContext:
    return risk_gates.GateContext(
        confidence=confidence,
        current_positions=[],
        trade_notional_usd=trade_notional_usd,
        daily_pnl=0.0,
        market_volume_24h_usd=market_volume_24h_usd,
        coin=coin,
        trade_side=side,
        has_binary_news_risk=False,
        equity=0.0,
        total_open_notional=0.0,
        composite_score=composite_score,
        primary_model=primary_model,
        volume_spike_fired=volume_spike_fired,
        breakout_fired=breakout_fired,
        momentum_burst_fired=momentum_burst_fired,
        chronos3_q10_path_pct=chronos3_q10_path_pct,
        chronos3_q90_path_pct=chronos3_q90_path_pct,
        chronos3_median_pct=chronos3_median_pct,
        chronos3_spread_pct=chronos3_spread_pct,
    )


# ── shadow posture / version tag ──────────────────────────────────────────────

def test_shadow_fire_is_version_tagged():
    cfg = dict(TAIL_CFG)
    ctx = _ctx(
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True
    assert result["shadow_would_block"] is True
    assert "chronos3_tail_trigger" in result["reason"]
    assert "chronos_tail_trigger" not in result["reason"]


def test_live_mode_blocks_deep_tail():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is False
    assert "chronos3_tail_trigger" in result["reason"]
    assert "chronos_tail_trigger" not in result["reason"]


def test_shallow_tail_passes():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.4, -0.9, -1.2, -0.8, -0.4, -0.2],
        chronos3_q90_path_pct=[0.2, 0.5, 0.8, 0.6, 0.3, 0.1],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True
    assert result.get("reason") is None


def test_breach_after_window_is_ignored():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.4, -0.9, -1.2, -0.8, -0.4, -0.2, -9.0],
        chronos3_q90_path_pct=[0.2, 0.5, 0.8, 0.6, 0.3, 0.1, 9.0],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True


def test_wider_window_catches_the_same_breach():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    cfg["window_steps"] = 7
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.4, -0.9, -1.2, -0.8, -0.4, -2.0, -9.0],
        chronos3_q90_path_pct=[0.2, 0.5, 0.8, 0.6, 0.3, 1.0, 9.0],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is False


def test_missing_paths_fail_open():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(confidence=0.65)
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True


def test_short_path_is_none_not_partial():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-1.0],
        chronos3_q90_path_pct=[0.5],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True


def test_disabled_gate_passes():
    cfg = dict(TAIL_CFG)
    cfg["enabled"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True
    assert result.get("reason") is None


# ── conviction / composite escapes ─────────────────────────────────────────────

def test_high_conviction_does_not_block():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.95,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True


def test_conviction_escape_boundary_is_inclusive():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    cfg["min_conf"] = 0.85
    ctx = _ctx(
        confidence=0.85,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True


def test_composite_escape_allows():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        composite_score=86.5,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
        momentum_burst_fired=True,
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True


def test_composite_escape_closed_on_impulse():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        composite_score=86.5,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
        volume_spike_fired=True,
        breakout_fired=True,
        momentum_burst_fired=True,
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is False
    assert "chronos3_tail_trigger" in result["reason"]
    assert "composite escape closed on fresh-impulse class" in result["reason"]


def test_impulse_threshold_three_needs_all_three():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    cfg["impulse_min_triggers"] = 3
    ctx = _ctx(
        confidence=0.65,
        composite_score=86.5,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
        volume_spike_fired=True,
        breakout_fired=True,
        momentum_burst_fired=False,
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True


def test_band_is_config_inert_not_a_filter():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    first = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    cfg["band"] = [-3.5, -1.0]
    second = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert first["pass"] is False
    assert second["pass"] is False
    assert "chronos3_tail_trigger" in first["reason"]
    assert "chronos3_tail_trigger" in second["reason"]


def test_aligned_positive_q90_cannot_exempt_adverse_q10():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.2, 0.8, 3.8, 1.0, 0.6, 0.3],
        chronos3_median_pct=2.0,
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is False


def test_short_deep_q90_blocks():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        side="short",
        chronos3_q10_path_pct=[-0.4, -0.9, -1.1, -0.6, -0.2],
        chronos3_q90_path_pct=[0.2, 0.8, 3.8, 1.0, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is False


# ── all-gates wiring / result identity ─────────────────────────────────────

def test_eval_all_gates_has_versioned_result_key():
    cfg = dict(TAIL_CFG)
    result = risk_gates.eval_all_gates(
        _ctx(
            confidence=0.65,
            chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        ),
        _pair(cfg),
    )
    assert "chronos3_tail_trigger" in result["results"]
    assert "chronos_tail_trigger" in result["results"]
    gate = result["results"]["chronos3_tail_trigger"]
    assert gate["pass"] is True
    assert gate["shadow_would_block"] is True
    assert "chronos3_tail_trigger" in gate["reason"]


def test_eval_all_gates_live_mode_blocks():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    result = risk_gates.eval_all_gates(
        _ctx(
            confidence=0.65,
            chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
            chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
        ),
        _pair(cfg),
    )
    gate = result["results"]["chronos3_tail_trigger"]
    assert gate["pass"] is False
    assert "chronos3_tail_trigger" in gate["reason"]


def test_eval_all_gates_shadow_does_not_block_stack():
    cfg = dict(TAIL_CFG)
    result = risk_gates.eval_all_gates(
        _ctx(
            confidence=0.65,
            chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
            chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
        ),
        _pair(cfg),
    )
    gate = result["results"]["chronos3_tail_trigger"]
    assert gate["pass"] is True
    assert gate["shadow_would_block"] is True


def test_executor_gate_side_uses_chronos3_paths_not_chronos2():
    src = (
        Path(__file__).parent.parent / "hermes_trader/agents/executor.py"
    ).read_text()
    assert "chronos3_q10_path_pct=_chronos3_q10p" in src
    assert "chronos3_q90_path_pct=_chronos3_q90p" in src
    assert "chronos3_tail_trigger" in src
    assert "chronos3_q10_path_pct=_chronos_q10p" not in src


def test_executor_shadow_log_line_is_version_tagged():
    executor = (
        Path(__file__).parent.parent / "hermes_trader/agents/executor.py"
    ).read_text()
    signal = (
        Path(__file__).parent.parent / "hermes_trader/agents/chronos3_signal.py"
    ).read_text()
    assert "get_chronos3_signal_sync" in executor
    assert "_chronos3_q10p" in executor
    assert "[gate][SHADOW] [chronos-3] chronos3_tail_trigger" in executor
    assert "chronos3_signal" in executor
    assert "_format_chronos3_signal_log" in signal
    assert "[chronos-3]" in signal
    assert "amazon/chronos-3-base" in signal


def test_shipped_chronos3_gate_config_is_enabled_shadow_by_default():
    cfg = (Path(__file__).parent.parent / ".agent-config.json").read_text()
    import json
    data = json.loads(cfg)
    block = data.get("chronos3_tail_trigger_gate") or {}
    if not block:
        pytest.skip("chronos3_tail_trigger_gate not yet deployed in live config")
    assert block.get("enabled") is True
    assert block.get("shadow_mode") is True
    assert block.get("window_steps") == 6
    assert block.get("min_adv_path_pct") == 3.0
    assert block.get("min_conf") == 0.9


def test_malformed_gate_numeric_fails_open():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    cfg["window_steps"] = "junk"
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True
    assert "shadow_would_block" not in result


def test_malformed_gate_threshold_fails_open():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    cfg["min_adv_path_pct"] = "junk"
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True
    assert "shadow_would_block" not in result


def test_string_false_enabled_does_not_arm_gate():
    cfg = dict(TAIL_CFG)
    cfg["enabled"] = "false"
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True
    assert result.get("reason") is None


def test_string_false_shadow_mode_is_live_not_shadow():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = "false"
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[-0.5, -2.2, -3.1, -2.8, -1.8, -0.8],
        chronos3_q90_path_pct=[0.4, 1.0, 1.2, 0.9, 0.6, 0.3],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is False
    assert "shadow_would_block" not in result


def test_nan_gate_path_fails_open():
    cfg = dict(TAIL_CFG)
    cfg["shadow_mode"] = False
    ctx = _ctx(
        confidence=0.65,
        chronos3_q10_path_pct=[float("nan"), -3.0, -4.0, -4.0, -3.0, -2.0],
        chronos3_q90_path_pct=[float("nan"), 3.0, 4.0, 4.0, 3.0, 2.0],
    )
    result = risk_gates.chronos3_tail_trigger_gate(ctx, cfg)
    assert result["pass"] is True
    assert "shadow_would_block" not in result
