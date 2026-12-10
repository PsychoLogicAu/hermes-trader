"""Tests for the version-tagged Chronos-3 shadow signal.

Chronos-3 is a SEPARATE module/configured signal (`chronos3_signal` /
`agents/chronos3_signal.py`), not a mutation of the Chronos-2 signal:
  * log tag is `[chronos-3]` and the model id is rendered explicitly,
  * only `in_prompt:false` is wired by default (shadow accrual, executor attach),
  * the 3.x model's 103-knot quantile grid is matched at 0.10/0.90 for the
    gate path and 0.05/0.95 for wider-knot accrual,
  * all failures are error signals / fail-open, never a raise into the trade
    or gate path.

The forecast smoke tests use a fake pipeline so no model or network is
involved; the executor wiring tests fake the sync read.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from hermes_trader.agents import chronos3_signal as c3  # noqa: E402
from hermes_trader.agents import executor as ex  # noqa: E402
from hermes_trader.models.types import Candle  # noqa: E402


def _sig(
    medal=None,
    spread=None,
    side="long",
    q10=None,
    q90=None,
    q05=None,
    q95=None,
    error=None,
    model_id="amazon/chronos-3-base",
    horizon=12,
    ms=100.0,
):
    base = 100.0
    q_low = base * (1 + (q10[-1] if q10 is not None else -1.0) / 100)
    q_high = base * (1 + (q90[-1] if q90 is not None else 1.0) / 100)
    return c3.Chronos3Signal(
        coin="TEST3",
        side=side,
        context_last=base,
        median=base if medal is None else base * (1 + medal / 100),
        q_low=q_low,
        q_high=q_high,
        median_pct=medal,
        spread_pct=spread,
        horizon=horizon,
        model_id=model_id,
        inference_ms=ms,
        q10_path_pct=q10,
        q90_path_pct=q90,
        q05_path_pct=q05,
        q95_path_pct=q95,
        error=error,
    )


# ── version tag / model id in the log line ────────────────────────────────────

def test_log_line_is_version_tagged():
    line = c3._format_chronos3_signal_log(_sig(1.0, 2.0), debug=False)
    assert line.startswith("[chronos-3]")
    assert "chronos-2" not in line
    assert "amazon/chronos-3-base" not in line


def test_debug_line_carries_model_id_and_numeric_detail():
    line = c3._format_chronos3_signal_log(_sig(1.0, 2.0), debug=True)
    assert "model=amazon/chronos-3-base" in line
    assert "inference=100ms" in line
    assert "q_low=" in line and "q_high=" in line


def test_error_line_is_version_tagged():
    line = c3._format_chronos3_signal_log(_sig(error="disabled"), debug=False)
    assert line.startswith("[chronos-3]")
    assert "disabled" in line
    assert "chronos-2" not in line


# ── confidence floor ──────────────────────────────────────────────────────────

def test_confidence_ratio_is_abs_median_over_spread():
    assert c3.confidence_ratio(_sig(-0.08, 4.98)) == pytest.approx(0.08 / 4.98)
    assert c3.confidence_ratio(_sig(1.67, 6.45)) == pytest.approx(1.67 / 6.45)


def test_confidence_ratio_is_zero_when_spread_or_median_missing():
    assert c3.confidence_ratio(_sig(-0.08, None)) == 0.0
    assert c3.confidence_ratio(_sig(None, 4.98)) == 0.0
    assert c3.confidence_ratio(_sig(None, None)) == 0.0


def test_log_neutral_below_floor():
    line = c3._format_chronos3_signal_log(_sig(-0.08, 4.98), debug=False)
    assert "NEUTRAL (ratio 0.02 < 0.25)" in line
    assert "ALIGN" not in line and "MISMATCH" not in line


def test_log_align_above_floor():
    line = c3._format_chronos3_signal_log(_sig(1.67, 6.45), debug=False)
    assert "ALIGN" in line


def test_log_mismatch_above_floor():
    line = c3._format_chronos3_signal_log(_sig(-0.75, 2.0), debug=False)
    assert "MISMATCH" in line


def test_log_none_median_is_neutral():
    line = c3._format_chronos3_signal_log(_sig(None, 4.98), debug=False)
    assert "NEUTRAL (no median)" in line


def test_floor_zero_disables_not_default():
    assert c3.resolve_min_conf_ratio({"min_conf_ratio": 0}) == 0.0
    assert c3.resolve_min_conf_ratio({"min_conf_ratio": 0.0}) == 0.0
    assert c3.resolve_min_conf_ratio({}) == 0.25
    assert c3.resolve_min_conf_ratio({"min_conf_ratio": 0.4}) == 0.4
    assert c3.resolve_min_conf_ratio({"min_conf_ratio": -1}) == 0.0
    assert c3.resolve_min_conf_ratio({"min_conf_ratio": "junk"}) == 0.25


def test_floor_zero_end_to_end_never_neutral():
    line = c3._format_chronos3_signal_log(
        _sig(-0.08, 4.98), False,
        c3.resolve_min_conf_ratio({"min_conf_ratio": 0}),
    )
    assert "NEUTRAL" not in line


# ── wide-tail suffix / quantile matching ─────────────────────────────────────

def test_wide_tail_suffix_renders_both_gate_and_wide_knots():
    line = c3._format_chronos3_signal_log(
        _sig(
            -1.2,
            6.0,
            q10=[-0.5, -1.2, -2.8, -2.0, -1.0, -0.5],
            q90=[0.4, 0.9, 1.8, 1.2, 0.8, 0.3],
            q05=[-1.1, -2.1, -3.8, -2.7, -1.4, -0.7],
            q95=[0.7, 1.4, 2.6, 1.9, 1.2, 0.5],
        ),
        debug=False,
    )
    assert "wide_tail6(q10/q90)=" in line
    assert "wide_tail6(q05/q95)=" in line
    assert line.count("wide_tail6") == 2


def test_wide_tail_suffix_absent_when_paths_are_missing_or_short():
    line = c3._format_chronos3_signal_log(_sig(1.0, 2.0), debug=False)
    assert "wide_tail6" not in line
    line = c3._format_chronos3_signal_log(
        _sig(1.0, 2.0, q10=[-1.0], q90=[0.5]), debug=False
    )
    assert "wide_tail6" not in line


def test_find_quantile_index_is_closest_knot():
    knots = [0.1, 0.5, 0.9, 0.05, 0.95]
    assert c3._find_quantile_index(knots, 0.1) == 0
    assert c3._find_quantile_index(knots, 0.5) == 1
    assert c3._find_quantile_index(knots, 0.9) == 2
    assert c3._find_quantile_index(knots, 0.05) == 3
    assert c3._find_quantile_index(knots, 0.95) == 4


def test_coarse_grid_does_not_mislabel_wide_knots():
    class Coarse:
        quantiles = [0.1, 0.5, 0.9]

        def predict(self, inputs, prediction_length):
            f = torch.zeros(1, 3, prediction_length)
            for i in range(3):
                f[0, i, :] = 100.0 + (i - 1) * 5.0
            return [f]

    real_pipeline = c3._get_chronos3_pipeline
    c3._get_chronos3_pipeline = lambda: Coarse()
    try:
        sig = c3._forecast_from_candles(
            "TEST3", "long", [Candle(t=0, o=100, h=100, l=100, c=100, v=1.0)] * 10,
            {"context_length": 10, "forecast_horizon": 6},
        )
    finally:
        c3._get_chronos3_pipeline = real_pipeline
    assert sig.q05_path_pct is None and sig.q95_path_pct is None
    assert sig.q10_path_pct is not None


def test_dense_grid_sets_q05_and_q95_paths():
    class Dense:
        quantiles = [0.05, 0.1, 0.5, 0.9, 0.95]

        def predict(self, inputs, prediction_length):
            f = torch.zeros(1, 5, prediction_length)
            f[0, 0, :] = 98.0
            f[0, 1, :] = 99.0
            f[0, 2, :] = 101.0
            f[0, 3, :] = 103.0
            f[0, 4, :] = 104.0
            return [f]

    real_pipeline = c3._get_chronos3_pipeline
    c3._get_chronos3_pipeline = lambda: Dense()
    try:
        sig = c3._forecast_from_candles(
            "TEST3", "long", [Candle(t=0, o=100, h=100, l=100, c=100, v=1.0)] * 10,
            {"context_length": 10, "forecast_horizon": 6},
        )
    finally:
        c3._get_chronos3_pipeline = real_pipeline
    assert sig.q05_path_pct == pytest.approx([-2.0] * 6)
    assert sig.q95_path_pct == pytest.approx([4.0] * 6)
    assert sig.q10_path_pct == pytest.approx([-1.0] * 6)
    assert sig.q90_path_pct == pytest.approx([3.0] * 6)


def test_forecast_from_candles_fake_pipeline_works_end_to_end():
    class Fake:
        quantiles = [0.05, 0.1, 0.5, 0.9, 0.95]

        def predict(self, inputs, prediction_length):
            f = torch.zeros(1, 5, prediction_length)
            f[0, 0, :] = 97.0
            f[0, 1, :] = 98.5
            f[0, 2, :] = 100.5
            f[0, 3, :] = 102.0
            f[0, 4, :] = 103.0
            return [f]

    real_pipeline = c3._get_chronos3_pipeline
    c3._get_chronos3_pipeline = lambda: Fake()
    try:
        sig = c3._forecast_from_candles(
            "TEST3", "long", [Candle(t=0, o=100, h=100, l=100, c=100, v=1.0)] * 10,
            {"context_length": 10, "forecast_horizon": 6},
        )
    finally:
        c3._get_chronos3_pipeline = real_pipeline
    assert sig.median_pct == pytest.approx(0.5)
    assert sig.spread_pct == pytest.approx(3.5)
    assert sig.q10_path_pct == pytest.approx([-1.5] * 6)


def test_no_candles_is_an_error_signal_not_a_raise():
    real_pipeline = c3._get_chronos3_pipeline
    c3._get_chronos3_pipeline = lambda: object()
    try:
        sig = c3._forecast_from_candles(
            "TEST3", "long", [], {"context_length": 10, "forecast_horizon": 6}
        )
    finally:
        c3._get_chronos3_pipeline = real_pipeline
    assert sig.error == "no candles"
    assert sig.median_pct is None


def test_zero_last_close_is_an_error_signal_not_a_raise():
    class Fake:
        quantiles = [0.05, 0.1, 0.5, 0.9, 0.95]

        def predict(self, inputs, prediction_length):
            f = torch.zeros(1, 5, prediction_length)
            f[0, 0, :] = 0.0
            f[0, 1, :] = 0.0
            f[0, 2, :] = 0.0
            f[0, 3, :] = 0.0
            f[0, 4, :] = 0.0
            return [f]

    real_pipeline = c3._get_chronos3_pipeline
    c3._get_chronos3_pipeline = lambda: Fake()
    try:
        sig = c3._forecast_from_candles(
            "TEST3", "long",
            [Candle(t=0, o=0, h=0, l=0, c=0, v=1.0)] * 10,
            {"context_length": 10, "forecast_horizon": 6},
        )
    finally:
        c3._get_chronos3_pipeline = real_pipeline
    assert sig.error is not None
    assert "positive" in sig.error or "division" in sig.error
    assert sig.median_pct is None


# ── cache, timeout, and fail-open semantics ───────────────────────────────────

def test_timeout_abandons_and_never_caches():
    real_cfg = c3._get_chronos3_config
    real_compute = c3._compute_chronos3_signal
    real_get, real_set = c3._cache_get, c3._cache_set
    try:
        c3._get_chronos3_config = lambda: {
            "enabled": True,
            "cache_ttl_seconds": 300,
            "timeout_seconds": 0.2,
            "context_length": 10,
            "forecast_horizon": 6,
        }
        c3._cache_get = lambda coin, ttl: None
        c3._compute_chronos3_signal = lambda coin, side, cfg: (
            time.sleep(2.0),
            _sig(1.0, 2.0, error="timeout"),
        )[1]
        stored = []
        c3._cache_set = lambda coin, sig, ttl: stored.append((coin, sig))

        start = time.time()
        sig = c3._fetch_chronos3_signal("TEST3", "long")
        elapsed = time.time() - start
        assert elapsed < 1.5, f"caller blocked {elapsed:.1f}s past the 0.2s deadline"
        assert sig.error is not None and "timeout" in sig.error
        assert sig.median_pct is None
        assert stored == [], "timed-out signal must never be cached"
    finally:
        c3._get_chronos3_config = real_cfg
        c3._compute_chronos3_signal = real_compute
        c3._cache_get, c3._cache_set = real_get, real_set


def test_within_deadline_caches_normally():
    real_cfg = c3._get_chronos3_config
    real_compute = c3._compute_chronos3_signal
    real_get, real_set = c3._cache_get, c3._cache_set
    try:
        c3._get_chronos3_config = lambda: {
            "enabled": True,
            "cache_ttl_seconds": 300,
            "timeout_seconds": 5,
            "context_length": 10,
            "forecast_horizon": 6,
        }
        c3._cache_get = lambda coin, ttl: None
        c3._compute_chronos3_signal = lambda coin, side, cfg: _sig(1.0, 2.0)
        stored = []
        c3._cache_set = lambda coin, sig, ttl: stored.append((coin, sig))
        sig = c3._fetch_chronos3_signal("TEST3", "long")
        assert sig.error is None and sig.median_pct == pytest.approx(1.0)
        assert stored and stored[0][0] == "TEST3"
    finally:
        c3._get_chronos3_config = real_cfg
        c3._compute_chronos3_signal = real_compute
        c3._cache_get, c3._cache_set = real_get, real_set


def test_compute_crash_surfaces_as_error_signal():
    real_cfg = c3._get_chronos3_config
    real_compute = c3._compute_chronos3_signal
    real_get = c3._cache_get
    try:
        c3._get_chronos3_config = lambda: {
            "enabled": True,
            "cache_ttl_seconds": 300,
            "timeout_seconds": 5,
            "context_length": 10,
            "forecast_horizon": 6,
        }
        c3._cache_get = lambda coin, ttl: None

        def boom(coin, side, cfg):
            raise RuntimeError("kaboom")

        c3._compute_chronos3_signal = boom
        sig = c3._fetch_chronos3_signal("TEST3", "long")
        assert sig.error is not None and "kaboom" in sig.error
    finally:
        c3._get_chronos3_config = real_cfg
        c3._compute_chronos3_signal = real_compute
        c3._cache_get = real_get


def test_disabled_signal_returns_error_signal():
    real_cfg = c3._get_chronos3_config
    try:
        c3._get_chronos3_config = lambda: {"enabled": False}
        sig = c3._fetch_chronos3_signal("TEST3", "long")
    finally:
        c3._get_chronos3_config = real_cfg
    assert sig.error == "disabled"
    assert sig.median_pct is None


def test_async_wrapper_is_non_blocking_and_disabled_no_op():
    real_cfg = c3._get_chronos3_config
    try:
        c3._get_chronos3_config = lambda: {"enabled": False}
        c3.get_chronos3_signal_async("TEST3", "long")
    finally:
        c3._get_chronos3_config = real_cfg
    # No exception; the worker is daemon and disabled returns quietly.
    assert True


# ── executor attach / PASS wiring ────────────────────────────────────────────

def test_attach_sets_version_tagged_fields():
    real = ex.get_chronos3_signal_sync
    try:
        ex.get_chronos3_signal_sync = lambda coin, side: _sig(1.0, 2.0)
        result = {}
        ex._attach_chronos3_to_result(result, "TEST3", "long")
    finally:
        ex.get_chronos3_signal_sync = real
    assert result["chronos3_median_pct"] == pytest.approx(1.0)
    assert result["chronos3_aligned"] is True
    assert result["chronos3_aligned_if_long"] is True
    assert result["chronos3_aligned_if_short"] is False
    assert result["chronos3_error"] is None


def test_attach_failure_is_fail_open():
    real = ex.get_chronos3_signal_sync
    try:
        def boom(coin, side):
            raise RuntimeError("kaboom")

        ex.get_chronos3_signal_sync = boom
        result = {}
        ex._attach_chronos3_to_result(result, "TEST3", "long")
    finally:
        ex.get_chronos3_signal_sync = real
    assert result["chronos3_median_pct"] is None
    assert result["chronos3_aligned"] is None
    assert result["chronos3_aligned_if_long"] is None
    assert result["chronos3_aligned_if_short"] is None
    assert result["chronos3_tail_pct"] is None
    assert result["chronos3_error"] == "kaboom"


def test_attach_tail_uses_gate_knots():
    real = ex.get_chronos3_signal_sync
    try:
        ex.get_chronos3_signal_sync = lambda coin, side: _sig(
            1.0, 2.0,
            q10=[-0.5, -1.2, -3.2, -2.0, -1.0, -0.5],
            q90=[0.4, 0.8, 1.0, 0.9, 0.5, 0.2],
        )
        result = {}
        ex._attach_chronos3_to_result(result, "TEST3", "long")
    finally:
        ex.get_chronos3_signal_sync = real
    assert result["chronos3_tail_pct"] == pytest.approx(-3.2)


def test_attach_uses_passed_gate_window_not_runtime_config():
    real = ex.get_chronos3_signal_sync
    try:
        ex.get_chronos3_signal_sync = lambda coin, side: _sig(
            medal=1.0,
            spread=2.0,
            q10=[-1.0, -0.5, -0.2, -9.0, -0.1, -0.1],
            q90=[1.0, 0.5, 0.2, 9.0, 0.1, 0.1],
        )
        result = {}
        cfg = {"chronos3_tail_trigger_gate": {"window_steps": 3}}
        ex._attach_chronos3_to_result(result, "TEST3", "long", cfg)
    finally:
        ex.get_chronos3_signal_sync = real
    assert result["chronos3_tail_pct"] == pytest.approx(-1.0)


def test_nan_forecast_is_error_signal_not_a_pass():
    class FakeNan:
        quantiles = [0.05, 0.1, 0.5, 0.9, 0.95]

        def predict(self, inputs, prediction_length):
            f = torch.zeros(1, 5, prediction_length)
            f[0, 1, :] = float("nan")
            f[0, 2, :] = 100.5
            f[0, 3, :] = 102.0
            f[0, 4, :] = 103.0
            return [f]

    real_pipeline = c3._get_chronos3_pipeline
    c3._get_chronos3_pipeline = lambda: FakeNan()
    try:
        sig = c3._forecast_from_candles(
            "TEST3", "long", [Candle(t=0, o=100, h=100, l=100, c=100, v=1.0)] * 10,
            {"context_length": 10, "forecast_horizon": 6},
        )
    finally:
        c3._get_chronos3_pipeline = real_pipeline
    assert sig.error == "non-finite forecast"
    assert sig.median_pct is None
    assert sig.q10_path_pct is None


def test_route_verdict_pass_branch_wires_chronos3():
    src = (
        Path(__file__).parent.parent / "hermes_trader/agents/executor.py"
    ).read_text()
    assert "_attach_chronos3_to_result(_res, coin or \"unknown\", \"long\")" in src
    assert "chronos3_median_pct" in src
    assert "chronos3_aligned_if_long" in src
    assert "chronos3_aligned_if_short" in src


def test_shipped_chronos3_config_is_enabled_and_shadow_only():
    cfg = (Path(__file__).parent.parent / ".agent-config.json").read_text()
    import json
    data = json.loads(cfg)
    block = data.get("chronos3_signal") or {}
    if not block:
        pytest.skip("chronos3_signal not yet deployed in live config")
    assert block.get("enabled") is True
    assert block.get("model_id") == "amazon/chronos-3-base"
    assert block.get("debug") is True
    assert block.get("in_prompt") is False
    assert block.get("forecast_horizon") == 12
    assert block.get("context_length") == 50
