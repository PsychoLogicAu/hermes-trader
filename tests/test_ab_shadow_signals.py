"""A/B shadow signals: early-cut at -1.5% spot (A) and paired max_loss 2.0 /
risk_per_trade_pct 0.0021 (B). Both are log-only accrual; never alter live
exits or sizing. Tests pin the log lines, one-log-per-position, fail-open
malformed config, and executor sizing wiring."""

import json
import logging
import time

import pytest

from hermes_trader.agents import dsl_exit
from hermes_trader.agents.dsl_exit import DSLTracker, ExitPolicy


def _policy(max_loss_pct=5.0, max_loss_roe_pct=30.0, protect_pct=1.5):
    return ExitPolicy(
        max_loss_pct=max_loss_pct,
        max_loss_roe_pct=max_loss_roe_pct,
        protect_pct=protect_pct,
        retrace_threshold=0.30,
        hard_timeout_minutes=180.0,
    )


def _tracker(tmp_path, monkeypatch, policy=None, leverage=5):
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl.json"))
    monkeypatch.setattr(dsl_exit, "_active_positions", {})
    return DSLTracker("BTC", "long", 100.0, time.time(), policy or _policy(), leverage=leverage)


def _records(caplog, marker):
    return [r for r in caplog.records if marker in r.getMessage()]


def test_shadow_finite_float_rejects_json_booleans():
    from hermes_trader.agents.risk_gates import _shadow_finite_float

    assert _shadow_finite_float(True) is None
    assert _shadow_finite_float(False) is None
    assert _shadow_finite_float(1.5) == 1.5
    assert _shadow_finite_float("1.5") == 1.5
    assert _shadow_finite_float(float("inf")) is None
    assert _shadow_finite_float("1e999") is None


def test_early_cut_shadow_logs_once_and_never_exits(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "early_cut_shadow": {"enabled": True, "depth_pct": 1.5},
    })
    t = _tracker(tmp_path, monkeypatch)
    caplog.set_level(logging.WARNING)

    v = t.check(98.5)  # long: -1.5% spot exactly
    assert v.exit is False
    recs = _records(caplog, "early_cut WOULD HAVE EXITED")
    assert len(recs) == 1
    msg = recs[0].getMessage()
    assert "NOT exiting" in msg
    assert "unrealized -1.50%" in msg
    assert "shadow accrual, A" in msg

    caplog.clear()
    v2 = t.check(97.0)  # deeper loss, same position: no second log
    assert v2.exit is False
    assert _records(caplog, "early_cut WOULD HAVE EXITED") == []


def test_early_cut_shadow_threshold_and_disabled(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "early_cut_shadow": {"enabled": True, "depth_pct": 1.5},
    })
    t = _tracker(tmp_path, monkeypatch)
    caplog.set_level(logging.WARNING)

    v = t.check(98.6)  # -1.4% spot: below threshold, no fire
    assert v.exit is False
    assert _records(caplog, "early_cut WOULD HAVE EXITED") == []

    v2 = t.check(98.5)
    assert v2.exit is False
    assert len(_records(caplog, "early_cut WOULD HAVE EXITED")) == 1

    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "early_cut_shadow": {"enabled": False, "depth_pct": 1.5},
    })
    t2 = _tracker(tmp_path, monkeypatch)
    caplog.clear()
    v3 = t2.check(98.5)
    assert v3.exit is False
    assert _records(caplog, "early_cut WOULD HAVE EXITED") == []


def test_early_cut_shadow_malformed_config_is_inert(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "early_cut_shadow": {"enabled": True, "depth_pct": "bad"},
    })
    t = _tracker(tmp_path, monkeypatch)
    caplog.set_level(logging.WARNING)
    v = t.check(98.5)
    assert v.exit is False
    assert _records(caplog, "early_cut WOULD HAVE EXITED") == []


def test_paired_stop_shadow_logs_once_and_never_exits(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
        },
    })
    t = _tracker(tmp_path, monkeypatch, leverage=5)
    caplog.set_level(logging.WARNING)

    v = t.check(98.0)  # long: loss 2.0% spot == shadow cap
    assert v.exit is False  # live cap is 5%; phase1 floor 95; no live exit
    recs = _records(caplog, "paired_stop_sizing WOULD HAVE EXITED")
    assert len(recs) == 1
    msg = recs[0].getMessage()
    assert "shadow cap 2.00% spot" in msg
    assert "live cap 5.00% spot" in msg
    assert "NOT exiting" in msg
    assert "shadow accrual, B" in msg

    caplog.clear()
    v2 = t.check(97.0)  # loss 3.0%, still above live 5% cap: no second log
    assert v2.exit is False
    assert _records(caplog, "paired_stop_sizing WOULD HAVE EXITED") == []


def test_paired_stop_shadow_fires_before_live_max_loss(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
        },
    })
    t = _tracker(tmp_path, monkeypatch, leverage=5)
    caplog.set_level(logging.WARNING)

    v = t.check(95.0)  # loss 5.0% == live max_loss cap
    assert v.exit is True and "max_loss" in v.reason
    recs = _records(caplog, "paired_stop_sizing WOULD HAVE EXITED")
    assert len(recs) == 1
    assert "shadow cap 2.00% spot" in recs[0].getMessage()


def test_paired_stop_shadow_respects_roe_cap(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
        },
    })
    t = _tracker(tmp_path, monkeypatch, leverage=20)
    caplog.set_level(logging.WARNING)

    v = t.check(98.5)  # loss 1.5% spot; ROE cap 30/20 = 1.5 binds shadow cap
    assert v.exit is True and "max_loss" in v.reason
    recs = _records(caplog, "paired_stop_sizing WOULD HAVE EXITED")
    assert len(recs) == 1
    assert "shadow cap 1.50% spot" in recs[0].getMessage()


def test_paired_stop_shadow_disabled_and_malformed(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "paired_stop_sizing_shadow": {"enabled": False, "max_loss_pct": 2.0},
    })
    t = _tracker(tmp_path, monkeypatch, leverage=5)
    caplog.set_level(logging.WARNING)
    v = t.check(95.0)
    assert v.exit is True
    assert _records(caplog, "paired_stop_sizing WOULD HAVE EXITED") == []

    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "paired_stop_sizing_shadow": {"enabled": True, "max_loss_pct": "bad"},
    })
    t2 = _tracker(tmp_path, monkeypatch, leverage=5)
    caplog.clear()
    v2 = t2.check(95.0)
    assert v2.exit is True
    assert _records(caplog, "paired_stop_sizing WOULD HAVE EXITED") == []


def test_shadow_logged_flags_survive_state_roundtrip(tmp_path, monkeypatch):
    t = _tracker(tmp_path, monkeypatch)
    t._early_cut_shadow_logged = True
    t._paired_stop_shadow_logged = True
    d = dsl_exit._tracker_to_dict(t)
    t2 = dsl_exit._tracker_from_dict(d)
    assert t2._early_cut_shadow_logged is True
    assert t2._paired_stop_shadow_logged is True


def test_executor_paired_stop_shadow_sizing_logs_without_resizing(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    cfg = {
        "leverage": 5,
        "dsl_exit": {
            "max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
            "protect_pct": 0.5, "retrace_threshold": 0.3,
            "hard_timeout_minutes": 180.0,
        },
        "atr_risk_sizing": {
            "enabled": True, "risk_per_trade_pct": 0.0053,
            "sizing_basis": "primary_stop",
        },
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
        },
    }
    ex, captured, _ = _exec_baseline(monkeypatch, cfg)
    caplog.set_level(logging.WARNING)

    r = ex.maybe_execute(_analysis())
    assert r["executed"] is True, r
    recs = _records(caplog, "paired_stop_sizing WOULD HAVE SIZED")
    assert len(recs) == 1
    msg = recs[0].getMessage()
    assert "notional $105" in msg
    assert "live notional $106" in msg
    assert "NOT resizing" in msg
    assert "shadow accrual, B" in msg
    # Live sizing unchanged: 106 notional / mid 100 = 1.06 coin.
    assert abs(captured["size"] - 1.06) < 1e-6


def test_executor_paired_stop_shadow_sizing_disabled_and_malformed(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    base = {
        "leverage": 5,
        "dsl_exit": {
            "max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
            "protect_pct": 0.5, "retrace_threshold": 0.3,
            "hard_timeout_minutes": 180.0,
        },
        "atr_risk_sizing": {
            "enabled": True, "risk_per_trade_pct": 0.0053,
            "sizing_basis": "primary_stop",
        },
    }
    ex, captured, _ = _exec_baseline(monkeypatch, {
        **base,
        "paired_stop_sizing_shadow": {"enabled": False, "max_loss_pct": 2.0},
    })
    caplog.set_level(logging.WARNING)
    r = ex.maybe_execute(_analysis())
    assert r["executed"] is True, r
    assert _records(caplog, "paired_stop_sizing WOULD HAVE SIZED") == []
    assert abs(captured["size"] - 1.06) < 1e-6

    ex2, captured2, _ = _exec_baseline(monkeypatch, {
        **base,
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": "bad", "risk_per_trade_pct": 0.0021,
        },
    })
    caplog.clear()
    r2 = ex2.maybe_execute(_analysis())
    assert r2["executed"] is True, r2
    assert _records(caplog, "paired_stop_sizing WOULD HAVE SIZED") == []
    assert abs(captured2["size"] - 1.06) < 1e-6


def test_malformed_early_cut_does_not_suppress_paired_stop(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "early_cut_shadow": {"enabled": True, "depth_pct": "bad"},
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
        },
    })
    t = _tracker(tmp_path, monkeypatch, leverage=5)
    caplog.set_level(logging.WARNING)

    v = t.check(98.0)
    assert v.exit is False
    assert _records(caplog, "early_cut WOULD HAVE EXITED") == []
    assert len(_records(caplog, "paired_stop_sizing WOULD HAVE EXITED")) == 1
    assert t._paired_stop_shadow_logged is True


def test_dsl_shadow_enabled_is_strict(tmp_path, monkeypatch, caplog):
    for enabled in ("false", 1, "true", None):
        monkeypatch.setattr(dsl_exit, "_shadow_config", lambda enabled=enabled: {
            "early_cut_shadow": {"enabled": enabled, "depth_pct": 1.5},
        })
        t = _tracker(tmp_path, monkeypatch)
        caplog.set_level(logging.WARNING)
        v = t.check(98.5)
        assert v.exit is False
        assert _records(caplog, "early_cut WOULD HAVE EXITED") == []


def test_dsl_shadow_numeric_finite_matrix(tmp_path, monkeypatch, caplog):
    for depth in (float("inf"), float("nan"), "1e999", "-inf", 0, -1, True, False):
        monkeypatch.setattr(dsl_exit, "_shadow_config", lambda depth=depth: {
            "early_cut_shadow": {"enabled": True, "depth_pct": depth},
        })
        t = _tracker(tmp_path, monkeypatch)
        caplog.set_level(logging.WARNING)
        v = t.check(98.5)
        assert v.exit is False
        assert _records(caplog, "early_cut WOULD HAVE EXITED") == []


def test_dsl_paired_stop_shadow_numeric_finite_matrix(tmp_path, monkeypatch, caplog):
    for max_loss in (float("inf"), float("nan"), "1e999", "-inf", 0, -1, True, False):
        monkeypatch.setattr(dsl_exit, "_shadow_config", lambda max_loss=max_loss: {
            "paired_stop_sizing_shadow": {
                "enabled": True, "max_loss_pct": max_loss, "risk_per_trade_pct": 0.0021,
            },
        })
        t = _tracker(tmp_path, monkeypatch, leverage=5)
        caplog.set_level(logging.WARNING)
        v = t.check(98.0)
        assert v.exit is False
        assert _records(caplog, "paired_stop_sizing WOULD HAVE EXITED") == []


def test_dsl_paired_stop_shadow_inf_at_roe_boundary_is_inert(tmp_path, monkeypatch, caplog):
    # leverage=20 makes the ROE cap 30/20 = 1.5 bind; bare float(inf) would
    # still produce a 1.50% shadow cap and emit a garbled marker.
    for max_loss in (float("inf"), float("nan"), "1e999", True):
        monkeypatch.setattr(dsl_exit, "_shadow_config", lambda max_loss=max_loss: {
            "paired_stop_sizing_shadow": {
                "enabled": True, "max_loss_pct": max_loss, "risk_per_trade_pct": 0.0021,
            },
        })
        t = _tracker(tmp_path, monkeypatch, leverage=20)
        caplog.set_level(logging.WARNING)
        v = t.check(98.5)
        assert v.exit is True and "max_loss" in v.reason  # live ROE cap still fires
        assert _records(caplog, "paired_stop_sizing WOULD HAVE EXITED") == []


def test_dsl_paired_stop_shadow_enabled_is_strict(tmp_path, monkeypatch, caplog):
    for enabled in ("false", 1, "true", None):
        monkeypatch.setattr(dsl_exit, "_shadow_config", lambda enabled=enabled: {
            "paired_stop_sizing_shadow": {
                "enabled": enabled, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
            },
        })
        t = _tracker(tmp_path, monkeypatch, leverage=5)
        caplog.set_level(logging.WARNING)
        v = t.check(98.0)
        assert v.exit is False
        assert _records(caplog, "paired_stop_sizing WOULD HAVE EXITED") == []


def test_dsl_shadow_absent_keys_are_inert(tmp_path, monkeypatch, caplog):
    cases = (
        {},
        {"early_cut_shadow": {}},
        {"early_cut_shadow": {"enabled": True}},
        {"early_cut_shadow": {"depth_pct": 1.5}},
        {"paired_stop_sizing_shadow": {}},
        {"paired_stop_sizing_shadow": {"enabled": True}},
        {"paired_stop_sizing_shadow": {"max_loss_pct": 2.0}},
    )
    for cfg in cases:
        monkeypatch.setattr(dsl_exit, "_shadow_config", lambda cfg=cfg: cfg)
        t = _tracker(tmp_path, monkeypatch, leverage=5)
        caplog.set_level(logging.WARNING)
        v = t.check(98.0)
        assert v.exit is False
        assert _records(caplog, "early_cut WOULD HAVE EXITED") == []
        assert _records(caplog, "paired_stop_sizing WOULD HAVE EXITED") == []


def test_shadow_config_read_failure_is_fail_open(monkeypatch):
    import hermes_trader.agents.config_store as cs

    def boom():
        raise RuntimeError("synthetic config failure")

    monkeypatch.setattr(cs, "read_agent_config", boom)
    assert dsl_exit._shadow_config() == {}


def test_dsl_check_config_read_failure_returns_live_verdict(tmp_path, monkeypatch, caplog):
    def boom():
        raise RuntimeError("synthetic config failure")

    monkeypatch.setattr(dsl_exit, "_shadow_config", boom)
    t = _tracker(tmp_path, monkeypatch, leverage=5)
    caplog.set_level(logging.WARNING)

    v = t.check(95.0)
    assert v.exit is True and "max_loss" in v.reason
    assert _records(caplog, "early_cut WOULD HAVE EXITED") == []
    assert _records(caplog, "paired_stop_sizing WOULD HAVE EXITED") == []


def test_dsl_shadow_numeric_strings_are_accepted(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(dsl_exit, "_shadow_config", lambda: {
        "early_cut_shadow": {"enabled": True, "depth_pct": "1.5"},
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": "2.0", "risk_per_trade_pct": "0.0021",
        },
    })
    t = _tracker(tmp_path, monkeypatch, leverage=5)
    caplog.set_level(logging.WARNING)

    v = t.check(98.0)
    assert v.exit is False
    assert len(_records(caplog, "early_cut WOULD HAVE EXITED")) == 1
    assert len(_records(caplog, "paired_stop_sizing WOULD HAVE EXITED")) == 1


def test_dsl_shadow_reads_real_config_store_root_blocks(tmp_path, monkeypatch, caplog):
    import hermes_trader.agents.config_store as cs

    monkeypatch.setattr(cs, "read_agent_config", lambda: {
        "early_cut_shadow": {"enabled": True, "depth_pct": 1.5},
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
        },
    })
    t = _tracker(tmp_path, monkeypatch, leverage=5)
    caplog.set_level(logging.WARNING)

    v = t.check(98.0)  # upct -2.0: A fires; loss 2.0: B fires
    assert v.exit is False
    assert len(_records(caplog, "early_cut WOULD HAVE EXITED")) == 1
    assert len(_records(caplog, "paired_stop_sizing WOULD HAVE EXITED")) == 1


def test_legacy_state_defaults_shadow_flags_false(tmp_path, monkeypatch):
    t = _tracker(tmp_path, monkeypatch)
    d = dsl_exit._tracker_to_dict(t)
    d.pop("early_cut_shadow_logged")
    d.pop("paired_stop_shadow_logged")
    t2 = dsl_exit._tracker_from_dict(d)
    assert t2._early_cut_shadow_logged is False
    assert t2._paired_stop_shadow_logged is False


def test_early_return_persists_shadow_flags(tmp_path, monkeypatch, caplog):
    cases = (
        ("a_only", {"early_cut_shadow": {"enabled": True, "depth_pct": 1.5}}, "early_cut_shadow_logged"),
        ("b_only", {"paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
        }}, "paired_stop_shadow_logged"),
        ("both", {
            "early_cut_shadow": {"enabled": True, "depth_pct": 1.5},
            "paired_stop_sizing_shadow": {
                "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
            },
        }, "both"),
    )
    for idx, (name, shadow_cfg, expected) in enumerate(cases):
        state_file = tmp_path / f"dsl_{name}.json"
        monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(state_file))
        monkeypatch.setattr(dsl_exit, "_shadow_config", lambda shadow_cfg=shadow_cfg: shadow_cfg)
        t = _tracker(tmp_path, monkeypatch, leverage=5)
        monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(state_file))
        monkeypatch.setattr(dsl_exit, "_active_positions", {"BTC_long": t})

        legacy = dsl_exit._tracker_to_dict(t)
        legacy.pop("early_cut_shadow_logged")
        legacy.pop("paired_stop_shadow_logged")
        state_file.write_text(json.dumps({"version": 1, "positions": [legacy]}))

        caplog.set_level(logging.WARNING)
        v = t.check(95.0)  # live max_loss early return
        assert v.exit is True and "max_loss" in v.reason, name

        if expected in ("early_cut_shadow_logged", "both"):
            assert t._early_cut_shadow_logged is True, name
        if expected in ("paired_stop_shadow_logged", "both"):
            assert t._paired_stop_shadow_logged is True, name

        data = json.loads(state_file.read_text())
        row = next(p for p in data["positions"] if p["coin"] == "BTC" and p["side"] == "long")
        if expected in ("early_cut_shadow_logged", "both"):
            assert row["early_cut_shadow_logged"] is True, name
        if expected in ("paired_stop_shadow_logged", "both"):
            assert row["paired_stop_shadow_logged"] is True, name
        t2 = dsl_exit._tracker_from_dict(row)
        if expected in ("early_cut_shadow_logged", "both"):
            assert t2._early_cut_shadow_logged is True, name
        if expected in ("paired_stop_shadow_logged", "both"):
            assert t2._paired_stop_shadow_logged is True, name


def test_executor_paired_stop_shadow_sizing_clamps_to_leverage_cap(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    cfg = {
        "leverage": 1,
        "dsl_exit": {
            "max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
            "protect_pct": 0.5, "retrace_threshold": 0.3,
            "hard_timeout_minutes": 180.0,
        },
        "atr_risk_sizing": {
            "enabled": True, "risk_per_trade_pct": 0.0053,
            "sizing_basis": "primary_stop",
        },
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 0.01, "risk_per_trade_pct": 0.0021,
        },
    }
    ex, captured, _ = _exec_baseline(monkeypatch, cfg)
    caplog.set_level(logging.WARNING)

    r = ex.maybe_execute(_analysis())
    assert r["executed"] is True, r
    recs = _records(caplog, "paired_stop_sizing WOULD HAVE SIZED")
    assert len(recs) == 1
    msg = recs[0].getMessage()
    assert "notional $1000" in msg
    assert "clamped:max_leverage" in msg
    assert abs(captured["size"] - 1.06) < 1e-6


def test_executor_paired_stop_shadow_sizing_strict_and_finite(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    base = {
        "leverage": 5,
        "dsl_exit": {
            "max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
            "protect_pct": 0.5, "retrace_threshold": 0.3,
            "hard_timeout_minutes": 180.0,
        },
        "atr_risk_sizing": {
            "enabled": True, "risk_per_trade_pct": 0.0053,
            "sizing_basis": "primary_stop",
        },
    }
    for shadow in (
        {"enabled": "false", "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021},
        {"enabled": 1, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021},
        {"enabled": True, "max_loss_pct": float("inf"), "risk_per_trade_pct": 0.0021},
        {"enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": float("nan")},
        {"enabled": True, "max_loss_pct": "1e999", "risk_per_trade_pct": 0.0021},
        {"enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": float("inf")},
        {"enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": "1e999"},
        {"enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0},
        {"enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": -1},
        {"enabled": True, "max_loss_pct": 2.0},
        {"enabled": True, "risk_per_trade_pct": 0.0021},
        {"enabled": True, "max_loss_pct": True, "risk_per_trade_pct": 0.0021},
        {"enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": True},
        {"enabled": True, "max_loss_pct": False, "risk_per_trade_pct": 0.0021},
        {"enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": False},
        {"enabled": True, "max_loss_pct": 0, "risk_per_trade_pct": 0.0021},
        {"enabled": True, "max_loss_pct": -1, "risk_per_trade_pct": 0.0021},
        {"max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021},
    ):
        ex, captured, _ = _exec_baseline(monkeypatch, {
            **base, "paired_stop_sizing_shadow": shadow,
        })
        caplog.set_level(logging.WARNING)
        r = ex.maybe_execute(_analysis())
        assert r["executed"] is True, r
        assert _records(caplog, "paired_stop_sizing WOULD HAVE SIZED") == []
        assert abs(captured["size"] - 1.06) < 1e-6


def test_executor_paired_stop_shadow_sizing_clamps_to_notional_cap(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    cfg = {
        "leverage": 5,
        "max_trade_notional_usd": 50,
        "dsl_exit": {
            "max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
            "protect_pct": 0.5, "retrace_threshold": 0.3,
            "hard_timeout_minutes": 180.0,
        },
        "atr_risk_sizing": {
            "enabled": True, "risk_per_trade_pct": 0.0053,
            "sizing_basis": "primary_stop",
        },
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": 2.0, "risk_per_trade_pct": 0.0021,
        },
    }
    ex, captured, _ = _exec_baseline(monkeypatch, cfg)
    caplog.set_level(logging.WARNING)

    r = ex.maybe_execute(_analysis())
    assert r["executed"] is True, r
    recs = _records(caplog, "paired_stop_sizing WOULD HAVE SIZED")
    assert len(recs) == 1
    msg = recs[0].getMessage()
    assert "WOULD HAVE SIZED BTC notional $50" in msg
    assert "clamped:notional_cap" in msg
    # Live sizing is also cap-bound here: 50 notional / mid 100 = 0.5 coin.
    assert abs(captured["size"] - 0.5) < 1e-6


def test_executor_paired_stop_shadow_sizing_numeric_strings_accepted(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    cfg = {
        "leverage": 5,
        "dsl_exit": {
            "max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
            "protect_pct": 0.5, "retrace_threshold": 0.3,
            "hard_timeout_minutes": 180.0,
        },
        "atr_risk_sizing": {
            "enabled": True, "risk_per_trade_pct": 0.0053,
            "sizing_basis": "primary_stop",
        },
        "paired_stop_sizing_shadow": {
            "enabled": True, "max_loss_pct": "2.0", "risk_per_trade_pct": "0.0021",
        },
    }
    ex, captured, _ = _exec_baseline(monkeypatch, cfg)
    caplog.set_level(logging.WARNING)

    r = ex.maybe_execute(_analysis())
    assert r["executed"] is True, r
    recs = _records(caplog, "paired_stop_sizing WOULD HAVE SIZED")
    assert len(recs) == 1
    assert "WOULD HAVE SIZED BTC notional $105" in recs[0].getMessage()
    assert abs(captured["size"] - 1.06) < 1e-6
