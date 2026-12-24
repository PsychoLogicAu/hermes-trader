"""CA-33 (board t_143922d4): primary_stop sizing must fund the stop that RESTS.

Sizing used to re-derive the effective stop with its own defaults (2.0 / 40.0)
and ignored dsl_exit.atr_stop, so the funded risk could disagree with the stop
that actually rests. These pins drive maybe_execute itself (wiring, not just the
helper) and assert both the notional and the logged stop pct against
`effective_max_loss_from_config` — the same helper the DSL loop and the backup
placement use — across a grid that includes atr_stop.enabled:True and
missing-key cases.
"""

import logging

import pytest

from hermes_trader.agents.dsl_exit import effective_max_loss_from_config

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
        # "off" — use a huge pct to take the book-room cap out of the grid.
        "max_total_notional_pct": 1000.0,
        "dsl_exit": dsl_exit,
        "atr_risk_sizing": {
            "enabled": True, "risk_per_trade_pct": RISK_PCT,
            "sizing_basis": "primary_stop",
        },
    }
    cfg.update(extra)
    return cfg


def _run(monkeypatch, caplog, dsl_exit, leverage=5, atr=None, extra=None):
    from test_cleanup import _analysis, _exec_baseline

    ex, captured, _ = _exec_baseline(
        monkeypatch, _cfg(dsl_exit, leverage, **(extra or {})))
    if atr is not None:
        monkeypatch.setattr(ex, "get_hl_atr", lambda *a, **k: atr)
    caplog.set_level(logging.INFO)
    result = ex.maybe_execute(_analysis())
    return result, captured


def _sizing_messages(caplog, marker="primary-stop equal-risk sizing"):
    return [r.getMessage() for r in caplog.records if marker in r.getMessage()]


@pytest.mark.parametrize("dsl_exit,leverage", [
    ({"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0}, 5),   # live-like: spot binds
    ({"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0}, 20),  # ROE cap binds
    ({}, 5),                                                 # missing keys -> 2.5/50
    ({}, 1),                                                 # missing keys at 1x
    ({"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
      "atr_stop": ATR_STOP}, 5),                             # atr_stop: 1.5*2% = 3%
    ({"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
      "atr_stop": ATR_STOP}, 20),                            # atr_stop + ROE binds
], ids=["live-like-spot-binds", "roe-cap-binds", "missing-keys-5x",
        "missing-keys-1x", "atr-stop-scaled", "atr-stop-roe-binds"])
def test_primary_stop_sizing_funds_the_resting_stop(monkeypatch, caplog,
                                                    dsl_exit, leverage):
    result, captured = _run(monkeypatch, caplog, dsl_exit, leverage)
    assert result["executed"] is True, result
    stop_pct = effective_max_loss_from_config(dsl_exit, leverage, ENTRY_ATR_PCT)
    expected_notional = RISK_PCT * EQUITY / (stop_pct / 100.0)
    assert expected_notional <= leverage * EQUITY  # grid stays below the lev clamp
    assert abs(captured["size"] * MID - expected_notional) < 1e-6
    sizing = _sizing_messages(caplog)
    assert len(sizing) == 1
    assert f"@ {stop_pct:.2f}% stop" in sizing[0]


def test_atr_stop_ceiling_caps_the_funded_stop(monkeypatch, caplog):
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0, "atr_stop": ATR_STOP}
    result, captured = _run(monkeypatch, caplog, dsl, 5, atr=10.0)
    assert result["executed"] is True, result
    # 1.5 * 10% = 15% -> ceiling 4.0% binds; ROE cap 30/5 = 6% does not.
    assert abs(captured["size"] * MID - RISK_PCT * EQUITY / 0.04) < 1e-6
    sizing = _sizing_messages(caplog)
    assert len(sizing) == 1 and "@ 4.00% stop" in sizing[0]


def test_atr_stop_floor_raises_the_funded_stop(monkeypatch, caplog):
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0, "atr_stop": ATR_STOP}
    result, captured = _run(monkeypatch, caplog, dsl, 5, atr=0.1)
    assert result["executed"] is True, result
    # 1.5 * 0.1% = 0.15% -> floor 1.0% binds.
    assert abs(captured["size"] * MID - RISK_PCT * EQUITY / 0.01) < 1e-6
    sizing = _sizing_messages(caplog)
    assert len(sizing) == 1 and "@ 1.00% stop" in sizing[0]


def test_zero_max_loss_fails_closed_instead_of_becoming_2pct(monkeypatch, caplog):
    # Old code did `float(_dsl.get("max_loss_pct", 2.0) or 2.0)`: a 0 became 2.0
    # and the trade sized against a stop that was never going to rest.
    result, captured = _run(
        monkeypatch, caplog, {"max_loss_pct": 0.0, "max_loss_roe_pct": 30.0}, 5)
    assert result["executed"] is False
    assert "primary_stop_sizing_zero" in result["reason"]
    assert "size" not in captured


def test_shadow_sizing_roe_cap_uses_exitpolicy_default(monkeypatch, caplog):
    # max_loss_roe_pct absent: the log-only B shadow must read the ExitPolicy
    # default (50.0), not the sizing path's old second literal (40.0).
    extra = {"paired_stop_sizing_shadow": {
        "enabled": True, "max_loss_pct": 5.0, "risk_per_trade_pct": 0.0021}}
    result, captured = _run(monkeypatch, caplog, {"max_loss_pct": 5.0}, 20,
                            extra=extra)
    assert result["executed"] is True, result
    # Both stops are min(5.0, 50/20) = 2.5% -> live $212, shadow $84.
    # (The old 40.0 default gave a shadow stop of 2.0% -> $105.)
    messages = _sizing_messages(caplog, "paired_stop_sizing WOULD HAVE SIZED")
    assert len(messages) == 1
    assert "notional $84" in messages[0]
    assert "live notional $212" in messages[0]
    assert abs(captured["size"] * MID - 212.0) < 1e-6
