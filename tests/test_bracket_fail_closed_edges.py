"""Adversarial fail-closed probes for bracket/account-state edge shapes."""

import pytest

from hermes_trader.agents import executor


def _no_side_effects(monkeypatch):
    calls = {"orders": [], "deregistered": [], "cancelled": [], "closed": []}
    monkeypatch.setattr(executor, "place_hl_order", lambda *a, **k: calls["orders"].append(a) or {"ok": True})
    monkeypatch.setattr(executor, "deregister_position", lambda *a: calls["deregistered"].append(a))
    monkeypatch.setattr(executor, "cancel_open_orders_for_coin", lambda c: calls["cancelled"].append(c))
    monkeypatch.setattr(executor, "record_close", lambda **kw: calls["closed"].append(kw))
    monkeypatch.setattr(executor.time, "sleep", lambda _seconds: None)
    return calls


@pytest.mark.parametrize("bad_equity", [float("inf"), float("nan"), 10 ** 400])
def test_flatten_does_not_confirm_flat_on_untrusted_equity(monkeypatch, bad_equity):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {"equity": bad_equity, "asset_positions": []})
    calls = _no_side_effects(monkeypatch)
    result = executor.flatten_exchange_position("BTC")
    assert result["ok"] is False
    assert result["position_still_open"] is True
    assert calls == {"orders": [], "deregistered": [], "cancelled": [], "closed": []}


@pytest.mark.parametrize("bad_equity", [float("inf"), float("nan")])
def test_close_does_not_confirm_flat_on_untrusted_initial_equity(monkeypatch, bad_equity):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {"equity": bad_equity, "asset_positions": []})
    calls = _no_side_effects(monkeypatch)
    result = executor.close_position_market("BTC")
    assert result["ok"] is False
    assert result["error"] == "account_read_unconfirmed"
    assert calls == {"orders": [], "deregistered": [], "cancelled": [], "closed": []}


@pytest.mark.parametrize("bad_szi", ["nan", "inf", 10 ** 400])
def test_close_rejects_bad_initial_szi_before_side_effects(monkeypatch, bad_szi):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": bad_szi, "entryPx": "100"}}],
        })
    calls = _no_side_effects(monkeypatch)
    result = executor.close_position_market("BTC")
    assert result["ok"] is False
    assert result["error"] in {"bad_szi", "non_finite_position"}
    assert calls == {"orders": [], "deregistered": [], "cancelled": [], "closed": []}


@pytest.mark.parametrize("bad_equity", [float("inf"), float("nan")])
def test_close_does_not_confirm_flat_on_untrusted_postread(monkeypatch, bad_equity):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    states = iter([
        {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": "1", "entryPx": "100"}}],
        },
        {"equity": bad_equity, "asset_positions": []},
    ])
    monkeypatch.setattr(executor, "fetch_account_state", lambda *a, **k: next(states))
    monkeypatch.setattr(executor, "get_hl_price", lambda coin: 100.0)
    monkeypatch.setattr(executor, "place_hl_order", lambda *a, **k: {"ok": True, "order_id": "OID"})
    calls = _no_side_effects(monkeypatch)
    result = executor.close_position_market("BTC")
    assert result["noop"] == "no_fill_postread_failed"
    assert len(calls["orders"]) == 1  # the initial reduce-only close only
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []
    assert calls["closed"] == []
