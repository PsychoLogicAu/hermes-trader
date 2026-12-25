"""Adversarial fail-closed probes for bracket/account-state edge shapes."""

import pytest

from hermes_trader.agents import executor
from hermes_trader.agents.config_store import JsonUnderflowFloat
from hermes_trader.client import exchange
from hermes_trader.client.exchange import _parse_order_result, _trigger_order_confirmed


def _no_side_effects(monkeypatch):
    calls = {"orders": [], "deregistered": [], "cancelled": [], "closed": []}
    monkeypatch.setattr(executor, "place_hl_order", lambda *a, **k: calls["orders"].append(a) or {"ok": True})
    monkeypatch.setattr(executor, "deregister_position", lambda *a: calls["deregistered"].append(a))
    monkeypatch.setattr(executor, "cancel_open_orders_for_coin", lambda c: calls["cancelled"].append(c))
    monkeypatch.setattr(executor, "record_close", lambda **kw: calls["closed"].append(kw))
    monkeypatch.setattr(executor.memory, "record_close", lambda c: calls["closed"].append(c))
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


@pytest.mark.parametrize("bad_equity", [float("inf"), float("nan")])
def test_flatten_zero_szi_requires_trusted_equity(monkeypatch, bad_equity):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": bad_equity,
            "asset_positions": [{"position": {"coin": "BTC", "szi": "0"}}],
        })
    calls = _no_side_effects(monkeypatch)
    result = executor.flatten_exchange_position("BTC")
    assert result["ok"] is False
    assert result["position_still_open"] is True
    assert calls["cancelled"] == []
    assert calls["orders"] == []


@pytest.mark.parametrize("bad_equity", [float("inf"), float("nan")])
def test_flatten_postread_zero_szi_requires_trusted_equity(monkeypatch, bad_equity):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    initial = {
        "equity": 1000.0,
        "asset_positions": [{"position": {"coin": "BTC", "szi": "1"}}],
    }
    post = {
        "equity": bad_equity,
        "asset_positions": [{"position": {"coin": "BTC", "szi": "0"}}],
    }
    states = iter([initial, post, initial, post])
    monkeypatch.setattr(executor, "fetch_account_state", lambda *a, **k: next(states))
    monkeypatch.setattr(executor, "get_hl_price", lambda coin: 100.0)
    calls = _no_side_effects(monkeypatch)
    result = executor.flatten_exchange_position("BTC")
    assert result["ok"] is False
    assert result["position_still_open"] is True
    assert len(calls["orders"]) == 2
    assert calls["cancelled"] == []


@pytest.mark.parametrize("bad_equity", [float("inf"), float("nan")])
def test_close_zero_szi_requires_trusted_equity(monkeypatch, bad_equity):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": bad_equity,
            "asset_positions": [{"position": {"coin": "BTC", "szi": "0", "entryPx": "100"}}],
        })
    calls = _no_side_effects(monkeypatch)
    result = executor.close_position_market("BTC")
    assert result["ok"] is False
    assert result["error"] == "account_read_unconfirmed"
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []


@pytest.mark.parametrize("bad_entry_px", ["nan", "inf", 10 ** 400, "bad", 0, -100, True, False])
def test_close_rejects_bad_initial_entry_px_before_side_effects(monkeypatch, bad_entry_px):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": "1", "entryPx": bad_entry_px}}],
        })
    calls = _no_side_effects(monkeypatch)
    result = executor.close_position_market("BTC")
    assert result["ok"] is False
    assert result["error"] == "bad_szi"
    assert calls["orders"] == []
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []


@pytest.mark.parametrize("bad_post_szi", ["bad", "nan", "inf", 10 ** 400, None])
def test_close_malformed_postread_szi_is_not_flat(monkeypatch, bad_post_szi):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    states = iter([
        {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": "1", "entryPx": "100"}}],
        },
        {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": bad_post_szi, "entryPx": "100"}}],
        },
    ])
    monkeypatch.setattr(executor, "fetch_account_state", lambda *a, **k: next(states))
    monkeypatch.setattr(executor, "get_hl_price", lambda coin: 100.0)
    calls = _no_side_effects(monkeypatch)
    result = executor.close_position_market("BTC")
    assert result["noop"] == "no_fill_position_still_open"
    assert len(calls["orders"]) == 1
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []
    assert calls["closed"] == []


@pytest.mark.parametrize("bad_szi", [False, True])
def test_flatten_and_close_reject_boolean_position_sizes(monkeypatch, bad_szi):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": bad_szi, "entryPx": "100"}}],
        })
    calls = _no_side_effects(monkeypatch)
    flattened = executor.flatten_exchange_position("BTC")
    closed = executor.close_position_market("BTC")
    assert flattened["ok"] is False
    assert closed["ok"] is False
    assert calls["orders"] == []
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []


@pytest.mark.parametrize("bad_fill_px", [-100, True, float("nan")])
def test_close_invalid_fill_price_is_not_booked_or_cleaned_up(monkeypatch, bad_fill_px):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": "1", "entryPx": "100"}}],
        })
    monkeypatch.setattr(executor, "get_hl_price", lambda coin: 100.0)
    calls = _no_side_effects(monkeypatch)

    def invalid_fill(**kwargs):
        calls["orders"].append(kwargs)
        return {"ok": True, "avg_px": bad_fill_px, "total_sz": 1}

    monkeypatch.setattr(executor, "place_hl_order", invalid_fill)
    result = executor.close_position_market("BTC")
    assert result["noop"] == "invalid_fill_price"
    assert len(calls["orders"]) == 1
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []
    assert calls["closed"] == []


def test_close_overfilled_fill_is_not_confirmed_or_booked(monkeypatch):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": "1", "entryPx": "100"}}],
        })
    monkeypatch.setattr(executor, "get_hl_price", lambda coin: 100.0)
    calls = _no_side_effects(monkeypatch)

    def overfilled(**kwargs):
        calls["orders"].append(kwargs)
        return {"ok": True, "avg_px": 100, "total_sz": 2}

    monkeypatch.setattr(executor, "place_hl_order", overfilled)
    result = executor.close_position_market("BTC")
    assert result["noop"] == "fill_size_unconfirmed"
    assert len(calls["orders"]) == 1
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []
    assert calls["closed"] == []


@pytest.mark.parametrize("fill", [
    {"avgPx": True, "totalSz": 1},
    {"avgPx": 100, "totalSz": True},
    {"avgPx": False, "totalSz": False},
])
def test_parse_order_result_does_not_coerce_boolean_fill_fields(fill):
    result = _parse_order_result({
        "status": "ok",
        "response": {"data": {"statuses": [{"filled": {"oid": "OID", **fill}}]}},
    })
    assert result["ok"] is True
    assert "avg_px" not in result
    assert "total_sz" not in result


def test_parse_order_result_aggregates_every_filled_status():
    result = _parse_order_result({
        "status": "ok",
        "response": {"data": {"statuses": [
            {"filled": {"oid": "OID1", "avgPx": "100", "totalSz": "1"}},
            {"filled": {"oid": "OID2", "avgPx": "100", "totalSz": "2"}},
        ]}},
    })
    assert result["total_sz"] == 3.0
    assert result["avg_px"] == 100.0


@pytest.mark.parametrize("size", ["0", "1"])
@pytest.mark.parametrize("bad_entry_px", [
    True, False, "bad", "1e-999", 10 ** 400, JsonUnderflowFloat("1e-999"),
])
def test_flatten_rejects_malformed_entry_px_before_side_effects(
        monkeypatch, size, bad_entry_px):
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": 1000.0,
            "asset_positions": [{"position": {
                "coin": "BTC", "szi": size, "entryPx": bad_entry_px,
            }}],
        })
    calls = _no_side_effects(monkeypatch)
    result = executor.flatten_exchange_position("BTC")
    assert result["ok"] is False
    assert result["error"] == "bad_entry_px"
    assert calls == {"orders": [], "deregistered": [], "cancelled": [], "closed": []}


def test_flatten_postread_malformed_entry_px_is_not_flat(monkeypatch):
    initial = {"equity": 1000.0, "asset_positions": [
        {"position": {"coin": "BTC", "szi": "1", "entryPx": "100"}},
    ]}
    post = {"equity": 1000.0, "asset_positions": [
        {"position": {"coin": "BTC", "szi": "0", "entryPx": "bad"}},
    ]}
    states = iter([initial, post, initial, post])
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(executor, "fetch_account_state", lambda *a, **k: next(states))
    monkeypatch.setattr(executor, "get_hl_price", lambda coin: 100.0)
    calls = _no_side_effects(monkeypatch)
    result = executor.flatten_exchange_position("BTC")
    assert result["ok"] is False
    assert result["position_still_open"] is True
    assert len(calls["orders"]) == 2
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []
    assert calls["closed"] == []


def test_close_postread_zero_szi_with_bad_entry_px_is_not_flat(monkeypatch):
    initial = {"equity": 1000.0, "asset_positions": [
        {"position": {"coin": "BTC", "szi": "1", "entryPx": "100"}},
    ]}
    post = {"equity": 1000.0, "asset_positions": [
        {"position": {"coin": "BTC", "szi": "0", "entryPx": True}},
    ]}
    states = iter([initial, post])
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(executor, "fetch_account_state", lambda *a, **k: next(states))
    monkeypatch.setattr(executor, "get_hl_price", lambda coin: 100.0)
    calls = _no_side_effects(monkeypatch)

    def no_fill(**kwargs):
        calls["orders"].append(kwargs)
        return {"ok": True, "order_id": "OID"}

    monkeypatch.setattr(executor, "place_hl_order", no_fill)
    result = executor.close_position_market("BTC")
    assert result["noop"] == "no_fill_position_still_open"
    assert len(calls["orders"]) == 1
    assert calls["deregistered"] == []
    assert calls["cancelled"] == []
    assert calls["closed"] == []


def test_real_trigger_order_rejects_boolean_filled_status(monkeypatch):
    class FakeExchange:
        def order(self, *args, **kwargs):
            return {"status": "ok", "response": {"data": {"statuses": [{"filled": True}]}}}

    monkeypatch.setattr(exchange, "PRIVATE_KEY_HEX", "synthetic-probe")
    monkeypatch.setattr(exchange, "_make_exchange", lambda: FakeExchange())
    monkeypatch.setattr(exchange, "get_coin_index", lambda coin: ("BTC", 2, None))
    result = exchange.place_hl_trigger_order(False, 1.0, 95.0, "sl", "BTC")
    assert result["ok"] is False
    assert result.get("error") in {"invalid_fill", "unconfirmed_trigger"}


@pytest.mark.parametrize("status", [
    {"resting": {"oid": 7}, "error": "bad"},
    {"resting": {"oid": None}},
    {"resting": {"oid": False}},
    {"resting": {"oid": True}},
])
def test_real_trigger_order_rejects_invalid_resting_status(monkeypatch, status):
    class FakeExchange:
        def order(self, *args, **kwargs):
            return {"status": "ok", "response": {"data": {"statuses": [status]}}}

    monkeypatch.setattr(exchange, "PRIVATE_KEY_HEX", "synthetic-probe")
    monkeypatch.setattr(exchange, "_make_exchange", lambda: FakeExchange())
    monkeypatch.setattr(exchange, "get_coin_index", lambda coin: ("BTC", 2, None))
    result = exchange.place_hl_trigger_order(False, 1.0, 95.0, "sl", "BTC")
    assert result["ok"] is False


@pytest.mark.parametrize("case", ["fill_resting", "fill_resting_key", "fill_scalar", "later_null", "later_bool", "later_missing"])
def test_real_trigger_order_rejects_mixed_or_malformed_fill_statuses(monkeypatch, case):
    first = {"filled": {"oid": "OID1", "avgPx": 100, "totalSz": 1}}
    if case == "fill_resting":
        statuses, size = [first, {"resting": {"oid": "OID2"}}], 1
    elif case == "fill_resting_key":
        statuses, size = [{"filled": first["filled"], "resting": {}}], 1
    elif case == "fill_scalar":
        statuses, size = [first, "scalar"], 1
    else:
        later = {"avgPx": 100, "totalSz": 1}
        if case == "later_null":
            later["oid"] = None
        elif case == "later_bool":
            later["oid"] = False
        statuses = [first, {"filled": later}]
        size = 2

    class FakeExchange:
        def order(self, *args, **kwargs):
            return {"status": "ok", "response": {"data": {"statuses": statuses}}}

    monkeypatch.setattr(exchange, "PRIVATE_KEY_HEX", "synthetic-probe")
    monkeypatch.setattr(exchange, "_make_exchange", lambda: FakeExchange())
    monkeypatch.setattr(exchange, "get_coin_index", lambda coin: ("BTC", 2, None))
    result = exchange.place_hl_trigger_order(False, size, 95.0, "sl", "BTC")
    assert result["ok"] is False


@pytest.mark.parametrize("status", [
    {"resting": {"oid": "OID2"}, "filled": {}},
    {"resting": {"oid": "OID2"}, "filled": None},
    {"resting": {"oid": "OID2"}, "filled": False},
    {"resting": {"oid": "OID2", "avgPx": 100, "totalSz": 1}},
])
def test_real_trigger_order_rejects_contradictory_resting_status(monkeypatch, status):
    class FakeExchange:
        def order(self, *args, **kwargs):
            return {"status": "ok", "response": {"data": {"statuses": [status]}}}

    monkeypatch.setattr(exchange, "PRIVATE_KEY_HEX", "synthetic-probe")
    monkeypatch.setattr(exchange, "_make_exchange", lambda: FakeExchange())
    monkeypatch.setattr(exchange, "get_coin_index", lambda coin: ("BTC", 2, None))
    result = exchange.place_hl_trigger_order(False, 1.0, 95.0, "sl", "BTC")
    assert result["ok"] is False
    parsed = _parse_order_result(
        {"status": "ok", "response": {"data": {"statuses": [status]}}},
        accept_resting=True,
    )
    assert parsed.get("error"), parsed


def test_trigger_confirmation_requires_explicit_outcome_and_matching_size():
    assert _trigger_order_confirmed({"ok": True}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": True, "order_id": "7", "error": "invalid_fill"}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "avg_px": 100, "total_sz": 1, "error": "invalid_fill"}, 1) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": True, "order_id": False}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "avg_px": 100, "total_sz": 1, "order_id": False}, 1) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": "yes", "avg_px": 100, "total_sz": 1}, 1) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": True, "order_id": "7",
         "avg_px": 100, "total_sz": 1}, 1) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": True, "order_id": "OID2",
         "filled": {"oid": "OID1", "avgPx": 100, "totalSz": 1}}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": True, "order_id": "7", "error": ""}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": True, "order_id": "7", "error": False}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "status": "error", "resting": True, "order_id": "BAD"}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "response": {"error": "bad"},
         "resting": True, "order_id": "BAD"}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": True, "order_id": "GOOD", "oid": "WRONG"}) is False
    assert _trigger_order_confirmed(
        {"ok": True, "resting": True, "order_id": "7"}) is True
    assert _trigger_order_confirmed(
        {"ok": True, "avg_px": 100, "total_sz": 1}, 1) is False
    assert _trigger_order_confirmed(
        {"ok": True, "order_id": "OID1", "avg_px": 100, "total_sz": 1}, 1) is True
    assert _trigger_order_confirmed(
        {"ok": True, "order_id": "OID1", "avg_px": 100, "total_sz": 2}, 1) is False


def test_parse_order_result_rejects_error_locations():
    fill = {"oid": "OID1", "avgPx": 100, "totalSz": 1}
    cases = [
        {"status": "ok", "error": "bad",
         "response": {"data": {"statuses": [{"filled": fill}]}}},
        {"status": "ok",
         "response": {"error": "bad", "data": {"statuses": [{"filled": fill}]}}},
        {"status": "ok",
         "response": {"data": {"error": "bad", "statuses": [{"filled": fill}]}}},
        {"status": "ok", "response": {"data": {"statuses": [
            {"filled": {**fill, "error": "bad"}},
        ]}}},
        {"status": "ok", "response": {"data": {"statuses": [
            {"resting": {"oid": 7, "error": "bad"}},
        ]}}},
    ]
    for marker in ("", False, 0):
        cases.extend([
            {"status": "ok", "error": marker,
             "response": {"data": {"statuses": [{"filled": fill}]}}},
            {"status": "ok",
             "response": {"error": marker, "data": {"statuses": [{"filled": fill}]}}},
            {"status": "ok",
             "response": {"data": {"error": marker, "statuses": [{"filled": fill}]}}},
            {"status": "ok", "response": {"data": {"statuses": [
                {"filled": {**fill, "error": marker}},
            ]}}},
            {"status": "ok", "response": {"data": {"statuses": [
                {"resting": {"oid": 7, "error": marker}},
            ]}}},
        ])
    for raw in cases:
        parsed = _parse_order_result(raw, accept_resting=True)
        assert parsed.get("error"), parsed
        assert _trigger_order_confirmed(parsed, 1) is False


@pytest.mark.parametrize("statuses", [None, False, 0, "", {}])
def test_parse_order_result_rejects_non_list_statuses(statuses):
    raw = {"status": "ok", "response": {"data": {"statuses": statuses}}}
    parsed = _parse_order_result(raw, accept_resting=True)
    assert parsed.get("error") == "invalid_order_statuses"


def test_parse_order_result_allows_empty_status_list():
    raw = {"status": "ok", "response": {"data": {"statuses": []}}}
    assert _parse_order_result(raw, accept_resting=True) == {"ok": True}


def test_parse_order_result_rejects_contradictory_raw_keys():
    fill = {"oid": "OID1", "avgPx": 100, "totalSz": 1}
    statuses = [{"filled": fill}]
    cases = [
        {"status": "ok", "filled": fill,
         "response": {"data": {"statuses": statuses}}},
        {"status": "ok", "response": {"resting": {}, "data": {"statuses": statuses}}},
        {"status": "ok", "response": {"data": {"filled": fill, "statuses": statuses}}},
        {"status": "ok", "response": {"data": {"statuses": [
            {"filled": {**fill, "avg_px": 99, "total_sz": 2}},
        ]}}},
        {"status": "ok", "ok": False,
         "response": {"data": {"statuses": statuses}}},
        {"status": "ok", "avgPx": 999, "totalSz": 999,
         "response": {"data": {"statuses": statuses}}},
        {"status": "ok", "order_id": "WRONG",
         "response": {"data": {"statuses": statuses}}},
        {"status": "ok", "response": {"avgPx": 999, "totalSz": 999,
                                      "data": {"statuses": statuses}}},
        {"status": "ok", "response": {"data": {"avgPx": 999, "totalSz": 999,
                                                "statuses": statuses}}},
        {"status": "ok", "response": {"data": {"statuses": [
            {"filled": fill, "avgPx": 999, "totalSz": 999},
        ]}}},
    ]
    for raw in cases:
        parsed = _parse_order_result(raw, accept_resting=True)
        assert parsed.get("error"), parsed
        assert _trigger_order_confirmed(parsed, 1) is False


@pytest.mark.parametrize("noop,confirmed", [
    ("already_flat", True),
    ("confirmed_flat", True),
    ("already_flat_settle_pending", True),
    ("zero_szi_settle_pending", True),
    ("zero_szi", True),
    ("no_fill_position_already_flat", True),
    ("duplicate_close_recent", True),
    ("no_fill_position_still_open", False),
    ("no_fill_postread_failed", False),
    ("invalid_fill_price", False),
    ("fill_size_unconfirmed", False),
    ("partial_fill_position_still_open", False),
])
def test_every_producer_close_noop_has_explicit_classification(noop, confirmed):
    assert executor._close_result_unconfirmed({"ok": True, "noop": noop}) is not confirmed
