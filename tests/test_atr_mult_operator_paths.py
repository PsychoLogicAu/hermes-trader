"""Regression tests for ATR bracket knobs on MCP, HTTP, and operator paths.

The executor already fails safe to a default; the defect class here is that
MCP/config writes and the manual /place-order endpoint could persist or consume
unsafe values. These tests drive those paths with mocked exchange calls and a
temporary config file, never the live config or a live order.
"""
import ast
import asyncio
import json
import math
import os
import pathlib
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict

import pytest
from fastapi import HTTPException

from hermes_trader.agents import config_store

ROOT = pathlib.Path(__file__).resolve().parents[1]
MCP_SCRIPT = ROOT / "scripts" / "hermes-mcp-server.py"
BAND_CHART = ROOT / "scripts" / "trade_band_chart.py"
STRATEGY_GRID = ROOT / "scripts" / "strategy_grid_search.py"


def _function_from_script(path: pathlib.Path, name: str, namespace: dict):
    """Extract one function without executing the script's env-loader/import block."""
    tree = ast.parse(path.read_text())
    node = next(
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def _handle_config():
    return _function_from_script(MCP_SCRIPT, "handle_config", {
        "json": json,
        "Dict": Dict,
        "Any": Any,
        "canonicalize_neutral_keys": config_store.canonicalize_neutral_keys,
        "config_jsonable": config_store.config_jsonable,
    })


class _Request:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body

    async def body(self):
        return json.dumps(self._body)


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    path = tmp_path / "agent-config.json"
    path.write_text(json.dumps({"sl_atr_mult": 1.5}))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(path))
    return path


@pytest.mark.parametrize("bad_atr", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
def test_place_order_rejects_invalid_atr_before_entry(config_file, monkeypatch, bad_atr):
    calls = _stub_exchange(monkeypatch)
    from hermes_trader import server
    from hermes_trader.client import exchange
    monkeypatch.setattr(exchange, "get_hl_atr", lambda *args: bad_atr)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 400
    assert calls["leverage"] == []
    assert calls["orders"] == []
    assert calls["triggers"] == []


@pytest.mark.parametrize("bad_avg", [float("nan"), float("inf"), 10 ** 400, "bad"])
def test_place_order_flattens_on_malformed_fill(config_file, monkeypatch, bad_avg):
    config_file.write_text(json.dumps({"sl_atr_mult": 1.5, "tp_atr_mult": 2.0}))
    calls = _stub_exchange(monkeypatch)
    from hermes_trader import server
    from hermes_trader.client import exchange

    def malformed_place(is_buy, size, mid_price, coin, **kwargs):
        calls["orders"].append((is_buy, size, mid_price, coin))
        calls["order_kwargs"].append(kwargs)
        return {"ok": True, "avg_px": bad_avg, "total_sz": size}

    monkeypatch.setattr(exchange, "place_hl_order", malformed_place)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 409
    assert len(calls["orders"]) == 2
    assert calls["order_kwargs"][1].get("reduce_only") is True
    assert calls["triggers"] == []


def _stub_exchange(monkeypatch):
    from hermes_trader.client import exchange

    calls = {"orders": [], "triggers": [], "leverage": [], "order_kwargs": []}
    monkeypatch.setattr(exchange, "get_hl_price", lambda coin: 100.0)
    monkeypatch.setattr(exchange, "get_hl_atr", lambda *args: 2.0)
    monkeypatch.setattr(
        exchange, "set_leverage",
        lambda coin, leverage: calls["leverage"].append((coin, leverage)),
    )
    monkeypatch.setattr(exchange, "min_entry_notional_usd", lambda *args: 0.0)
    monkeypatch.setattr(exchange, "entry_size_for_notional", lambda *args: 1.0)

    def place_hl_order(is_buy, size, mid_price, coin, **kwargs):
        calls["orders"].append((is_buy, size, mid_price, coin))
        calls["order_kwargs"].append(kwargs)
        return {"ok": True, "avg_px": mid_price, "total_sz": size}

    def place_hl_trigger_order(is_buy, size, px, kind, coin):
        calls["triggers"].append((is_buy, size, px, kind, coin))
        return {"ok": True, "resting": True, "order_id": f"TRIG-{kind}"}

    monkeypatch.setattr(exchange, "place_hl_order", place_hl_order)
    monkeypatch.setattr(exchange, "place_hl_trigger_order", place_hl_trigger_order)

    from hermes_trader.agents import executor
    monkeypatch.setattr(executor, "place_hl_order", place_hl_order)
    monkeypatch.setattr(executor, "get_hl_price", lambda coin: 100.0)
    monkeypatch.setattr(executor, "cancel_open_orders_for_coin", lambda coin: None)
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xMASTER")

    def fetch_state(user, **kwargs):
        if len(calls["orders"]) >= 2:
            return {"equity": 1000.0, "asset_positions": []}
        return {
            "equity": 1000.0,
            "asset_positions": [{"position": {"coin": "BTC", "szi": "1", "entryPx": "100"}}],
        }

    monkeypatch.setattr(executor, "fetch_account_state", fetch_state)
    return calls


async def _noop_session_log(entry):
    return None


def test_atr_mult_validator_rejects_bool_and_accepts_ceiling():
    assert config_store.validate_atr_mult("tp_atr_mult", 10.0) == 10.0
    with pytest.raises(ValueError, match="tp_atr_mult"):
        config_store.validate_atr_mult("tp_atr_mult", True)


def test_executor_bool_atr_mult_falls_back_with_warning(caplog):
    from hermes_trader.agents import executor

    assert executor._sl_atr_mult({"sl_atr_mult": True}) == 1.5
    assert executor._tp_atr_mult({"tp_atr_mult": True}) == 1.0
    assert "sl_atr_mult" in caplog.text
    assert "tp_atr_mult" in caplog.text


@pytest.mark.parametrize("bad", [0, -1, 10.5, 10 ** 400, True, float("nan"), float("inf"), "not-a-number"])
def test_mcp_config_rejects_unsafe_tp_atr_mult(config_file, bad):
    handle = _handle_config()
    with pytest.raises(ValueError, match="tp_atr_mult"):
        handle({"tp_atr_mult": bad})
    assert json.loads(config_file.read_text()) == {"sl_atr_mult": 1.5}


def test_mcp_config_writes_valid_tp_atr_mult(config_file):
    handle = _handle_config()
    result = json.loads(handle({"tp_atr_mult": 10.0}))
    assert result["tp_atr_mult"] == 10.0
    assert json.loads(config_file.read_text())["tp_atr_mult"] == 10.0


@pytest.mark.parametrize("key,bad", [
    ("tp_atr_mult", 10 ** 400),
    ("sl_atr_mult", 0),
    ("tp_atr_mult", True),
    ("tp_atr_mult", float("nan")),
])
def test_http_update_config_rejects_unsafe_atr(config_file, key, bad):
    from hermes_trader import server

    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.update_config(_Request({key: bad})))
    assert exc.value.status_code == 400
    assert json.loads(config_file.read_text()) == {"sl_atr_mult": 1.5}


@pytest.mark.parametrize("key,bad", [
    ("tp_atr_mult", 10 ** 400),
    ("tp_atr_mult", 0),
    ("tp_atr_mult", -1),
    ("tp_atr_mult", 10.5),
    ("tp_atr_mult", float("nan")),
    ("tp_atr_mult", True),
    ("sl_atr_mult", 10 ** 400),
])
def test_place_order_rejects_unsafe_atr_before_entry(config_file, monkeypatch, key, bad):
    from hermes_trader import server

    config_file.write_text(json.dumps({"sl_atr_mult": 1.5, key: bad}))
    calls = _stub_exchange(monkeypatch)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 400
    assert calls["leverage"] == []
    assert calls["orders"] == []
    assert calls["triggers"] == []


@pytest.mark.parametrize("fill", [
    {"avg_px": 100.0},
    {"avg_px": 100.0, "total_sz": 0.0},
    {"avg_px": 100.0, "total_sz": 0.5},
    {"avg_px": 100.0, "total_sz": 2.0},
    {"avg_px": 100.0, "total_sz": True},
    {"avg_px": True, "total_sz": 1.0},
    {"avg_px": 0.0, "total_sz": 1.0},
    {},
])
def test_place_order_reconciles_incomplete_fill(config_file, monkeypatch, fill):
    from hermes_trader import server
    from hermes_trader.client import exchange

    config_file.write_text(json.dumps({"sl_atr_mult": 1.5, "tp_atr_mult": 2.0}))
    calls = _stub_exchange(monkeypatch)

    def incomplete_place(is_buy, size, mid_price, coin, **kwargs):
        calls["orders"].append((is_buy, size, mid_price, coin))
        calls["order_kwargs"].append(kwargs)
        return {"ok": True, **fill}

    monkeypatch.setattr(exchange, "place_hl_order", incomplete_place)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 409
    assert len(calls["orders"]) == 2
    assert calls["triggers"] == []


def test_manual_close_uses_shared_state_validation(monkeypatch):
    from hermes_trader import server
    from hermes_trader.agents import executor

    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(
        executor, "fetch_account_state",
        lambda *a, **k: {
            "equity": float("nan"),
            "asset_positions": [{"position": {"coin": "BTC", "szi": "nan", "entryPx": "bad"}}],
        })
    orders = []
    monkeypatch.setattr(
        executor, "place_hl_order", lambda *a, **k: orders.append((a, k)) or {"ok": True})
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.close_position(_Request({"coin": "BTC"})))
    assert exc.value.status_code == 400
    assert orders == []


@pytest.mark.parametrize("noop", [
    "no_fill_position_still_open",
    "partial_fill_position_still_open",
    "fill_size_unconfirmed",
    "invalid_fill_price",
    "no_fill_postread_failed",
])
def test_manual_close_rejects_unconfirmed_noops(monkeypatch, noop):
    from hermes_trader import server

    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    monkeypatch.setattr(
        server, "close_position_market",
        lambda coin, exit_reason="": {"ok": True, "noop": noop})
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.close_position(_Request({"coin": "BTC"})))
    assert exc.value.status_code == 400


@pytest.mark.parametrize("bad_leverage", [1.5, "1.5", 0, -1, True, "bad", float("nan"), 10 ** 400])
def test_place_order_rejects_invalid_leverage_before_side_effects(config_file, monkeypatch, bad_leverage):
    from hermes_trader import server

    calls = _stub_exchange(monkeypatch)
    body = {"coin": "BTC", "side": "long", "leverage": bad_leverage, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 400
    assert calls["leverage"] == []
    assert calls["orders"] == []
    assert calls["triggers"] == []


@pytest.mark.parametrize("bad_risk", ["bad", True, float("nan"), -1.0, 10 ** 400])
def test_place_order_rejects_malformed_risk_before_leverage(config_file, monkeypatch, bad_risk):
    from hermes_trader import server

    calls = _stub_exchange(monkeypatch)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": bad_risk}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 400
    assert calls["leverage"] == []
    assert calls["orders"] == []
    assert calls["triggers"] == []


@pytest.mark.parametrize("bad_atr", [None, "bad", True, float("nan"), 10 ** 400, "1e-999"])
def test_place_order_rejects_nonnumeric_atr_cleanly(config_file, monkeypatch, bad_atr):
    from hermes_trader import server
    from hermes_trader.client import exchange

    calls = _stub_exchange(monkeypatch)
    monkeypatch.setattr(exchange, "get_hl_atr", lambda *args: bad_atr)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 400
    assert calls["leverage"] == []
    assert calls["orders"] == []


def test_place_order_accepts_numeric_string_atr(config_file, monkeypatch):
    from hermes_trader import server
    from hermes_trader.client import exchange

    config_file.write_text(json.dumps({"sl_atr_mult": 1.5, "tp_atr_mult": 2.0}))
    calls = _stub_exchange(monkeypatch)
    monkeypatch.setattr(exchange, "get_hl_atr", lambda *args: "2")
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    response = asyncio.run(server.place_order(_Request(body)))
    assert json.loads(response.body)["brackets"][0]["ok"] is True
    assert len(calls["triggers"]) == 2


def test_place_order_flattens_when_server_sl_fails(config_file, monkeypatch):
    from hermes_trader import server
    from hermes_trader.client import exchange

    config_file.write_text(json.dumps({"sl_atr_mult": 1.5, "tp_atr_mult": 2.0}))
    calls = _stub_exchange(monkeypatch)

    def sl_fails(is_buy, size, px, kind, coin):
        calls["triggers"].append((is_buy, size, px, kind, coin))
        return {"ok": kind != "sl", "resting": kind != "sl",
                "order_id": f"TRIG-{kind}" if kind != "sl" else None,
                "error": "sl rejected" if kind == "sl" else None}

    monkeypatch.setattr(exchange, "place_hl_trigger_order", sl_fails)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 409
    assert [t[3] for t in calls["triggers"]] == ["sl"]
    assert len(calls["orders"]) == 2


@pytest.mark.parametrize("bad_kind", ["sl", "tp"])
def test_place_order_rejects_unconfirmed_trigger_result(config_file, monkeypatch, bad_kind):
    from hermes_trader import server
    from hermes_trader.client import exchange

    config_file.write_text(json.dumps({"sl_atr_mult": 1.5, "tp_atr_mult": 2.0}))
    calls = _stub_exchange(monkeypatch)

    def unconfirmed(is_buy, size, px, kind, coin):
        calls["triggers"].append((is_buy, size, px, kind, coin))
        if kind == bad_kind:
            return {"ok": True, "resting": True, "order_id": f"TRIG-{kind}",
                    "error": "invalid_fill"}
        return {"ok": True, "resting": True, "order_id": f"TRIG-{kind}"}

    monkeypatch.setattr(exchange, "place_hl_trigger_order", unconfirmed)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 409
    expected = ["sl"] if bad_kind == "sl" else ["sl", "tp"]
    assert [t[3] for t in calls["triggers"]] == expected
    assert len(calls["orders"]) == 2


def test_place_order_places_validated_brackets(config_file, monkeypatch):
    from hermes_trader import server

    config_file.write_text(json.dumps({"sl_atr_mult": 1.5, "tp_atr_mult": 2.0}))
    calls = _stub_exchange(monkeypatch)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    response = asyncio.run(server.place_order(_Request(body)))
    payload = json.loads(response.body)
    assert len(calls["orders"]) == 1
    assert [(px, kind) for _, _, px, kind, _ in calls["triggers"]] == [
        (97.0, "sl"), (104.0, "tp"),
    ]
    assert payload["brackets"] == [
        {"type": "SL", "price": 97.0, "ok": True},
        {"type": "TP", "price": 104.0, "ok": True},
    ]


@pytest.mark.parametrize("side", ["long", "short"])
def test_place_order_rejects_tiny_positive_brackets_before_entry(config_file, monkeypatch, side):
    from hermes_trader import server

    config_file.write_text(json.dumps({"sl_atr_mult": 1e-20, "tp_atr_mult": 1e-20}))
    calls = _stub_exchange(monkeypatch)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": side, "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 400
    assert calls["leverage"] == []
    assert calls["orders"] == []
    assert calls["triggers"] == []


def test_place_order_flattens_when_fill_makes_brackets_collapse(config_file, monkeypatch):
    from hermes_trader import server
    from hermes_trader.client import exchange

    # Valid at mid=100, but rounds onto entry=1e12 after the mocked fill.
    config_file.write_text(json.dumps({"sl_atr_mult": 1e-10, "tp_atr_mult": 1e-10}))
    calls = _stub_exchange(monkeypatch)

    def place_with_large_fill(is_buy, size, mid_price, coin, **kwargs):
        calls["orders"].append((is_buy, size, mid_price, coin))
        calls["order_kwargs"].append(kwargs)
        if len(calls["orders"]) == 1:
            return {"ok": True, "avg_px": 1e12, "total_sz": size}
        return {"ok": True, "avg_px": mid_price, "total_sz": size}

    monkeypatch.setattr(exchange, "place_hl_order", place_with_large_fill)
    monkeypatch.setattr(server, "_append_session_log", _noop_session_log)
    body = {"coin": "BTC", "side": "long", "leverage": 5, "riskUSD": 100}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.place_order(_Request(body)))
    assert exc.value.status_code == 409
    assert len(calls["orders"]) == 2
    assert calls["orders"][0][0] is True
    assert calls["orders"][1][0] is False
    assert calls["order_kwargs"][1].get("reduce_only") is True
    assert calls["triggers"] == []


def test_band_chart_uses_guarded_atr_mult(caplog):
    load_band_params = _function_from_script(BAND_CHART, "load_band_params", {
        "TP_ATR_MULT": 1.0,
        "resolve_atr_mult": config_store.resolve_atr_mult,
    })
    params = load_band_params({
        "sl_atr_mult": 10 ** 400,
        "tp_atr_mult": 0,
        "band_snapback": {},
    }, "BTC")
    assert params["sl_atr_mult"] == 1.5
    assert params["tp_atr_mult"] == 1.0
    assert "sl_atr_mult" in caplog.text
    assert "tp_atr_mult" in caplog.text


def test_strategy_grid_uses_guarded_sl_atr_mult(caplog):
    current_option = _function_from_script(STRATEGY_GRID, "_current_option", {
        "Any": Any,
        "resolve_atr_mult": config_store.resolve_atr_mult,
    })
    option = current_option({"sl_atr_mult": 10 ** 400})
    assert option["sl_atr_mult"] == 1.5
    assert "sl_atr_mult" in caplog.text


def _assert_shared_atr_resolver(script):
    tree = ast.parse(script.read_text())
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "hermes_trader.agents.config_store"
        and any(alias.name == "resolve_atr_mult"
                and alias.asname in (None, "resolve_atr_mult") for alias in node.names)
        for node in ast.walk(tree)
    ), f"{script} must import resolve_atr_mult from the shared config store"
    assert not any(
        isinstance(node, (ast.Import, ast.ImportFrom))
        and any(
            (alias.asname == "resolve_atr_mult" and alias.name != "resolve_atr_mult")
            or (alias.name == "resolve_atr_mult"
                and getattr(node, "module", None) != "hermes_trader.agents.config_store")
            for alias in node.names
        )
        for node in ast.walk(tree)
    ), f"{script} must not import a different resolve_atr_mult binding"
    def binds_resolver(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = getattr(node, "args", None)
            if getattr(node, "name", None) == "resolve_atr_mult":
                return True
            if args is not None and (
                any(arg.arg == "resolve_atr_mult"
                    for arg in args.posonlyargs + args.args + args.kwonlyargs)
                or (args.vararg is not None and args.vararg.arg == "resolve_atr_mult")
                or (args.kwarg is not None and args.kwarg.arg == "resolve_atr_mult")
            ):
                return True
        if isinstance(node, ast.ClassDef) and node.name == "resolve_atr_mult":
            return True
        if isinstance(node, ast.Delete):
            if any(isinstance(part, ast.Name) and part.id == "resolve_atr_mult"
                   for target in node.targets for part in ast.walk(target)):
                return True
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(part, ast.Name) and part.id == "resolve_atr_mult"
                   for target in targets for part in ast.walk(target)):
                return True
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            if any(isinstance(part, ast.Name) and part.id == "resolve_atr_mult"
                   for part in ast.walk(node.target)):
                return True
        if isinstance(node, (ast.With, ast.AsyncWith)):
            if any(item.optional_vars is not None and any(
                    isinstance(part, ast.Name) and part.id == "resolve_atr_mult"
                    for part in ast.walk(item.optional_vars)) for item in node.items):
                return True
        if isinstance(node, ast.ExceptHandler) and node.name == "resolve_atr_mult":
            return True
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return "resolve_atr_mult" in node.names
        if isinstance(node, (ast.MatchAs, ast.MatchStar)):
            return getattr(node, "name", None) == "resolve_atr_mult"
        return False

    assert not any(binds_resolver(node) for node in ast.walk(tree)), (
        f"{script} must not define, parameterize, or assign a local "
        "resolve_atr_mult override"
    )


@pytest.mark.parametrize("script", [
    BAND_CHART,
    STRATEGY_GRID,
    ROOT / "scripts" / "band_snapback_backtest.py",
    ROOT / "scripts" / "band_snapback_grid.py",
    ROOT / "scripts" / "backtest_logged.py",
])
def test_analysis_scripts_import_shared_atr_resolver(script):
    _assert_shared_atr_resolver(script)


@pytest.mark.parametrize("source", [
    "from hermes_trader.agents.config_store import resolve_atr_mult\n"
    "def f():\n"
    "    from hermes_trader.client.exchange import _finite_float as resolve_atr_mult\n",
    "from hermes_trader.agents.config_store import resolve_atr_mult\n"
    "def f(resolve_atr_mult):\n"
    "    return resolve_atr_mult\n",
    "from hermes_trader.agents.config_store import resolve_atr_mult\n"
    "f = lambda resolve_atr_mult: resolve_atr_mult\n",
    "from hermes_trader.agents.config_store import resolve_atr_mult\n"
    "resolve_atr_mult += 1\n",
    "from hermes_trader.agents.config_store import resolve_atr_mult\n"
    "for resolve_atr_mult in []:\n"
    "    pass\n",
    "from hermes_trader.agents.config_store import resolve_atr_mult\n"
    "class resolve_atr_mult:\n"
    "    pass\n",
    "from hermes_trader.agents.config_store import resolve_atr_mult\n"
    "del resolve_atr_mult\n",
])
def test_resolver_ast_pin_rejects_nested_import_and_parameter_overrides(tmp_path, source):
    script = tmp_path / "mutated.py"
    script.write_text(source)
    with pytest.raises(AssertionError):
        _assert_shared_atr_resolver(script)


def _chart_open_row_params(cfg, op):
    load_params = _function_from_script(BAND_CHART, "load_band_params", {
        "TP_ATR_MULT": 1.0,
        "resolve_atr_mult": config_store.resolve_atr_mult,
    })
    helper = _function_from_script(BAND_CHART, "load_band_params_for_open_row", {
        "load_band_params": load_params,
        "resolve_atr_mult": config_store.resolve_atr_mult,
        "strict_finite_float": config_store.strict_finite_float,
        "TP_ATR_MULT": 1.0,
        "TP_SCALE_FRACTION": 0.5,
        "math": math,
    })
    return helper(cfg, "BTC", op)


def test_chart_uses_open_row_snapshot_multipliers():
    params = _chart_open_row_params(
        {"sl_atr_mult": 1.0, "tp_atr_mult": 1.0},
        {"config_snapshot": {"sl_atr_mult": 2.0, "tp_atr_mult": 3.0}},
    )
    assert params["sl_atr_mult"] == 2.0
    assert params["tp_atr_mult"] == 3.0
    assert 100.0 + 2.0 * params["tp_atr_mult"] == 106.0


def test_chart_legacy_open_row_uses_old_tp_default():
    params = _chart_open_row_params(
        {"sl_atr_mult": 2.0, "tp_atr_mult": 4.0},
        {"config_snapshot": {"sl_atr_mult": 2.0}},
    )
    assert params["sl_atr_mult"] == 2.0
    assert params["tp_atr_mult"] == 1.0


@pytest.mark.parametrize("snapshot,expected_sl,expected_tp,expected_fraction", [
    ({"sl_atr_mult": 2.0, "tp_atr_mult": 3.0,
      "tp_scale_fraction": 0.25, "tp_placed": True}, 96.0, 106.0, 0.25),
    ({"sl_atr_mult": 1.5, "tp_atr_mult": 2.0,
      "sl_basis": "dsl_stop", "sl_stop_pct": 5.0,
      "tp_scale_fraction": 0.25, "tp_placed": True}, 95.0, 104.0, 0.25),
    ({"sl_atr_mult": 2.0, "tp_atr_mult": 3.0,
      "sl_basis": "dsl_stop", "sl_stop_pct": None,
      "tp_scale_fraction": 0.25, "tp_placed": True}, None, 106.0, 0.25),
    ({"sl_atr_mult": 2.0, "tp_atr_mult": 3.0,
      "sl_basis": "dsl_stop", "sl_stop_pct": True,
      "tp_scale_fraction": 0.25, "tp_placed": True}, None, 106.0, 0.25),
    ({"sl_atr_mult": 2.0, "tp_atr_mult": 3.0,
      "tp_scale_fraction": 0.0, "tp_placed": False}, 96.0, None, 0.0),
    ({"sl_atr_mult": 2.0, "tp_atr_mult": 3.0,
      "tp_scale_fraction": 0.25, "tp_placed": False}, 96.0, None, 0.25),
    (None, 98.0, 102.0, 0.5),
])
def test_render_one_uses_open_row_tp_presence(
        tmp_path, snapshot, expected_sl, expected_tp, expected_fraction):
    load_params = _function_from_script(BAND_CHART, "load_band_params", {
        "TP_ATR_MULT": 1.0,
        "resolve_atr_mult": config_store.resolve_atr_mult,
    })
    open_params = _function_from_script(BAND_CHART, "load_band_params_for_open_row", {
        "load_band_params": load_params,
        "resolve_atr_mult": config_store.resolve_atr_mult,
        "strict_finite_float": config_store.strict_finite_float,
        "TP_ATR_MULT": 1.0,
        "TP_SCALE_FRACTION": 0.5,
        "math": math,
    })
    entry_ms = 1_000_000
    op = {"ts": entry_ms, "side": "long", "entry_px": 100.0}
    if snapshot is not None:
        op["config_snapshot"] = snapshot
    cfg = {"sl_atr_mult": 1.0, "tp_atr_mult": 1.0}
    captured = {}

    def fake_fetch(coin, interval, start_ms, end_ms):
        if interval == "4h":
            return [SimpleNamespace(t=entry_ms)]
        return [SimpleNamespace(t=entry_ms - i * 1000) for i in range(40)]

    def fake_plot(*args):
        captured["bp"] = args[6]
        captured["sl_px"] = args[8]
        captured["tp_px"] = args[9]

    render = _function_from_script(BAND_CHART, "render_one", {
        "locate_trade": lambda rows, coin, at: (op, None),
        "datetime": datetime,
        "timezone": timezone,
        "load_band_params_for_open_row": open_params,
        "load_band_params": load_params,
        "TP_SCALE_FRACTION": 0.5,
        "WIN_MS": {"1h": 3_600_000, "4h": 14_400_000},
        "time": time,
        "fetch_range": fake_fetch,
        "band_snapback": lambda *a, **k: {"reason": "ok", "fired": False},
        "atr4h_at_entry": lambda a, i: 2.0,
        "plot_trade": fake_plot,
        "os": os,
        "entry_dt": lambda dt: "00:00Z",
    })
    at = datetime.fromtimestamp(entry_ms / 1000.0, tz=timezone.utc)
    render([], cfg, "BTC", at, str(tmp_path))
    assert captured["sl_px"] == expected_sl
    assert captured["tp_px"] == expected_tp
    assert captured["bp"].get("tp_scale_fraction") == expected_fraction


@pytest.mark.parametrize("bad", [
    None, "false", True, float("nan"), float("inf"), -0.1, 1.1, 10 ** 400,
    "1e-999", config_store.parse_json_float("1e-999"),
])
def test_write_agent_config_rejects_invalid_tp_scale_fraction(config_file, bad):
    with pytest.raises(ValueError):
        config_store.write_agent_config({"tp_scale_fraction": bad})
    assert json.loads(config_file.read_text()) == {"sl_atr_mult": 1.5}
    assert not pathlib.Path(f"{config_file}.tmp").exists()


@pytest.mark.parametrize("good", [0.0, 0.25, 1.0, "0.5"])
def test_write_agent_config_normalizes_valid_tp_scale_fraction(config_file, good):
    config_store.write_agent_config({"tp_scale_fraction": good})
    assert json.loads(config_file.read_text())["tp_scale_fraction"] == float(good)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_write_agent_config_rejects_unrelated_nonfinite(config_file, bad_value):
    config_file.write_text(json.dumps({"sl_atr_mult": 1.5}))
    with pytest.raises(ValueError):
        config_store.write_agent_config({"other": bad_value})
    assert json.loads(config_file.read_text()) == {"sl_atr_mult": 1.5}


def test_write_agent_config_rejects_nested_underflow(config_file):
    original = config_file.read_text()
    with pytest.raises(ValueError):
        config_store.write_agent_config({
            "dsl_exit": {"atr_stop": {"atr_mult": config_store.parse_json_float("1e-999")}},
        })
    assert config_file.read_text() == original
    assert not pathlib.Path(f"{config_file}.tmp").exists()
