"""Regression tests for ATR bracket knobs on MCP, HTTP, and operator paths.

The executor already fails safe to a default; the defect class here is that
MCP/config writes and the manual /place-order endpoint could persist or consume
unsafe values. These tests drive those paths with mocked exchange calls and a
temporary config file, never the live config or a live order.
"""
import ast
import asyncio
import json
import pathlib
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


def _stub_exchange(monkeypatch):
    from hermes_trader.client import exchange

    calls = {"orders": [], "triggers": [], "leverage": []}
    monkeypatch.setattr(exchange, "get_hl_price", lambda coin: 100.0)
    monkeypatch.setattr(exchange, "get_hl_atr", lambda *args: 2.0)
    monkeypatch.setattr(
        exchange, "set_leverage",
        lambda coin, leverage: calls["leverage"].append((coin, leverage)),
    )
    monkeypatch.setattr(exchange, "min_entry_notional_usd", lambda *args: 0.0)
    monkeypatch.setattr(exchange, "entry_size_for_notional", lambda *args: 1.0)

    def place_hl_order(is_buy, size, px, coin):
        calls["orders"].append((is_buy, size, px, coin))
        return {"ok": True, "avg_px": px, "total_sz": size}

    def place_hl_trigger_order(is_buy, size, px, kind, coin):
        calls["triggers"].append((is_buy, size, px, kind, coin))
        return {"ok": True}

    monkeypatch.setattr(exchange, "place_hl_order", place_hl_order)
    monkeypatch.setattr(exchange, "place_hl_trigger_order", place_hl_trigger_order)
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
    assert calls["orders"] == []
    assert calls["triggers"] == []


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
