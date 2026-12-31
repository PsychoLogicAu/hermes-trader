"""Focused regression pins for fail-closed account producer shapes."""

import pytest

from hermes_trader.client import hl_client as hl
from hermes_trader.client import universe


_MISSING = object()


def _perp(positions=_MISSING, **margin):
    values = {
        "accountValue": margin.get("accountValue", "100"),
        "totalNtlPos": margin.get("totalNtlPos", "10"),
        "totalMarginUsed": margin.get("totalMarginUsed", "5"),
    }
    result = {"marginSummary": values}
    if positions is not _MISSING:
        result["assetPositions"] = positions
    return result


def _position(szi="1", **extra):
    pos = {"coin": "BTC", "szi": szi, "entryPx": "1", "unrealizedPnl": "0"}
    pos.update(extra)
    return {"position": pos}


def _install_main(monkeypatch, perp, spot=None):
    if spot is None:
        spot = {"balances": []}
    monkeypatch.setattr(
        hl, "_http_post",
        lambda path, payload, **kwargs: (
            perp if payload.get("type") == "clearinghouseState" else spot),
    )


def _assert_main_degraded(state):
    assert state["main_fetch_failed"] is True
    assert state["fetch_failed"] is True
    assert state["aggregate_invalid"] is True


@pytest.mark.parametrize("positions", [
    _MISSING,
    None,
    {},
    ["not-a-row"],
    [{"position": []}],
    [{"position": {"coin": "BTC"}}],
    [_position(None)],
    [_position("")],
    [_position(True)],
    [_position("1e-4000")],
    [_position("1e9999")],
    [_position("nan")],
])
def test_main_account_rejects_missing_or_malformed_positions(monkeypatch, positions):
    _install_main(monkeypatch, _perp(positions))
    _assert_main_degraded(hl.fetch_account_state("0xUSER"))


@pytest.mark.parametrize("field,value", [
    ("entryPx", None),
    ("entryPx", ""),
    ("entryPx", True),
    ("entryPx", "1e-4000"),
    ("unrealizedPnl", None),
    ("unrealizedPnl", "not-a-number"),
    ("unrealizedPnl", "1e9999"),
])
def test_main_account_rejects_present_malformed_optional_numbers(monkeypatch, field, value):
    row = _position("1", **{field: value})
    _install_main(monkeypatch, _perp([row]))
    _assert_main_degraded(hl.fetch_account_state("0xUSER"))


def test_main_account_keeps_valid_flat_and_open_controls(monkeypatch):
    _install_main(monkeypatch, _perp([
        _position("0"),
        _position("2", coin="ETH"),
    ]))
    state = hl.fetch_account_state("0xUSER")
    assert state["main_fetch_failed"] is False
    assert state["fetch_failed"] is False
    assert state["aggregate_invalid"] is False
    assert [row["position"]["coin"] for row in state["asset_positions"]] == ["ETH"]

    _install_main(monkeypatch, _perp([]))
    state = hl.fetch_account_state("0xUSER")
    assert state["asset_positions"] == []
    assert state["main_fetch_failed"] is False
    assert state["fetch_failed"] is False
    assert state["aggregate_invalid"] is False


def _dex(positions=_MISSING, **margin):
    result = _perp(positions, **margin)
    result["marginSummary"] = {
        "accountValue": margin.get("accountValue", "20"),
        "totalNtlPos": margin.get("totalNtlPos", "2"),
        "totalMarginUsed": margin.get("totalMarginUsed", "1"),
    }
    return result


@pytest.mark.parametrize("positions", [
    _MISSING,
    None,
    {},
    ["not-a-row"],
    [{"position": []}],
    [{"position": {"coin": "BTC"}}],
    [_position(None)],
    [_position("")],
    [_position(True)],
    [_position("1e-4000")],
    [_position("1e9999")],
])
def test_dex_parser_rejects_malformed_position_reads(positions):
    assert hl._parse_dex_clearinghouse_state(_dex(positions)) is None


def test_dex_parser_keeps_valid_empty_zero_and_open_controls():
    expected = {"accountValue": 20.0, "totalNtlPos": 2.0, "totalMarginUsed": 1.0}
    assert hl._parse_dex_clearinghouse_state(_dex([])) == expected
    assert hl._parse_dex_clearinghouse_state(_dex([_position("0")])) == expected
    assert hl._parse_dex_clearinghouse_state(_dex([_position("2")])) == expected


def test_hip3_aggregation_never_coerces_malformed_rows(monkeypatch):
    monkeypatch.setattr(universe, "list_hip3_dexes", lambda: ["xyz"])
    for positions in (_MISSING, [_position("1e-4000")], [{"position": []}]):
        dex = _dex(positions)

        def fake_post(path, payload, **kwargs):
            kind = payload.get("type")
            if kind == "clearinghouseState" and payload.get("dex") == "xyz":
                return dex
            if kind == "clearinghouseState":
                return _perp([])
            return {"balances": []}

        monkeypatch.setattr(hl, "_http_post", fake_post)
        state = hl.fetch_account_state("0xUSER", include_hip3=True)
        assert state["main_fetch_failed"] is False
        assert state["fetch_failed"] is True
        assert state["aggregate_invalid"] is True
        assert state["failed_dexes"] == {"xyz"}
        assert state["asset_positions"] == []


def test_hip3_aggregation_keeps_valid_open_control(monkeypatch):
    monkeypatch.setattr(universe, "list_hip3_dexes", lambda: ["xyz"])
    dex = _dex([_position("2", coin="TOKEN")])

    def fake_post(path, payload, **kwargs):
        kind = payload.get("type")
        if kind == "clearinghouseState" and payload.get("dex") == "xyz":
            return dex
        if kind == "clearinghouseState":
            return _perp([])
        return {"balances": []}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    state = hl.fetch_account_state("0xUSER", include_hip3=True)
    assert state["main_fetch_failed"] is False
    assert state["fetch_failed"] is False
    assert state["aggregate_invalid"] is False
    assert state["equity"] == 120.0
    assert state["asset_positions"][0]["position"]["coin"] == "xyz:TOKEN"


def test_account_read_shape_rejects_malformed_failed_dexes():
    from hermes_trader.agents import executor
    assert executor._account_read_shape_valid(
        {"asset_positions": [], "failed_dexes": True}) is False
    assert executor._account_read_shape_valid(
        {"asset_positions": [], "failed_dexes": [1]}) is False
    assert executor._account_read_shape_valid(
        {"asset_positions": [], "failed_dexes": ["xyz"]}) is True
    assert executor._account_read_shape_valid(
        {"asset_positions": [], "failed_dexes": None}) is True


def test_hl_strict_account_number_rejects_non_json_numeric_forms():
    from hermes_trader.client import hl_client
    for lexeme in ("+5.6", ".5", "1."):
        assert hl_client._strict_account_number(lexeme) is None
    assert hl_client._strict_account_number("0.5") == pytest.approx(0.5)
    assert hl_client._strict_account_number("-5.6") == pytest.approx(-5.6)
    assert hl_client._strict_account_number("+5.6", nonnegative=True) is None
