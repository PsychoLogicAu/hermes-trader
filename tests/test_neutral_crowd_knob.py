"""Independent neutral-regime with-crowd confidence bar.

The new keys are deliberately absent-inert: deploying the code must not change
the historical neutral SHORT_CROWDED pass until an operator arms the knob.
"""
import json
import logging

import pytest

from hermes_trader.agents import hyperfeed, market_regime
from hermes_trader.agents import risk_gates as rg
from hermes_trader.agents.config_store import JsonUnderflowFloat
from hermes_trader.agents.risk_gates import GateContext, market_regime_gate
from hermes_trader.client.hl_client import SnapshotOnlyMarketError


def _ctx(confidence=0.54, trade_side="short", coin="ENA", composite_score=0.0):
    return GateContext(
        confidence=confidence, current_positions=[], trade_notional_usd=30.0,
        daily_pnl=0.0, market_volume_24h_usd=1e8, coin=coin,
        trade_side=trade_side, has_binary_news_risk=False, equity=1000.0,
        total_open_notional=0.0, composite_score=composite_score,
    )


def _stub(monkeypatch, regime="neutral", funding="SHORT_CROWDED"):
    monkeypatch.setattr(market_regime, "detect_regime", lambda c: regime)
    monkeypatch.setattr(
        hyperfeed, "market_get_funding_regime",
        lambda: {"regime": funding, "regimes_by_class": {"crypto": funding}},
    )
    monkeypatch.setattr(market_regime, "classify_asset", lambda c: "crypto")


def test_absent_knob_preserves_neutral_pass_and_is_silent(monkeypatch, caplog):
    _stub(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        implicit = market_regime_gate(_ctx())
        explicit = market_regime_gate(
            _ctx(), neutral_crowded_with_min_conf=rg._CFG_ABSENT,
            neutral_crowded_with_shadow=False,
        )
    assert implicit == explicit
    assert implicit["pass"] is True and implicit["via"] == "neutral"
    assert "shadow_would_block" not in implicit
    assert not [r for r in caplog.records if "neutral_crowded_with" in r.getMessage()]


def test_live_neutral_knob_blocks_low_conf_short(monkeypatch):
    _stub(monkeypatch)
    r = market_regime_gate(
        _ctx(confidence=0.54), neutral_crowded_with_min_conf=0.72,
        neutral_crowded_with_shadow=False,
    )
    assert r["pass"] is False
    assert r["via"] == "crowded_squeeze"
    assert r["crowd_scope"] == "neutral"
    assert r["with_crowd"] is True
    assert "need conf >= 0.72, have 0.54" in r["reason"]


def test_live_neutral_knob_allows_confidence_at_bar(monkeypatch):
    _stub(monkeypatch)
    r = market_regime_gate(
        _ctx(confidence=0.72), neutral_crowded_with_min_conf=0.72,
        neutral_crowded_with_shadow=False,
    )
    assert r["pass"] is True and r["via"] == "neutral"
    assert r["with_crowd"] is True and r["crowd_scope"] == "neutral"
    assert "shadow_would_block" not in r


def test_shadow_neutral_knob_accrues_without_blocking(monkeypatch, caplog):
    _stub(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        r = market_regime_gate(
            _ctx(confidence=0.54), neutral_crowded_with_min_conf=0.72,
        )
    assert r["pass"] is True and r["via"] == "neutral"
    assert r["shadow_would_block"] is True
    assert r["crowd_scope"] == "neutral"
    lines = [rec.getMessage() for rec in caplog.records
             if "[gate][SHADOW] neutral_crowded_with" in rec.getMessage()]
    assert len(lines) == 1
    assert "ENA SHORT" in lines[0]


def test_new_knob_does_not_change_aligned_branch(monkeypatch):
    _stub(monkeypatch, regime="down")
    r = market_regime_gate(
        _ctx(confidence=0.40), crowded_with_min_conf=0.0,
        neutral_crowded_with_min_conf=0.72,
        neutral_crowded_with_shadow=False,
    )
    assert r["pass"] is True and r["via"] == "aligned"


def test_new_knob_is_scoped_to_neutral_short_crowded(monkeypatch):
    _stub(monkeypatch, funding="LONG_CROWDED")
    r = market_regime_gate(
        _ctx(confidence=0.10, trade_side="long"),
        neutral_crowded_with_min_conf=0.72,
        neutral_crowded_with_shadow=False,
    )
    assert r["pass"] is True and r["via"] == "neutral"


def test_zero_neutral_knob_is_off(monkeypatch):
    _stub(monkeypatch)
    r = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.0,
        neutral_crowded_with_shadow=False,
    )
    assert r["pass"] is True and r["via"] == "neutral"
    assert "shadow_would_block" not in r


@pytest.mark.parametrize(
    "raw", [None, "junk", float("nan"), float("inf"), True, -0.1,
            "-1e-999", "-1e-324", "1e-999",
            "1e-9999999999999999999", "-1e-9999999999999999999"])
def test_malformed_neutral_knob_is_inert_in_shadow(monkeypatch, caplog, raw):
    _stub(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        r = market_regime_gate(_ctx(), neutral_crowded_with_min_conf=raw)
    assert r["pass"] is True and r["via"] == "neutral"
    assert "shadow_would_block" not in r
    assert any("neutral_crowded_with_min_conf" in rec.getMessage()
               for rec in caplog.records)


@pytest.mark.parametrize(
    "raw", [None, "junk", float("nan"), float("inf"), True, -0.1,
            "-1e-999", "-1e-324", "1e-999",
            "1e-9999999999999999999", "-1e-9999999999999999999"])
def test_malformed_neutral_knob_fails_closed_when_live(monkeypatch, caplog, raw):
    _stub(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        r = market_regime_gate(
            _ctx(), neutral_crowded_with_min_conf=raw,
            neutral_crowded_with_shadow=False,
        )
    assert r["pass"] is False
    assert r["via"] == "crowded_squeeze"
    assert "neutral_crowded_with_min_conf" in r["reason"]
    assert "CLOSED" in r["reason"]
    assert any("neutral_crowded_with_min_conf" in rec.getMessage()
               for rec in caplog.records)


def test_eval_all_gates_forwards_raw_knobs_and_absent_sentinel(monkeypatch):
    captured = {}

    def spy(ctx, *args, **kwargs):
        captured.update(kwargs)
        return {"pass": True}

    monkeypatch.setattr(rg, "market_regime_gate", spy)
    try:
        rg.eval_all_gates(
            _ctx(), config={"min_ai_confidence": 0.3,
                            "neutral_crowded_with_min_conf": 0.72,
                            "neutral_crowded_with_shadow": False})
    except Exception:
        pass  # other gates may need a fuller context; forwarding is the pin
    assert captured["neutral_crowded_with_min_conf"] == 0.72
    assert captured["neutral_crowded_with_shadow"] is False

    captured.clear()
    try:
        rg.eval_all_gates(_ctx(), config={"min_ai_confidence": 0.3})
    except Exception:
        pass
    assert captured["neutral_crowded_with_min_conf"] is rg._CFG_ABSENT
    assert captured["neutral_crowded_with_shadow"] is True


def test_eval_all_gates_absent_neutral_knob_is_silent(monkeypatch, caplog):
    _stub(monkeypatch)
    real = rg.market_regime_gate
    captured = {}

    def spy(ctx, *args, **kwargs):
        result = real(ctx, *args, **kwargs)
        captured["result"] = result
        return result

    monkeypatch.setattr(rg, "market_regime_gate", spy)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        try:
            rg.eval_all_gates(_ctx(), config={"min_ai_confidence": 0.3})
        except Exception:
            pass
    assert captured["result"]["pass"] is True
    assert captured["result"]["via"] == "neutral"
    assert "shadow_would_block" not in captured["result"]
    assert not [rec for rec in caplog.records
                if "neutral_crowded_with" in rec.getMessage()]


def test_eval_all_gates_live_neutral_knob_reaches_gate(monkeypatch):
    _stub(monkeypatch)
    real = rg.market_regime_gate
    captured = {}

    def spy(ctx, *args, **kwargs):
        result = real(ctx, *args, **kwargs)
        captured["result"] = result
        return result

    monkeypatch.setattr(rg, "market_regime_gate", spy)
    try:
        rg.eval_all_gates(
            _ctx(confidence=0.54),
            config={"min_ai_confidence": 0.3,
                    "neutral_crowded_with_min_conf": 0.72,
                    "neutral_crowded_with_shadow": False})
    except Exception:
        pass  # later gates may need a fuller context; the regime result is the pin
    assert captured["result"]["pass"] is False
    assert captured["result"]["via"] == "crowded_squeeze"
    assert captured["result"]["crowd_scope"] == "neutral"


@pytest.mark.parametrize("raw", ["-1e-999", "-1e-324", "1e-999"])
def test_eval_all_gates_forwards_underflow_without_raising(monkeypatch, caplog, raw):
    _stub(monkeypatch)
    monkeypatch.setattr(rg, "apply_seat_gate_bars", lambda config, model: config)
    real = rg.market_regime_gate
    captured = {}

    def spy(ctx, *args, **kwargs):
        captured["raw"] = kwargs["neutral_crowded_with_min_conf"]
        result = real(ctx, *args, **kwargs)
        captured["result"] = result
        return result

    monkeypatch.setattr(rg, "market_regime_gate", spy)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        try:
            rg.eval_all_gates(
                _ctx(), config={"min_ai_confidence": 0.3,
                                "neutral_crowded_with_min_conf": raw,
                                "neutral_crowded_with_shadow": False})
        except Exception:
            if "result" not in captured:
                raise  # the gate itself raised; later gates may need more context
    assert captured["raw"] == raw
    result = captured["result"]
    assert result["pass"] is False
    assert result["via"] == "crowded_squeeze"
    assert "neutral_crowded_with_min_conf" in result["reason"]
    assert "CLOSED" in result["reason"]
    assert any("neutral_crowded_with_min_conf" in rec.getMessage()
               for rec in caplog.records)


def test_malformed_shadow_flag_defaults_to_shadow(monkeypatch, caplog):
    _stub(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        r = market_regime_gate(
            _ctx(), neutral_crowded_with_min_conf=0.72,
            neutral_crowded_with_shadow="not-a-bool",
        )
    assert r["pass"] is True and r["shadow_would_block"] is True
    assert any("neutral_crowded_with_shadow is malformed" in rec.getMessage()
               for rec in caplog.records)


def test_seat_profile_gate_bars_can_override_new_knob(monkeypatch):
    from hermes_trader.agents import config_store

    monkeypatch.setattr(
        config_store, "read_model_profile_for_model",
        lambda name: {"gate_bars": {
            "neutral_crowded_with_min_conf": 0.65,
            "neutral_crowded_with_shadow": False,
        }},
    )
    merged = config_store.apply_seat_gate_bars(
        {"neutral_crowded_with_min_conf": 0.72,
         "neutral_crowded_with_shadow": True}, "current-seat")
    assert merged["neutral_crowded_with_min_conf"] == 0.65
    assert merged["neutral_crowded_with_shadow"] is False


_UNDERFLOW_TOKENS = (
    "1e-999", "-1e-999", "1e-324", "-1e-324",
    "1e-9999999999999999999", "-1e-9999999999999999999",
)


@pytest.mark.parametrize("token", ["0.5", "1e-323"])
def test_json_parse_float_keeps_ordinary_values_plain(token):
    from hermes_trader.agents import config_store

    value = json.loads(token, parse_float=config_store.parse_json_float)
    assert type(value) is float
    assert value == float(token)


@pytest.mark.parametrize("token", ["0", "0.0", "-0.0", "0e-999"])
def test_json_parse_float_keeps_explicit_zero_unwrapped(token):
    from hermes_trader.agents import config_store

    value = json.loads(token, parse_float=config_store.parse_json_float)
    assert not isinstance(value, config_store.JsonUnderflowFloat)
    assert value == 0.0


@pytest.mark.parametrize("token", _UNDERFLOW_TOKENS)
@pytest.mark.parametrize("shadow", [True, False])
def test_json_underflow_reaches_direct_and_eval_gates_as_malformed(
        monkeypatch, caplog, token, shadow):
    from hermes_trader.agents import config_store

    _stub(monkeypatch)
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr("hermes_trader.agents.config.get_config", lambda: {})
    raw = json.loads(token, parse_float=config_store.parse_json_float)
    assert isinstance(raw, config_store.JsonUnderflowFloat)
    assert raw.lexeme == token

    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        direct = market_regime_gate(
            _ctx(), neutral_crowded_with_min_conf=raw,
            neutral_crowded_with_shadow=shadow,
        )
        if shadow:
            assert direct["pass"] is True and direct["via"] == "neutral"
            assert "shadow_would_block" not in direct
        else:
            assert direct["pass"] is False
            assert direct["via"] == "crowded_squeeze"
            assert direct["malformed"] is True
            assert "CLOSED" in direct["reason"]

        real = rg.market_regime_gate
        captured = {}

        def spy(ctx, *args, **kwargs):
            captured["raw"] = kwargs["neutral_crowded_with_min_conf"]
            captured["result"] = real(ctx, *args, **kwargs)
            return captured["result"]

        monkeypatch.setattr(rg, "market_regime_gate", spy)
        monkeypatch.setattr(rg, "apply_seat_gate_bars", lambda config, model: config)
        evaluated = rg.eval_all_gates(
            _ctx(), config={"min_ai_confidence": 0.3,
                            "neutral_crowded_with_min_conf": raw,
                            "neutral_crowded_with_shadow": shadow})

    assert captured["raw"] is raw
    assert captured["result"] == direct
    assert evaluated["results"]["market_regime"] == direct
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("neutral_crowded_with_min_conf" in message and token in message
               for message in messages)


def test_config_and_profile_ingestion_preserve_underflow(tmp_path, monkeypatch):
    from hermes_trader.agents import config_store

    config_path = tmp_path / "agent.json"
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    config_path.write_text(
        '{"neutral_crowded_with_min_conf":1e-999,'
        '"ordinary":0.5,"off":0.0,"zero":0}'
    )
    (profile_dir / "seat.json").write_text(
        '{"gate_bars":{"neutral_crowded_with_min_conf":-1e-324}}'
    )
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    monkeypatch.setattr(config_store, "MODEL_CONFIG_DIR", str(profile_dir))

    config = config_store.read_agent_config()
    profile = config_store.read_model_profile("seat")
    config_bar = config["neutral_crowded_with_min_conf"]
    profile_bar = profile["gate_bars"]["neutral_crowded_with_min_conf"]
    assert isinstance(config_bar, config_store.JsonUnderflowFloat)
    assert config_bar.lexeme == "1e-999"
    assert isinstance(profile_bar, config_store.JsonUnderflowFloat)
    assert profile_bar.lexeme == "-1e-324"
    assert type(config["ordinary"]) is float and config["ordinary"] == 0.5
    assert type(config["off"]) is float and config["off"] == 0.0
    assert not isinstance(config["zero"], config_store.JsonUnderflowFloat)
    assert config["zero"] == 0


def test_write_agent_config_preserves_underflow_as_string(tmp_path, monkeypatch):
    from hermes_trader.agents import config_store

    config_path = tmp_path / "agent.json"
    config_path.write_text('{"mode":"OFF"}\n')
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    wrapper = config_store.parse_json_float("1e-999")

    config_store.write_agent_config({
        "mode": "OFF", "neutral_crowded_with_min_conf": wrapper,
    })

    written = json.loads(config_path.read_text())
    assert written["neutral_crowded_with_min_conf"] == "1e-999"
    assert type(written["neutral_crowded_with_min_conf"]) is str
    assert not (tmp_path / "agent.json.tmp").exists()


_UNICODE_NUMERIC_TOKENS = ("１e-999", "١e-999", "０.５", "٠.٥", "１", "١")


@pytest.mark.parametrize("token", _UNICODE_NUMERIC_TOKENS)
def test_json_parse_float_rejects_unicode_numeric_lexemes(token):
    from hermes_trader.agents import config_store

    with pytest.raises(ValueError, match="JSON number"):
        config_store.parse_json_float(token)


@pytest.mark.parametrize("raw", _UNICODE_NUMERIC_TOKENS)
def test_cli_config_coercion_keeps_unicode_numeric_lexemes_as_strings(monkeypatch, raw):
    from hermes_trader import __main__ as cli
    from hermes_trader.agents import config_store

    written = {}
    monkeypatch.setattr(config_store, "read_agent_config", lambda: {})
    monkeypatch.setattr(config_store, "write_agent_config", lambda cfg: written.update(cfg))

    cli.cmd_config(f"neutral_crowded_with_min_conf={raw}")

    assert written["neutral_crowded_with_min_conf"] == raw
    assert type(written["neutral_crowded_with_min_conf"]) is str


@pytest.mark.parametrize("raw", _UNICODE_NUMERIC_TOKENS)
def test_dashboard_set_coercion_keeps_unicode_numeric_lexemes_as_strings(monkeypatch, raw):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from hermes_trader import dashboard
    from hermes_trader.agents import config_store

    app = FastAPI()
    written = {}
    monkeypatch.setattr(dashboard, "_require_operator", lambda request: None)
    monkeypatch.setattr(dashboard, "read_agent_config", lambda: {})
    monkeypatch.setattr(config_store, "write_agent_config", lambda cfg: written.update(cfg))
    dashboard.register_routes(app)

    response = TestClient(app).post(
        "/api/dashboard/operator/terminal",
        json={"command": f"set neutral_crowded_with_min_conf {raw}"},
    )

    assert response.status_code == 200, response.text
    assert written["neutral_crowded_with_min_conf"] == raw
    assert type(written["neutral_crowded_with_min_conf"]) is str


@pytest.mark.parametrize("raw", _UNICODE_NUMERIC_TOKENS)
@pytest.mark.parametrize("shadow", [True, False])
def test_unicode_string_neutral_knob_is_malformed_direct_and_eval(
        monkeypatch, caplog, raw, shadow):
    _stub(monkeypatch)
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr("hermes_trader.agents.config.get_config", lambda: {})

    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        direct = market_regime_gate(
            _ctx(), neutral_crowded_with_min_conf=raw,
            neutral_crowded_with_shadow=shadow,
        )
        if shadow:
            assert direct["pass"] is True and direct["via"] == "neutral"
            assert "shadow_would_block" not in direct
        else:
            assert direct["pass"] is False
            assert direct["via"] == "crowded_squeeze"
            assert direct["malformed"] is True
            assert "CLOSED" in direct["reason"]

        real = rg.market_regime_gate
        captured = {}

        def spy(ctx, *args, **kwargs):
            captured["raw"] = kwargs["neutral_crowded_with_min_conf"]
            captured["result"] = real(ctx, *args, **kwargs)
            return captured["result"]

        monkeypatch.setattr(rg, "market_regime_gate", spy)
        monkeypatch.setattr(rg, "apply_seat_gate_bars", lambda config, model: config)
        evaluated = rg.eval_all_gates(
            _ctx(), config={"min_ai_confidence": 0.3,
                            "neutral_crowded_with_min_conf": raw,
                            "neutral_crowded_with_shadow": shadow})

    assert captured["raw"] == raw
    assert captured["result"] == direct
    assert evaluated["results"]["market_regime"] == direct
    assert any("neutral_crowded_with_min_conf" in rec.getMessage()
               for rec in caplog.records)


@pytest.mark.parametrize("token, expected", [
    ("0.5", 0.5), (".5", 0.5), ("1.", 1.0), ("+0.5", 0.5),
])
def test_scalar_parser_preserves_ascii_float_forms(token, expected):
    from hermes_trader.agents.config_store import parse_scalar_float

    value = parse_scalar_float(token)
    assert type(value) is float
    assert value == expected


@pytest.mark.parametrize("token", ["1e-999", "+1e-999", ".1e-999"])
def test_scalar_parser_preserves_ascii_underflow_lexemes(token):
    from hermes_trader.agents.config_store import JsonUnderflowFloat, parse_scalar_float

    value = parse_scalar_float(token)
    assert isinstance(value, JsonUnderflowFloat)
    assert value.lexeme == token


def test_zero_significand_with_extreme_exponent_remains_off(monkeypatch):
    _stub(monkeypatch)
    result = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf="0e-9999999999999999999",
        neutral_crowded_with_shadow=False,
    )
    assert result["pass"] is True and result["via"] == "neutral"
    assert "malformed" not in result


def test_underflowed_shadow_flag_defaults_to_shadow(monkeypatch, caplog):
    from hermes_trader.agents.config_store import parse_json_float

    _stub(monkeypatch)
    raw_shadow = parse_json_float("1e-999")
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        result = market_regime_gate(
            _ctx(confidence=0.54), neutral_crowded_with_min_conf=0.72,
            neutral_crowded_with_shadow=raw_shadow,
        )
    assert result["pass"] is True and result["shadow_would_block"] is True
    assert any("neutral_crowded_with_shadow is malformed" in rec.getMessage()
               for rec in caplog.records)


def test_config_preset_preserves_underflow_as_string(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    from hermes_trader.agents.config_store import JsonUnderflowFloat

    spec = importlib.util.spec_from_file_location(
        "config_preset_underflow_test",
        Path(__file__).parents[1] / "scripts" / "config_preset.py",
    )
    assert spec is not None and spec.loader is not None
    preset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preset)
    config_path = tmp_path / "agent.json"
    config_path.write_text(
        '{"neutral_crowded_with_min_conf":1e-999,'
        '"neutral_crowded_with_shadow":false,'
        '"enable_crypto":true,"enable_hip3":false}\n'
    )
    monkeypatch.setattr(preset, "CONFIG_FILE", config_path)

    loaded = preset._load()
    assert isinstance(loaded["neutral_crowded_with_min_conf"], JsonUnderflowFloat)
    assert preset.cmd_apply("hip3_only", None, True, False) == 0
    written = json.loads(config_path.read_text())
    assert written["neutral_crowded_with_min_conf"] == "1e-999"
    assert type(written["neutral_crowded_with_min_conf"]) is str
    assert written["enable_crypto"] is False and written["enable_hip3"] is True


def test_http_config_roundtrip_preserves_underflow_and_fails_closed(
        tmp_path, monkeypatch):
    import asyncio
    from typing import Any, cast

    from hermes_trader import server
    from hermes_trader.agents import config_store

    class Request:
        def __init__(self, body):
            self._body = body

        async def body(self):
            return self._body

    config_path = tmp_path / "agent.json"
    config_path.write_text(
        '{"mode":"LIVE","neutral_crowded_with_min_conf":1e-999,'
        '"neutral_crowded_with_shadow":false}\n'
    )
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    monkeypatch.setattr(server, "read_agent_config", config_store.read_agent_config)
    monkeypatch.setattr(server, "write_agent_config", config_store.write_agent_config)
    _stub(monkeypatch)
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})

    get = asyncio.run(server.get_config())
    assert b'"neutral_crowded_with_min_conf":"1e-999"' in get.body
    response = asyncio.run(server.update_config(cast(Any, Request(get.body))))
    assert response.status_code == 200
    written = config_store.read_agent_config()
    assert written["neutral_crowded_with_min_conf"] == "1e-999"
    result = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=written["neutral_crowded_with_min_conf"],
        neutral_crowded_with_shadow=written["neutral_crowded_with_shadow"],
    )
    assert result["pass"] is False and result["via"] == "crowded_squeeze"


def test_dashboard_kill_persists_off_and_closes_with_underflow(
        tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_trader import dashboard
    from hermes_trader.agents import config_store, executor

    config_path = tmp_path / "agent.json"
    config_path.write_text(
        '{"mode":"LIVE","neutral_crowded_with_min_conf":1e-999,'
        '"neutral_crowded_with_shadow":false}\n'
    )
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    monkeypatch.setattr(dashboard, "read_agent_config", config_store.read_agent_config)
    monkeypatch.setattr(dashboard, "_require_operator", lambda request: None)
    monkeypatch.setattr(dashboard, "resolve_user_address", lambda: "0xuser")
    monkeypatch.setattr(
        dashboard, "fetch_account_state",
        lambda *args, **kwargs: {"asset_positions": [
            {"position": {"coin": "ENA", "szi": "1"}},
        ]},
    )
    closed = []
    monkeypatch.setattr(
        executor, "close_position_market",
        lambda coin, reason: closed.append((coin, reason)) or {"ok": True},
    )
    app = FastAPI()
    dashboard.register_routes(app)
    client = TestClient(app, raise_server_exceptions=False)

    mode = client.post("/api/dashboard/operator/mode", json={"mode": "OFF"})
    kill = client.post("/api/dashboard/operator/terminal", json={"command": "kill"})

    assert mode.status_code == 200, mode.text
    assert kill.status_code == 200, kill.text
    assert closed == [("ENA", "operator_flatten_all")]
    written = json.loads(config_path.read_text())
    assert written["mode"] == "OFF"
    assert written["neutral_crowded_with_min_conf"] == "1e-999"


def test_config_jsonable_scopes_lossless_strings_to_neutral_keys():
    from hermes_trader.agents import config_store

    neutral = config_store.parse_json_float("1e-999")
    unrelated = config_store.parse_json_float("1e-999")
    nested = config_store.parse_json_float("-1e-324")
    result = config_store.config_jsonable({
        "neutral_crowded_with_min_conf": neutral,
        "max_total_notional_pct": unrelated,
        "gate_bars": {"neutral_crowded_with_min_conf": nested},
    })
    assert result["neutral_crowded_with_min_conf"] == "1e-999"
    assert type(result["neutral_crowded_with_min_conf"]) is str
    assert type(result["max_total_notional_pct"]) is float
    assert result["max_total_notional_pct"] == 0.0
    assert result["gate_bars"]["neutral_crowded_with_min_conf"] == "-1e-324"


def test_unrelated_underflow_write_keeps_numeric_consumers(tmp_path, monkeypatch):
    from hermes_trader.agents import config_store
    from hermes_trader.agents import config as agent_config

    config_path = tmp_path / "agent.json"
    config_path.write_text('{"max_total_notional_pct":1e-999}\n')
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    cfg = config_store.read_agent_config()
    assert isinstance(cfg["max_total_notional_pct"], float)
    config_store.write_agent_config(cfg)
    after = config_store.read_agent_config()
    assert type(after["max_total_notional_pct"]) is float
    assert after["max_total_notional_pct"] == 0.0

    _stub(monkeypatch)
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    monkeypatch.setattr(agent_config, "get_config", lambda: {})
    monkeypatch.setattr(rg, "apply_seat_gate_bars", lambda config, model: config)
    result = rg.eval_all_gates(_ctx(), config=after)
    assert isinstance(result, dict)
    assert rg.equity_risk_cap(_ctx(), after["max_total_notional_pct"])["pass"] is False


def test_unrelated_abstention_underflow_stays_fail_closed_after_write(
        tmp_path, monkeypatch):
    from hermes_trader.agents import config_store

    config_path = tmp_path / "agent.json"
    config_path.write_text(
        '{"abstention_veto_gate":{"enabled":true,"shadow_mode":false,'
        '"max_confidence":1e-999,"max_blocks_per_day":0}}\n'
    )
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    ctx = _ctx(confidence=0.1)
    ctx.duelist_verdict = "PASS"
    ctx.duelist_confidence = 0.4
    cfg = config_store.read_agent_config()
    before = rg.abstention_veto_gate(ctx, cfg["abstention_veto_gate"])
    config_store.write_agent_config(cfg)
    after_cfg = config_store.read_agent_config()
    after = rg.abstention_veto_gate(ctx, after_cfg["abstention_veto_gate"])
    assert before["pass"] is False and after["pass"] is False
    assert type(after_cfg["abstention_veto_gate"]["max_confidence"]) is float


def test_camel_aliases_keep_underflow_lossless_and_fail_closed(monkeypatch):
    from hermes_trader.agents import config_store

    _stub(monkeypatch)
    monkeypatch.setattr(market_regime, "regime_divergence", lambda coin: {})
    raw = config_store.parse_json_float("1e-999")
    cfg = {"neutralCrowdedWithMinConf": raw,
           "neutral_crowded_with_shadow": False}
    before = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=rg._cfg(
            cfg, "neutral_crowded_with_min_conf", rg._CFG_ABSENT),
        neutral_crowded_with_shadow=False,
    )
    after_cfg = config_store.config_jsonable(cfg)
    after = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=rg._cfg(
            after_cfg, "neutral_crowded_with_min_conf", rg._CFG_ABSENT),
        neutral_crowded_with_shadow=False,
    )
    assert after_cfg["neutral_crowded_with_min_conf"] == "1e-999"
    assert before["pass"] is False and after["pass"] is False
    assert after["malformed"] is True

    shadow_cfg = {"neutral_crowded_with_min_conf": 0.72,
                  "neutralCrowdedWithShadow": raw}
    before_shadow = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.72,
        neutral_crowded_with_shadow=rg._cfg(
            shadow_cfg, "neutral_crowded_with_shadow", True),
    )
    after_shadow_cfg = config_store.config_jsonable(shadow_cfg)
    after_shadow = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.72,
        neutral_crowded_with_shadow=rg._cfg(
            after_shadow_cfg, "neutral_crowded_with_shadow", True),
    )
    assert after_shadow_cfg["neutral_crowded_with_shadow"] == "1e-999"
    assert before_shadow["pass"] is True and before_shadow["shadow_would_block"] is True
    assert after_shadow["pass"] is True and after_shadow["shadow_would_block"] is True


def test_cli_unrelated_unicode_numeric_coercion_is_legacy(monkeypatch):
    from hermes_trader import __main__ as cli
    from hermes_trader.agents import config_store

    written = {}
    monkeypatch.setattr(config_store, "read_agent_config", lambda: {})
    monkeypatch.setattr(config_store, "write_agent_config", lambda cfg: written.update(cfg))
    cli.cmd_config("max_total_notional_pct=１")
    assert written["max_total_notional_pct"] == 1
    assert type(written["max_total_notional_pct"]) is int


def test_dashboard_coercion_and_response_use_scoped_values(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_trader import dashboard
    from hermes_trader.agents import config_store

    written = {}
    monkeypatch.setattr(dashboard, "_require_operator", lambda request: None)
    monkeypatch.setattr(dashboard, "read_agent_config", lambda: {})
    monkeypatch.setattr(config_store, "write_agent_config", lambda cfg: written.update(cfg))
    app = FastAPI()
    dashboard.register_routes(app)
    client = TestClient(app)

    unicode_response = client.post(
        "/api/dashboard/operator/terminal",
        json={"command": "set max_total_notional_pct １"},
    )
    assert unicode_response.status_code == 200
    assert written["max_total_notional_pct"] == 1
    assert type(written["max_total_notional_pct"]) is int

    neutral_response = client.post(
        "/api/dashboard/operator/terminal",
        json={"command": "set neutral_crowded_with_min_conf 1e-999"},
    )
    assert neutral_response.status_code == 200
    assert "→ 1e-999" in neutral_response.json()["response"]
    assert "type=str" in neutral_response.json()["response"]

    unrelated_response = client.post(
        "/api/dashboard/operator/terminal",
        json={"command": "set max_total_notional_pct 1e-999"},
    )
    assert unrelated_response.status_code == 200
    assert "→ 0.0" in unrelated_response.json()["response"]
    assert "type=float" in unrelated_response.json()["response"]


def test_conflicting_neutral_aliases_fail_closed(monkeypatch):
    from hermes_trader.agents import config_store

    _stub(monkeypatch)
    cfg = {"neutral_crowded_with_min_conf": 0.0,
           "neutralCrowdedWithMinConf": 0.9}
    normalized = config_store.canonicalize_neutral_keys(cfg)
    assert normalized["neutral_crowded_with_min_conf"] == config_store._NEUTRAL_CONFLICT
    assert "neutralCrowdedWithMinConf" not in normalized
    live = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=rg._cfg(
            normalized, "neutral_crowded_with_min_conf", rg._CFG_ABSENT),
        neutral_crowded_with_shadow=False,
    )
    shadow = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=rg._cfg(
            normalized, "neutral_crowded_with_min_conf", rg._CFG_ABSENT),
        neutral_crowded_with_shadow=True,
    )
    assert live["pass"] is False and live["malformed"] is True
    assert shadow["pass"] is True and "shadow_would_block" not in shadow


def test_cli_camel_write_replaces_canonical_value(monkeypatch):
    from hermes_trader import __main__ as cli
    from hermes_trader.agents import config_store

    written = {}
    monkeypatch.setattr(config_store, "read_agent_config", lambda: {
        "neutral_crowded_with_min_conf": 0.0,
        "neutral_crowded_with_shadow": False,
    })
    monkeypatch.setattr(config_store, "write_agent_config", lambda cfg: written.update(cfg))
    cli.cmd_config("neutralCrowdedWithMinConf=0.9")
    assert written["neutral_crowded_with_min_conf"] == 0.9
    assert "neutralCrowdedWithMinConf" not in written
    assert rg._cfg(written, "neutral_crowded_with_min_conf", rg._CFG_ABSENT) == 0.9


def test_dashboard_camel_write_replaces_canonical_value(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_trader import dashboard
    from hermes_trader.agents import config_store

    written = {}
    monkeypatch.setattr(dashboard, "_require_operator", lambda request: None)
    monkeypatch.setattr(dashboard, "read_agent_config", lambda: {
        "neutral_crowded_with_min_conf": 0.0,
        "neutral_crowded_with_shadow": False,
    })
    monkeypatch.setattr(config_store, "write_agent_config", lambda cfg: written.update(cfg))
    app = FastAPI()
    dashboard.register_routes(app)
    client = TestClient(app)
    response = client.post(
        "/api/dashboard/operator/terminal",
        json={"command": "set neutralCrowdedWithMinConf 0.9"},
    )
    assert response.status_code == 200
    assert written["neutral_crowded_with_min_conf"] == 0.9
    assert "neutralCrowdedWithMinConf" not in written
    assert "config[neutral_crowded_with_min_conf]: 0.0 → 0.9" in response.json()["response"]


def test_profile_camel_aliases_override_before_merge(monkeypatch):
    from hermes_trader.agents import config_store

    monkeypatch.setattr(config_store, "read_model_profile_for_model", lambda name: {
        "gate_bars": {
            "neutralCrowdedWithMinConf": 0.9,
            "neutralCrowdedWithShadow": False,
        }
    })
    merged = config_store.apply_seat_gate_bars({
        "neutral_crowded_with_min_conf": 0.0,
        "neutral_crowded_with_shadow": True,
    }, "seat")
    assert merged["neutral_crowded_with_min_conf"] == 0.9
    assert merged["neutral_crowded_with_shadow"] is False
    assert "neutralCrowdedWithMinConf" not in merged
    assert "neutralCrowdedWithShadow" not in merged


def test_unknown_funding_armed_bar_fails_closed_and_shadow_accrues(monkeypatch):
    _stub(monkeypatch, regime="neutral", funding="NEUTRAL")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {
        "regime": "NEUTRAL", "regimes_by_class": {"crypto": "NEUTRAL"}, "assets": [],
    })
    live = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.9,
        neutral_crowded_with_shadow=False,
    )
    shadow = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.9,
        neutral_crowded_with_shadow=True,
    )
    absent = market_regime_gate(_ctx())
    zero = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.0,
        neutral_crowded_with_shadow=False,
    )
    assert live["pass"] is False and live["funding"] == "UNKNOWN"
    assert live["funding_unknown"] is True
    assert shadow["pass"] is True and shadow["shadow_would_block"] is True
    assert absent["pass"] is True and "funding_unknown" not in absent
    assert zero["pass"] is True


def test_funding_exception_armed_bar_fails_closed(monkeypatch):
    _stub(monkeypatch, regime="neutral", funding="NEUTRAL")
    def fail():
        raise RuntimeError("metadata unavailable")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", fail)
    result = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.9,
        neutral_crowded_with_shadow=False,
    )
    assert result["pass"] is False and result["funding"] == "UNKNOWN"
    assert result["funding_unknown"] is True


def test_valid_explicit_neutral_funding_does_not_block(monkeypatch):
    _stub(monkeypatch, regime="neutral", funding="NEUTRAL")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {
        "regime": "NEUTRAL", "regimes_by_class": {"crypto": "NEUTRAL"},
        "assets": [{"asset": "BTC"}],
    })
    result = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.9,
        neutral_crowded_with_shadow=False,
    )
    assert result["pass"] is True and result["funding"] == "NEUTRAL"
    assert "funding_unknown" not in result


def test_nonfinite_and_nested_neutral_values_are_json_safe():
    from hermes_trader.agents import config_store

    underflow = config_store.parse_json_float("1e-999")
    cfg = {
        "neutral_crowded_with_min_conf": float("nan"),
        "neutral_crowded_with_shadow": float("inf"),
        "gate_bars": {"neutralCrowdedWithMinConf": underflow},
        "ordinary": 1.0,
    }
    safe = config_store.config_jsonable(cfg)
    assert safe["neutral_crowded_with_min_conf"] == "nan"
    assert safe["neutral_crowded_with_shadow"] == "inf"
    assert safe["gate_bars"]["neutral_crowded_with_min_conf"] == "1e-999"
    json.dumps(safe, allow_nan=False)

    nested = config_store.config_jsonable({
        "neutral_crowded_with_min_conf": {"nested": underflow},
    })
    assert nested["neutral_crowded_with_min_conf"]["nested"] == "1e-999"


def test_equivalent_cross_type_aliases_collapse_without_losing_underflow():
    from hermes_trader.agents import config_store

    zero = config_store.canonicalize_neutral_keys({
        "neutral_crowded_with_min_conf": 0,
        "neutralCrowdedWithMinConf": 0.0,
        "neutral_crowded_with_shadow": False,
        "neutralCrowdedWithShadow": 0,
    })
    assert zero["neutral_crowded_with_min_conf"] == 0
    assert zero["neutral_crowded_with_shadow"] is False
    string_zero = config_store.canonicalize_neutral_keys({
        "neutral_crowded_with_min_conf": 0.0,
        "neutralCrowdedWithMinConf": "0",
    })
    assert string_zero["neutral_crowded_with_min_conf"] == 0.0
    underflow = config_store.parse_json_float("1e-999")
    conflict = config_store.canonicalize_neutral_keys({
        "neutral_crowded_with_min_conf": 0,
        "neutralCrowdedWithMinConf": underflow,
    })
    assert conflict["neutral_crowded_with_min_conf"] == config_store._NEUTRAL_CONFLICT


def test_equivalent_false_shadow_alias_does_not_disarm_live_bar(monkeypatch):
    from hermes_trader.agents import config_store

    _stub(monkeypatch)
    cfg = config_store.canonicalize_neutral_keys({
        "neutral_crowded_with_min_conf": 0.9,
        "neutral_crowded_with_shadow": False,
        "neutralCrowdedWithShadow": 0,
    })
    assert cfg["neutral_crowded_with_shadow"] is False
    result = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=rg._cfg(
            cfg, "neutral_crowded_with_min_conf", rg._CFG_ABSENT),
        neutral_crowded_with_shadow=rg._cfg(
            cfg, "neutral_crowded_with_shadow", True),
    )
    assert result["pass"] is False and result["via"] == "crowded_squeeze"


@pytest.mark.parametrize("payload", [
    {"regime": "UNKNOWN", "regimes_by_class": {"crypto": "UNKNOWN"}, "assets": [{}]},
    {"regime": "BOGUS", "regimes_by_class": {"crypto": "BOGUS"}, "assets": [{}]},
    {"regime": "SHORT_CROWDED", "regimes_by_class": {"crypto": 123}, "assets": [{}]},
    {"regime": "SHORT_CROWDED", "regimes_by_class": {"crypto": ["SHORT_CROWDED"]}, "assets": [{}]},
    {"regime": 123, "regimes_by_class": {"crypto": "NEUTRAL"}, "assets": [{}]},
])
def test_invalid_funding_payload_armed_bar_blocks_but_absent_passes(
        monkeypatch, payload):
    _stub(monkeypatch, regime="neutral", funding="NEUTRAL")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: payload)
    armed = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.9,
        neutral_crowded_with_shadow=False,
    )
    absent = market_regime_gate(_ctx())
    assert armed["pass"] is False and armed["funding"] == "UNKNOWN"
    assert armed["funding_unknown"] is True
    assert absent["pass"] is True


def test_zero_neutral_bar_preserves_legacy_aligned_block(monkeypatch):
    _stub(monkeypatch, regime="down", funding="SHORT_CROWDED")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {
        "regime": "SHORT_CROWDED",
        "regimes_by_class": {"crypto": "SHORT_CROWDED"}, "assets": [],
    })
    result = market_regime_gate(
        _ctx(), crowded_with_min_conf=0.9,
        neutral_crowded_with_min_conf=0.0,
        neutral_crowded_with_shadow=False,
    )
    assert result["pass"] is False and result["via"] == "crowded_squeeze"
    assert result["funding"] == "SHORT_CROWDED"
    assert result["with_crowd"] is True


def test_zero_neutral_bar_preserves_legacy_counter_block(monkeypatch):
    _stub(monkeypatch, regime="neutral", funding="SHORT_CROWDED")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {
        "regime": "SHORT_CROWDED",
        "regimes_by_class": {"crypto": "SHORT_CROWDED"}, "assets": [],
    })
    result = market_regime_gate(
        _ctx(trade_side="long"), neutral_crowded_with_min_conf=0.0,
        neutral_crowded_with_shadow=False,
    )
    assert result["pass"] is False and result["via"] == "blocked"
    assert result["funding"] == "SHORT_CROWDED"
    assert result["against_funding"] is True


@pytest.mark.parametrize("assets", [
    None, [], [None], [123], [[]], [{}], [{"asset": None}],
    "x", {}, 0, False,
])
def test_malformed_assets_armed_bar_blocks_but_absent_passes(monkeypatch, assets):
    _stub(monkeypatch, regime="neutral", funding="NEUTRAL")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {
        "regime": "NEUTRAL", "regimes_by_class": {"crypto": "NEUTRAL"},
        "assets": assets,
    })
    armed = market_regime_gate(
        _ctx(), neutral_crowded_with_min_conf=0.9,
        neutral_crowded_with_shadow=False,
    )
    absent = market_regime_gate(_ctx())
    assert armed["pass"] is False and armed["funding"] == "UNKNOWN"
    assert armed["funding_unknown"] is True
    assert absent["pass"] is True and absent["funding"] == "NEUTRAL"
    assert "funding_unknown" not in absent


@pytest.mark.parametrize("value", [None, "", 0, False, [], {}])
def test_absent_knob_preserves_falsy_funding_metadata(monkeypatch, value):
    _stub(monkeypatch, regime="neutral", funding="NEUTRAL")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {
        "regime": value, "regimes_by_class": {"crypto": value},
    })
    result = market_regime_gate(_ctx())
    assert result["pass"] is True and result["funding"] == value
    assert "funding_unknown" not in result


def test_malformed_present_funding_fields_armed_bar_blocks(monkeypatch):
    _stub(monkeypatch, regime="neutral", funding="NEUTRAL")
    payloads = [
        {"regime": "NEUTRAL", "regimes_by_class": None},
        {"regime": "NEUTRAL", "regimes_by_class": []},
        {"regime": "NEUTRAL", "regimes_by_class": {"crypto": None}},
        {"regime": None, "regimes_by_class": {"crypto": "NEUTRAL"}},
        {"regime": "BOGUS", "regimes_by_class": {"crypto": "NEUTRAL"}},
    ]
    for payload in payloads:
        monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: payload)
        result = market_regime_gate(
            _ctx(), neutral_crowded_with_min_conf=0.9,
            neutral_crowded_with_shadow=False,
        )
        assert result["pass"] is False and result["funding"] == "UNKNOWN"


def test_nonfinite_shadow_warns_and_defaults_to_shadow(monkeypatch, caplog):
    _stub(monkeypatch, regime="neutral", funding="SHORT_CROWDED")
    monkeypatch.setattr(hyperfeed, "market_get_funding_regime", lambda: {
        "regime": "SHORT_CROWDED", "regimes_by_class": {"crypto": "SHORT_CROWDED"},
        "assets": [{"asset": "BTC"}],
    })
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        result = market_regime_gate(
            _ctx(), neutral_crowded_with_min_conf=0.9,
            neutral_crowded_with_shadow=float("nan"),
        )
    assert result["pass"] is True and result["shadow_would_block"] is True
    assert any("neutral_crowded_with_shadow" in record.getMessage()
               and "malformed" in record.getMessage()
               for record in caplog.records)


@pytest.mark.parametrize("raw", [
    None, "junk", float("nan"), float("inf"), True, -0.1,
    "-1e-999", "-1e-324", "1e-999",
    "1e-9999999999999999999", "-1e-9999999999999999999",
    JsonUnderflowFloat("1e-999"),
])
def test_strict_snapshot_rejects_malformed_neutral_bar(raw):
    with pytest.raises(SnapshotOnlyMarketError):
        rg._normalize_strict_nested_confidence_config(
            {"neutral_crowded_with_min_conf": raw})


@pytest.mark.parametrize("raw,expected", [
    (0.72, 0.72), ("0.72", 0.72), (0.0, 0.0), ("0e-999", 0.0),
])
def test_strict_snapshot_normalizes_neutral_bar(raw, expected):
    normalized = rg._normalize_strict_nested_confidence_config(
        {"neutral_crowded_with_min_conf": raw})
    assert normalized["neutral_crowded_with_min_conf"] == expected


def test_strict_snapshot_canonicalizes_neutral_aliases():
    normalized = rg._normalize_strict_nested_confidence_config({
        "neutralCrowdedWithMinConf": "0.72",
        "neutralCrowdedWithShadow": False,
    })
    assert normalized == {
        "neutral_crowded_with_min_conf": 0.72,
        "neutral_crowded_with_shadow": False,
    }


@pytest.mark.parametrize("config", [
    {"neutral_crowded_with_min_conf": 0.5,
     "neutralCrowdedWithMinConf": 0.72},
    {"neutral_crowded_with_shadow": False,
     "neutralCrowdedWithShadow": True},
])
def test_strict_snapshot_rejects_neutral_alias_conflicts(config):
    with pytest.raises(SnapshotOnlyMarketError, match="alias conflict"):
        rg._normalize_strict_nested_confidence_config(config)


@pytest.mark.parametrize("raw", [
    None, "not-a-bool", 0, 1, float("nan"), JsonUnderflowFloat("1e-999"),
])
def test_strict_snapshot_rejects_malformed_neutral_shadow(raw):
    with pytest.raises(SnapshotOnlyMarketError):
        rg._normalize_strict_nested_confidence_config({
            "neutral_crowded_with_min_conf": 0.72,
            "neutral_crowded_with_shadow": raw,
        })


def test_strict_snapshot_neutral_absence_stays_absent():
    assert rg._normalize_strict_nested_confidence_config({}) == {}


@pytest.mark.parametrize("config,key", [
    ({"neutral_crowded_with_min_conf": None},
     "neutral_crowded_with_min_conf"),
    ({"neutral_crowded_with_min_conf": 0.72,
      "neutral_crowded_with_shadow": "not-a-bool"},
     "neutral_crowded_with_shadow"),
])
def test_strict_eval_rejects_neutral_config_before_gate(monkeypatch, config, key):
    ctx = _ctx()
    ctx.require_config_snapshot = True
    ctx.decision_profile_snapshot = {
        "config": config,
        "primary_profile": {}, "duelist_profile": {},
        "confidence_floor": 0.8,
    }
    ctx.decision_signal_snapshot = {}

    def preflight_reached(*args, **kwargs):
        raise AssertionError("preflight reached before strict neutral validation")

    monkeypatch.setattr(rg, "_preflight_snapshot_market", preflight_reached)
    with pytest.raises(SnapshotOnlyMarketError, match=key):
        rg.eval_all_gates(ctx, config={})


@pytest.mark.parametrize("raw,key", [
    ({"neutral_crowded_with_shadow": True,
      "neutralCrowdedWithShadow": None}, "neutralCrowdedWithShadow"),
    ({"neutral_crowded_with_shadow": False,
      "neutralCrowdedWithShadow": 0}, "neutralCrowdedWithShadow"),
    ({"neutral_crowded_with_min_conf": 0.72,
      "neutralCrowdedWithMinConf": " 0.72 "}, "neutralCrowdedWithMinConf"),
])
def test_strict_eval_rejects_raw_neutral_aliases_before_canonicalization(
        tmp_path, monkeypatch, raw, key):
    from hermes_trader.agents import config_store

    config_path = tmp_path / "agent.json"
    config_path.write_text(json.dumps(raw))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(config_path))
    loaded = config_store.read_agent_config()
    # The public mapping retains the legacy canonicalization result; raw values
    # are metadata, not extra keys or a change to ordinary consumers.
    assert dict(loaded) == config_store.canonicalize_neutral_keys(raw)

    ctx = _ctx()
    ctx.require_config_snapshot = True
    ctx.decision_profile_snapshot = {
        "config": loaded,
        "primary_profile": {}, "duelist_profile": {},
        "confidence_floor": 0.8,
    }
    ctx.decision_signal_snapshot = {}

    def preflight_reached(*args, **kwargs):
        raise AssertionError("preflight reached before raw alias validation")

    monkeypatch.setattr(rg, "_preflight_snapshot_market", preflight_reached)
    with pytest.raises(SnapshotOnlyMarketError, match=key):
        rg.eval_all_gates(ctx, config={})


@pytest.mark.parametrize("flatten_snapshot,flatten_local", [
    (True, False),
    (False, True),
])
def test_strict_eval_rejects_flattened_provenance_required_snapshot(
        monkeypatch, flatten_snapshot, flatten_local):
    from hermes_trader.agents import config_store

    raw = config_store._wrap_raw_neutral({
        "neutral_crowded_with_shadow": False,
    })
    snapshot_config = dict(raw) if flatten_snapshot else raw
    local_config = dict(raw) if flatten_local else {}
    ctx = _ctx()
    ctx.require_config_snapshot = True
    ctx.decision_profile_snapshot = {
        "config": snapshot_config,
        "primary_profile": {}, "duelist_profile": {},
        "confidence_floor": 0.8,
        "_raw_neutral_provenance_required": True,
    }
    ctx.decision_signal_snapshot = {}

    def preflight_reached(*args, **kwargs):
        raise AssertionError("preflight reached without provenance validation")

    monkeypatch.setattr(rg, "_preflight_snapshot_market", preflight_reached)
    with pytest.raises(SnapshotOnlyMarketError, match="provenance"):
        rg.eval_all_gates(ctx, config=local_config)


def test_strict_eval_rejects_divergent_local_raw_neutral(monkeypatch):
    from hermes_trader.agents import config_store

    snapshot_config = config_store._wrap_raw_neutral({
        "neutral_crowded_with_shadow": False,
    })
    local_config = config_store._wrap_raw_neutral({
        "neutral_crowded_with_shadow": True,
        "neutralCrowdedWithShadow": None,
    })
    ctx = _ctx()
    ctx.require_config_snapshot = True
    ctx.decision_profile_snapshot = {
        "config": snapshot_config,
        "primary_profile": {}, "duelist_profile": {},
        "confidence_floor": 0.8,
        "_raw_neutral_provenance_required": True,
    }
    ctx.decision_signal_snapshot = {}

    def preflight_reached(*args, **kwargs):
        raise AssertionError("preflight reached before local raw validation")

    monkeypatch.setattr(rg, "_preflight_snapshot_market", preflight_reached)
    with pytest.raises(SnapshotOnlyMarketError, match="neutralCrowdedWithShadow"):
        rg.eval_all_gates(ctx, config=local_config)


def test_raw_neutral_merge_uses_winning_inline_values(monkeypatch):
    from hermes_trader.agents import config_store

    profile = config_store._wrap_raw_neutral({
        "gate_bars": {"neutralCrowdedWithShadow": None},
    })
    monkeypatch.setattr(config_store, "read_model_profile", lambda name: profile)
    valid_inline = config_store._wrap_raw_neutral({
        "model_profile": "seat",
        "gate_bars": {"neutralCrowdedWithShadow": True},
    })
    resolved = config_store.resolve_model_slot(valid_inline)
    rg._validate_raw_neutral_provenance(resolved)
    rg._require_raw_neutral_provenance(resolved)
    assert resolved["gate_bars"]["neutralCrowdedWithShadow"] is True
    assert resolved["gate_bars"]._raw_neutral == {
        "neutralCrowdedWithShadow": True,
    }

    removed_inline = config_store._wrap_raw_neutral({
        "model_profile": "seat", "gate_bars": {},
    })
    resolved = config_store.resolve_model_slot(removed_inline)
    rg._validate_raw_neutral_provenance(resolved)
    rg._require_raw_neutral_provenance(resolved)
    assert resolved["gate_bars"] == {}

    for key in ("neutral_crowded_with_shadow", "neutralCrowdedWithShadow"):
        top_profile = config_store._wrap_raw_neutral({key: None})
        monkeypatch.setattr(
            config_store, "read_model_profile", lambda name, p=top_profile: p)
        top_inline = config_store._wrap_raw_neutral({
            "model_profile": "seat", key: True,
        })
        resolved = config_store.resolve_model_slot(top_inline)
        rg._validate_raw_neutral_provenance(resolved)
        rg._require_raw_neutral_provenance(resolved)
        assert resolved[key] is True
        assert resolved._raw_neutral[key] is True


def test_cross_alias_overlay_uses_only_winning_source(monkeypatch):
    from hermes_trader.agents import config_store
    from hermes_trader.agents import risk_gates

    profile = config_store._wrap_raw_neutral({
        "neutral_crowded_with_shadow": None,
    })
    monkeypatch.setattr(config_store, "read_model_profile", lambda name: profile)
    inline = config_store._wrap_raw_neutral({
        "model_profile": "seat",
        "neutralCrowdedWithShadow": True,
    })
    resolved = config_store.resolve_model_slot(inline)

    assert resolved["neutralCrowdedWithShadow"] is True
    assert "neutral_crowded_with_shadow" not in resolved
    assert resolved._raw_neutral == {"neutralCrowdedWithShadow": True}
    risk_gates._validate_raw_neutral_provenance(resolved)
    risk_gates._require_raw_neutral_provenance(resolved)


def test_direct_profile_bar_removes_shadowed_nested_alias(monkeypatch):
    from hermes_trader.agents import config_store
    from hermes_trader.agents import risk_gates

    profile = config_store._wrap_raw_neutral({
        "gate_bars": {"neutralCrowdedWithShadow": True},
    })
    monkeypatch.setattr(
        config_store, "read_model_profile_for_model", lambda name: profile)
    config = config_store._wrap_raw_neutral({
        "gate_bars": {"neutral_crowded_with_shadow": None},
    })
    merged = config_store.apply_seat_gate_bars(config, "seat")

    assert merged["neutral_crowded_with_shadow"] is True
    assert merged["gate_bars"] == {}
    assert merged["gate_bars"]._raw_neutral == {}
    risk_gates._validate_raw_neutral_provenance(merged)
    risk_gates._require_raw_neutral_provenance(merged)
