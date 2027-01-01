"""Tests for the decision-voice observer (Clef-family /v1/systemone shadow).

Covers: dormancy gating (no model / no endpoint / disabled), the state and
question builders (close_now only when held, state bound), the answers ->
verdict mapping (all five verdict routes, confidence from the score scale),
the call contract (never raises, no row on failure), and the research()
integration (row written, analysis field, session event, prompt_log record).
No network: the endpoint is monkeypatched like the duel-store tests.
"""

import json

import pytest

from hermes_trader.agents import decision_voice as dv
from hermes_trader.agents import research
from hermes_trader.models.types import Candle


# ── helpers ────────────────────────────────────────────────────────────────

def _candles(n: int = 40) -> list:
    base = 100.0
    return [
        Candle(t=1_700_000_000_000 + i * 3_600_000, o=base, h=base + 1,
               l=base - 1, c=base + (i % 5) * 0.2, v=1000)
        for i in range(n)
    ]


def _perception(**over):
    p = {
        "id": "pid-dv-1", "coin": "BTC", "mid": 50_000.0,
        "composite_score": 62.0, "daily_move_pct": 3.1,
        "triggers": [
            {"name": "momentumBurst", "fired": True, "reason": "vol surge"},
            {"name": "dailyMover", "fired": False, "reason": ""},
        ],
    }
    p.update(over)
    return p


def _tf(bull: bool = True):
    return {
        "ema8": 101.0 if bull else 99.0,
        "ema21": 100.0,
        "rsi14": 61.0 if bull else 39.0,
        "atr14": 1.2, "adx14": 25.0,
        "last_close": 100.8, "last_time": 1_700_000_000_000,
    }


def _answers(direction_probs, conviction_probs, trap=0.1, news=0.0, close=None):
    a = {
        "direction": {"type": "choice", "probabilities": direction_probs,
                      "choice": max(direction_probs, key=direction_probs.get),
                      "confidence": 0.7},
        "conviction": {"type": "score", "probabilities": conviction_probs,
                       "score": 2.0, "confidence": 0.6, "legend": []},
        "trap": {"type": "noul", "noul": trap},
        "news_negative": {"type": "noul", "noul": news},
    }
    if close is not None:
        a["close_now"] = {"type": "noul", "noul": close}
    return a


@pytest.fixture(autouse=True)
def _isolated_dv_file(tmp_path, monkeypatch):
    p = tmp_path / "dv.jsonl"
    monkeypatch.setenv("HERMES_DV_FILE", str(p))
    # Fresh agent-config per test: the config FILE persists across tests in
    # the conftest tmp dir, so a model written by one test would otherwise
    # leak into the next (dormancy assertions are order-dependent without
    # this).
    import hermes_trader.agents.config_store as cs
    from pathlib import Path
    Path(cs.CONFIG_PATH).unlink(missing_ok=True)
    yield p


@pytest.fixture
def _dv_on(monkeypatch, tmp_path):
    """Enable the decision voice against a fake endpoint (config slot + env).
    Owns the agent-config file for one test (CONFIG_PATH-direct pattern, with
    backup/restore like test_duel_store's agent_cfg fixture)."""
    import hermes_trader.agents.config_store as cs
    from pathlib import Path
    cfg_path = Path(cs.CONFIG_PATH)
    had = cfg_path.exists()
    backup = cfg_path.read_text() if had else None
    with open(cfg_path, "w") as f:
        json.dump({"mode": "SHADOW", "llm": {"decision_voice": {"model": "clef-flash"}}}, f)
    monkeypatch.setenv("LLM_DV_BASE_URL", "http://dv.test:8080")
    monkeypatch.delenv("LLM_DV_API_KEY", raising=False)
    yield
    if backup is None:
        cfg_path.unlink(missing_ok=True)
    else:
        cfg_path.write_text(backup)


# ── dormancy gating ────────────────────────────────────────────────────────

def test_dormant_with_no_config(monkeypatch):
    monkeypatch.delenv("LLM_DV_BASE_URL", raising=False)
    assert dv._dv_config() is None
    assert not dv.dv_enabled()


def test_dormant_model_without_endpoint(monkeypatch):
    import hermes_trader.agents.config_store as cs
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "SHADOW", "llm": {"decision_voice": {"model": "clef-flash"}}}, f)
    monkeypatch.delenv("LLM_DV_BASE_URL", raising=False)
    assert dv._dv_config() is None


def test_dormant_endpoint_without_model(monkeypatch):
    monkeypatch.setenv("LLM_DV_BASE_URL", "http://dv.test:8080")
    assert dv._dv_config() is None


def test_explicit_disable_flag(monkeypatch):
    import hermes_trader.agents.config_store as cs
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "SHADOW",
                   "llm": {"decision_voice": {"model": "clef-flash", "enabled": False}}}, f)
    monkeypatch.setenv("LLM_DV_BASE_URL", "http://dv.test:8080")
    assert dv._dv_config() is None


def test_config_resolves_with_both(monkeypatch):
    import hermes_trader.agents.config_store as cs
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "LIVE",
                   "llm": {"decision_voice": {"model": "clef-flash", "timeout_s": 5}}}, f)
    monkeypatch.setenv("LLM_DV_BASE_URL", "http://192.168.1.16:8080/")
    cfg = dv._dv_config()
    assert cfg is not None
    assert cfg["model"] == "clef-flash"
    assert cfg["base_url"] == "http://192.168.1.16:8080/"
    assert cfg["timeout_s"] == 5.0


# ── state + schema builders ────────────────────────────────────────────────

def test_close_question_only_when_held():
    assert "close_now" not in dv.build_questions(held=False)
    assert "close_now" in dv.build_questions(held=True)
    # every question is one of the three llama.cpp decision types
    for q in dv.build_questions(held=True).values():
        assert q["type"] in ("choice", "score", "noul")


# ── B.45: news field + question ride ONLY a live feed ──────────────────────

def test_news_question_only_when_live():
    assert "news_negative" not in dv.build_questions(held=False)
    assert "news_negative" not in dv.build_questions(held=True, news_live=False)
    assert "news_negative" in dv.build_questions(held=False, news_live=True)


def test_news_field_dropped_when_feed_dead():
    for dead in ("no news", "", "  NO NEWS ", "none"):
        st = dv.build_state("BTC", _perception(), _tf(), _tf(), _tf(),
                            "0.0100%/hr", dead, [], win_rate=0.5, n_closes=3)
        assert "news_recent" not in st, dead
    st = dv.build_state("BTC", _perception(), _tf(), _tf(), _tf(),
                        "0.0100%/hr", "exchange halts BTC withdrawals", [],
                        win_rate=0.5, n_closes=3)
    assert st["news_recent"] == "exchange halts BTC withdrawals"


def test_news_live_helper():
    assert dv._news_live("some headline") is True
    assert dv._news_live("no news") is False
    assert dv._news_live("No News") is False
    assert dv._news_live("") is False
    assert dv._news_live(None) is False


def test_meta_fields_dropped_from_state():
    # B.45 per-field gauntlet: both meta fields price net-negative for the
    # decision seat — composite_score strip +1.67%, track_record add −11.96%.
    st = dv.build_state("BTC", _perception(), _tf(), _tf(), _tf(),
                        "0.0100%/hr", "no news", [], win_rate=0.63, n_closes=650)
    assert "composite_score" not in st
    assert "track_record" not in st
    # the rest of the schema is untouched
    assert st["mid"] == 50_000.0 and st["daily_move_pct"] == 3.1
    assert "tf_1h" in st and "triggers_fired" in st


def test_state_shape_and_held_block():
    st = dv.build_state(
        "BTC", _perception(), _tf(), _tf(), _tf(bull=False), "0.0100%/hr",
        "headline here", [{"coin": "BTC", "side": "long", "size_usd": 33.0,
                           "entry_px": 48_000.0, "unrealized_pnl_usd": -1.32}],
        win_rate=0.55, n_closes=20,
    )
    assert st["coin"] == "BTC" and st["mid"] == 50_000.0
    assert st["triggers_fired"] == ["momentumBurst"]
    assert st["tf_1h"]["ema8_above_ema21"] is True
    assert st["tf_1d"]["ema8_above_ema21"] is False
    assert st["held_position"]["side"] == "long"
    # B.39 close-voice audit fix: entry + PnL ride the state (signed for side)
    assert st["held_position"]["entry_px"] == 48_000.0
    assert st["held_position"]["unrealized_pnl_usd"] == -1.32
    assert st["held_position"]["pnl_pct_vs_entry"] == 4.17  # (50000-48000)/48000
    # JSON-serialisable (the systemone body is JSON)
    json.dumps(st)


def test_state_fade_names_stripped_fields_carried():
    """B.44: side-less fade names are danger-tokens for the decision model —
    they come OUT of triggers_fired and side-aware fields go IN."""
    p = _perception(triggers=[
        {"name": "momentumBurst", "fired": True, "reason": "vol surge"},
        {"name": "mfiExtreme", "fired": True, "reason": "long — MFI 12 <= 20 oversold",
         "side": "long", "kind": "oversold", "mfi_value": 12, "threshold": 20},
        {"name": "rsiDivergence", "fired": True, "reason": "short — bearish RSI divergence",
         "side": "short", "flavour": "bearish", "extreme_pct": 1.8},
    ])
    st = dv.build_state("BTC", p, _tf(), _tf(), _tf(), "0.0100%/hr", "n", [],
                        win_rate=0.5, n_closes=10)
    assert st["triggers_fired"] == ["momentumBurst"]
    assert st["mfi_extreme"] == {
        "signal": "mfi_oversold", "trade_side": "long",
        "expected_move": "price_reverts_from_volume_exhaustion",
        "mfi_value": 12, "threshold": 20,
    }
    assert st["rsi_divergence"] == {
        "signal": "rsi_divergence_bearish", "trade_side": "short",
        "expected_move": "momentum_reversal_from_divergence",
        "price_extreme_pct": 1.8,
    }
    json.dumps(st)


def test_state_fade_name_stripped_even_without_structured_keys():
    """Strip is unconditional (strip-only arm measured +40.5%): a fade name
    never rides triggers_fired even if its payload lacks the new keys."""
    p = _perception(triggers=[
        {"name": "mfiExtreme", "fired": True, "reason": "long — MFI 12 <= 20 oversold"},
    ])
    st = dv.build_state("BTC", p, _tf(), _tf(), _tf(), "0.0100%/hr", "n", [],
                        win_rate=0.5, n_closes=10)
    assert st["triggers_fired"] == []
    assert "mfi_extreme" not in st


def test_state_fade_shape_names_for_models_that_read_them_directionally():
    """fade_shape='names' (decision2 profile, fade_fields=false): the names
    STAY in triggers_fired and no side-aware fields are emitted — the B.44
    fields price −46.2% on decision2 (WATCHLIST B.44/B.45 re-run), so the
    shape is a per-model profile knob, not a global constant."""
    p = _perception(triggers=[
        {"name": "momentumBurst", "fired": True, "reason": "vol surge"},
        {"name": "mfiExtreme", "fired": True, "reason": "long — MFI 12 <= 20 oversold",
         "side": "long", "kind": "oversold", "mfi_value": 12, "threshold": 20},
        {"name": "rsiDivergence", "fired": True, "reason": "short — bearish",
         "side": "short", "flavour": "bearish", "extreme_pct": 1.8},
    ])
    st = dv.build_state("BTC", p, _tf(), _tf(), _tf(), "0.0100%/hr", "n", [],
                        win_rate=0.5, n_closes=10, fade_shape="names")
    assert st["triggers_fired"] == ["momentumBurst", "mfiExtreme", "rsiDivergence"]
    assert "mfi_extreme" not in st and "rsi_divergence" not in st
    json.dumps(st)


def test_state_composite_score_is_a_per_model_knob():
    """composite_score is MODEL-DEPENDENT (B.45 re-run): harmful on nano
    (strip +1.67%), +12.04% on decision2 (scoreadd, 908 calls) — so it rides
    the state only when the profile turns emit_composite_score on."""
    st_off = dv.build_state("BTC", _perception(), _tf(), _tf(), _tf(),
                            "0.0100%/hr", "n", [], win_rate=0.5, n_closes=10)
    assert "composite_score" not in st_off  # default = nano shape, field absent
    st_on = dv.build_state("BTC", _perception(), _tf(), _tf(), _tf(),
                           "0.0100%/hr", "n", [], win_rate=0.5, n_closes=10,
                           emit_composite_score=True)
    assert st_on["composite_score"] == 62.0  # decision2 profile shape


def test_state_vwap_fields_knob():
    """vwapDeviation numeric fields (B.46): the NAME always rides
    triggers_fired on the seat path; the numeric vwap_deviation block is a
    per-model profile knob (vw-full arm shape), default off."""
    vw_hit = {"name": "vwapDeviation", "fired": True,
              "reason": "long — vwap fade: px -2.3σ from VWAP 741.4 anchored at swing high 9 bars ago",
              "score": 0, "side": "long", "shape": "fade", "z": -2.31, "age": 9}
    p = _perception(triggers=[vw_hit])
    st_off = dv.build_state("BTC", p, _tf(), _tf(), _tf(), "0.0100%/hr", "n", [],
                            win_rate=0.5, n_closes=10)
    assert "vwap_deviation" not in st_off
    assert st_off["triggers_fired"] == ["vwapDeviation"]  # name always flows
    st_on = dv.build_state("BTC", p, _tf(), _tf(), _tf(), "0.0100%/hr", "n", [],
                           win_rate=0.5, n_closes=10, vwap_fields=True)
    assert st_on["vwap_deviation"] == {
        "shape": "fade", "suggested_side": "long",
        "z_sigma": -2.31, "anchor_age_bars": 9,
    }
    json.dumps(st_on)


def test_state_held_pnl_signed_for_short():
    # short at mid ABOVE entry = losing: pnl_pct must be negative
    st = dv.build_state(
        "BTC", _perception(), _tf(), _tf(), _tf(), "N/A", "no news",
        [{"coin": "BTC", "side": "short", "size_usd": 33.0,
          "entry_px": 48_000.0, "unrealized_pnl_usd": -2.5}],
        win_rate=0.5, n_closes=3,
    )
    assert st["held_position"]["pnl_pct_vs_entry"] == -4.17
    assert st["held_position"]["unrealized_pnl_usd"] == -2.5


def test_state_held_without_entry_keys_still_works():
    # defensive: an open_positions row missing the new keys (older callers /
    # partial fetch) must not break the state build
    st = dv.build_state(
        "BTC", _perception(), _tf(), _tf(), _tf(), "N/A", "no news",
        [{"coin": "BTC", "side": "long", "size_usd": 33.0}],
        win_rate=0.5, n_closes=3,
    )
    assert st["held_position"]["side"] == "long"
    assert "entry_px" not in st["held_position"]
    assert "pnl_pct_vs_entry" not in st["held_position"]


def test_state_not_polluted_by_other_positions():
    st = dv.build_state(
        "BTC", _perception(), _tf(), _tf(), _tf(), "N/A", "no news",
        [{"coin": "ETH", "side": "short", "size_usd": 40.0}],
        win_rate=0.5, n_closes=3,
    )
    assert "held_position" not in st


def test_state_bounded_under_max_chars():
    st = dv.build_state(
        "BTC", _perception(), _tf(), _tf(), _tf(), "N/A", "x" * 5000,
        [], win_rate=0.5, n_closes=3, max_state_chars=2000,
    )
    assert len(json.dumps(st)) <= 2000 + 1600  # news clipped to budget/4


# ── answers -> verdict mapping ─────────────────────────────────────────────

def test_verdict_long_from_direction():
    p = dv.verdict_from_answers(
        _answers({"long": 0.6, "short": 0.1, "none": 0.3},
                 {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2}),
        "BTC", _perception(),
    )
    assert p["verdict"] == "LONG" and p["side"] == "long"
    assert p["confidence"] > 0.5


def test_verdict_short():
    p = dv.verdict_from_answers(
        _answers({"long": 0.1, "short": 0.7, "none": 0.2},
                 {0: 0.1, 1: 0.1, 2: 0.3, 3: 0.4, 4: 0.1}),
        "BTC", _perception(),
    )
    assert p["verdict"] == "SHORT" and p["side"] == "short"


def test_verdict_pass_vs_veto_on_trap():
    conv = {0: 0.5, 1: 0.3, 2: 0.2, 3: 0.0, 4: 0.0}
    none_probs = {"long": 0.1, "short": 0.1, "none": 0.8}
    p_pass = dv.verdict_from_answers(_answers(none_probs, conv, trap=0.2), "BTC", _perception())
    p_veto = dv.verdict_from_answers(_answers(none_probs, conv, trap=0.8), "BTC", _perception())
    assert p_pass["verdict"] == "PASS"
    assert p_veto["verdict"] == "VETO"


def test_verdict_close_only_via_close_question():
    # not asked -> never CLOSE, even with a huge trap
    p = dv.verdict_from_answers(
        _answers({"long": 0.1, "short": 0.1, "none": 0.8}, {0: 1.0}, trap=0.9),
        "BTC", _perception(),
    )
    assert p["verdict"] != "CLOSE"
    # asked (held) and true -> CLOSE
    p2 = dv.verdict_from_answers(
        _answers({"long": 0.1, "short": 0.1, "none": 0.8}, {0: 1.0}, close=0.7),
        "BTC", _perception(),
    )
    assert p2["verdict"] == "CLOSE"


def test_news_risk_negative_flag():
    p = dv.verdict_from_answers(
        _answers({"long": 0.6, "short": 0.2, "none": 0.2}, {2: 1.0}, news=0.8),
        "BTC", _perception(),
    )
    assert p["news_risk"] == "negative"


def test_confidence_clamped_and_reasoning_present():
    p = dv.verdict_from_answers(
        _answers({"long": 1.0, "short": 0.0, "none": 0.0}, {4: 1.0}),
        "BTC", _perception(),
    )
    assert 0.0 <= p["confidence"] <= 1.0
    assert "dir L" in p["reasoning"]


def test_malformed_answers_degrade_to_pass():
    p = dv.verdict_from_answers({"direction": {}}, "BTC", _perception())
    assert p["verdict"] == "PASS"
    assert p["confidence"] == 0.0
    assert not p["ai_down"]


# ── the call contract ──────────────────────────────────────────────────────

def test_call_never_raises_on_dead_endpoint(monkeypatch):
    answers, wall_ms, server_ms = dv.call_systemone(
        "http://127.0.0.1:1", "", "clef-flash", {"coin": "BTC"}, {}, timeout_s=1.0,
    )
    assert answers is None
    assert wall_ms >= 0


def test_record_dv_appends_jsonl(_isolated_dv_file):
    dv.record_dv({"coin": "BTC", "dv_verdict": "PASS"})
    dv.record_dv({"coin": "ETH", "dv_verdict": "LONG"})
    rows = [json.loads(l) for l in _isolated_dv_file.read_text().splitlines()]
    assert len(rows) == 2 and all("ts" in r for r in rows)


# ── research() integration ─────────────────────────────────────────────────

def _patch_research_deps(monkeypatch, verdict_json):
    """Standard research() dep patching (mirrors test_duel_store): candles,
    funding, news, account state, the LLM call."""
    monkeypatch.setattr(research, "fetch_hl_candles", lambda *a, **k: _candles())
    monkeypatch.setattr(research, "_fetch_funding_rate", lambda c: "0.01%/hr")
    monkeypatch.setattr(research, "_fetch_news", lambda c: "no news")
    monkeypatch.setattr(research, "resolve_user_address", lambda: None)
    monkeypatch.setattr(research, "_call_ai", lambda sp, um: (verdict_json, None))
    monkeypatch.setattr(research, "build_prior_call_block", lambda *a, **k: "")
    monkeypatch.setattr(research, "build_rvol_block", lambda c: "")










# ── observer conf calibration scalar (conf_multiplier, B.46 2026-10-16) ──

def test_observer_conf_multiplier_defaults_to_one(monkeypatch):
    import hermes_trader.agents.config_store as cs
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "SHADOW",
                   "llm": {"decision_voice": {"model": "clef-flash"}}}, f)
    monkeypatch.setenv("LLM_DV_BASE_URL", "http://dv.test:8080")
    cfg = dv._dv_config()
    assert cfg is not None and cfg["conf_multiplier"] == 1.0
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "SHADOW",
                   "llm": {"decision_voice": {"model": "d3-flash",
                                              "conf_multiplier": 1.4}}}, f)
    cfg = dv._dv_config()
    assert cfg is not None and cfg["conf_multiplier"] == 1.4


def test_observer_conf_multiplier_scales_dv_confidence(_dv_on, monkeypatch):
    import hermes_trader.agents.config_store as cs
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "SHADOW",
                   "llm": {"decision_voice": {"model": "d3-flash",
                                              "conf_multiplier": 1.4}}}, f)
    monkeypatch.setenv("LLM_DV_BASE_URL", "http://dv.test:8080")
    # conv exp level 3.0 / (5-1) -> raw conf 0.75 -> 0.75*1.4 -> clamp 1.0
    answers = _answers({"long": 0.8, "short": 0.05, "none": 0.15},
                       {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2})
    monkeypatch.setattr(dv, "call_systemone", lambda *a, **k: (answers, 42, 30))
    row = dv.decision_voice_verdict(
        "BTC", _perception(), _tf(), _tf(), _tf(), "", "", [], 0.5, 0,
        primary_verdict="PASS", primary_confidence=0.0)
    assert row is not None
    assert row["dv_confidence"] == 1.0
    assert "conv0.75" in row["dv_reasoning"]   # raw conv kept for audit


# ── [setup-shadow] setup-tag accrual (t_daf39dec) ──────────────────────────

def _tfk(ema8=101.0, ema21=100.0, adx14=25.0):
    """bare tf dict for the tag helper (only ema8/ema21/adx14 are read)."""
    return {"ema8": ema8, "ema21": ema21, "adx14": adx14}


def test_setup_tag_line_silent_when_no_tag_fires():
    line = dv._setup_tag_line(
        "BTC", {"chg3_pct": 0.2, "daily_move_pct": 0.5, "triggers": []},
        _tfk(ema8=99.0), _tfk(ema8=99.0), _tfk(ema8=99.0))
    assert line is None


def test_setup_tag_line_all_four_classes():
    # 1h up / 4h down / 1d up, adx 25, chg3 +1.4, 24h +3.1, rc fired
    p = {"chg3_pct": 1.4, "daily_move_pct": 3.1,
         "triggers": [{"name": "rangeCompression", "fired": True}]}
    line = dv._setup_tag_line("BTC", p, _tfk(), _tfk(ema8=99.0), _tfk())
    assert line is not None and "tags=S1,S3,S6,S7" in line
    assert "chg3=+1.40" in line and "chg24=+3.10" in line and "adx1d=25.0" in line


def test_setup_tag_line_threshold_boundaries():
    # chg3=-0.5 suppresses S1/S6/S7; S3 band is closed: 8.5 out, 8.0 in,
    # 2.0 in, 1.5 out.
    p = {"chg3_pct": -0.5, "daily_move_pct": 8.5,
         "triggers": [{"name": "rangeCompression", "fired": True}]}
    assert dv._setup_tag_line("BTC", p, _tfk(), _tfk(), _tfk()) is None
    p["daily_move_pct"] = 8.0
    line = dv._setup_tag_line("BTC", p, _tfk(), _tfk(), _tfk())
    assert line is not None and "tags=S3" in line
    p["daily_move_pct"] = 2.0
    line = dv._setup_tag_line("BTC", p, _tfk(), _tfk(), _tfk())
    assert line is not None and "tags=S3" in line
    p["daily_move_pct"] = 1.5
    assert dv._setup_tag_line("BTC", p, _tfk(), _tfk(), _tfk()) is None
    # S1 strict: chg3 exactly 1.0 does NOT fire S1 (battery: > +1)
    p2 = {"chg3_pct": 1.0, "daily_move_pct": 0.0, "triggers": []}
    line = dv._setup_tag_line("BTC", p2, _tfk(), _tfk(ema8=99.0), _tfk())
    assert line is not None and "S1" not in line.split(" ")[2]   # tags= field


def test_setup_tag_line_survives_missing_scalars():
    # no chg3/d24/adx at all (old perception dicts, thin data) -> no crash,
    # only adx-free classes can fire; d24 None blocks S3, chg3 None blocks S7
    p = {"chg3_pct": None, "daily_move_pct": None,
         "triggers": [{"name": "rangeCompression", "fired": True}]}
    assert dv._setup_tag_line("BTC", p, _tfk(), _tfk(), _tfk(adx14=None)) is None


def test_build_state_setup_shadow_knob_state_stays_identical(caplog):
    import logging
    args = ("BTC", {"id": "pid-1", "coin": "BTC", "mid": 100.0,
                    "chg3_pct": 1.4, "daily_move_pct": 3.1,
                    "triggers": [{"name": "rangeCompression", "fired": True}]},
            _tfk(), _tfk(ema8=99.0), _tfk(), "0.01%", "", [], 0.5, 0)
    with caplog.at_level(logging.INFO, logger="hermes_trader.agents.decision_voice"):
        off = dv.build_state(*args)
        on = dv.build_state(*args, setup_shadow=True)
    assert json.dumps(off) == json.dumps(on)      # prompt bytes untouched
    lines = [r.message for r in caplog.records if "setup-shadow" in r.message]
    assert len(lines) == 1 and "tags=S1,S3,S6,S7" in lines[0]


def test_primary_metadata_response_identity_and_legacy_fake(monkeypatch):
    answers = _answers(
        {"long": 0.8, "short": 0.05, "none": 0.15},
        {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
    )
    cfg = {
        "base_url": "http://so.test:8080", "api_key": "",
        "model": "configured-model", "timeout_s": 30.0,
        "max_state_chars": dv.DEFAULT_MAX_STATE_CHARS,
    }
    seen = {}

    def metadata_fake(base_url, api_key, model, state, questions,
                      timeout_s=30.0, metadata=None):
        seen["before"] = dict(metadata or {})
        metadata["model"] = "configured-model"
        return answers, 10, 5

    monkeypatch.setattr(dv, "call_systemone", metadata_fake)
    so = dv.systemone_primary_verdict(
        "BTC", _perception(), _tf(), _tf(), _tf(), "0.01%/hr", "no news",
        [], 0.5, 3, cfg,
    )
    assert seen["before"] == {}
    assert so["response_model"] == "configured-model"
    assert so["attribution_verified"] is True

    def old_fake(base_url, api_key, model, state, questions, timeout_s=30.0):
        return answers, 10, 5

    monkeypatch.setattr(dv, "call_systemone", old_fake)
    so = dv.systemone_primary_verdict(
        "BTC", _perception(), _tf(), _tf(), _tf(), "0.01%/hr", "no news",
        [], 0.5, 3, cfg,
    )
    assert so is not None
    assert so["response_model"] is None
    assert so["attribution_verified"] is None


def test_real_call_adapter_passes_metadata_without_network(monkeypatch):
    async def fake_async(base_url, api_key, model, state, questions,
                         timeout_s, metadata=None):
        metadata["model"] = "server-model"
        return {"direction": {}}, 5

    monkeypatch.setattr(dv, "_async_dv_call", fake_async)
    metadata = {}
    answers, wall_ms, server_ms = dv._call_systemone_with_metadata(
        "http://so.test", "", "configured-model", {}, {}, 30.0, metadata,
    )
    assert answers == {"direction": {}}
    assert server_ms == 5
    assert metadata["model"] == "server-model"


def test_typed_answer_validation_preserves_abstain_but_rejects_bad_envelopes():
    questions = {"direction": {"type": "choice"}}
    empty_map = dv.parse_typed_answers(
        {"direction": {"probabilities": {}}}, "BTC", {"mid": 100}, questions
    )
    assert empty_map["verdict"] == "PASS"
    assert empty_map["confidence"] == 0.0
    for bad in (
        {},
        {"direction": {"probabilities": {"long": "0.9"}}},
        {"direction": {}},
    ):
        with pytest.raises(ValueError):
            if bad == {"direction": {}}:
                dv.parse_typed_answers(
                    bad, "BTC", {"mid": 100},
                    {"direction": {}, "trap": {}},
                )
            else:
                dv.parse_typed_answers(bad, "BTC", {"mid": 100}, questions)


def test_typed_answer_validation_enforces_question_shapes_and_requested_keys():
    questions = dv.build_questions(held=False, news_live=False)
    base = _answers(
        {"long": 0.8, "short": 0.05, "none": 0.15},
        {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
    )
    valid = dv.parse_typed_answers(base, "BTC", {"mid": 100}, questions)
    assert valid["verdict"] == "LONG"
    assert valid["confidence"] == 0.75  # unrequested legacy news_negative 0.0 is neutral

    bad_answers = [
        {**base, "direction": {"type": "choice", "noul": 0.5}},
        {
            **base,
            "direction": {
                "type": "choice", "probabilities": {"long": 0.9},
                "choice": "long", "confidence": 0.7,
            },
        },
        {
            **base,
            "conviction": {
                "type": "score", "probabilities": {},
                "score": 2.0, "confidence": 0.6, "legend": [],
            },
        },
        {
            **base,
            "conviction": {
                "type": "score", "probabilities": {4: 1.0},
                "score": 4.0, "confidence": 0.6, "legend": [],
            },
        },
        {**base, "news_negative": {"type": "noul", "noul": 0.8}},
        {
            **base,
            "direction": {
                "type": "choice",
                "probabilities": {"long": 0.8, "short": 0.05, "none": 0.15},
                "choice": "short", "confidence": 0.7,
            },
        },
        {
            **base,
            "direction": {
                "type": "choice",
                "probabilities": {"long": 0.8, "short": 0.05, "none": 0.15},
                "choice": "long",
            },
        },
        {
            **base,
            "direction": {
                "type": "choice",
                "probabilities": {"long": 0.8, "short": 0.05, "none": 0.15},
                "choice": "long", "confidence": 0.7, "extra": 0.2,
            },
        },
        {
            **base,
            "conviction": {
                "type": "score",
                "probabilities": {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
                "score": 2.0, "confidence": 0.6, "legend": [], "extra": 0.2,
            },
        },
        {
            **base,
            "news_negative": {"type": "noul", "noul": 0.0, "confidence": 0.5},
        },
        {
            **base,
            "direction": {
                "type": "choice",
                "probabilities": {"long": 0.8, "short": 0.05, "none": 0.15},
                "choice": "bogus", "confidence": 0.7,
            },
        },
        {
            **base,
            "conviction": {
                "type": "score", "probabilities": {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
                "score": 2.0, "legend": [],
            },
        },
        {
            **base,
            "conviction": {
                "type": "score", "probabilities": {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
                "score": 5.0, "confidence": 0.6, "legend": [],
            },
        },
        {
            **base,
            "conviction": {
                "type": "score", "probabilities": {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
                "score": 10**400, "confidence": 0.6, "legend": [],
            },
        },
        {**base, "trap": {"type": "noul", "noul": 0.1, "confidence": 0.5}},
        {
            **base,
            "direction": {
                "type": "choice",
                "probabilities": {"long": 10**400, "short": 0.05, "none": 0.15},
                "choice": "long", "confidence": 0.7,
            },
        },
        {**base, "foo": {"type": "noul", "noul": 0.2}},
    ]
    for bad in bad_answers:
        with pytest.raises(ValueError):
            dv.parse_typed_answers(bad, "BTC", {"mid": 100}, questions)
    with pytest.raises(ValueError):
        dv.parse_typed_answers(
            {"other": {"type": "choice", "probabilities": {}}}, "BTC", {"mid": 100},
            {"other": {"type": "choice", "criteria": {"a": "a", "b": "b"}}},
        )
    with pytest.raises(ValueError):
        dv.parse_typed_answers(base, "BTC", {"mid": 100}, [])


def test_metadata_supported_binds_the_forwarding_wrapper_signature():
    def metadata_target(base_url, api_key, model, state, questions,
                        timeout_s=30.0, metadata=None):
        return {}, 10, 5

    def wrapper_without_metadata(base_url, api_key, model, state, questions,
                                timeout_s=30.0):
        return metadata_target(base_url, api_key, model, state, questions, timeout_s)

    wrapper_without_metadata.__wrapped__ = metadata_target

    def wrapper_with_kwargs(*args, **kwargs):
        return metadata_target(*args, **kwargs)

    wrapper_with_kwargs.__wrapped__ = metadata_target

    args = ("http://so.test", "", "configured-model", {}, {})
    kwargs = {"timeout_s": 30.0}
    metadata = {"model": "configured-model"}
    assert dv._metadata_supported(
        wrapper_without_metadata, args, kwargs, metadata
    ) is False
    assert dv._metadata_supported(wrapper_with_kwargs, args, kwargs, metadata) is True


def test_primary_empty_answer_envelope_is_no_observation(monkeypatch):
    cfg = {
        "base_url": "http://so.test:8080", "api_key": "",
        "model": "configured-model", "timeout_s": 30.0,
        "max_state_chars": dv.DEFAULT_MAX_STATE_CHARS,
    }

    def fake_call(base_url, api_key, model, state, questions,
                  timeout_s=30.0, metadata=None):
        metadata["model"] = model
        return {}, 10, 5

    monkeypatch.setattr(dv, "call_systemone", fake_call)
    result = dv.systemone_primary_verdict(
        "BTC", _perception(), _tf(), _tf(), _tf(), "0.01%/hr", "no news",
        [], 0.5, 3, cfg,
    )
    assert result is None
