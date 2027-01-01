"""Tests for the systemone PRIMARY-engine seat (llm.primary_engine switch).

The decision model (Clef / Decision-2.0 / d3 family, llama.cpp
POST /v1/systemone) can replace the chat LLM as the entry verdict engine.
Covers: the config resolver (default = "llm", fail-open degradation, hot
read, env URL override), the research() branch (default path untouched —
LLM called, systemone machinery never touched; systemone path — verdict
mapping, archive shape, failure-PASS + ai_down with NO LLM fallback,
held CLOSE, VETO), and verdict-shape parity with parse_verdict.
No network: call_systemone is monkeypatched like the DV observer tests.
"""

import json

import pytest

from hermes_trader.agents import decision_voice as dv
from hermes_trader.agents import research
from hermes_trader.models.types import Candle


# ── helpers (mirror tests/test_decision_voice.py) ─────────────────────────

def _candles(n: int = 40) -> list:
    base = 100.0
    return [
        Candle(t=1_700_000_000_000 + i * 3_600_000, o=base, h=base + 1,
               l=base - 1, c=base + (i % 5) * 0.2, v=1000)
        for i in range(n)
    ]


def _perception(**over):
    p = {
        "id": "pid-so-1", "coin": "BTC", "mid": 50_000.0,
        "composite_score": 62.0, "daily_move_pct": 3.1,
        "triggers": [
            {"name": "momentumBurst", "fired": True, "reason": "vol surge"},
        ],
    }
    p.update(over)
    return p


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
def _isolate(monkeypatch, tmp_path):
    """Fresh agent-config per test (CONFIG_PATH-direct pattern) + isolated DV
    file so a leaked observer row can't pollute assertions."""
    import hermes_trader.agents.config_store as cs
    from pathlib import Path
    Path(cs.CONFIG_PATH).unlink(missing_ok=True)
    monkeypatch.setenv("HERMES_DV_FILE", str(tmp_path / "dv.jsonl"))
    monkeypatch.delenv("LLM_SYSTEMONE_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_SYSTEMONE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_DV_BASE_URL", raising=False)
    yield


def _write_cfg(slot):
    import hermes_trader.agents.config_store as cs
    llm = {"primary_engine": slot} if slot is not None else {}
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "SHADOW", "llm": llm}, f)


def _patch_research_deps(monkeypatch, verdict_json='x\n{"verdict":"PASS","confidence":0.2}'):
    """Standard research() dep patching + call capture."""
    calls = {"llm": 0, "systemone": 0}
    monkeypatch.setattr(research, "fetch_hl_candles", lambda *a, **k: _candles())
    monkeypatch.setattr(research, "_fetch_funding_rate", lambda c: "0.01%/hr")
    monkeypatch.setattr(research, "_fetch_news", lambda c: "no news")
    monkeypatch.setattr(research, "resolve_user_address", lambda: None)
    monkeypatch.setattr(research, "build_prior_call_block", lambda *a, **k: "")
    monkeypatch.setattr(research, "build_rvol_block", lambda c: "")

    def llm(sp, um):
        calls["llm"] += 1
        return verdict_json, None
    monkeypatch.setattr(research, "_call_ai", llm)

    real = dv.call_systemone

    def counting(*a, **k):
        calls["systemone"] += 1
        return real(*a, **k)
    monkeypatch.setattr(dv, "call_systemone", counting)
    return calls


def _capture_archive(monkeypatch):
    rows = []
    monkeypatch.setattr(research.prompt_log, "record_call", lambda rec: rows.append(rec))
    return rows


# ── config resolver ───────────────────────────────────────────────────────

def test_default_no_block_is_llm_engine():
    assert dv.primary_engine_config() == {"engine": "llm"}


def test_malformed_slot_degrades_to_llm():
    _write_cfg({"engine": "banana"})
    assert dv.primary_engine_config() == {"engine": "llm"}
    import hermes_trader.agents.config_store as cs
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "SHADOW", "llm": {"primary_engine": "not-a-dict"}}, f)
    assert dv.primary_engine_config() == {"engine": "llm"}
    # unreadable config file -> fail-open, never raises
    with open(cs.CONFIG_PATH, "w") as f:
        f.write("{not json")
    assert dv.primary_engine_config() == {"engine": "llm"}


def test_systemone_missing_model_or_url_is_inert(monkeypatch, caplog):
    _write_cfg({"engine": "systemone", "base_url": "http://x:8080"})  # no model
    assert dv.primary_engine_config() == {"engine": "llm"}
    _write_cfg({"engine": "systemone", "model": "d2"})  # no url anywhere
    assert dv.primary_engine_config() == {"engine": "llm"}
    assert "INERT" in caplog.text  # an intended flip that no-ops logs LOUDLY


def test_env_url_overrides_config_base_url(monkeypatch):
    _write_cfg({"engine": "systemone", "model": "d2", "base_url": "http://cfg:8080"})
    monkeypatch.setenv("LLM_SYSTEMONE_BASE_URL", "http://env:8081")
    cfg = dv.primary_engine_config()
    assert cfg["engine"] == "systemone" and cfg["base_url"] == "http://env:8081"


def test_hot_read_follows_config_file():
    _write_cfg({"engine": "llm"})
    assert dv.primary_engine_config() == {"engine": "llm"}
    _write_cfg({"engine": "systemone", "model": "d2", "base_url": "http://x:8080"})
    cfg = dv.primary_engine_config()
    assert cfg["engine"] == "systemone" and cfg["model"] == "d2"
    assert cfg["timeout_s"] == dv.DEFAULT_TIMEOUT_S
    assert cfg["max_state_chars"] == dv.DEFAULT_MAX_STATE_CHARS


# ── verdict-shape parity with parse_verdict ───────────────────────────────

def test_verdict_shape_parity():
    so = dv.verdict_from_answers(
        _answers({"long": 0.7, "short": 0.1, "none": 0.2}, {4: 1.0}),
        "BTC", _perception(),
    )
    llm = research.parse_verdict('{"verdict":"LONG","confidence":0.8}', "BTC", _perception())
    assert set(so.keys()) - {"_answers"} == set(llm.keys())


# ── research() branch: default path untouched ─────────────────────────────

def test_research_default_path_unchanged(monkeypatch):
    calls = _patch_research_deps(monkeypatch, 'clean trend\n{"verdict":"LONG","confidence":0.78,"side":"long"}')
    rows = _capture_archive(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "LONG" and a["side"] == "long"
    assert calls["llm"] == 1 and calls["systemone"] == 0
    prim = [r for r in rows if r.get("role") == "primary"]
    assert len(prim) == 1
    assert prim[0]["system_prompt"] is not None  # chat prompt archived as before


def test_research_default_when_slot_absent_from_llm_block(monkeypatch):
    # the LIVE config shape (llm.primary/duelist/decision_voice, no
    # primary_engine key) must keep the chat path byte-for-byte
    import hermes_trader.agents.config_store as cs
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump({"mode": "LIVE", "llm": {
            "primary": {"model": "chat-model"},
            "duelist": {"model": ""},
            "decision_voice": {"model": "clef-flash"},
        }}, f)
    calls = _patch_research_deps(monkeypatch, 'x\n{"verdict":"PASS","confidence":0.3}')
    a = research.research("BTC", _perception())
    assert calls["llm"] == 1 and calls["systemone"] == 0
    assert a["verdict"] == "PASS"


# ── research() branch: systemone success ──────────────────────────────────

def _arm_systemone(monkeypatch, answers, held=False):
    _write_cfg({"engine": "systemone", "model": "d2-lux", "base_url": "http://so.test:8080"})
    seen = {}

    def fake_call(base_url, api_key, model, state, questions, timeout_s=30.0,
                  metadata=None):
        seen["base_url"] = base_url
        seen["model"] = model
        seen["questions"] = questions
        seen["state"] = state
        if metadata is not None:
            metadata["model"] = model
        return answers, 42, 30
    monkeypatch.setattr(dv, "call_systemone", fake_call)
    if held:
        monkeypatch.setattr(research, "resolve_user_address", lambda: "0xabc")
        monkeypatch.setattr(research, "fetch_account_state", lambda user, include_hip3=False: {
            "equity": "1000",
            "asset_positions": [{"position": {
                "coin": "BTC", "szi": "0.1", "positionValue": "5000",
                "entryPx": "49000", "unrealizedPnl": "100",
            }}],
        })
    return seen


def test_research_systemone_long(monkeypatch):
    answers = _answers({"long": 0.8, "short": 0.05, "none": 0.15},
                       {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2})
    seen = _arm_systemone(monkeypatch, answers)
    calls = _patch_research_deps(monkeypatch)
    rows = _capture_archive(monkeypatch)
    a = research.research("BTC", _perception())

    assert calls["llm"] == 0  # the 27B is NOT called
    assert a["verdict"] == "LONG" and a["side"] == "long"
    assert a["ai_down"] is False
    assert a["primary_model"] == "d2-lux"  # the model that ANSWERED
    assert seen["base_url"] == "http://so.test:8080" and seen["model"] == "d2-lux"
    assert "close_now" not in seen["questions"]  # not held

    prim = [r for r in rows if r.get("role") == "primary"]
    assert len(prim) == 1 and prim[0]["model"] == "d2-lux"
    assert prim[0]["system_prompt"] is None
    req = json.loads(prim[0]["user_message"])
    assert set(req) == {"state", "questions"} and req["state"]["coin"] == "BTC"
    assert json.loads(prim[0]["raw_response"]) == json.loads(json.dumps(answers))
    assert prim[0]["parsed"]["verdict"] == "LONG"






def test_research_systemone_prior_block_observability(monkeypatch):
    """B.32 (2026-10-19): the systemone seat does NOT receive the prior-call
    block. The archive must record computed=True / injected=False and carry
    the block TEXT (the counterfactual record), while the actual request
    stays block-free — injected=False must remain the truth."""
    answers = _answers({"long": 0.8, "short": 0.05, "none": 0.15},
                       {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2})
    _arm_systemone(monkeypatch, answers)
    _patch_research_deps(monkeypatch)
    monkeypatch.setattr(research, "build_prior_call_block",
                        lambda *a, **k: "Your recent history on BTC (stateful context — x)")
    rows = _capture_archive(monkeypatch)
    research.research("BTC", _perception())
    prim = [r for r in rows if r.get("role") == "primary"]
    assert len(prim) == 1
    assert prim[0]["prior_block_computed"] is True
    assert prim[0]["prior_block_injected"] is False
    assert prim[0]["prior_block_text"].startswith("Your recent history on BTC")
    # The block must NOT have leaked into what the seat actually saw.
    assert "recent history on BTC" not in prim[0]["user_message"]


def test_research_systemone_veto(monkeypatch):
    answers = _answers({"long": 0.1, "short": 0.1, "none": 0.8},
                       {0: 0.4, 1: 0.3, 2: 0.3, 3: 0.0, 4: 0.0}, trap=0.8)
    _arm_systemone(monkeypatch, answers)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "VETO"  # executor refuses VETO before any override


def test_research_systemone_held_close(monkeypatch):
    answers = _answers({"long": 0.1, "short": 0.1, "none": 0.8},
                       {0: 0.5, 1: 0.3, 2: 0.2, 3: 0.0, 4: 0.0}, close=0.7)
    _patch_research_deps(monkeypatch)
    # NOTE: _arm_systemone must run AFTER _patch_research_deps — the deps
    # helper stubs resolve_user_address to None, which would clobber the
    # held-book stub. (For the non-held tests order is irrelevant.)
    seen = _arm_systemone(monkeypatch, answers, held=True)
    a = research.research("BTC", _perception())
    assert "close_now" in seen["questions"]  # held -> question asked
    assert a["verdict"] == "CLOSE"
    # state carries the P&L context (B.39 close-voice fix rides the seat too)
    assert seen["state"]["held_position"]["entry_px"] == 49000.0


# ── entry trap veto (seat-level knob) ─────────────────────────────────────

def _arm_veto(monkeypatch, trap, threshold, shadow):
    _write_cfg({"engine": "systemone", "model": "d2-lux",
                "base_url": "http://so.test:8080",
                "trap_veto": {"threshold": threshold,
                              "mode": "shadow" if shadow else "live"}})
    answers = _answers({"long": 0.8, "short": 0.05, "none": 0.15},
                       {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2}, trap=trap)
    monkeypatch.setattr(dv, "call_systemone",
                        lambda *a, **k: (answers, 42, 30))


def test_trap_veto_live_downgrades_to_veto(monkeypatch, caplog):
    _arm_veto(monkeypatch, trap=0.5, threshold=0.35, shadow=False)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "VETO" and a["side"] is None
    assert "trap_veto" in a["reasoning"]
    assert "VETOED (entry blocked)" in caplog.text


def test_trap_veto_shadow_proceeds_with_accrual(monkeypatch, caplog):
    _arm_veto(monkeypatch, trap=0.5, threshold=0.35, shadow=True)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "LONG"  # entry proceeds
    assert "WOULD BE VETOED (shadow" in caplog.text


def test_trap_veto_off_by_default_and_below_threshold(monkeypatch):
    # threshold absent -> LONG even with trap 0.9 (byte-identical seat)
    _arm_veto(monkeypatch, trap=0.9, threshold=0.0, shadow=False)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "LONG"
    # threshold present but trap below it -> LONG
    _arm_veto(monkeypatch, trap=0.3, threshold=0.35, shadow=False)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "LONG"


def test_trap_veto_never_touches_close(monkeypatch):
    # held + close_now >= 0.5 + trap above threshold -> CLOSE stays CLOSE
    _write_cfg({"engine": "systemone", "model": "d2-lux",
                "base_url": "http://so.test:8080",
                "trap_veto": {"threshold": 0.35, "mode": "live"}})
    answers = _answers({"long": 0.1, "short": 0.1, "none": 0.8},
                       {0: 0.5, 1: 0.3, 2: 0.2, 3: 0.0, 4: 0.0},
                       trap=0.9, close=0.7)
    monkeypatch.setattr(dv, "call_systemone",
                        lambda *a, **k: (answers, 42, 30))
    _patch_research_deps(monkeypatch)
    monkeypatch.setattr(research, "resolve_user_address", lambda: "0xabc")
    monkeypatch.setattr(research, "fetch_account_state", lambda user, include_hip3=False: {
        "equity": "1000",
        "asset_positions": [{"position": {
            "coin": "BTC", "szi": "0.1", "positionValue": "5000",
            "entryPx": "49000", "unrealizedPnl": "100",
        }}],
    })
    a = research.research("BTC", _perception())
    assert a["verdict"] == "CLOSE"


# ── research() branch: failure = PASS + ai_down, NO LLM fallback ──────────

def test_research_systemone_failure_pass_ai_down(monkeypatch, caplog):
    _write_cfg({"engine": "systemone", "model": "d2-lux", "base_url": "http://so.test:8080"})
    monkeypatch.setattr(dv, "call_systemone", lambda *a, **k: (None, 12, None))
    calls = _patch_research_deps(monkeypatch)
    rows = _capture_archive(monkeypatch)
    a = research.research("BTC", _perception())

    assert a["verdict"] == "PASS"
    assert a["ai_down"] is True  # error code, not an opinion
    assert calls["llm"] == 0     # NO LLM fallback — 27B stays unloaded
    assert "no LLM fallback" in caplog.text
    prim = [r for r in rows if r.get("role") == "primary"]
    assert prim and prim[0]["parsed"]["ai_down"] is True
    assert prim[0]["user_message"] is None  # no request was rendered

# ── per-cohort trap-veto bar overrides (B.46 fade-short promote) ──────────

_VWAP_SHORT = {"name": "vwapDeviation", "fired": True, "reason": "vwap fade",
               "side": "short", "shape": "fade", "z": 2.4, "age": 10}


def _arm_veto_ovr(monkeypatch, trap, threshold, overrides, vwap_fields=True):
    slot = {"engine": "systemone", "model": "d2-lux",
            "base_url": "http://so.test:8080",
            "trap_veto": {"threshold": threshold, "mode": "live"},
            "vwap_fields": vwap_fields}
    if overrides is not None:
        slot["trap_veto"]["overrides"] = overrides
    _write_cfg(slot)
    answers = _answers({"long": 0.05, "short": 0.8, "none": 0.15},
                       {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2}, trap=trap)
    monkeypatch.setattr(dv, "call_systemone",
                        lambda *a, **k: (answers, 42, 30))


def test_trap_veto_cohort_bar_passes_with_signal(monkeypatch, caplog):
    # fade-short state + SHORT verdict + trap between global and cohort bar
    # -> entry proceeds, grep-separable INFO line, regime-tagged
    import logging
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.decision_voice")
    from hermes_trader.agents import market_regime
    monkeypatch.setattr(market_regime, "detect_regime", lambda coin, **k: "down")
    _arm_veto_ovr(monkeypatch, trap=0.62, threshold=0.5,
                  overrides={"vwap-fade-short": 0.75})
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception(triggers=[dict(_VWAP_SHORT)]))
    assert a["verdict"] == "SHORT" and a["side"] == "short"
    assert "cohort bar 0.75" in caplog.text
    assert "global bar 0.50 overridden" in caplog.text
    assert "(regime=down)" in caplog.text  # B.46 regime-cuttable join line


def test_trap_veto_cohort_bar_regime_read_fails_open(monkeypatch, caplog):
    # a regime-read fault must never cost the entry or the line
    import logging
    caplog.set_level(logging.INFO, logger="hermes_trader.agents.decision_voice")
    from hermes_trader.agents import market_regime
    def boom(coin, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr(market_regime, "detect_regime", boom)
    _arm_veto_ovr(monkeypatch, trap=0.62, threshold=0.5,
                  overrides={"vwap-fade-short": 0.75})
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception(triggers=[dict(_VWAP_SHORT)]))
    assert a["verdict"] == "SHORT"
    assert "(regime=unknown)" in caplog.text


def test_trap_veto_cohort_bar_absent_key_is_noop(monkeypatch):
    # no overrides key -> byte-identical baseline: global bar vetoes
    _arm_veto_ovr(monkeypatch, trap=0.62, threshold=0.5, overrides=None)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception(triggers=[dict(_VWAP_SHORT)]))
    assert a["verdict"] == "VETO"
    assert "trap 0.62 > 0.50" in a["reasoning"]


def test_trap_veto_cohort_bar_counter_signal_keeps_global(monkeypatch):
    # fade-SHORT state but LONG verdict (counter-fade = the weld class):
    # the cohort bar must NOT apply
    _arm_veto_ovr(monkeypatch, trap=0.62, threshold=0.5,
                  overrides={"vwap-fade-short": 0.75})
    _patch_research_deps(monkeypatch)
    answers = _answers({"long": 0.8, "short": 0.05, "none": 0.15},
                       {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2}, trap=0.62)
    monkeypatch.setattr(dv, "call_systemone",
                        lambda *a, **k: (answers, 42, 30))
    a = research.research("BTC", _perception(triggers=[dict(_VWAP_SHORT)]))
    assert a["verdict"] == "VETO"


def test_trap_veto_cohort_bar_no_vwap_state_keeps_global(monkeypatch):
    # override armed but state carries no vwap field -> global bar
    _arm_veto_ovr(monkeypatch, trap=0.62, threshold=0.5,
                  overrides={"vwap-fade-short": 0.75})
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())  # default triggers, no vwap
    assert a["verdict"] == "VETO"


def test_trap_veto_cohort_bar_malformed_fails_open(monkeypatch):
    _arm_veto_ovr(monkeypatch, trap=0.62, threshold=0.5,
                  overrides={"vwap-fade-short": "abc", 5: None})
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception(triggers=[dict(_VWAP_SHORT)]))
    assert a["verdict"] == "VETO"  # malformed entries dropped -> global bar


def test_trap_veto_malformed_block_fails_safe(monkeypatch, caplog):
    """A broken knob never vetoes: bad threshold -> gate OFF (loud line);
    bad mode -> fail-safe shadow (proceeds with accrual, not VETO)."""
    import logging
    caplog.set_level(logging.WARNING, logger="hermes_trader.agents.decision_voice")
    _write_cfg({"engine": "systemone", "model": "d2-lux",
                "base_url": "http://so.test:8080",
                "trap_veto": {"threshold": "abc", "mode": "live"}})
    answers = _answers({"long": 0.8, "short": 0.05, "none": 0.15},
                       {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2}, trap=0.9)
    monkeypatch.setattr(dv, "call_systemone",
                        lambda *a, **k: (answers, 42, 30))
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "LONG"
    assert "trap veto OFF for this seat" in caplog.text

    _write_cfg({"engine": "systemone", "model": "d2-lux",
                "base_url": "http://so.test:8080",
                "trap_veto": {"threshold": 0.35, "mode": "banana"}})
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "LONG"  # shadow, not VETO
    assert "fail-safe to shadow" in caplog.text
    assert "WOULD BE VETOED (shadow" in caplog.text


def test_trap_veto_cohort_bar_above_cohort_bar_still_vetoes(monkeypatch, caplog):
    _arm_veto_ovr(monkeypatch, trap=0.80, threshold=0.5,
                  overrides={"vwap-fade-short": 0.75})
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception(triggers=[dict(_VWAP_SHORT)]))
    assert a["verdict"] == "VETO"
    assert "trap 0.80 > 0.75" in a["reasoning"]
    assert "VETOED (entry blocked)" in caplog.text
    assert "(vwap-fade-short)" in caplog.text  # cohort tag annotated


def test_trap_veto_cohort_bar_shadow_mode_uses_cohort_bar(monkeypatch, caplog):
    # shadow + cohort bar: trap under cohort bar -> no accrual line at all
    _arm_veto_ovr(monkeypatch, trap=0.62, threshold=0.5,
                  overrides={"vwap-fade-short": 0.75})
    import hermes_trader.agents.config_store as cs
    cfg = json.load(open(cs.CONFIG_PATH))
    cfg["llm"]["primary_engine"]["trap_veto"]["mode"] = "shadow"
    with open(cs.CONFIG_PATH, "w") as f:
        json.dump(cfg, f)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception(triggers=[dict(_VWAP_SHORT)]))
    assert a["verdict"] == "SHORT"
    assert "WOULD BE VETOED" not in caplog.text  # cohort bar cleared it


def test_trap_veto_cohort_tag_pure_helper():
    assert dv._trap_veto_cohort_tag(
        {"vwap_deviation": {"shape": "Fade", "suggested_side": "SHORT"}},
        "short") == "vwap-fade-short"
    assert dv._trap_veto_cohort_tag(
        {"vwap_deviation": {"shape": "fade", "suggested_side": "short"}},
        "long") is None                      # counter-signal
    assert dv._trap_veto_cohort_tag({}, "short") is None
    assert dv._trap_veto_cohort_tag(
        {"vwap_deviation": "garbage"}, "short") is None
    assert dv._trap_veto_cohort_tag(None, None) is None
    assert dv._trap_veto_cohort_tag(
        {"vwap_deviation": {"shape": "", "suggested_side": "short"}},
        "short") is None                     # shapeless -> no tag


def test_parse_trap_veto_overrides_normalises():
    assert dv._parse_trap_veto_overrides(
        {"VWAP-Fade-Short ": 0.75, "x": "abc", "y": None, "z": "0.5"}
    ) == {"vwap-fade-short": 0.75, "z": 0.5}
    assert dv._parse_trap_veto_overrides(None) == {}
    assert dv._parse_trap_veto_overrides(["nope"]) == {}


# ── seat conf calibration scalar (conf_multiplier, B.46 2026-10-16) ──────

def _arm_mult(monkeypatch, mult):
    cfg = {"engine": "systemone", "model": "d3-flash",
           "base_url": "http://so.test:8080"}
    if mult is not None:
        cfg["conf_multiplier"] = mult
    _write_cfg(cfg)
    # conv exp level 3.0 / (5-1) -> raw conf 0.75
    answers = _answers({"long": 0.8, "short": 0.05, "none": 0.15},
                       {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2})
    monkeypatch.setattr(dv, "call_systemone", lambda *a, **k: (answers, 42, 30))


def test_conf_multiplier_off_by_default_is_byte_identical(monkeypatch):
    _arm_mult(monkeypatch, None)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["verdict"] == "LONG" and a["confidence"] == 0.75


def test_conf_multiplier_scales_seat_confidence(monkeypatch):
    _arm_mult(monkeypatch, 1.2)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["confidence"] == 0.9                      # 0.75 * 1.2


def test_conf_multiplier_clamps_at_one(monkeypatch):
    _arm_mult(monkeypatch, 1.4)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert a["confidence"] == 1.0                      # 0.75 * 1.4 -> clamp


def test_conf_multiplier_keeps_raw_conv_in_reasoning(monkeypatch):
    # offline pricing stays raw-scale: reasoning keeps the RAW conv value
    _arm_mult(monkeypatch, 1.4)
    _patch_research_deps(monkeypatch)
    a = research.research("BTC", _perception())
    assert "conv0.75" in a["reasoning"]


def test_research_propagates_response_model_and_verification(monkeypatch):
    _write_cfg({"engine": "systemone", "model": "d2-lux",
                "base_url": "http://so.test:8080"})
    answers = _answers(
        {"long": 0.8, "short": 0.05, "none": 0.15},
        {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
    )

    def fake_call(base_url, api_key, model, state, questions,
                  timeout_s=30.0, metadata=None):
        metadata["model"] = "server-other"
        return answers, 42, 30

    monkeypatch.setattr(dv, "call_systemone", fake_call)
    _patch_research_deps(monkeypatch)
    monkeypatch.setattr(research.systemone_challenger, "dispatch",
                        lambda **kwargs: False)
    rows = _capture_archive(monkeypatch)
    analysis = research.research("BTC", _perception())

    assert analysis["primary_model"] is None
    assert analysis["primary_model_configured"] == "d2-lux"
    assert analysis["primary_response_model"] == "server-other"
    assert analysis["primary_attribution_verified"] is False
    primary = next(r for r in rows if r.get("role") == "primary")
    assert primary["response_model"] == "server-other"
    assert primary["attribution_verified"] is False
    assert primary["request_complete"] is True
    assert primary["response_complete"] is True


def test_research_missing_response_identity_is_not_verified(monkeypatch):
    _write_cfg({"engine": "systemone", "model": "d2-lux",
                "base_url": "http://so.test:8080"})
    answers = _answers(
        {"long": 0.8, "short": 0.05, "none": 0.15},
        {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
    )
    # Old producer fakes still work, but their absent metadata is unknown,
    # not a verified configured identity.
    monkeypatch.setattr(dv, "call_systemone", lambda *a, **k: (answers, 42, 30))
    _patch_research_deps(monkeypatch)
    rows = _capture_archive(monkeypatch)
    analysis = research.research("BTC", _perception())

    assert analysis["primary_model"] is None
    assert analysis["primary_model_configured"] == "d2-lux"
    assert analysis["primary_response_model"] is None
    assert analysis["primary_attribution_verified"] is None
    primary = next(r for r in rows if r.get("role") == "primary")
    assert primary["response_model"] is None
    assert primary["attribution_verified"] is None


@pytest.mark.parametrize("malformed_answers", [[], {}])
def test_research_rejects_malformed_systemone_envelopes_without_fabricated_attribution(
    monkeypatch, malformed_answers,
):
    _write_cfg({"engine": "systemone", "model": "d2-lux",
                "base_url": "http://so.test:8080"})

    def fake_call(base_url, api_key, model, state, questions,
                  timeout_s=30.0, metadata=None):
        metadata["model"] = "d2-lux"
        return malformed_answers, 12, 7

    monkeypatch.setattr(dv, "call_systemone", fake_call)
    _patch_research_deps(monkeypatch)
    rows = _capture_archive(monkeypatch)
    analysis = research.research("BTC", _perception())

    assert analysis["verdict"] == "PASS"
    assert analysis["confidence"] == 0.0
    assert analysis["ai_down"] is True
    assert analysis["primary_model"] is None
    assert analysis["primary_model_configured"] == "d2-lux"
    assert analysis["primary_response_model"] is None
    assert analysis["primary_attribution_verified"] is None
    primary = next(r for r in rows if r.get("role") == "primary")
    assert primary["parsed"]["ai_down"] is True
    assert primary["response_model"] is None
    assert primary["attribution_verified"] is None


@pytest.mark.parametrize("mutation", [
    "questions_list", "questions_empty", "confidence_string",
    "confidence_nan", "confidence_bool", "contradictory_side",
    "entry_not_number", "stop_not_number", "tp_not_number",
    "news_risk_bad", "reasoning_not_str", "ai_down_not_bool",
    "close_guard_not_bool", "raw_confidence_nan", "raw_verdict_bad",
    "empty_conviction_map",
])
def test_research_second_boundary_rejects_malformed_primary_results(monkeypatch, mutation):
    _write_cfg({"engine": "systemone", "model": "d2-lux",
                "base_url": "http://so.test:8080"})
    answers = _answers(
        {"long": 0.8, "short": 0.05, "none": 0.15},
        {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
    )
    if mutation == "empty_conviction_map":
        answers = {**answers, "conviction": {
            "type": "score", "probabilities": {},
            "score": 2.0, "confidence": 0.6, "legend": [],
        }}
    questions = dv.build_questions(held=False, news_live=False)
    parsed = {
        "verdict": "LONG", "confidence": 0.75, "side": "long",
        "entry_px": 50000.0, "stop_px": 0.0, "tp_px": 0.0,
        "news_risk": "none", "reasoning": "", "ai_down": False,
        "close_guard_downgraded": False,
    }
    raw_parsed = {"verdict": "LONG", "confidence": 0.75}
    if mutation == "questions_list":
        questions = []
    elif mutation == "questions_empty":
        questions = {}
    elif mutation == "confidence_string":
        parsed["confidence"] = "0.75"
    elif mutation == "confidence_nan":
        parsed["confidence"] = float("nan")
    elif mutation == "confidence_bool":
        parsed["confidence"] = True
    elif mutation == "contradictory_side":
        parsed["side"] = "short"
    elif mutation == "entry_not_number":
        parsed["entry_px"] = "not-a-number"
    elif mutation == "stop_not_number":
        parsed["stop_px"] = "not-a-number"
    elif mutation == "tp_not_number":
        parsed["tp_px"] = "not-a-number"
    elif mutation == "news_risk_bad":
        parsed["news_risk"] = "positive"
    elif mutation == "reasoning_not_str":
        parsed["reasoning"] = []
    elif mutation == "ai_down_not_bool":
        parsed["ai_down"] = "false"
    elif mutation == "close_guard_not_bool":
        parsed["close_guard_downgraded"] = "false"
    elif mutation == "raw_confidence_nan":
        raw_parsed["confidence"] = float("nan")
    elif mutation == "raw_verdict_bad":
        raw_parsed["verdict"] = "BOGUS"

    malformed_result = {
        "answers": answers, "questions": questions,
        "parsed": parsed, "raw_parsed": raw_parsed, "state": {"coin": "BTC"},
        "request_json": json.dumps({"state": {"coin": "BTC"}, "questions": questions}),
        "request_sha256": "abc", "wall_ms": 42, "server_ms": 30,
    }
    monkeypatch.setattr(
        research, "systemone_primary_verdict",
        lambda *args, **kwargs: malformed_result,
    )
    _patch_research_deps(monkeypatch)
    rows = _capture_archive(monkeypatch)
    analysis = research.research("BTC", _perception())

    assert analysis["verdict"] == "PASS"
    assert analysis["confidence"] == 0.0
    assert analysis["ai_down"] is True
    assert analysis["primary_model"] is None
    assert analysis["primary_model_configured"] == "d2-lux"
    assert analysis["primary_response_model"] is None
    assert analysis["primary_attribution_verified"] is None
    primary = next(r for r in rows if r.get("role") == "primary")
    assert primary["parsed"]["ai_down"] is True
    assert primary["response_model"] is None
    assert primary["attribution_verified"] is None
