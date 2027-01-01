"""Pins for the log-only systemone challenger."""

import json
import time

import pytest

from hermes_trader.agents import decision_voice as dv
from hermes_trader.agents import research
from hermes_trader.agents import systemone_challenger as challenger
from hermes_trader.models.types import Candle


def _candles(n=40):
    return [
        Candle(t=1_700_000_000_000 + i * 3_600_000, o=100.0, h=101.0,
               l=99.0, c=100.0 + (i % 5) * 0.2, v=1000)
        for i in range(n)
    ]


def _perception(**over):
    value = {
        "id": "pid-challenger-1", "coin": "BTC", "mid": 50_000.0,
        "composite_score": 62.0, "daily_move_pct": 3.1,
        "triggers": [{"name": "momentumBurst", "fired": True, "reason": "vol surge"}],
    }
    value.update(over)
    return value


def _answers(direction, conviction, trap=0.1, news=0.0, close=None):
    value = {
        "direction": {
            "type": "choice", "probabilities": direction,
            "choice": max(direction, key=direction.get), "confidence": 0.7,
        },
        "conviction": {
            "type": "score", "probabilities": conviction,
            "score": 2.0, "confidence": 0.6, "legend": [],
        },
        "trap": {"type": "noul", "noul": trap},
        "news_negative": {"type": "noul", "noul": news},
    }
    if close is not None:
        value["close_now"] = {"type": "noul", "noul": close}
    return value


SYNTHETIC_QUESTIONS = {
    "direction": {
        "type": "choice",
        "criteria": {"long": "long", "short": "short", "none": "none"},
    },
    "conviction": {"type": "score", "criteria": ["0", "1", "2", "3", "4"]},
    "trap": {"type": "noul"},
}

PRIMARY_ANSWERS = _answers(
    {"long": 0.8, "short": 0.05, "none": 0.15},
    {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
)
CHALLENGER_ANSWERS = _answers(
    {"long": 0.1, "short": 0.75, "none": 0.15},
    {0: 0.0, 1: 0.1, 2: 0.2, 3: 0.5, 4: 0.2}, trap=0.4,
)


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    import hermes_trader.agents.config_store as cs

    monkeypatch.setattr(cs, "CONFIG_PATH", str(tmp_path / "agent-config.json"))
    monkeypatch.setattr(cs, "MODEL_CONFIG_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("HERMES_CHALLENGER_FILE", str(tmp_path / "challenger.jsonl"))
    monkeypatch.setenv("HERMES_PROMPT_LOG_DIR", str(tmp_path / "prompt-log"))
    for name in (
        "LLM_CHALLENGER_BASE_URL", "LLM_CHALLENGER_API_KEY",
        "LLM_SYSTEMONE_BASE_URL", "LLM_SYSTEMONE_API_KEY",
        "LLM_DV_BASE_URL", "LLM_DV_API_KEY", "LLM_DUEL_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    yield


def _write_config(llm):
    import hermes_trader.agents.config_store as cs

    with open(cs.CONFIG_PATH, "w") as handle:
        json.dump({"mode": "SHADOW", "llm": llm}, handle)


def _patch_research(monkeypatch):
    monkeypatch.setattr(research, "fetch_hl_candles", lambda *args: _candles())
    monkeypatch.setattr(research, "_fetch_funding_rate", lambda coin: "0.01%/hr")
    monkeypatch.setattr(research, "_fetch_news", lambda coin: "BTC headline")
    monkeypatch.setattr(research, "resolve_user_address", lambda: None)
    monkeypatch.setattr(research, "build_prior_call_block", lambda *args, **kwargs: "")
    monkeypatch.setattr(research, "build_rvol_block", lambda coin: "")
    monkeypatch.setattr(research, "_call_ai", lambda *args: ('{"verdict":"PASS","confidence":0.2}', None))
    # Make the challenger deterministic in research-level tests.  The real
    # dispatcher is tested separately.
    monkeypatch.setattr(
        research.systemone_challenger, "dispatch",
        lambda **kwargs: challenger.run_now(**kwargs),
    )


def _patch_primary(monkeypatch, answers=PRIMARY_ANSWERS):
    monkeypatch.setattr(dv, "call_systemone", lambda *args, **kwargs: (answers, 42, 30))


def _patch_challenger(monkeypatch, answers=CHALLENGER_ANSWERS):
    monkeypatch.setattr(
        challenger, "_call_systemone", lambda *args, **kwargs: (answers, 55, 40)
    )


def test_profile_is_own_slot_and_does_not_inherit_gate_bars(tmp_path, monkeypatch):
    import hermes_trader.agents.config_store as cs

    models = tmp_path / "models"
    models.mkdir()
    (models / "challenger.json").write_text(json.dumps({
        "model": "mobius-1-flash-FP8",
        "base_url": "http://challenger.test:8097",
        "timeout_s": 300,
        "gate_bars": {"runner_entry_gate": {"min_confidence": 0.99}},
        "trap_veto": {"mode": "live", "threshold": 0.1},
    }))
    _write_config({"challenger": {"model_profile": "challenger"}})
    cfg = challenger.challenger_config()
    assert cfg["model"] == "mobius-1-flash-FP8"
    assert cfg["base_url"] == "http://challenger.test:8097"
    assert cfg["timeout_s"] == 300
    assert "gate_bars" not in cfg and "trap_veto" not in cfg


def test_research_pairs_exact_request_and_keeps_primary_authoritative(monkeypatch):
    _write_config({
        "primary_engine": {
            "engine": "systemone", "model": "bison-1-iq4xs",
            "base_url": "http://primary.test:8090",
        },
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    _patch_research(monkeypatch)
    _patch_primary(monkeypatch)
    _patch_challenger(monkeypatch)
    archives = []
    monkeypatch.setattr(research.prompt_log, "record_call", archives.append)

    analysis = research.research("BTC", _perception())
    rows = list(challenger.iter_rows())

    assert analysis["verdict"] == "LONG"
    assert len(rows) == 1
    row = rows[0]
    assert row["log_only"] is True
    assert len(row["request_sha256"]) == 64
    assert row["primary"]["model"] == "bison-1-iq4xs"
    assert row["primary"]["raw_parsed"]["verdict"] == "LONG"
    assert row["challenger"]["parsed"]["verdict"] == "SHORT"
    assert row["comparison"]["raw_verdict_agreement"] is False
    assert row["challenger"]["ok"] is True
    assert "challenger" not in analysis
    assert "decision_voice_at_entry" not in analysis
    assert "duelist_at_entry" not in analysis
    assert "dv_close_fire" not in analysis
    primary_archive = next(r for r in archives if r.get("role") == "primary")
    assert primary_archive["request_sha256"] == row["request_sha256"]
    assert json.loads(row["request_json"])["state"]["coin"] == "BTC"
    assert json.loads(primary_archive["user_message"]) == json.loads(row["request_json"])
    challenger_archive = next(r for r in archives if r.get("role") == "systemone_challenger")
    assert challenger_archive["request_sha256"] == row["request_sha256"]
    assert challenger_archive["primary_archive_ts"] == primary_archive["ts"]


def test_raw_primary_verdict_is_compared_before_primary_trap_veto(monkeypatch):
    _write_config({
        "primary_engine": {
            "engine": "systemone", "model": "bison-1-iq4xs",
            "base_url": "http://primary.test:8090",
            "trap_veto": {"mode": "live", "threshold": 0.35},
        },
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    _patch_research(monkeypatch)
    _patch_primary(monkeypatch, _answers(
        {"long": 0.8, "short": 0.05, "none": 0.15},
        {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2}, trap=0.8,
    ))
    _patch_challenger(monkeypatch, PRIMARY_ANSWERS)

    analysis = research.research("BTC", _perception())
    row = list(challenger.iter_rows())[0]
    assert analysis["verdict"] == "VETO"
    assert row["primary"]["raw_parsed"]["verdict"] == "LONG"
    assert row["primary"]["parsed"]["verdict"] == "VETO"
    assert row["comparison"]["primary_raw_verdict"] == "LONG"
    assert row["comparison"]["primary_final_verdict"] == "VETO"


def test_challenger_failure_is_no_observation(monkeypatch):
    _write_config({
        "primary_engine": {
            "engine": "systemone", "model": "bison-1-iq4xs",
            "base_url": "http://primary.test:8090",
        },
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    _patch_research(monkeypatch)
    _patch_primary(monkeypatch)
    monkeypatch.setattr(challenger, "_call_systemone", lambda *args, **kwargs: (None, 12, None))

    analysis = research.research("BTC", _perception())
    row = list(challenger.iter_rows())[0]
    assert analysis["verdict"] == "LONG"
    assert row["challenger"]["ok"] is False
    assert row["challenger"]["parsed"] is None
    assert row["challenger"]["error"] == "no_answers"
    assert row["comparison"]["raw_verdict_agreement"] is None


def test_chat_primary_never_dispatches_systemone_challenger(monkeypatch):
    _write_config({
        "primary": {"model": "chat-model"},
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    _patch_research(monkeypatch)
    called = []
    monkeypatch.setattr(challenger, "_call_systemone", lambda *args, **kwargs: called.append(args))

    analysis = research.research("BTC", _perception())
    assert analysis["verdict"] == "PASS"
    assert called == []
    assert list(challenger.iter_rows()) == []


def test_dispatch_is_nonblocking_and_drains(monkeypatch):
    _write_config({
        "primary_engine": {
            "engine": "systemone", "model": "bison-1-iq4xs",
            "base_url": "http://primary.test:8090",
        },
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    # Use a real primary result without calling research().
    primary = {
        "model": "bison-1-iq4xs", "answers": PRIMARY_ANSWERS,
        "raw_parsed": {"verdict": "LONG", "confidence": 0.7},
        "parsed": {"verdict": "LONG", "confidence": 0.7},
        "state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS,
        "request_json": json.dumps({"state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS}),
        "request_sha256": "abc", "wall_ms": 42, "server_ms": 30,
    }
    archive = {"ts": 123, "mode": "SHADOW"}
    monkeypatch.setattr(challenger, "_execute", lambda task: time.sleep(0.15))
    started = time.monotonic()
    assert challenger.dispatch(
        coin="BTC", perception=_perception(), primary=primary, primary_archive=archive,
    ) is True
    assert time.monotonic() - started < 0.1
    assert challenger.drain(timeout_s=2) is True


def test_challenger_timeout_nonfinite_and_unbounded_fall_back(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    _write_config({"challenger": {"model_profile": "challenger"}})
    for raw in (float("inf"), float("-inf"), float("nan"), "1e999",
                10**18, 0, -1, 301, True, False):
        (models / "challenger.json").write_text(json.dumps({
            "model": "mobius-1-flash-FP8",
            "base_url": "http://challenger.test:8097",
            "timeout_s": raw,
        }))
        cfg = challenger.challenger_config()
        assert cfg is not None, raw
        assert cfg["timeout_s"] == challenger._DEFAULT_TIMEOUT_S, raw


def test_dispatch_task_construction_failure_is_fail_safe(monkeypatch):
    def broken_task(**kwargs):
        raise RuntimeError("task construction failed")

    monkeypatch.setattr(challenger, "_make_task", broken_task)
    assert challenger.dispatch(
        coin="BTC", perception=_perception(), primary={}, primary_archive={},
    ) is False


def test_dispatch_thread_start_failure_is_fail_safe(monkeypatch):
    class BadThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread start failed")

    monkeypatch.setattr(challenger, "_workers_started", False)
    monkeypatch.setattr(challenger.threading, "Thread", BadThread)
    monkeypatch.setattr(challenger, "_make_task", lambda **kwargs: {"task": True})
    assert challenger.dispatch(
        coin="BTC", perception=_perception(), primary={}, primary_archive={},
    ) is False


def test_dispatch_queue_full_is_fail_safe(monkeypatch):
    class FullQueue:
        def put_nowait(self, task):
            raise challenger.queue.Full

    monkeypatch.setattr(challenger, "_make_task", lambda **kwargs: {"task": True})
    monkeypatch.setattr(challenger, "_ensure_workers", lambda: True)
    monkeypatch.setattr(challenger, "_queue", FullQueue())
    assert challenger.dispatch(
        coin="BTC", perception=_perception(), primary={}, primary_archive={},
    ) is False


def test_run_now_task_construction_failure_is_fail_safe(monkeypatch):
    def broken_task(**kwargs):
        raise RuntimeError("task construction failed")

    monkeypatch.setattr(challenger, "_make_task", broken_task)
    assert challenger.run_now(
        coin="BTC", perception=_perception(), primary={}, primary_archive={},
    ) is None


def test_run_now_execution_failure_is_fail_safe(monkeypatch):
    monkeypatch.setattr(challenger, "_make_task", lambda **kwargs: {"task": True})

    def broken_execute(task):
        raise RuntimeError("execution failed")

    monkeypatch.setattr(challenger, "_execute", broken_execute)
    assert challenger.run_now(
        coin="BTC", perception=_perception(), primary={}, primary_archive={},
    ) is None


def test_challenger_parse_failure_marks_ok_false(monkeypatch):
    _write_config({
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    primary = {
        "model": "bison-1-iq4xs", "answers": PRIMARY_ANSWERS,
        "raw_parsed": {"verdict": "LONG", "confidence": 0.7},
        "parsed": {"verdict": "LONG", "confidence": 0.7},
        "state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS,
        "request_json": json.dumps({"state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS}),
        "request_sha256": "abc", "wall_ms": 42, "server_ms": 30,
    }
    task = challenger._make_task(
        coin="BTC", perception=_perception(), primary=primary,
        primary_archive={"ts": 123, "mode": "SHADOW"},
    )
    assert task is not None
    monkeypatch.setattr(
        challenger, "_call_systemone",
        lambda *args, **kwargs: (CHALLENGER_ANSWERS, 10, 5),
    )

    def fail_parse(*args, **kwargs):
        raise ValueError("bad typed answer")

    monkeypatch.setattr(challenger.systemone, "verdict_from_answers", fail_parse)
    archives = []
    monkeypatch.setattr(challenger.prompt_log, "record_call", archives.append)
    challenger._execute(task)
    row = list(challenger.iter_rows())[-1]
    assert row["challenger"]["ok"] is False
    assert archives[-1]["challenger_ok"] is False
    assert row["challenger"]["parsed"] is None
    assert "parse:" in row["challenger"]["error"]


@pytest.mark.parametrize("bad_answers", [
    {
        **CHALLENGER_ANSWERS,
        "direction": {
            "type": "choice", "probabilities": {"long": 0.9},
            "choice": "long", "confidence": 0.7,
        },
    },
    {
        **CHALLENGER_ANSWERS,
        "conviction": {
            "type": "score", "probabilities": {},
            "score": 2.0, "confidence": 0.6, "legend": [],
        },
    },
    {
        **CHALLENGER_ANSWERS,
        "news_negative": {"type": "noul", "noul": 0.8},
    },
])
def test_malformed_challenger_typed_answers_are_error_rows(monkeypatch, bad_answers):
    _write_config({
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    primary = {
        "model": "bison-1-iq4xs", "answers": PRIMARY_ANSWERS,
        "raw_parsed": {"verdict": "LONG", "confidence": 0.7},
        "parsed": {"verdict": "LONG", "confidence": 0.7},
        "state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS,
        "request_json": json.dumps(
            {"state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS}
        ),
        "request_sha256": "abc", "wall_ms": 42, "server_ms": 30,
    }
    task = challenger._make_task(
        coin="BTC", perception=_perception(), primary=primary,
        primary_archive={"ts": 123, "mode": "SHADOW"},
    )
    assert task is not None
    monkeypatch.setattr(
        challenger, "_call_systemone",
        lambda *args, **kwargs: (
            bad_answers, 10, 5, "mobius-1-flash-FP8"
        ),
    )
    archives = []
    monkeypatch.setattr(challenger.prompt_log, "record_call", archives.append)
    challenger._execute(task)
    row = list(challenger.iter_rows())[-1]
    assert row["challenger"]["ok"] is False
    assert row["challenger"]["parsed"] is None
    assert row["comparison"]["challenger_verdict"] is None
    assert row["comparison"]["raw_verdict_agreement"] is None
    assert row["log_only"] is True
    assert archives[-1]["challenger_ok"] is False
    assert archives[-1]["parsed"] == {}
    assert "parse:" in row["challenger"]["error"]


@pytest.mark.parametrize("candidate", [{"verdict": "BOGUS"}, ["not", "a", "dict"]])
def test_challenger_invalid_parse_is_durable_no_observation(monkeypatch, candidate):
    _write_config({
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    primary = {
        "model": "bison-1-iq4xs", "answers": PRIMARY_ANSWERS,
        "raw_parsed": {"verdict": "LONG", "confidence": 0.7},
        "parsed": {"verdict": "LONG", "confidence": 0.7},
        "state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS,
        "request_json": json.dumps({"state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS}),
        "request_sha256": "abc", "wall_ms": 42, "server_ms": 30,
    }
    task = challenger._make_task(
        coin="BTC", perception=_perception(), primary=primary,
        primary_archive={"ts": 123, "mode": "SHADOW"},
    )
    assert task is not None
    monkeypatch.setattr(
        challenger, "_call_systemone",
        lambda *args, **kwargs: (CHALLENGER_ANSWERS, 10, 5),
    )
    monkeypatch.setattr(
        challenger.systemone, "verdict_from_answers",
        lambda *args, **kwargs: candidate,
    )
    archives = []
    monkeypatch.setattr(challenger.prompt_log, "record_call", archives.append)

    challenger._execute(task)
    row = list(challenger.iter_rows())[-1]
    assert row["challenger"]["ok"] is False
    assert row["challenger"]["parsed"] is None
    assert row["comparison"]["challenger_verdict"] is None
    assert row["comparison"]["raw_verdict_agreement"] is None
    assert archives[-1]["challenger_ok"] is False
    assert archives[-1]["parsed"] == {}
    assert "parse:" in row["challenger"]["error"]


def test_confirmed_challenger_model_mismatch_is_no_observation(monkeypatch):
    _write_config({
        "challenger": {
            "model": "mobius-1-flash-FP8", "base_url": "http://challenger.test:8097",
        },
    })
    primary = {
        "model": "bison-1-iq4xs", "answers": PRIMARY_ANSWERS,
        "raw_parsed": {"verdict": "LONG", "confidence": 0.7},
        "parsed": {"verdict": "LONG", "confidence": 0.7},
        "state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS,
        "request_json": json.dumps({"state": {"coin": "BTC"}, "questions": SYNTHETIC_QUESTIONS}),
        "request_sha256": "abc", "wall_ms": 42, "server_ms": 30,
    }
    task = challenger._make_task(
        coin="BTC", perception=_perception(), primary=primary,
        primary_archive={"ts": 123, "mode": "SHADOW"},
    )
    assert task is not None
    monkeypatch.setattr(
        challenger, "_call_systemone",
        lambda *args, **kwargs: (CHALLENGER_ANSWERS, 10, 5, "other-model"),
    )

    def forbidden_parse(*args, **kwargs):
        raise AssertionError("wrong-model answers must not be parsed")

    monkeypatch.setattr(challenger.systemone, "verdict_from_answers", forbidden_parse)
    challenger._execute(task)
    row = list(challenger.iter_rows())[-1]
    assert row["challenger"]["ok"] is False
    assert row["challenger"]["error"] == "attribution_mismatch"
    assert row["challenger"]["parsed"] is None
    assert row["comparison"]["challenger_verdict"] is None
