"""Replay attribution metadata, quarantine, and legacy-fake pins."""

import json
import urllib.request
import pytest
from types import SimpleNamespace

from hermes_trader.agents import decision_voice as dv
from scripts import llm_ab_replay as replay


def _answers():
    return {
        "direction": {
            "type": "choice", "probabilities": {"long": 0.8, "short": 0.05, "none": 0.15},
            "choice": "long", "confidence": 0.7,
        },
        "conviction": {
            "type": "score", "probabilities": {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
            "score": 2.0, "confidence": 0.6, "legend": [],
        },
        "trap": {"type": "noul", "noul": 0.1},
        "news_negative": {"type": "noul", "noul": 0.0},
    }


TYPED_QUESTIONS = {
    "direction": {
        "type": "choice",
        "criteria": {"long": "long", "short": "short", "none": "none"},
    },
    "conviction": {"type": "score", "criteria": ["0", "1", "2", "3", "4"]},
    "trap": {"type": "noul"},
}


def _typed_row(pid="p"):
    blob = json.dumps({
        "state": {"coin": "BTC", "mid": 50000.0},
        "questions": TYPED_QUESTIONS,
    })
    return {
        "perception_id": pid, "coin": "BTC", "ts": 1,
        "system_prompt": None, "user_message": blob,
    }


def _replay_args():
    return SimpleNamespace(
        concurrency=1, inject_vwap=False, fade_mode=None, strip_fields=None,
        profile_shape=None, only_vwap_episodes=False, ext_fields="none",
        strip_ext=False, arm="review",
    )


def _props_ok(monkeypatch):
    class PropsResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"model_path": "expected-model"}).encode()

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *args, **kwargs: PropsResponse(),
    )


def _arm():
    return {
        "kind": "systemone", "base_url": "http://fake",
        "model": "expected-model", "expect_model_path": "expected-model",
    }


def test_prep_carries_response_attribution(tmp_path, monkeypatch):
    row = {
        "role": "primary", "mode": "LIVE", "perception_id": "p", "ts": 1,
        "coin": "BTC", "system_prompt": "system", "user_message": "user",
        "model": "configured-seat", "response_model": "actual-seat",
        "attribution_verified": False, "parsed": {"verdict": "LONG"},
        "request_complete": True, "response_complete": True,
    }
    monkeypatch.setattr(replay, "COHORT", tmp_path / "cohort.jsonl")
    monkeypatch.setattr(replay, "iter_archive_rows", lambda: iter([row]))
    replay.cmd_prep(None)
    got = json.loads(replay.COHORT.read_text().strip())
    assert got["model_incumbent"] == "configured-seat"
    assert got["response_model"] == "actual-seat"
    assert got["attribution_verified"] is False


def test_systemone_arm_mismatch_is_rejected_before_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "SCRATCH", tmp_path)
    _props_ok(monkeypatch)

    def fake_call(base_url, api_key, model, state, questions,
                  timeout_s=30.0, metadata=None):
        metadata["model"] = "other-model"
        return _answers(), 12, 7

    monkeypatch.setattr(dv, "call_systemone", fake_call)

    def forbidden_parse(*args, **kwargs):
        raise AssertionError("wrong-model answers must not be parsed")

    monkeypatch.setattr(dv, "verdict_from_answers", forbidden_parse)
    replay._replay_systemone(
        _replay_args(), _arm(), "", [_typed_row()], set(), "review",
    )
    got = json.loads(replay.results_path("review").read_text().strip())
    assert "arm response model mismatch" in got["error"]
    assert got["response_model"] == "other-model"
    assert got["attribution_verified"] is False
    assert "parsed" not in got


def test_legacy_call_fake_stays_unverified_but_remains_replayable(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "SCRATCH", tmp_path)
    _props_ok(monkeypatch)

    def old_fake(base_url, api_key, model, state, questions, timeout_s=30.0):
        return _answers(), 12, 7

    monkeypatch.setattr(dv, "call_systemone", old_fake)
    replay._replay_systemone(
        _replay_args(), _arm(), "", [_typed_row()], set(), "review",
    )
    got = json.loads(replay.results_path("review").read_text().strip())
    assert got["parsed"]["verdict"] == "LONG"
    assert got["response_model"] is None
    assert got["attribution_verified"] is None


def test_score_quarantines_confirmed_incumbent_mismatch(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(replay, "SCRATCH", tmp_path)
    monkeypatch.setattr(replay, "COHORT", tmp_path / "cohort.jsonl")
    monkeypatch.setattr(replay, "ARMS_FILE", tmp_path / "arms.json")
    monkeypatch.setattr(replay, "LEDGER", tmp_path / "ledger.jsonl")
    cohort_rows = [
        {
            "perception_id": "bad", "ts": 1, "coin": "BTC", "mid": 100,
            "model_incumbent": "configured-seat", "response_model": "other-seat",
            "attribution_verified": False,
            "incumbent_parsed": {"verdict": "LONG"}, "incumbent_wall_ms": 10,
        },
        {
            "perception_id": "unknown", "ts": 2, "coin": "BTC", "mid": 100,
            "model_incumbent": "configured-seat", "response_model": None,
            "attribution_verified": None,
            "incumbent_parsed": {"verdict": "PASS"}, "incumbent_wall_ms": 10,
        },
    ]
    replay.COHORT.write_text("".join(json.dumps(r) + "\n" for r in cohort_rows))
    result_rows = [
        {
            "perception_id": "bad", "arm": "arm", "coin": "BTC", "ts": 1,
            "model": "arm-model", "response_model": "arm-model",
            "attribution_verified": True, "wall_ms": 10,
            "parsed": {"verdict": "LONG"},
        },
        {
            "perception_id": "unknown", "arm": "arm", "coin": "BTC", "ts": 2,
            "model": "arm-model", "response_model": "arm-model",
            "attribution_verified": True, "wall_ms": 10,
            "parsed": {"verdict": "PASS"},
        },
    ]
    replay.results_path("arm").write_text(
        "".join(json.dumps(r) + "\n" for r in result_rows)
    )
    replay.ARMS_FILE.write_text(json.dumps({"arms": [{"tag": "arm", "kind": "systemone"}]}))
    replay.LEDGER.write_text("")

    cohort = {r["perception_id"]: r for r in cohort_rows}
    assert [r["perception_id"] for r in replay._scoreable_rows(result_rows, cohort)] == ["unknown"]
    replay.cmd_score(SimpleNamespace(arm="arm"))
    assert "n=1" in capsys.readouterr().out


@pytest.mark.parametrize("malformed_answers", [{}, []])
def test_typed_replay_malformed_answers_are_error_rows_not_pass(
    tmp_path, monkeypatch, malformed_answers,
):
    monkeypatch.setattr(replay, "SCRATCH", tmp_path)
    _props_ok(monkeypatch)

    def fake_call(base_url, api_key, model, state, questions,
                  timeout_s=30.0, metadata=None):
        metadata["model"] = model
        return malformed_answers, 12, 7

    monkeypatch.setattr(dv, "call_systemone", fake_call)
    replay._replay_systemone(
        _replay_args(), _arm(), "", [_typed_row()], set(), "review",
    )
    got = json.loads(replay.results_path("review").read_text().strip())
    assert "invalid typed answers" in got["error"]
    assert "parsed" not in got
    assert "dv_answers" not in got


@pytest.mark.parametrize("malformed_answers", [
    {
        **_answers(),
        "direction": {
            "type": "choice", "probabilities": {"long": 0.9},
            "choice": "long", "confidence": 0.7,
        },
    },
    {
        **_answers(),
        "conviction": {
            "type": "score", "probabilities": {},
            "score": 2.0, "confidence": 0.6, "legend": [],
        },
    },
    {
        **_answers(),
        "news_negative": {"type": "noul", "noul": 0.8},
    },
])
def test_typed_replay_malformed_shape_or_unrequested_extra_is_error_row(
    tmp_path, monkeypatch, malformed_answers,
):
    monkeypatch.setattr(replay, "SCRATCH", tmp_path)
    _props_ok(monkeypatch)

    def fake_call(base_url, api_key, model, state, questions,
                  timeout_s=30.0, metadata=None):
        metadata["model"] = model
        return malformed_answers, 12, 7

    monkeypatch.setattr(dv, "call_systemone", fake_call)
    replay._replay_systemone(
        _replay_args(), _arm(), "", [_typed_row()], set(), "review",
    )
    got = json.loads(replay.results_path("review").read_text().strip())
    assert "invalid typed answers" in got["error"]
    assert "parsed" not in got
    assert "dv_answers" not in got


def test_score_filter_rejects_invalid_answers_and_error_markers():
    cohort = {"p": {"perception_id": "p", "incumbent_parsed": {"verdict": "PASS"}}}
    rows = [
        {"perception_id": "p", "parsed": {"verdict": "PASS"}, "dv_answers": {}},
        {"perception_id": "p", "parsed": {"verdict": "PASS"}, "error": False},
        {"perception_id": "p", "parsed": {"verdict": "PASS"}},
    ]
    kept = replay._scoreable_rows(rows, cohort)
    assert kept == [rows[2]]
