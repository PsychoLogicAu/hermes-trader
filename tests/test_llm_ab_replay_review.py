"""Regression pins for SystemOne archive prep and fail-closed replay."""

import json
import urllib.request
from types import SimpleNamespace

from hermes_trader.agents import decision_voice as dv
from scripts import llm_ab_replay as replay


def _answers():
    return {
        "direction": {
            "type": "choice",
            "probabilities": {"long": 0.8, "short": 0.05, "none": 0.15},
            "choice": "long", "confidence": 0.7,
        },
        "conviction": {
            "type": "score",
            "probabilities": {0: 0.0, 1: 0.0, 2: 0.2, 3: 0.6, 4: 0.2},
            "score": 2.0, "confidence": 0.6, "legend": [],
        },
        "trap": {"type": "noul", "noul": 0.1},
        "news_negative": {"type": "noul", "noul": 0.0},
    }


def _row(pid, system_prompt, user_message, **flags):
    row = {
        "role": "primary", "mode": "LIVE", "perception_id": pid,
        "ts": 1, "coin": "BTC", "system_prompt": system_prompt,
        "user_message": user_message, "parsed": {"verdict": "PASS"},
    }
    row.update(flags)
    return row


def test_prep_accepts_complete_typed_rows_and_skips_incomplete(tmp_path, monkeypatch):
    blob = json.dumps({
        "state": {"coin": "BTC", "mid": 50000.0},
        "questions": {"direction": {}},
    })
    complete = {
        "request_complete": True, "request_truncated": False,
        "response_complete": True, "response_truncated": False,
    }
    rows = [
        _row("typed", None, blob, **complete),
        _row("chat", "system prompt", "chat user prompt", **complete),
        _row("clipped", None, blob + "…[TRUNCATED]",
             request_complete=False, request_truncated=True,
             response_complete=True, response_truncated=False),
        _row("state-only", None, json.dumps({"state": {}}), **complete),
        _row("bad-response", None, blob,
             request_complete=True, request_truncated=False,
             response_complete=False, response_truncated=True),
    ]
    monkeypatch.setattr(replay, "COHORT", tmp_path / "cohort.jsonl")
    monkeypatch.setattr(replay, "iter_archive_rows", lambda: iter(rows))
    replay.cmd_prep(None)
    got = [json.loads(line) for line in replay.COHORT.read_text().splitlines()]
    assert [row["perception_id"] for row in got] == ["typed", "chat"]
    assert got[0]["system_prompt"] is None
    assert got[0]["user_message"] == blob
    assert got[0]["request_complete"] is True
    assert got[1]["system_prompt"] == "system prompt"


def test_systemone_replay_rejects_invalid_blob_without_chat_fallback(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(replay, "SCRATCH", tmp_path)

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
    calls = []

    def fake_call(base_url, api_key, model, state, questions, timeout_s=30.0):
        calls.append({"state": state, "questions": questions})
        return _answers(), 12, 7

    monkeypatch.setattr(dv, "call_systemone", fake_call)

    def no_reconstruct(*args, **kwargs):
        raise AssertionError("chat reconstruction must not be used for a typed row")

    monkeypatch.setattr(replay, "_state_from_prompt", no_reconstruct)
    monkeypatch.setattr(dv, "build_questions", no_reconstruct)
    valid_questions = {
        "direction": {
            "type": "choice",
            "criteria": {"long": "long", "short": "short", "none": "none"},
        },
        "conviction": {"type": "score", "criteria": ["0", "1", "2", "3", "4"]},
        "trap": {"type": "noul"},
    }
    valid_blob = json.dumps({
        "state": {"coin": "BTC", "mid": 50000.0},
        "questions": valid_questions,
    })
    complete = {
        "request_complete": True, "request_truncated": False,
        "response_complete": True, "response_truncated": False,
    }
    rows = [
        _row("invalid", None, json.dumps({"state": {}}), **complete),
        _row("valid", None, valid_blob, **complete),
    ]
    args = SimpleNamespace(
        concurrency=1, inject_vwap=False, fade_mode=None, strip_fields=None,
        profile_shape=None, only_vwap_episodes=False, ext_fields="none",
        strip_ext=False, arm="review",
    )
    arm = {
        "kind": "systemone", "base_url": "http://fake",
        "model": "expected-model", "expect_model_path": "expected-model",
    }
    replay._replay_systemone(args, arm, "", rows, set(), "review")
    got = [json.loads(line) for line in
           (tmp_path / "_ab_review_results.jsonl").read_text().splitlines()]
    assert len(got) == 2
    assert "invalid or incomplete systemone typed blob" in got[0]["error"]
    assert "parsed" not in got[0]
    assert got[1]["parsed"]["verdict"] == "LONG"
    assert len(calls) == 1
    assert calls[0]["state"]["coin"] == "BTC"
    assert calls[0]["questions"] == valid_questions
