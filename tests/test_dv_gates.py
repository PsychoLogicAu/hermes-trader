"""Shared primary route_verdict regressions after observer retirement."""
from __future__ import annotations

from hermes_trader.agents import executor


def _analysis(**over):
    analysis = {
        "id": "a1", "coin": "TEST", "verdict": "LONG", "side": "long",
        "confidence": 0.80, "composite_score": 55, "entry_px": 100.0,
        "perception_id": "pid-primary-1",
    }
    analysis.update(over)
    return analysis


def _rec_close(coin, reason):
    return {"coin": coin, "reason": reason}


def test_route_verdict_primary_close_not_re_tagged(monkeypatch):
    """A primary CLOSE keeps its ai_close identity and routing."""
    monkeypatch.setattr(executor, "_ai_close_slot_defer_check", lambda c: None)
    analysis = _analysis(verdict="CLOSE")
    result = executor.route_verdict(
        analysis, execute_fn=lambda x: None, close_fn=_rec_close)
    assert result["action"] == "close"
    assert "close_source" not in result
    assert result["result"]["reason"].startswith("ai_close")


def test_route_verdict_no_spec_routes_normally():
    analysis = _analysis()  # verdict LONG, with no observer close spec
    executed = []
    result = executor.route_verdict(
        analysis, execute_fn=lambda x: executed.append(x), close_fn=_rec_close)
    assert result["action"] == "execute" and executed
