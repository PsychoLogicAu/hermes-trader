"""Pins for marketd's caller-owned HTTP retry ladder (t_a25c1123)."""

import pytest

from hermes_trader import marketd as md
from hermes_trader.client import hl_client as hl


class _Bucket:
    def __init__(self, available):
        self._available = available

    def acquire(self, weight, max_wait=0):
        return self._available


class _Response:
    def raise_for_status(self):
        return None

    def json(self):
        return {"ok": True}


class _Session:
    def __init__(self):
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append((url, json, timeout))
        return _Response()


def test_no_retry_https_adapter_and_legacy_adapter_are_distinct():
    no_retry = hl._get_session_no_retry()
    adapter = no_retry.get_adapter("https://api.hyperliquid.xyz/info")
    assert getattr(adapter.max_retries, "total", 0) == 0
    http_adapter = no_retry.get_adapter("http://marketd/info")
    assert getattr(http_adapter.max_retries, "total", 0) == 0
    assert no_retry is hl._get_session_no_retry()

    legacy = hl._get_session()
    legacy_adapter = legacy.get_adapter("https://api.hyperliquid.xyz/info")
    assert getattr(legacy_adapter.max_retries, "total", None) == 2


def test_http_post_budget_exception_and_legacy_none(monkeypatch):
    monkeypatch.delenv("HERMES_HL_SOURCE", raising=False)
    monkeypatch.setattr(hl, "_HL_LIMITER", _Bucket(False))
    payload = {"type": "clearinghouseState"}
    with pytest.raises(hl.RateBudgetExhausted):
        hl._http_post("/info", payload, budget_wait=0.0, raise_on_budget=True)
    # Existing callers retain the original None-on-budget-refusal contract.
    assert hl._http_post("/info", payload, budget_wait=0.0) is None


def test_http_post_uses_no_retry_session_when_requested(monkeypatch):
    monkeypatch.delenv("HERMES_HL_SOURCE", raising=False)
    monkeypatch.setattr(hl, "_HL_LIMITER", _Bucket(True))
    legacy = _Session()
    no_retry = _Session()
    monkeypatch.setattr(hl, "_get_session", lambda: legacy)
    monkeypatch.setattr(hl, "_get_session_no_retry", lambda: no_retry)
    result = hl._http_post("/info", {"type": "clearinghouseState"},
                           retry_transport=False)
    assert result == {"ok": True}
    assert len(no_retry.calls) == 1
    assert legacy.calls == []


def test_marketd_real_acquire_race_refunds_zero_egress(monkeypatch):
    """Exercise the real _http_post path: preflight passes, acquire then fails."""
    class RacingBucket:
        def __init__(self):
            self._acquires = iter([False, True])
            self.calls = 0

        def available(self):
            return 600.0

        def acquire(self, weight, max_wait=0):
            self.calls += 1
            return next(self._acquires, True)

    bucket = RacingBucket()
    session = _Session()
    md._RESERVE.clear()
    md.STATS.reset()
    md._LOG503_STATE.clear()
    monkeypatch.setattr(hl, "_HL_LIMITER", bucket)
    monkeypatch.setattr(md, "HL_LIMITER", bucket)
    monkeypatch.setattr(hl, "_get_session_no_retry", lambda: session)
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.delenv("HERMES_HL_SOURCE", raising=False)
    result = md._clearinghouse_state_upstream(
        {"type": "clearinghouseState", "user": "0xreal-race"},
        "main", {"fetch": True, "consumer_caps": {"main": 4}}, 2)
    assert result == {"ok": True}
    assert bucket.calls == 2
    assert len(session.calls) == 1  # only the successful acquire reached HTTP
    assert md._cap_used("main") == 2.0
    md._RESERVE.clear()


def test_fetch_account_state_distinguishes_failure_from_empty(monkeypatch):
    def failed_post(path, payload, timeout=5, **kw):
        if payload["type"] == "clearinghouseState":
            return None
        return {"balances": []}

    monkeypatch.setattr(hl, "_http_post", failed_post)
    state = hl.fetch_account_state("0xUSER")
    assert state["fetch_failed"] is True
    assert state["main_fetch_failed"] is True

    # Contract change: missing assetPositions is a failed read, not an empty
    # valid account.  A valid empty control must include an explicit empty list.
    monkeypatch.setattr(hl, "_http_post", lambda *a, **k: {})
    state = hl.fetch_account_state("0xUSER")
    assert state["fetch_failed"] is True
    assert state["main_fetch_failed"] is True

    def empty_post(path, payload, timeout=5, **kw):
        if payload["type"] == "clearinghouseState":
            return {"marginSummary": {"accountValue": "0", "totalNtlPos": "0",
                                     "totalMarginUsed": "0"}, "assetPositions": []}
        return {"balances": []}

    monkeypatch.setattr(hl, "_http_post", empty_post)
    state = hl.fetch_account_state("0xUSER")
    assert state["fetch_failed"] is False
    assert state["main_fetch_failed"] is False


def test_fetch_account_state_prefailed_dex_is_not_queried(monkeypatch):
    from hermes_trader.client import universe

    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(payload.copy())
        if payload["type"] == "clearinghouseState":
            return {"marginSummary": {"accountValue": "0", "totalNtlPos": "0",
                                     "totalMarginUsed": "0"}, "assetPositions": []}
        return {"balances": []}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    monkeypatch.setattr(universe, "list_hip3_dexes", lambda: ["xyz", "flx"])
    state = hl.fetch_account_state(
        "0xUSER", include_hip3=True, prefailed_dexes={"xyz"})
    dex_calls = [p["dex"] for p in calls if p.get("dex")]
    assert dex_calls == ["flx"]
    assert state["failed_dexes"] == {"xyz"}
    assert state["queried_dexes"] == {"", "flx"}
    assert state["main_fetch_failed"] is False
    assert state["fetch_failed"] is True


def test_fetch_account_state_spot_failure_is_main_failure(monkeypatch):
    def fake_post(path, payload, timeout=5, **kw):
        if payload["type"] == "clearinghouseState":
            return {"marginSummary": {"accountValue": "0", "totalNtlPos": "0",
                                     "totalMarginUsed": "0"}, "assetPositions": []}
        return None

    monkeypatch.setattr(hl, "_http_post", fake_post)
    state = hl.fetch_account_state("0xUSER")
    assert state["fetch_failed"] is True
    assert state["main_fetch_failed"] is True
