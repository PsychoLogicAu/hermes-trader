"""W2 consumer-seam pins (docs/MARKETD.md §4, t_4745c540).

The seam lives at hl_client._http_post — the single choke point every /info
call in the fleet shares (candles, mids, ctx/universe, account reads, and
exchange.py's one openOrders read). These pins guard the P2 rollback
posture: default-direct is byte-identical; proxy-served never double-meters;
proxy-DOWN degrades to legacy direct; proxy-503 never fires at HL directly;
/exchange never proxied.
"""
import pytest
import requests

from hermes_trader.client import hl_client as hl
from hermes_trader.client.rate_limit import HL_LIMITER


class FakeResp:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "payload": json,
                           "headers": headers, "timeout": timeout})
        item = self.script.pop(0) if self.script else FakeResp(body=[])
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture()
def seam(monkeypatch):
    monkeypatch.delenv("HERMES_HL_SOURCE", raising=False)
    monkeypatch.delenv("HERMES_MARKETD_URL", raising=False)
    monkeypatch.delenv("HERMES_MARKETD_TIMEOUT_S", raising=False)
    fake = FakeSession([])
    monkeypatch.setattr(hl, "_get_session", lambda: fake)
    return fake


PROXY = "http://marketd:8300"


def test_default_is_direct_no_proxy_call(seam, monkeypatch):
    out = hl._http_post("/info", {"type": "allMids"})
    assert seam.calls[0]["url"] == hl.HL_API + "/info"
    assert "X-Consumer" not in (seam.calls[0]["headers"] or {})


def test_proxy_success_headers_and_payload(seam, monkeypatch):
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    seam.script = [FakeResp(200, {"BTC": "100"})]
    out = hl._http_post("/info", {"type": "allMids"})
    assert out == {"BTC": "100"}
    c = seam.calls[0]
    assert c["url"] == PROXY + "/info"
    assert c["headers"]["X-Consumer"] == "main"
    assert c["payload"] == {"type": "allMids"}


def test_exchange_never_proxied(seam, monkeypatch):
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    seam.script = [FakeResp(200, {})]
    hl._http_post("/exchange", {"type": "orderAsgn"})
    assert seam.calls[0]["url"] == hl.HL_API + "/exchange"


def test_proxy_down_falls_back_to_direct(seam, monkeypatch):
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    seam.script = [requests.exceptions.ConnectionError("refused"),
                   FakeResp(200, {"BTC": "1"})]
    out = hl._http_post("/info", {"type": "allMids"})
    assert out == {"BTC": "1"}
    assert seam.calls[0]["url"] == PROXY + "/info"
    assert seam.calls[1]["url"] == hl.HL_API + "/info"


def test_proxy_503_no_direct_fire(seam, monkeypatch):
    # marketd metered the shared budget dry; firing at HL is the 429 class
    # the meter exists to prevent. Consumer sees exactly local-exhaustion
    # semantics (None -> its own retry/backoff).
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    seam.script = [FakeResp(503, {"detail": "preflight"})]
    assert hl._http_post("/info", {"type": "candleSnapshot"}) is None
    assert len(seam.calls) == 1


def test_proxy_4xx_dropped_not_retried_at_hl(seam, monkeypatch):
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    seam.script = [FakeResp(400, {"detail": "not whitelisted"})]
    assert hl._http_post("/info", {"type": "fronom"}) is None
    assert len(seam.calls) == 1


def test_source_proxy_without_url_fails_safe(seam, monkeypatch):
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    seam.script = [FakeResp(200, {"ok": True})]
    out = hl._http_post("/info", {"type": "allMids"})
    assert out == {"ok": True}
    assert seam.calls[0]["url"] == hl.HL_API + "/info"


def test_local_bucket_not_consumed_when_proxied(seam, monkeypatch):
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    before = HL_LIMITER.available()
    hl._http_post("/info", {"type": "metaAndAssetCtxs"})   # weight 20
    after = HL_LIMITER.available()
    assert after > before - 1.0      # nothing deducted (refill noise only)


def test_local_bucket_consumed_on_fallback(seam, monkeypatch):
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    seam.script = [requests.exceptions.ConnectionError("down"),
                   FakeResp(200, [])]
    before = HL_LIMITER.available()
    hl._http_post("/info", {"type": "metaAndAssetCtxs"})   # weight 20
    after = HL_LIMITER.available()
    assert after < before - 19.0     # legacy path metered properly


def test_candles_parse_proxy_wire(seam, monkeypatch):
    # marketd serves model-dumped FLOATS, HL serves strings; the shared
    # Candle parse path must accept both (W2 audit item I7 parity).
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    t = 1_700_000_000_000
    seam.script = [FakeResp(200, [
        {"t": t, "o": 1.5, "h": 2.5, "l": 0.5, "c": 1.5, "v": 10.0},
    ])]
    out = hl.fetch_hl_candles("PARITY", "5m", 1)
    assert len(out) == 1 and out[0].o == 1.5


def test_consumer_attribution_env_override(seam, monkeypatch):
    # audit-2 F4: attribution must distinguish processes — the variant will
    # set HERMES_MARKETD_CONSUMER=variant; default stays 'main'.
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    monkeypatch.setenv("HERMES_MARKETD_CONSUMER", "variant")
    seam.script = [FakeResp(200, {})]
    hl._http_post("/info", {"type": "allMids"})
    assert seam.calls[0]["headers"]["X-Consumer"] == "variant"


def test_consumer_env_invalid_chars_attributes_main(seam, monkeypatch):
    # audit-3 F3: a malformed HERMES_MARKETD_CONSUMER (newline) must not
    # take the proxy path down via requests InvalidHeader (that surfaces
    # as 'marketd unreachable' and bypasses the fleet meter via direct
    # fallback). Validation attributes 'main' instead and still proxies.
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    monkeypatch.setenv("HERMES_MARKETD_CONSUMER", "bad\nvalue")
    seam.script = [FakeResp(200, {})]
    out = hl._http_post("/info", {"type": "allMids"})
    assert out is not None
    assert seam.calls[0]["url"] == PROXY + "/info"
    assert seam.calls[0]["headers"]["X-Consumer"] == "main"


def test_503_log_storm_capped_to_one_per_minute(seam, monkeypatch, caplog):
    # owner-spotted spam (2026-11-30): backfill storm = thousands of INFO
    # 503 lines/hour consumer-side. One line per 60s + suppressed count;
    # the (True, None) contract per call is unchanged.
    import logging as _logging
    monkeypatch.setattr(hl, "_LOG503_STATE", {})
    monkeypatch.setenv("HERMES_HL_SOURCE", "proxy")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY)
    seam.script = [FakeResp(503, {}) for _ in range(6)]
    with caplog.at_level(_logging.INFO, logger="hermes_trader.client.hl_client"):
        for _ in range(5):
            assert hl._http_post("/info", {"type": "candleSnapshot"}) is None
        # round-4 minor: slots are PER ptype — a second storming ptype must
        # get its own line immediately, not hide behind candleSnapshot's slot
        assert hl._http_post("/info", {"type": "allMids"}) is None
    infos = [r.getMessage() for r in caplog.records
             if r.levelno == _logging.INFO and "503" in r.getMessage()]
    assert len(infos) == 2, infos          # one per ptype, not one global
    assert hl._LOG503_STATE["candleSnapshot"]["suppressed"] == 4  # carried


def test_source_case_and_whitespace_tolerant(seam, monkeypatch):
    monkeypatch.setenv("HERMES_HL_SOURCE", " PROXY ")
    monkeypatch.setenv("HERMES_MARKETD_URL", PROXY + "/")
    seam.script = [FakeResp(200, {})]
    hl._http_post("/info", {"type": "allMids"})
    assert seam.calls[0]["url"] == PROXY + "/info"   # trailing slash normalized
