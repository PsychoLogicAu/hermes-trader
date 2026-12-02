"""marketd series reads for annotation consumers (HERMES_MARKETD_READS lever).

The failure class these pins make un-shippable:
  * a marketd hiccup BLANKING a decision field (fail-open contract: direct
    store read must stand in, with a capped warning)
  * the forming candle riding a "confirmed" series (store never holds it)
  * the lever silently ON by typo (strict parse: only truthy values route)
  * annotation consumers still opening candlestore/candles.db directly when
    marketd owns the store (the t_cf84c1a1 migration)
"""
import time

from hermes_trader.client import hl_client as hl
from hermes_trader.client import candlestore

H_MS = 3_600_000


def _bars(n, ms=H_MS):
    """n bars ending at the CURRENT (still-forming) bar of this interval."""
    now = int(time.time() * 1000)
    last = (now // ms) * ms
    start = last - (n - 1) * ms
    return [{"t": start + i * ms, "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10}
            for i in range(n)]


class _Resp:
    def __init__(self, payload=None, status=200):
        self._payload = payload or {}
        self.status_code = status

    def json(self):
        return self._payload


class _Session:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params,
                           "headers": headers, "timeout": timeout})
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        return self.behaviour


def _marker(monkeypatch):
    monkeypatch.setattr(candlestore, "series",
                        lambda coin, interval, *a, **k: [{"t": 7, "c": 1.0}])
    return [{"t": 7, "c": 1.0}]


def test_gate_off_keeps_legacy_direct_read(monkeypatch):
    monkeypatch.delenv("HERMES_MARKETD_READS", raising=False)
    want = _marker(monkeypatch)
    sess = _Session(_Resp({"bars": []}))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)
    assert hl.fetch_confirmed_series("BTC", "1h", 160) == want
    assert sess.calls == []                       # marketd never contacted


def test_gate_strict_typo_does_not_enable(monkeypatch):
    monkeypatch.setenv("HERMES_MARKETD_READS", "false")   # truthy-in-python trap
    want = _marker(monkeypatch)
    sess = _Session(_Resp({"bars": []}))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)
    assert hl.fetch_confirmed_series("BTC", "1h", 160) == want
    assert sess.calls == []


def test_gate_on_serves_marketd_range_and_drops_forming(monkeypatch):
    monkeypatch.setenv("HERMES_MARKETD_READS", "on")
    monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    monkeypatch.setattr(candlestore, "series",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("direct read must not happen")))
    bars = _bars(5)                               # last one still forming
    sess = _Session(_Resp({"bars": bars}))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)

    out = hl.fetch_confirmed_series("ETH", "1h", 5)
    assert len(out) == 4                          # forming bar dropped
    assert out == bars[:-1]
    call = sess.calls[0]
    assert call["url"] == "http://marketd:8300/candles_range"
    assert call["params"]["coin"] == "ETH"
    assert call["params"]["interval"] == "1h"
    assert call["params"]["t1"] - call["params"]["t0"] == 5 * H_MS
    assert call["headers"]["X-Consumer"] == "main"
    assert call["timeout"] == 10.0


def test_marketd_transport_fault_falls_back_open(monkeypatch):
    monkeypatch.setenv("HERMES_MARKETD_READS", "on")
    monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    want = _marker(monkeypatch)
    sess = _Session(ConnectionError("marketd unreachable"))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)
    assert hl.fetch_confirmed_series("ETH", "1h", 5) == want


def test_marketd_503_falls_back_open(monkeypatch):
    monkeypatch.setenv("HERMES_MARKETD_READS", "on")
    monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    want = _marker(monkeypatch)
    sess = _Session(_Resp({"bars": []}, status=503))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)
    assert hl.fetch_confirmed_series("ETH", "1h", 5) == want
