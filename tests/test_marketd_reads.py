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

import pytest

from hermes_trader.client import hl_client as hl
from hermes_trader.client import candlestore

H_MS = 3_600_000


@pytest.fixture(autouse=True)
def _reset_read_latch(monkeypatch):
    """Every pin starts with the breaker disarmed (module-level state)."""
    monkeypatch.setattr(hl, "_READ_LATCH", {"fails": 0, "until": 0.0})
    yield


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


@pytest.mark.parametrize("use_marketd", [False, True])
def test_direct_read_honors_requested_count_and_window(monkeypatch, use_marketd):
    seen = {}
    rows = [{"t": i, "c": 1.0} for i in range(1000)]

    def _series(coin, interval, t0_ms=None, t1_ms=None, limit=None):
        seen.update(coin=coin, interval=interval, t0_ms=t0_ms,
                    t1_ms=t1_ms, limit=limit)
        return rows

    monkeypatch.setattr(candlestore, "series", _series)
    if use_marketd:
        monkeypatch.setenv("HERMES_MARKETD_READS", "on")
        monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
        monkeypatch.setattr(hl, "_get_session",
                            lambda: _Session(ConnectionError("forced fallback")))
    else:
        monkeypatch.delenv("HERMES_MARKETD_READS", raising=False)

    out = hl.fetch_confirmed_series("ETH", "1h", 1)
    assert out == [rows[-1]]
    assert seen["t1_ms"] is not None and seen["t0_ms"] is None
    assert seen["limit"] == 1


@pytest.mark.parametrize("count", [0, -2])
@pytest.mark.parametrize("mode", ["direct", "marketd", "fallback"])
def test_nonpositive_count_returns_empty_without_reads(monkeypatch, count, mode):
    direct_calls = []

    def _series(*args, **kwargs):
        direct_calls.append((args, kwargs))
        return [{"t": 1, "c": 1.0}]

    monkeypatch.setattr(candlestore, "series", _series)
    sess = _Session(_Resp({"bars": []}))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)
    if mode == "direct":
        monkeypatch.delenv("HERMES_MARKETD_READS", raising=False)
    else:
        monkeypatch.setenv("HERMES_MARKETD_READS", "on")
        monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    if mode == "fallback":
        sess.behaviour = ConnectionError("forced fallback")

    assert hl.fetch_confirmed_series("ETH", "1h", count) == []
    assert direct_calls == []
    assert sess.calls == []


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
    assert call["timeout"] == 4.0


def test_marketd_series_is_capped_to_requested_count(monkeypatch):
    monkeypatch.setenv("HERMES_MARKETD_READS", "on")
    monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    monkeypatch.setattr(candlestore, "series",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("direct read must not happen")))
    bars = _bars(10)
    sess = _Session(_Resp({"bars": bars}))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)
    out = hl.fetch_confirmed_series("ETH", "1h", 3)
    assert out == bars[:-1][-3:]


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


# ── audit round-2 pins (I8/F4 breaker, F5 malformed payloads) ──────────

def test_marketd_hang_latches_after_consecutive_failures(monkeypatch):
    monkeypatch.setenv("HERMES_MARKETD_READS", "on")
    monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    monkeypatch.setenv("HERMES_MARKETD_READ_FAILS", "2")
    monkeypatch.setenv("HERMES_MARKETD_READ_SKIP_S", "120")
    want = _marker(monkeypatch)
    sess = _Session(TimeoutError("marketd hang"))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)

    assert hl.fetch_confirmed_series("ETH", "1h", 5) == want   # attempt 1
    assert hl.fetch_confirmed_series("ETH", "1h", 5) == want   # attempt 2 -> latch
    assert hl.fetch_confirmed_series("ETH", "1h", 5) == want   # skipped window
    assert len(sess.calls) == 2                    # third call never touched HTTP
    assert hl._READ_LATCH["until"] > time.time()


@pytest.mark.parametrize("payload", [
    {"bars": [{"o": 1}]},          # KeyError 't'
    {"bars": 42},                  # TypeError (not iterable)
    {"bars": {"t": 1}},            # TypeError (string indices)
])
def test_malformed_marketd_payload_fails_open_not_raises(monkeypatch, payload):
    monkeypatch.setenv("HERMES_MARKETD_READS", "on")
    monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    want = _marker(monkeypatch)
    sess = _Session(_Resp(payload))
    monkeypatch.setattr(hl, "_get_session", lambda: sess)
    # F5: a malformed 200 body must fail open to the direct read, never raise.
    assert hl.fetch_confirmed_series("ETH", "1h", 5) == want


def test_empty_marketd_payload_is_an_answer_not_a_fault(monkeypatch):
    monkeypatch.setenv("HERMES_MARKETD_READS", "on")
    monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    _marker(monkeypatch)                           # direct read WOULD answer
    sess = _Session(_Resp({}))                     # 200, no bars key
    monkeypatch.setattr(hl, "_get_session", lambda: sess)
    assert hl.fetch_confirmed_series("ETH", "1h", 5) == []
    assert sess.calls                              # marketd was asked


def test_marketd_success_resets_the_breaker(monkeypatch):
    monkeypatch.setenv("HERMES_MARKETD_READS", "on")
    monkeypatch.setenv("HERMES_MARKETD_URL", "http://marketd:8300")
    monkeypatch.setenv("HERMES_MARKETD_READ_FAILS", "1")
    want = _marker(monkeypatch)
    monkeypatch.setattr(hl, "_get_session",
                        lambda: _Session(TimeoutError("hang")))
    hl.fetch_confirmed_series("ETH", "1h", 5)      # fail -> latch armed
    assert hl._READ_LATCH["until"] > time.time()

    hl._READ_LATCH["until"] = 0.0                  # skip window elapses
    monkeypatch.setattr(hl, "_get_session",
                        lambda: _Session(_Resp({"bars": _bars(4)})))
    out = hl.fetch_confirmed_series("ETH", "1h", 5)
    assert out and out[0]["t"]                     # marketd served
    assert hl._READ_LATCH == {"fails": 0, "until": 0.0}


# ── I12: the CALL SITE must route through marketd (not just the helper) ──

def _fake_series(calls):
    def fake(coin, interval, count=160):
        calls.append((coin, interval, count))
        n = max(count, 40)
        now = int(time.time() * 1000)
        last = (now // H_MS) * H_MS          # forming bar excluded by t < last
        return [{"t": last - (n - i) * H_MS, "o": 100.0, "h": 101.0,
                 "l": 99.0, "c": 100.0, "v": 1.0} for i in range(n)]
    return fake


def test_decision_voice_calls_marketd_series(monkeypatch):
    calls = []
    monkeypatch.setattr(hl, "fetch_confirmed_series", _fake_series(calls))
    from hermes_trader.agents import decision_voice as dv
    now = int(time.time() * 1000)
    dv._ext_position_fields("BTC", 100.0, now)     # field may be None: fine
    assert calls == [("BTC", "1h", 160)]


def test_chase_shadow_calls_marketd_series(monkeypatch):
    calls = []
    monkeypatch.setattr(hl, "fetch_confirmed_series", _fake_series(calls))
    from hermes_trader.agents import chase_shadow as chs
    chs.log_chase_shadow("FOO", "short", {})       # enabled by default
    assert calls == [("FOO", "1h", 330), ("BTC", "1h", 60)]


def test_skip_window_nonfinite_falls_to_default(monkeypatch):
    # audit round-3: SKIP_S=inf disabled the breaker's expiry permanently;
    # 0/negative would make it expire immediately (skip armed forever).
    monkeypatch.setenv("HERMES_MARKETD_READ_SKIP_S", "inf")
    assert hl._read_skip_s() == 120.0
    monkeypatch.setenv("HERMES_MARKETD_READ_SKIP_S", "nan")
    assert hl._read_skip_s() == 120.0
    monkeypatch.setenv("HERMES_MARKETD_READ_SKIP_S", "0")
    assert hl._read_skip_s() == 120.0
    monkeypatch.setenv("HERMES_MARKETD_READ_SKIP_S", "-5")
    assert hl._read_skip_s() == 120.0
    monkeypatch.setenv("HERMES_MARKETD_READ_SKIP_S", "5")
    assert hl._read_skip_s() == 5.0


def test_read_fail_threshold_clamps_nonpositive(monkeypatch):
    # audit round-3 coverage: max(1, ...) was unpinned; FAILS=0 would latch
    # the breaker on the FIRST fault (0 >= 0) in the mutated build.
    monkeypatch.setenv("HERMES_MARKETD_READ_FAILS", "0")
    assert hl._read_fail_threshold() == 1
    monkeypatch.setenv("HERMES_MARKETD_READ_FAILS", "-1")
    assert hl._read_fail_threshold() == 1
    monkeypatch.setenv("HERMES_MARKETD_READ_FAILS", "3")
    assert hl._read_fail_threshold() == 3
