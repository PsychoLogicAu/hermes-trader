"""marketd W1 pins (docs/MARKETD.md, t_4745c540).

The failure class these tests exist to make un-shippable:
  * two fleet fetchers/writers on one egress IP (double-writer guard)
  * marketd spending HL weight while the fleet isn't cut over (P0 posture)
  * persisting candleSnapshot's forming bar through the proxy
  * per-consumer fan-out NOT deduping (the very reason marketd exists)
  * a dry bucket burning _http_post's retry budget instead of answering 503

No real HL is ever contacted: hl_client._http_post is faked at the seam
every consumer path (fetch_hl_candles included) runs through.
"""
import json
import logging
import threading
import time

from collections import deque

import pytest
from fastapi.testclient import TestClient

from hermes_trader import marketd as md
from hermes_trader.agents import config_store
from hermes_trader.client import candlestore as cs
from hermes_trader.client import hl_client as hl
from hermes_trader.client.rate_limit import TokenBucket, endpoint_weight

MS5 = 300_000


def _bars(n, interval_ms=MS5):
    """n bars ending at the CURRENT (still-forming) bar of this interval."""
    now_ms = int(time.time() * 1000)
    last = (now_ms // interval_ms) * interval_ms
    t0 = last - (n - 1) * interval_ms
    return [
        {"t": t0 + i * interval_ms, "o": "1", "h": "2", "l": "0.5",
         "c": "1.5", "v": "10"}
        for i in range(n)
    ]


def _form_t():
    return (int(time.time() * 1000) // MS5) * MS5


@pytest.fixture()
def env(tmp_path, monkeypatch):
    agent_cfg = tmp_path / "agent-config.json"
    agent_cfg.write_text(json.dumps({"candle_store": {"enabled": False}}))
    md_cfg = tmp_path / "marketd-config.json"
    md_cfg.write_text(json.dumps({}))
    monkeypatch.setattr(config_store, "CONFIG_PATH", str(agent_cfg))
    monkeypatch.setenv("HERMES_CANDLESTORE_DIR", str(tmp_path / "cstore"))
    monkeypatch.setenv("HERMES_MARKETD_CONFIG", str(md_cfg))

    cs.reset_store()
    hl._CANDLE_WINDOWS.clear()
    md._SNAP_CACHE.clear()
    md._ACCT_CACHE.clear()
    md._FLIGHT.clear()
    md._FLIGHT_WAITERS.clear()
    md._FLIGHT_FAILURE.clear()
    md._FAILED_FLIGHT.clear()
    md._MD_CACHE.update(at=0.0, val=None)
    md._LOG503_STATE.clear()
    md._RESERVE.clear()
    md._RETENTION_AT["at"] = 0.0
    md.STATS.reset()

    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(payload)
        payload["_kw"] = kw  # pins (budget_wait contract) inspect this
        t = payload.get("type")
        if t == "candleSnapshot":
            return _bars(100)
        if t == "allMids":
            return {"BTC": "100.0"}
        if t == "clearinghouseState":
            return {"marginSummary": {"accountValue": "42"}}
        return {}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    yield {"calls": calls, "agent_cfg": agent_cfg, "md_cfg": md_cfg}
    cs.reset_store()
    hl._CANDLE_WINDOWS.clear()


@pytest.fixture()
def client(env):
    with TestClient(md.app) as c:
        yield c


def _set_md(env, cfg):
    env["md_cfg"].write_text(json.dumps(cfg))
    md._MD_CACHE.update(at=0.0, val=None)


def _agent_store_enabled(env):
    env["agent_cfg"].write_text(json.dumps({"candle_store": {"enabled": True}}))
    cs.reset_store()  # also resets the hot _cfg cache


# ── posture: default is P0 (no weight, store-confirmed only) ────────────

def test_default_posture_never_spends_candle_weight(client, env):
    st = cs.get_store()
    assert st is not None
    st.upsert_bars("BTC", "5m", _bars(10))  # last one forming: not stored
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 10},
                   headers={"X-Consumer": "ops"})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "store-confirmed"
    assert body["partial"] is False
    assert len(body["bars"]) == 9          # confirmed only
    # ZERO candleSnapshot calls: the P0 posture is weightless
    assert not [c for c in env["calls"]
                if c.get("type") == "candleSnapshot"]


# ── whitelist + wire format ─────────────────────────────────────────────

def test_unknown_type_rejected_no_upstream(client, env):
    r = client.post("/info", json={"type": "fronom"})
    assert r.status_code == 400
    assert env["calls"] == []


def test_post_info_candle_count_derivation(client, env):
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    _agent_store_enabled(env)
    now = int(time.time() * 1000)
    r = client.post("/info", json={"type": "candleSnapshot", "req": {
        "coin": "BTC", "interval": "5m",
        "startTime": now - 10 * MS5, "endTime": now}})
    assert r.status_code == 200
    bars = r.json()
    assert len(bars) == 10
    assert {"t", "o", "h", "l", "c", "v"} <= set(bars[0].keys())
    assert r.headers["x-marketd-source"] == "live"


# ── partials: served live, NEVER persisted ──────────────────────────────

def test_forming_candle_served_but_never_persisted(client, env):
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    _agent_store_enabled(env)
    r = client.get("/candles", params={"coin": "ETH", "interval": "5m",
                                       "count": 5})
    body = r.json()
    assert body["partial"] is True
    assert len(body["bars"]) == 5
    assert body["bars"][-1]["t"] == _form_t()          # forming served
    stored = cs.series("ETH", "5m")                    # harvest ran...
    assert len(stored) == 99                           # ...minus the forming bar
    assert stored[-1]["t"] != _form_t()


# ── dedupe: THE point of marketd ────────────────────────────────────────

def test_window_dedupe_across_consumers(client, env):
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    r1 = client.get("/candles", params={"coin": "SOL", "interval": "5m",
                                        "count": 100},
                    headers={"X-Consumer": "main"})
    r2 = client.get("/candles", params={"coin": "SOL", "interval": "5m",
                                        "count": 50},
                    headers={"X-Consumer": "variant"})
    assert r1.json()["source"] == "live"
    assert r2.json()["source"] == "window"
    assert len(r2.json()["bars"]) == 50
    sol_fetches = [c for c in env["calls"] if c.get("type") == "candleSnapshot"
                   and c["req"]["coin"] == "SOL"]
    assert len(sol_fetches) == 1                       # one fetch, two consumers
    stats = client.get("/stats").json()
    # both consumers accounted; variant's read was a window hit (0 weight)
    assert stats["weight_per_consumer"].get("main") == 20
    assert "variant" not in stats["weight_per_consumer"]   # zero rows suppressed
    assert stats["window_hits"] >= 1 and stats["store_reads"] == 0


# ── audit follow-up pins (2026-11-30 independent review) ────────────────

def test_posture_fetch_requires_real_true(client, env):
    # {"fetch": "false"} must NOT enable weight-spend (bool("false") is True)
    for bad in ("false", "true", 1, 0, "yes"):
        _set_md(env, {"fetch": bad})
        r = client.get("/candles", params={"coin": "DOGE", "interval": "5m",
                                           "count": 5})
        assert r.status_code == 200
        assert r.json()["source"] == "store-confirmed", bad
    assert not [c for c in env["calls"]
                if c.get("type") == "candleSnapshot"]


def test_candle_single_flight_same_key(client, env):
    # THE fan-out pattern marketd exists to kill: N concurrent consumers on
    # a cold window must cost ONE candleSnapshot, not N×w20.
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    state = {"calls": 0, "inflight": 0, "max": 0}
    lock = threading.Lock()

    def counted_post(path, payload, timeout=5, **kw):
        with lock:
            state["calls"] += 1
            state["inflight"] += 1
            state["max"] = max(state["max"], state["inflight"])
        time.sleep(0.4)
        with lock:
            state["inflight"] -= 1
        return _bars(100)

    hl_real = hl._http_post
    hl._http_post = counted_post
    try:
        res = []
        ts = [threading.Thread(
            target=lambda: res.append(client.get(
                "/candles", params={"coin": "XRP", "interval": "5m",
                                    "count": 100})))
            for _ in range(5)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    finally:
        hl._http_post = hl_real
    assert state["calls"] == 1
    assert state["max"] == 1
    assert all(r.status_code == 200 for r in res)
    assert all(r.json()["source"] in ("live", "window") for r in res)


def test_upstream_bounded_healthz_alive_under_stall(client, env, monkeypatch):
    # stalled HL must not occupy the whole threadpool: inflight upstream is
    # capped and event-loop routes (/healthz) keep answering (audit I4).
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    monkeypatch.setattr(md, "_UPSTREAM_SEM", threading.Semaphore(2))
    state = {"inflight": 0, "max": 0}
    lock = threading.Lock()

    def stall_post(path, payload, timeout=5, **kw):
        with lock:
            state["inflight"] += 1
            state["max"] = max(state["max"], state["inflight"])
        time.sleep(0.6)
        with lock:
            state["inflight"] -= 1
        return _bars(20)

    hl_real = hl._http_post
    hl._http_post = stall_post
    try:
        # distinct coins: window keys differ, so ONLY the semaphore bounds them
        ts = [threading.Thread(
            target=lambda c=c: client.get("/candles", params={
                "coin": f"COIN{c}", "interval": "5m", "count": 10}))
            for c in range(6)]
        for t in ts:
            t.start()
        time.sleep(0.1)
        t0 = time.time()
        hz = client.get("/healthz")
        latency = time.time() - t0
        for t in ts:
            t.join()
    finally:
        hl._http_post = hl_real
    assert state["max"] <= 2                       # semaphore held
    assert hz.status_code == 200
    assert latency < 0.5                           # healthz never starved


def test_503_emits_greppable_throttled_log(client, env, caplog):
    import logging
    orig = md.HL_LIMITER.available
    md.HL_LIMITER.available = lambda: 0.0
    try:
        with caplog.at_level(logging.WARNING, logger="marketd"):
            for _ in range(5):
                assert client.post("/info", json={"type": "allMids"}).status_code == 503
    finally:
        md.HL_LIMITER.available = orig
    lines = [r for r in caplog.records
             if "[marketd] 503" in r.getMessage()]
    assert len(lines) == 1                         # greppable, NOT per-call spam
    assert "allMids" in lines[0].getMessage()


def test_account_cache_bounded_growth(client, env):
    for i in range(600):
        client.post("/info", json={"type": "clearinghouseState",
                                   "user": f"0x{i:04d}"})
    assert len(md._ACCT_CACHE) <= md._CACHE_MAX + md._CACHE_MAX // 8


def test_openOrders_whitelisted(client, env):
    _set_md(env, {"fetch": True})   # meter path; posture gate pinned separately
    r = client.post("/info", json={"type": "openOrders", "user": "0xabc"})
    assert r.status_code == 200


def test_post_info_fresh_passthrough(client, env, monkeypatch):
    # fast-exit semantics travel through the proxy: fresh=True must bypass
    # the window READ on the server side (upgrade-only write-back stays).
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    seen = {}

    def recorder(coin, interval, count, fresh=False, budget_wait=None):
        seen["fresh"] = fresh
        seen["budget_wait"] = budget_wait
        return []

    monkeypatch.setattr(hl, "fetch_hl_candles", recorder)
    now = int(time.time() * 1000)
    r = client.post("/info", json={"type": "candleSnapshot", "fresh": True,
                                   "req": {"coin": "BTC", "interval": "5m",
                                           "startTime": now - 10 * MS5,
                                           "endTime": now}})
    assert r.status_code == 200
    assert seen.get("fresh") is True
    r2 = client.post("/info", json={"type": "candleSnapshot",
                                    "req": {"coin": "BTC", "interval": "5m",
                                            "startTime": now - 10 * MS5,
                                            "endTime": now}})
    assert r2.status_code == 200
    assert seen.get("fresh") is False


# ── audit-2 (2026-11-30) follow-up pins ─────────────────────────────────

def test_audit2_live_http_post_types_whitelisted(client, env):
    # F1: these three are LIVE _http_post("/info") callers (fundingHistory ->
    # funding facts in every seat prompt; userNonFundingLedgerUpdates -> PnL
    # contributions; dashboard book l2Book). Unwhitelisted they 400 -> None
    # under source=proxy = silent data degradation at P2. (fetch:true: at
    # fetch:false the audit-3 posture gate 503s them weight-free instead.)
    _set_md(env, {"fetch": True})
    now = int(time.time() * 1000)
    for payload in (
        {"type": "fundingHistory", "coin": "BTC",
         "startTime": now - 3_600_000, "endTime": now},
        {"type": "userNonFundingLedgerUpdates", "user": "0xabc",
         "startTime": now - 86_400_000, "endTime": now},
        {"type": "l2Book", "coin": "BTC"},
    ):
        r = client.post("/info", json=payload)
        assert r.status_code == 200, (payload["type"], r.status_code, r.text)


def test_audit2_writer_role_hot_rearm_refused(client, env):
    # F3: boot guard is startup-only but the candlestore posture is HOT.
    # Flipping candle_store.enabled:true on a RUNNING process without the
    # ack must make serving refuse loudly (500), not continue silently —
    # same semantics as the boot RuntimeError.
    _agent_store_enabled(env)                       # hot flip, no ack
    _set_md(env, {"fetch": False})                  # writer_ack stays null
    r = client.get("/candles?coin=BTC&interval=5m&count=5")
    assert r.status_code == 500, r.text
    now = int(time.time() * 1000)
    r = client.post("/info", json={"type": "candleSnapshot",
                                   "req": {"coin": "BTC", "interval": "5m",
                                           "startTime": now - 10 * MS5,
                                           "endTime": now}})
    assert r.status_code == 500, r.text
    _set_md(env, {"fetch": False, "writer_ack": "p2"})   # acked -> serves
    r = client.get("/candles?coin=BTC&interval=5m&count=5")
    assert r.status_code == 200


# ── audit-3 (2026-11-30) posture-gate / bounds pins ────────────────────

def test_audit3_p0_posture_gates_every_info_type(client, env):
    # audit-3 F2: fetch:false must be WEIGHT-INERT for every /info type.
    # Pre-fix, snapshot/account paths spent real HL weight at P0 posture
    # (probe matrix: allMids -2, metaAndAssetCtxs -20, fundingHistory -20).
    # Now: fresh cache is empty, so every spend-path must 503 with ZERO
    # upstream calls; the store-confirmed candle path stays served.
    now_ms = int(time.time() * 1000)
    avail_before = md.HL_LIMITER.available()
    for ptype in ("allMids", "metaAndAssetCtxs", "clearinghouseState",
                  "fundingHistory", "l2Book"):
        r = client.post("/info", json={"type": ptype, "coin": "BTC",
                                       "user": "0xabc"})
        assert r.status_code == 503, (ptype, r.status_code, r.text)
    assert env["calls"] == [], f"upstream spent at P0: {env['calls']}"
    assert md.HL_LIMITER.available() > avail_before - 0.01  # nothing deducted
    now = now_ms
    r = client.post("/info", json={"type": "candleSnapshot",
                                   "req": {"coin": "BTC", "interval": "5m",
                                           "startTime": now - 10 * MS5,
                                           "endTime": now}})
    assert r.status_code == 200   # store path, zero weight, unaffected


def test_audit3_flight_dict_bounded(client, env):
    # audit-3 F4: payload-keyed flights (fundingHistory endTime=now) are
    # unique per call — _FLIGHT must not grow unboundedly.
    _set_md(env, {"fetch": True})
    for i in range(1300):
        md._cached_info_post({"type": "clearinghouseState",
                              "user": f"0x{i:05d}"}, "t", 2.0)
    assert len(md._FLIGHT) <= md._FLIGHT_MAX + 8, len(md._FLIGHT)


def test_audit3_healthz_writer_ack_dynamic(client, env):
    # audit-3 F6: writer_ack_ok must reflect the LIVE posture, not the
    # successful boot — after a hot-arm flip it must read false.
    _agent_store_enabled(env)                    # hot flip, no ack
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["writer_posture"] is True
    assert body["writer_ack_ok"] is False
    _set_md(env, {"fetch": False, "writer_ack": "p2"})
    assert client.get("/healthz").json()["writer_ack_ok"] is True


# ── snapshot single-flight: N consumers, one upstream call ──────────────

def test_snapshot_single_flight(client, env):
    _set_md(env, {"fetch": True})
    state = {"calls": 0, "inflight": 0, "max_inflight": 0}
    lock = threading.Lock()

    def slow_post(path, payload, timeout=5, **kw):
        with lock:
            state["calls"] += 1
            state["inflight"] += 1
            state["max_inflight"] = max(state["max_inflight"], state["inflight"])
        time.sleep(0.3)  # wide window: any second concurrent post would show
        with lock:
            state["inflight"] -= 1
        return {"BTC": "100.0"}

    hl_real = hl._http_post
    hl._http_post = slow_post
    try:
        results, errs = [], []

        def grab():
            try:
                results.append(client.post("/info", json={"type": "allMids"},
                                           headers={"X-Consumer": "variant"}))
            except Exception as e:      # pragma: no cover
                errs.append(e)

        ts = [threading.Thread(target=grab) for _ in range(5)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert not errs
        assert all(r.status_code == 200 for r in results)
    finally:
        hl._http_post = hl_real
    assert state["calls"] == 1           # N consumers, ONE upstream call
    assert state["max_inflight"] == 1
    stats = client.get("/stats").json()
    assert stats["hits"] >= 4


# ── exhaustion answers 503 WITHOUT burning the retry budget ─────────────

def test_preflight_503_on_dry_bucket(client, env, monkeypatch):
    _set_md(env, {"fetch": True})
    monkeypatch.setenv("HERMES_HL_RATE_MAX_WAIT_S", "0.1")  # hot-read
    md.HL_LIMITER.available  # attribute exists (W1 additive on TokenBucket)
    orig = md.HL_LIMITER.available
    md.HL_LIMITER.available = lambda: 0.0
    try:
        r = client.post("/info", json={"type": "allMids"})
        assert r.status_code == 503
    finally:
        md.HL_LIMITER.available = orig
    assert not [c for c in env["calls"] if c.get("type") == "allMids"]
    assert client.get("/stats").json()["exhausted_503"] >= 1


def test_preflight_503_on_candle_path(client, env, monkeypatch):
    # Round-4: the preflight now WAITS by default (parity). This pin keeps the
    # wait=0 contract: patience disabled => instant refuse, zero upstream.
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    monkeypatch.setenv("HERMES_HL_RATE_MAX_WAIT_S", "0")
    orig = md.HL_LIMITER.available
    md.HL_LIMITER.available = lambda: 0.0
    try:
        r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                           "count": 50})
        assert r.status_code == 503
    finally:
        md.HL_LIMITER.available = orig
    assert not [c for c in env["calls"]
                if c.get("type") == "candleSnapshot"]


def test_direct_parity_wait_serves_on_refill(client, env, monkeypatch):
    # P2 finding (2026-11-30): bucket hovering near zero is NORMAL on busy
    # days; direct mode waited for refill and scans stayed 0-gap. marketd's
    # instant preflight-refusal broke that. Now: dry at first check, tokens
    # arrive 0.5s into the wait -> the request must WAIT and succeed, not
    # 503. (Contract for the truly-never-refilled case stays pinned in
    # test_preflight_503_on_dry_bucket.)
    _set_md(env, {"fetch": True})
    monkeypatch.setenv("HERMES_HL_RATE_MAX_WAIT_S", "5")
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        return 0.0 if state["n"] == 1 else 600.0

    monkeypatch.setattr(md.HL_LIMITER, "available", flaky)
    r = client.post("/info", json={"type": "allMids"})
    assert r.status_code == 200, r.text
    assert state["n"] >= 2          # waited, then re-checked


def test_waiter_cap_fails_fast(client, env, monkeypatch):
    # Round-1 starvation class kept out deliberately: a flood of waiting
    # requests must NOT all park on threads — beyond _WAITERS_MAX they
    # fail fast exactly like the old preflight did.
    _set_md(env, {"fetch": True})
    monkeypatch.setenv("HERMES_HL_RATE_MAX_WAIT_S", "30")
    monkeypatch.setattr(md, "_WAITERS", {"n": md._WAITERS_MAX})
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 0.0)
    t0 = time.time()
    r = client.post("/info", json={"type": "allMids"})
    assert r.status_code == 503
    assert time.time() - t0 < 1.0  # no 30s park beyond the cap


def test_direct_parity_candle_post_refill(client, env, monkeypatch):
    """ROUND-4 BLOCKER (F1): the INCIDENT path is the candleSnapshot POST
    (scan reads) -> serve_candles, a DIFFERENT preflight from
    _cached_info_post — the wait-parity fix must cover it. Dry at first
    check, tokens on the next poll => WAIT and serve, not fast-refuse."""
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    monkeypatch.setenv("HERMES_HL_RATE_MAX_WAIT_S", "5")
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        return 0.0 if state["n"] == 1 else 600.0

    monkeypatch.setattr(md.HL_LIMITER, "available", flaky)
    now_ms = int(time.time() * 1000)
    t0 = time.monotonic()
    r = client.post("/info", json={
        "type": "candleSnapshot",
        "req": {"coin": "PARITYX", "interval": "5m",
                "startTime": now_ms - 50 * 300000, "endTime": now_ms}})
    held = time.monotonic() - t0
    assert r.status_code == 200, r.text
    assert held >= 0.4              # waited for refill, no fast-refuse
    assert any(c.get("type") == "candleSnapshot" for c in env["calls"])


def test_upstream_fetch_budget_wait_zero(client, env):
    """ROUND-4 BLOCKER contract: marketd's candle upstream fetch must carry
    budget_wait=0.0 — the preflight wait is the ONLY patience in the chain.
    Stacked env-sized acquire parks (3 retries x 30s) put the worst-case
    hold past the consumer seam timeout = meters leak via direct fallback."""
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    r = client.get("/candles", params={"coin": "BWDIX", "interval": "5m",
                                       "count": 10})
    assert r.status_code == 200, r.text
    kw = [c["_kw"] for c in env["calls"] if c.get("type") == "candleSnapshot"]
    assert kw and all(k.get("budget_wait") == 0.0 for k in kw)


def test_historical_window_passthrough(client, env):
    """ROUND-4 storm generator: HISTORICAL candleSnapshot windows (backfill)
    must pass through to HL EXACTLY — the store/window cache are latest-N and
    can never fill a historical gap (the deferred-plans storm measured
    2026-11-30: plans=1162 deferred=1062, cycle after cycle). Proof = the
    EXACT window reaches the upstream seam (fixture returns its canned bars;
    pre-fix the forwarded req itself was rewritten to a now-based window)."""
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    r = client.post("/info", json={
        "type": "candleSnapshot",
        "req": {"coin": "HISTX", "interval": "5m",
                "startTime": 1700000000000, "endTime": 1700000600000}})
    assert r.status_code == 200, r.text
    assert r.headers.get("X-Marketd-Source") == "passthrough"
    sent = [c for c in env["calls"] if c.get("type") == "candleSnapshot"][-1]
    assert sent["req"]["startTime"] == 1700000000000   # exact window forwarded
    assert sent["req"]["endTime"] == 1700000600000
    assert sent["_kw"].get("budget_wait") == 0.0       # instant internal acquire
    assert isinstance(r.json(), list) and len(r.json()) >= 1
    stats = md.STATS.snapshot()
    assert stats["weight_per_type"].get("candleSnapshot") == 20.0


def test_historical_posture_gate(client, env):
    """fetch:false must also gate the historical pass-through (P0 posture:
    zero upstream weight while shadowing)."""
    _set_md(env, {"fetch": False, "writer_ack": "p2"})
    r = client.post("/info", json={
        "type": "candleSnapshot",
        "req": {"coin": "HISTX", "interval": "5m",
                "startTime": 1700000000000, "endTime": 1700000600000}})
    assert r.status_code == 503
    assert "posture" in r.text
    assert not [c for c in env["calls"] if c.get("type") == "candleSnapshot"]


def test_wait_env_malformed_warns_not_500(client, env, monkeypatch, caplog):
    """ROUND-4 F3: garbage in HERMES_HL_RATE_MAX_WAIT_S must never raise
    into the route (500 = invisible in /stats + contract-error at the seam).
    Warn + default 30, then behave normally."""
    _set_md(env, {"fetch": True, "writer_ack": "p2"})
    monkeypatch.setenv("HERMES_HL_RATE_MAX_WAIT_S", "thirty-ish")
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        return 0.0 if state["n"] == 1 else 600.0

    monkeypatch.setattr(md.HL_LIMITER, "available", flaky)
    now_ms = int(time.time() * 1000)
    r = client.post("/info", json={
        "type": "candleSnapshot",
        "req": {"coin": "PARSEX", "interval": "5m",
                "startTime": now_ms - 10 * 300000, "endTime": now_ms}})
    assert r.status_code == 200, r.text  # not 500
    assert any("HERMES_HL_RATE_MAX_WAIT_S" in m.getMessage()
               for m in caplog.records)


def test_clearinghouse_state_retries_transient_upstream_failure(client, env, monkeypatch):
    """C (t_a25c1123): a transient clearinghouseState failure is retried at
    marketd, with no second env-sized bucket wait and no direct egress."""
    _set_md(env, {"fetch": True, "account_ttl_s": 0})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(kw.get("budget_wait"))
        if len(calls) == 1:
            return None
        return {"marginSummary": {"accountValue": "42"}}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xretry"})
    assert r.status_code == 200, r.text
    assert len(calls) == 2
    assert calls == [0.0, 0.0]
    snap = md.STATS.snapshot()
    assert snap["weight_per_consumer"]["main"] == 4.0
    assert snap["upstream_errors"] == 1
    assert snap["total_calls"] == 2


def test_clearinghouse_state_persistent_failure_is_bounded(client, env, monkeypatch):
    _set_md(env, {"fetch": True, "account_ttl_s": 0})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(kw.get("budget_wait"))
        return None

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xpersistent"})
    assert r.status_code == 503
    assert len(calls) == 3
    assert calls == [0.0, 0.0, 0.0]
    snap = md.STATS.snapshot()
    assert snap["upstream_errors"] == 3
    assert snap["weight_per_consumer"]["main"] == 6.0
    assert snap["total_calls"] == 3


def test_clearinghouse_state_valid_empty_response_is_not_retried(client, env, monkeypatch):
    """A real empty/zero account response is not an upstream failure; C must
    not turn a genuine flat account into repeated successful reads."""
    _set_md(env, {"fetch": True, "account_ttl_s": 0})
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(payload)
        return {}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", json={
        "type": "clearinghouseState", "user": "0xempty"})
    assert r.status_code == 200
    assert len(calls) == 1


def test_clearinghouse_state_dry_retry_refunds_reservation(client, env, monkeypatch):
    """A dry retry sends no bytes; it must not block the next attempt or
    remain in the consumer's 60s cap window."""
    _set_md(env, {"fetch": True, "account_ttl_s": 0,
                  "consumer_caps": {"main": 4}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    available = iter([600.0, 0.0, 600.0])
    monkeypatch.setattr(md.HL_LIMITER, "available",
                        lambda: next(available, 600.0))
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(payload)
        if len(calls) == 1:
            return None
        return {"marginSummary": {"accountValue": "42"}}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xdry"})
    assert r.status_code == 200, r.text
    assert len(calls) == 2       # dry middle attempt made no HTTP call
    # The real failed POST and the successful retry each hold w2; the dry
    # attempt reserved nothing and made no HTTP call.
    assert md._cap_used("main") == 4.0
    snap = md.STATS.snapshot()
    assert snap["upstream_errors"] == 1
    assert snap["total_calls"] == 2
    assert snap["weight_per_consumer"]["main"] == 4.0


def test_clearinghouse_state_failed_preflight_is_retried(client, env, monkeypatch):
    """A transient initial refill failure must not bypass the C retry ladder."""
    _set_md(env, {"fetch": True, "account_ttl_s": 0,
                  "consumer_caps": {"main": 2}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    available = iter([0.0, 600.0])
    monkeypatch.setattr(md.HL_LIMITER, "available",
                        lambda: next(available, 600.0))
    monkeypatch.setattr(md, "_wait_for_tokens", lambda weight: False)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(kw.get("budget_wait"))
        return {"marginSummary": {"accountValue": "42"}}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xpreflight"})
    assert r.status_code == 200, r.text
    assert calls == [0.0]  # only the recovered attempt reaches HL
    assert md._cap_used("main") == 2.0  # failed preflight refunded
    snap = md.STATS.snapshot()
    assert snap["exhausted_503"] == 0
    assert snap["upstream_errors"] == 0
    assert snap["total_calls"] == 1
    assert snap["weight_per_consumer"]["main"] == 2.0


def test_clearinghouse_state_persistent_preflight_failure_is_bounded(
        client, env, monkeypatch):
    """Persistent dry preflights stay bounded and never send direct egress."""
    _set_md(env, {"fetch": True, "account_ttl_s": 0,
                  "consumer_caps": {"main": 2}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 0.0)
    monkeypatch.setattr(md, "_wait_for_tokens", lambda weight: False)
    calls = []
    monkeypatch.setattr(hl, "_http_post",
                        lambda *a, **k: calls.append((a, k)))
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xpreflightfail"})
    assert r.status_code == 503
    assert "preflight" in r.text
    assert calls == []
    assert md._cap_used("main") == 0.0
    snap = md.STATS.snapshot()
    assert snap["exhausted_503"] == 1
    assert snap["upstream_errors"] == 0
    assert snap["total_calls"] == 1
    assert snap["weight_per_consumer"].get("main", 0.0) == 0.0


def test_clearinghouse_state_retry_respects_consumer_cap(client, env, monkeypatch):
    """Each real retry is demand against the consumer cap, not a free retry."""
    _set_md(env, {"fetch": True, "account_ttl_s": 0,
                  "consumer_caps": {"main": 4}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(payload)
        return None

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xcapped"})
    assert r.status_code == 503
    assert "consumer cap" in r.text
    assert len(calls) == 2       # two w2 attempts fill the cap; third is refused
    assert md._cap_used("main") == 4.0
    assert md.STATS.snapshot()["capped"] >= 1


def test_clearinghouse_state_budget_race_refunds_and_disables_transport_retries(
        client, env, monkeypatch):
    """A post-preflight acquire failure is zero-egress, not an upstream 503.
    The first reservation must be refunded before the recovered attempt; the
    marketd call must also disable urllib3's hidden wire retries."""
    _set_md(env, {"fetch": True, "account_ttl_s": 0,
                  "consumer_caps": {"main": 4}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(kw)
        if len(calls) == 1 and kw.get("raise_on_budget"):
            raise hl.RateBudgetExhausted("bucket drained after preflight")
        if len(calls) == 1:
            return None
        return {"marginSummary": {"accountValue": "42"}}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xacquire-race"})
    assert r.status_code == 200, r.text
    assert md._cap_used("main") == 2.0
    assert calls[0]["retry_transport"] is False
    assert calls[0]["raise_on_budget"] is True
    assert [c["budget_wait"] for c in calls] == [0.0, 0.0]


def test_clearinghouse_state_backoff_values_are_pinned(client, env, monkeypatch):
    _set_md(env, {"fetch": True, "account_ttl_s": 0})
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    sleeps = []
    monkeypatch.setattr(md.time, "sleep", sleeps.append)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(kw)
        if len(calls) <= 2:
            return None
        return {"marginSummary": {"accountValue": "42"}}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xbackoff"})
    assert r.status_code == 200, r.text
    assert sleeps == [0.3, 0.6]
    assert all(c["retry_transport"] is False for c in calls)


def test_clearinghouse_state_dex_payload_uses_retry_ladder(client, env, monkeypatch):
    _set_md(env, {"fetch": True, "account_ttl_s": 0})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    payloads = []

    def fake_post(path, payload, timeout=5, **kw):
        payloads.append(payload.copy())
        if len(payloads) == 1:
            return None
        return {"marginSummary": {"accountValue": "42"}}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", headers={"X-Consumer": "main"}, json={
        "type": "clearinghouseState", "user": "0xdex",
        "dex": "hyperliquid"})
    assert r.status_code == 200, r.text
    assert len(payloads) == 2
    assert all(p["dex"] == "hyperliquid" for p in payloads)


def test_clearinghouse_state_concurrent_followers_share_persistent_failure(
        env, monkeypatch):
    """A follower that waited on the same key must not run another full ladder."""
    from concurrent.futures import ThreadPoolExecutor
    from fastapi import HTTPException

    _set_md(env, {"fetch": True, "account_ttl_s": 60,
                  "consumer_caps": {"main": 12}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []
    calls_lock = threading.Lock()
    entered = 0
    entered_lock = threading.Lock()
    both_entered = threading.Event()
    start = threading.Barrier(2)

    def fake_post(path, payload, timeout=5, **kw):
        with calls_lock:
            calls.append(payload)
            first = len(calls) == 1
        if first:
            assert both_entered.wait(2)
        return None

    monkeypatch.setattr(hl, "_http_post", fake_post)
    payload = {"type": "clearinghouseState", "user": "0xflight-failure"}

    def call(_):
        nonlocal entered
        start.wait()
        with entered_lock:
            entered += 1
            if entered == 2:
                both_entered.set()
        try:
            md._cached_info_post(payload, "main", 60)
        except HTTPException as e:
            return e.status_code
        return 200

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(call, range(2)))
    assert statuses == [503, 503]
    assert len(calls) == 3
    assert md._cap_used("main") == 6.0


def test_clearinghouse_state_atomic_flight_claim_prevents_double_ladder(
        env, monkeypatch):
    """Two callers cannot both claim leadership before either acquires."""
    from concurrent.futures import ThreadPoolExecutor
    from fastapi import HTTPException

    class CoordinatedLock:
        # The old implementation used __enter__ after sampling locked(); the
        # new one uses acquire() to claim leadership. This fixture makes the
        # old interleaving deterministic while remaining compatible with both.
        def __init__(self):
            self._lock = threading.Lock()
            self._state_lock = threading.Lock()
            self._barrier = threading.Barrier(2)
            self._entered = 0
            self._claimed = False
            self.follower_waiting = threading.Event()

        def locked(self):
            return self._lock.locked()

        def acquire(self, blocking=True):
            with self._state_lock:
                self._claimed = True
            return self._lock.acquire(blocking)

        def release(self):
            self._lock.release()

        def __enter__(self):
            with self._state_lock:
                self._entered += 1
                n = self._entered
                claimed = self._claimed
            if claimed:
                self.follower_waiting.set()
            elif n <= 2:
                self._barrier.wait(timeout=2)
            self._lock.acquire()
            return self

        def __exit__(self, *exc):
            self._lock.release()

    _set_md(env, {"fetch": True, "account_ttl_s": 60,
                  "consumer_caps": {"main": 12}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    payload = {"type": "clearinghouseState", "user": "0xatomic-flight"}
    key = md._cache_key(payload)
    coordinated = CoordinatedLock()
    monkeypatch.setattr(md, "_FLIGHT", {key: coordinated})
    monkeypatch.setattr(md, "_FLIGHT_WAITERS", {})
    calls = []
    calls_lock = threading.Lock()
    start = threading.Barrier(2)

    def fake_post(path, body, timeout=5, **kw):
        with calls_lock:
            calls.append(body.copy())
            first = len(calls) == 1
        if first and coordinated.claimed:
            assert coordinated.follower_waiting.wait(2)
        return None

    monkeypatch.setattr(hl, "_http_post", fake_post)

    def call(_):
        start.wait()
        try:
            md._cached_info_post(payload, "main", 60)
            return 200
        except HTTPException as e:
            return e.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(call, range(2)))
    assert statuses == [503, 503]
    assert len(calls) == 3
    assert md._cap_used("main") == 6.0
    assert not md._FLIGHT_WAITERS


def test_clearinghouse_state_sequential_request_can_retry_after_failure(
        env, monkeypatch):
    from fastapi import HTTPException

    _set_md(env, {"fetch": True, "account_ttl_s": 60,
                  "consumer_caps": {"main": 12}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(payload)
        if len(calls) <= 3:
            return None
        return {"marginSummary": {"accountValue": "42"}}

    monkeypatch.setattr(hl, "_http_post", fake_post)
    payload = {"type": "clearinghouseState", "user": "0xsequential"}
    with pytest.raises(HTTPException) as first:
        md._cached_info_post(payload, "main", 60)
    assert first.value.status_code == 503
    # Failure sharing is flight-local; a later sequential request may recover.
    result = md._cached_info_post(payload, "main", 60)
    assert result["marginSummary"]["accountValue"] == "42"
    assert len(calls) == 4
    assert md._cache_key(payload) not in md._FAILED_FLIGHT
    assert not md._FLIGHT_WAITERS


def test_clearinghouse_state_flight_maps_stay_bounded(env, monkeypatch):
    from fastapi import HTTPException

    _set_md(env, {"fetch": True, "account_ttl_s": 60,
                  "consumer_caps": {"main": 1000}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md, "_FLIGHT_MAX", 2)
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(payload.copy())
        return None

    monkeypatch.setattr(hl, "_http_post", fake_post)
    for i in range(4):
        payload = {"type": "clearinghouseState", "user": f"0xbound-{i}"}
        with pytest.raises(HTTPException) as exc:
            md._cached_info_post(payload, "main", 60)
        assert exc.value.status_code == 503
    assert len(md._FLIGHT) <= 2
    assert len(md._FAILED_FLIGHT) <= 2
    assert not md._FLIGHT_WAITERS
    assert len(calls) == 12


def test_flight_cap_fails_new_key_when_all_entries_active(env, monkeypatch):
    from fastapi import HTTPException
    _set_md(env, {"fetch": True, "account_ttl_s": 60})
    monkeypatch.setattr(md, "_FLIGHT_MAX", 2)
    with md._flight("A"):
        with md._flight("B"):
            with pytest.raises(HTTPException) as exc:
                with md._flight("C"):
                    pass
            assert exc.value.status_code == 503
            assert exc.value.detail == "marketd flight capacity exhausted"
    assert len(md._FLIGHT) == 2


def test_clearinghouse_state_waiter_failure_survives_failed_map_eviction(
        env, monkeypatch):
    from fastapi import HTTPException

    class GateLock:
        def __init__(self):
            self._lock = threading.Lock()
            self._state_lock = threading.Lock()
            self._enters = 0
            self._block_once = True
            self.blocked = threading.Event()
            self.release_event = threading.Event()

        def locked(self):
            return self._lock.locked()

        def acquire(self, blocking=True):
            return self._lock.acquire(blocking)

        def release(self):
            self._lock.release()

        def __enter__(self):
            with self._state_lock:
                self._enters += 1
                block = self._block_once
                self._block_once = False
            if block:
                self.blocked.set()
                self.release_event.wait(timeout=2)
            self._lock.acquire()
            return self

        def __exit__(self, *exc):
            self._lock.release()

    _set_md(env, {"fetch": True, "account_ttl_s": 60,
                  "consumer_caps": {"main": 1000}})
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(md, "_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(md, "_FLIGHT_MAX", 2)
    monkeypatch.setattr(md, "_UPSTREAM_SEM", threading.Semaphore(8))
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    k_payload = {"type": "clearinghouseState", "user": "K"}
    k_key = md._cache_key(k_payload)
    lock = GateLock()
    monkeypatch.setattr(md, "_FLIGHT", {k_key: lock})
    monkeypatch.setattr(md, "_FLIGHT_WAITERS", {})
    monkeypatch.setattr(md, "_FLIGHT_FAILURE", {}, raising=False)
    calls = []
    calls_lock = threading.Lock()
    k_calls = 0
    a_entered = threading.Event()

    def fake_post(path, payload, timeout=5, **kw):
        nonlocal k_calls
        with calls_lock:
            calls.append(payload.copy())
            if payload.get("user") == "K":
                k_calls += 1
                n = k_calls
            else:
                n = 0
        if payload.get("user") == "K" and n == 1:
            a_entered.set()
            assert lock.blocked.wait(2)
        return None

    monkeypatch.setattr(hl, "_http_post", fake_post)

    def call(user):
        try:
            md._cached_info_post({"type": "clearinghouseState", "user": user},
                                 "main", 60)
            return 200
        except HTTPException as e:
            return e.status_code

    results = []
    ta = threading.Thread(target=lambda: results.append(call("K")))
    ta.start()
    assert a_entered.wait(2)
    tb = threading.Thread(target=lambda: results.append(call("K")))
    tb.start()
    assert lock.blocked.wait(2)
    ta.join(2)
    assert not ta.is_alive()
    # Other failures evict K's key-map marker while B is still registered.
    assert call("L") == 503
    assert call("M") == 503
    lock.release_event.set()
    tb.join(2)
    assert not tb.is_alive()
    assert results == [503, 503]
    assert k_calls == 3
    assert len(calls) == 9
    assert md._cap_used("main") == 18.0
    assert not md._FLIGHT_WAITERS


def test_non_clearinghouse_upstream_failure_is_not_retried(client, env, monkeypatch):
    _set_md(env, {"fetch": True})
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 600.0)
    calls = []

    def fake_post(path, payload, timeout=5, **kw):
        calls.append(payload)
        return None

    monkeypatch.setattr(hl, "_http_post", fake_post)
    r = client.post("/info", json={"type": "allMids"})
    assert r.status_code == 503
    assert len(calls) == 1


def test_upstream_failure_503(client, env):
    _set_md(env, {"fetch": True})
    monkey_ok = client.post("/info", json={"type": "allMids"})
    assert monkey_ok.status_code == 200
    hl._http_post = lambda path, payload, timeout=5: None
    md._SNAP_CACHE.clear()
    r = client.post("/info", json={"type": "allMids"})
    assert r.status_code == 503


# ── double-writer guard (the un-shippable failure) ──────────────────────

def test_writer_guard_blocks_two_fleet_writers(env):
    # main still owns the store (enabled false here) -> marketd reader ok
    md.check_writer_guard(md.marketd_config())
    _agent_store_enabled(env)
    with pytest.raises(RuntimeError):
        md.check_writer_guard({"writer_ack": None})
    with pytest.raises(RuntimeError):
        md.check_writer_guard({"writer_ack": "yes"})
    md.check_writer_guard({"writer_ack": "p2"})       # cutover ack passes


def test_startup_guard_boots_when_disabled(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["fetch"] is False
    assert body["writer_posture"] is False


def test_startup_refuses_double_writer(env):
    # wiring pin: the lifespan guard must actually gate boot, not just exist
    _agent_store_enabled(env)
    with pytest.raises(RuntimeError):
        with TestClient(md.app):
            pass  # pragma: no cover


# ── per-consumer accounting ─────────────────────────────────────────────

def test_stats_per_consumer_weight(client, env):
    _set_md(env, {"fetch": True})
    client.post("/info", json={"type": "allMids"},
                headers={"X-Consumer": "main"})
    client.post("/info", json={"type": "allMids"},
                headers={"X-Consumer": "main"})   # ttl hit, not weight
    client.post("/info", json={"type": "clearinghouseState", "user": "0xabc"},
                headers={"X-Consumer": "variant"})
    stats = client.get("/stats").json()
    w = stats["weight_per_consumer"]
    assert w.get("main") == 2        # allMids w2, once (second was a hit)
    assert w.get("variant") == 2     # clearinghouseState w2
    assert stats["hits"] >= 1


# ── TokenBucket.available() (additive, no consumption) ──────────────────

def test_available_does_not_consume():
    b = TokenBucket(capacity=100, refill_per_sec=0)
    assert b.available() == 100
    assert b.acquire(20, max_wait=0) is True
    assert b.available() == 80
    assert b.acquire(20, max_wait=0) is True
    assert b.available() == 60


# ── per-consumer weight caps (t_04e1805c option B, owner 2026-12-01) ────

def _candle_post(client, coin, consumer="main"):
    return client.post("/info", headers={"X-Consumer": consumer}, json={
        "type": "candleSnapshot",
        "req": {"coin": coin, "interval": "5m",
                "startTime": _form_t() - 50 * MS5, "endTime": _form_t()}})


def test_consumer_caps_inert_by_default(client, env):
    """No consumer_caps in the hot config => behaviour byte-for-byte the old
    meter: every real fetch rides the global bucket alone."""
    _set_md(env, {"fetch": True})
    for coin in ("BTC", "ETH", "SOL"):
        r = _candle_post(client, coin)
        assert r.status_code == 200, r.text


def test_consumer_cap_blocks_next_real_fetch_not_window_hits(client, env):
    """The cap counts ONLY upstream spend: a cap of 20 lets one cold candle
    through, keeps serving the same window FREE from the cache, and refuses
    the next cold candle with a greppable consumer_cap 503."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20}})
    r1 = _candle_post(client, "BTC")
    assert r1.status_code == 200 and r1.headers.get("X-Marketd-Source") == "live"
    r2 = _candle_post(client, "BTC")
    assert r2.status_code == 200 and r2.headers.get("X-Marketd-Source") == "window"
    r3 = _candle_post(client, "ETH")
    assert r3.status_code == 503 and "consumer cap" in r3.text
    snap = client.get("/stats").json()
    assert snap["reserved_weight_per_consumer"] == {"main": 20.0}
    assert snap["consumer_caps"] == {"main": 20}
    assert any(e[4] == "capped" for e in md.STATS.entries)


def test_consumer_caps_are_per_label_and_hot(client, env):
    """Labels are bounded individually (the whole point: live must not be
    starved by shadow, nor shadow by live), and editing the config file
    applies within the hot window — no restart."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20}})
    assert _candle_post(client, "BTC", "main").status_code == 200
    assert _candle_post(client, "ETH", "main").status_code == 503
    assert _candle_post(client, "ETH", "variant").status_code == 200  # own window
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20, "variant": 20}})
    assert _candle_post(client, "SOL", "variant").status_code == 503


def test_malformed_cap_fails_open_uncapped(client, env):
    """An operator typo in a cap value must NOT raise into the route or
    freeze the fleet: the bucket stays the egress truth (same posture as
    the HERMES_HL_RATE_MAX_WAIT_S guard)."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": "tweny", "eth": -5}})
    assert _candle_post(client, "BTC", "main").status_code == 200
    assert _candle_post(client, "ETH", "eth").status_code == 200


def test_historical_passthrough_capped(client, env):
    """Backfill passthrough is metered egress and MUST honor the cap too —
    the replay/backfill consumer is exactly the burst class caps exist for."""
    _set_md(env, {"fetch": True, "writer_ack": "p2",
                  "consumer_caps": {"hist": 20}})
    body = {"type": "candleSnapshot",
            "req": {"coin": "HISTX", "interval": "5m",
                    "startTime": 1700000000000, "endTime": 1700000600000}}
    r = client.post("/info", headers={"X-Consumer": "hist"}, json=body)
    assert r.status_code == 200 and r.headers.get("X-Marketd-Source") == "passthrough"
    body["req"]["coin"] = "HISTY"
    r2 = client.post("/info", headers={"X-Consumer": "hist"}, json=body)
    assert r2.status_code == 503 and "consumer cap" in r2.text


def test_snapshot_cache_hit_never_charges_cap(client, env):
    """A cap exhausted by fetches must still allow cache-hit answers: the
    cap bounds egress, not service."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20},
                  "snapshot_ttl_s": 60})
    assert client.post("/info", headers={"X-Consumer": "main"},
                       json={"type": "allMids"}).status_code == 200  # w2 charge
    _candle_post(client, "BTC")  # charges 20 -> cap now reached/exceeded
    r = client.post("/info", headers={"X-Consumer": "main"},
                    json={"type": "allMids"})
    assert r.status_code == 200  # cache hit, zero weight, not capped


# --- pins closing the audit's mutation holes (deleg_eb751d8d, 2026-12-01) ---

def test_consumer_cap_refuses_snapshot_upstream_fetch(client, env):
    """Audit finding 1 (mutation a1 was GREEN): the cap must bind at the
    SNAPSHOT/ACCOUNT upstream dispatch point too, not only candle/backfill.
    A fresh-miss allMids fills the window; the next fresh-miss account fetch
    (different cache key, so no hit can mask it) must 503 consumer_cap."""
    w = endpoint_weight("allMids")
    _set_md(env, {"fetch": True, "consumer_caps": {"snapc": w}})
    r1 = client.post("/info", headers={"X-Consumer": "snapc"},
                     json={"type": "allMids"})
    assert r1.status_code == 200  # fills the window exactly
    r2 = client.post("/info", headers={"X-Consumer": "snapc"},
                     json={"type": "clearinghouseState", "user": "0xdeadbeef"})
    assert r2.status_code == 503 and "consumer cap" in r2.text


def test_default_cap_key_bounds_unnamed_consumers(client, env):
    """Audit mutation e GREEN: docs advertise a "default" fallback cap —
    an un-named label (e.g. a new research daemon) must still be bounded."""
    _set_md(env, {"fetch": True, "consumer_caps": {"default": 20}})
    assert _candle_post(client, "BTC", "w6-research").status_code == 200
    assert _candle_post(client, "ETH", "w6-research").status_code == 503
    assert _candle_post(client, "SOL", "other").status_code == 200  # per-label


def test_label_flood_evicts_expired_reservations(env, monkeypatch):
    """Audit mutation d GREEN: header-supplied labels must not grow
    _RESERVE without bound — when the guard fires, labels whose NEWEST
    entry left the window are dropped, live ones kept."""
    base = time.time()
    _t = [0.0]
    monkeypatch.setattr(md.time, "time", lambda: base + _t[0])
    for i in range(130):  # flood past the 128-label guard, all in-window
        md._cap_reserve(f"lbl{i}", "candleSnapshot", 20, {})
    assert len(md._RESERVE) == 130
    # round-2 probe g: MIXED-age label (one entry expired, one in-window)
    # must SURVIVE eviction — the guard keys on the NEWEST entry (v[-1]),
    # evicting on the oldest (v[0]) would discard live demand.
    md._RESERVE["mixed"] = deque([(base, 20, -2), (base + 30, 20, -1)])
    _t[0] = 61.0  # flooded labels fully expired; "mixed" keeps its +30 entry
    md._cap_reserve("fresh", "candleSnapshot", 20, {})
    assert len(md._RESERVE) == 2  # guard EVICTS expired, keeps mixed+fresh
    assert md.cap_reserve_snapshot() == {"mixed": 20.0, "fresh": 20.0}


def test_capped_refusal_logs_greppable_reason(client, env, caplog):
    """Round-2 probe j GREEN: docs §6 promises reason=consumer_cap is
    greppable. A refusal must emit the throttled [marketd] 503 WARNING
    naming ptype/reason/consumer — operators debug caps from logs alone."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20}})
    assert _candle_post(client, "BTC").status_code == 200
    with caplog.at_level(logging.WARNING, logger="marketd"):
        assert _candle_post(client, "ETH").status_code == 503
    lines = [r.getMessage() for r in caplog.records]
    assert any("[marketd] 503 candleSnapshot reason=consumer_cap" in m
               and "consumer=main" in m for m in lines)


# ── reserve leak (t_4fe2bfa9): failed dispatches must refund their reservation ──

def test_cap_refund_releases_failed_preflight_reservation(client, env, monkeypatch):
    """A preflight refusal spent no egress: the reservation must be handed
    back, or one failed scan starves the consumer for the rest of the 60s
    window (the exact reserve leak t_4fe2bfa9)."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20}})
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 0.0)
    monkeypatch.setattr(md, "_wait_for_tokens", lambda weight: False)
    r = _candle_post(client, "BTC")
    assert r.status_code == 503 and "preflight" in r.text
    assert md._cap_used("main") == 0.0
    assert client.get("/stats").json()["reserved_weight_per_consumer"] == {}


def test_cap_refund_releases_failed_info_preflight_reservation(client, env, monkeypatch):
    """The /info dispatch point has the same leak: bucket timeout != spend."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20}})
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 0.0)
    monkeypatch.setattr(md, "_wait_for_tokens", lambda weight: False)
    r = client.post("/info", headers={"X-Consumer": "main"},
                    json={"type": "allMids"})
    assert r.status_code == 503 and "preflight" in r.text
    assert md._cap_used("main") == 0.0


def test_cap_refund_releases_failed_historical_preflight_reservation(client, env,
                                                                    monkeypatch):
    """Historical passthrough's preflight refusal is zero-egress too."""
    monkeypatch.delenv("HERMES_HL_SOURCE", raising=False)
    _set_md(env, {"fetch": True, "writer_ack": "p2",
                  "consumer_caps": {"hist": 20}})
    monkeypatch.setattr(md.HL_LIMITER, "available", lambda: 0.0)
    monkeypatch.setattr(md, "_wait_for_tokens", lambda weight: False)
    body = {"type": "candleSnapshot",
            "req": {"coin": "HISTX", "interval": "5m",
                    "startTime": 1700000000000, "endTime": 1700000600000}}
    r = client.post("/info", headers={"X-Consumer": "hist"}, json=body)
    assert r.status_code == 503 and "preflight" in r.text
    assert md._cap_used("hist") == 0.0


def test_cap_reserve_holds_upstream_failure_reservation(client, env, monkeypatch):
    """Real upstream failures HOLD the reservation: bytes may have reached
    HL and been metered, so refunding would under-count the window."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20}})
    monkeypatch.setattr(hl, "_http_post", lambda *a, **k: None)
    r = client.post("/info", headers={"X-Consumer": "main"},
                    json={"type": "allMids"})
    assert r.status_code == 503 and "upstream" in r.text
    w = endpoint_weight("allMids")
    assert md._cap_used("main") == w
    assert client.get("/stats").json()["reserved_weight_per_consumer"] == {
        "main": float(w)}


def test_cap_reserve_holds_historical_upstream_failure_reservation(client, env,
                                                                  monkeypatch):
    """Historical passthrough's upstream-error path keeps its reservation."""
    monkeypatch.delenv("HERMES_HL_SOURCE", raising=False)
    _set_md(env, {"fetch": True, "writer_ack": "p2",
                  "consumer_caps": {"hist": 20}})
    monkeypatch.setattr(hl, "_http_post", lambda *a, **k: None)
    body = {"type": "candleSnapshot",
            "req": {"coin": "HISTX", "interval": "5m",
                    "startTime": 1700000000000, "endTime": 1700000600000}}
    r = client.post("/info", headers={"X-Consumer": "hist"}, json=body)
    assert r.status_code == 503 and "upstream" in r.text
    assert md._cap_used("hist") == endpoint_weight("candleSnapshot")


def test_cap_reserve_holds_failed_candle_dispatch(client, env, monkeypatch):
    """A raised candle fetch is a real upstream-error path: HOLD, do not
    refund (bytes may have been sent)."""
    _set_md(env, {"fetch": True, "consumer_caps": {"main": 20}})

    def boom(*args, **kwargs):
        raise RuntimeError("upstream exploded")

    monkeypatch.setattr(hl, "fetch_hl_candles", boom)
    with pytest.raises(RuntimeError):
        _candle_post(client, "BTC")
    assert md._cap_used("main") == endpoint_weight("candleSnapshot")


def test_cap_refund_is_idempotent_and_window_safe(env, monkeypatch):
    """Refund releases exactly one reservation, is idempotent, and cannot
    remove a different live entry when its own handle is stale."""
    clock = [1_000_000.0]
    monkeypatch.setattr(md.time, "time", lambda: clock[0])
    md._RESERVE.clear()
    cfg = {"consumer_caps": {"unit": 40}}
    first = md._cap_reserve("unit", "candleSnapshot", 20, cfg)
    second = md._cap_reserve("unit", "candleSnapshot", 20, cfg)  # same time
    assert first is not None and second is not None
    assert first != second  # frozen-clock review pin: handles stay unique
    assert md._cap_used("unit") == 40.0
    md._cap_refund(second)
    assert md._cap_used("unit") == 20.0
    md._cap_refund(second)  # idempotent: must not remove the first entry
    assert md._cap_used("unit") == 20.0
    md._cap_refund(first)
    assert md._cap_used("unit") == 0.0

    clock[0] += 61.0
    fresh = md._cap_reserve("unit", "candleSnapshot", 20, cfg)
    md._cap_refund(second)  # stale handle: evicted entry must stay a no-op
    assert md._cap_used("unit") == 20.0
    md._cap_refund(fresh)
    assert md._cap_used("unit") == 0.0


# ── candles_range: backtest/replay store reads (zero weight, explicit holes)
#   t_ee05f12f — the class these pins make un-shippable: a backtest route that
#   silently spends HL weight, masks a gap as flat, or serves a forming bar.

def _anchored_bars(start_ms, n, interval_ms=MS5):
    """Deterministic CONFIRMED bars at fixed epochs (never a forming bar)."""
    return [{"t": start_ms + i * interval_ms, "o": "1", "h": "2",
             "l": "0.5", "c": "1.5", "v": "10"} for i in range(n)]


def _range(client, t0, t1, coin="BTC", interval="5m", consumer="analysis",
           fill=0, persist=0):
    params = {"coin": coin, "interval": interval, "t0": t0, "t1": t1}
    if fill:
        params["fill"] = fill
    if persist:
        params["persist"] = persist
    return client.get("/candles_range", params=params,
                      headers={"X-Consumer": consumer})


def test_candles_range_exact_window_zero_weight(client, env):
    now = int(time.time() * 1000)
    start = (now // MS5 - 60) * MS5
    cs.get_store().upsert_bars("BTC", "5m", _anchored_bars(start, 30))
    _set_md(env, {"fetch": True})           # weight-on posture must NOT matter
    r = _range(client, start, start + 30 * MS5)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source"] == "store-range"
    assert body["partial"] is False
    assert [b["t"] for b in body["bars"]] == [start + i * MS5
                                              for i in range(30)]
    assert body["holes"] == [] and body["missing_bars"] == 0
    assert not [c for c in env["calls"]
                if c.get("type") == "candleSnapshot"]   # ZERO HL weight
    snap = md.STATS.snapshot()
    assert snap["store_reads"] >= 1
    assert "analysis" not in snap["weight_per_consumer"]  # never a weight row


def test_candles_range_posture_independent(client, env):
    now = int(time.time() * 1000)
    start = (now // MS5 - 60) * MS5
    cs.get_store().upsert_bars("BTC", "5m", _anchored_bars(start, 10))
    args = dict(params={"coin": "BTC", "interval": "5m",
                        "t0": start, "t1": start + 10 * MS5})
    _set_md(env, {"fetch": False})
    off = client.get("/candles_range", **args)
    _set_md(env, {"fetch": True})
    on = client.get("/candles_range", **args)
    assert off.status_code == on.status_code == 200
    assert off.json()["bars"] == on.json()["bars"]
    assert off.json()["source"] == on.json()["source"] == "store-range"


def test_candles_range_reports_holes_not_silent(client, env):
    now = int(time.time() * 1000)
    start = (now // MS5 - 100) * MS5
    st = cs.get_store()
    st.upsert_bars("BTC", "5m", _anchored_bars(start, 5))
    st.upsert_bars("BTC", "5m", _anchored_bars(start + 8 * MS5, 5))
    r = _range(client, start, start + 13 * MS5)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["bars"]) == 10
    assert body["missing_bars"] == 3
    assert body["holes"] == [[start + 5 * MS5, start + 8 * MS5]]


def test_candles_range_tail_hole_and_empty_range(client, env):
    now = int(time.time() * 1000)
    start = (now // MS5 - 100) * MS5
    cs.get_store().upsert_bars("BTC", "5m", _anchored_bars(start, 4))
    body = _range(client, start, start + 10 * MS5).json()
    assert body["missing_bars"] == 6
    assert body["holes"] == [[start + 4 * MS5, start + 10 * MS5]]
    # empty store window: honest 0 bars + a hole (never a silent full series)
    empty = _range(client, start - 10 * MS5, start - 5 * MS5).json()
    assert empty["bars"] == [] and empty["missing_bars"] == 5


def test_candles_range_window_cap(client, env):
    _set_md(env, {"fetch": False, "max_range_bars": 100})
    r = _range(client, 0, 101 * 60_000, interval="1m")
    assert r.status_code == 400
    assert "max_range_bars" in r.json()["detail"]
    # malformed cap fails to the DEFAULT (50k), never a route 500
    _set_md(env, {"fetch": False, "max_range_bars": "wide"})
    assert _range(client, 0, 101 * 60_000, interval="1m").status_code == 200


def test_candles_range_bad_input(client, env):
    assert _range(client, 0, 60_000, interval="7m").status_code == 400
    assert _range(client, 600_000, 600_000).status_code == 400


def test_candles_range_writer_role_refused(client, env):
    _agent_store_enabled(env)                # hot flip, no ack
    _set_md(env, {"fetch": False})           # writer_ack stays null
    assert _range(client, 0, 10 * MS5).status_code == 500
    _set_md(env, {"fetch": False, "writer_ack": "p2"})
    assert _range(client, 0, 10 * MS5).status_code == 200


# ── candles_range fill=1: metered gap fill for backtests (t_ee05f12f) ──
#   The class these pins make un-shippable: a backtest fill that silently
#   spends unbounded HL weight, pretends HL can return pre-retention bars, or
#   mutates the shared store (main must stay the sole writer).

def test_candles_range_fill_fills_recoverable_hole(client, env):
    now = int(time.time() * 1000)
    base = (now // MS5) * MS5
    hole_start = base - 40 * MS5
    hole_end = hole_start + 4 * MS5          # exactly 4 slots missing
    st = cs.get_store()
    st.upsert_bars("BTC", "5m", _anchored_bars(hole_start - 10 * MS5, 10))
    st.upsert_bars("BTC", "5m", _anchored_bars(hole_end, 5))
    stored_before = st.count_bars("BTC", "5m")
    t0, t1 = hole_start - 10 * MS5, hole_end + 5 * MS5
    _set_md(env, {"fetch": True})
    before = _range(client, t0, t1).json()
    assert before["missing_bars"] == 4
    assert before["fill"]["requested"] is False
    assert not [c for c in env["calls"] if c.get("type") == "candleSnapshot"]
    r = _range(client, t0, t1, fill=1)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["missing_bars"] == 0 and body["holes"] == []
    assert body["fill"] == {"requested": True, "chunks": 1, "weight": 20,
                            "filled_bars": 4, "persisted": False}
    ts = [b["t"] for b in body["bars"]]
    assert ts == sorted(ts) and len(ts) == 19
    assert all(hole_start + i * MS5 in ts for i in range(4))
    # METERED once, through the same candleSnapshot path as every other fetch
    assert [c for c in env["calls"] if c.get("type") == "candleSnapshot"]
    # never persisted: main remains the sole store writer
    assert st.count_bars("BTC", "5m") == stored_before


def test_candles_range_fill_needs_fetch_posture(client, env):
    now = int(time.time() * 1000)
    base = (now // MS5) * MS5
    hole_start = base - 40 * MS5
    cs.get_store().upsert_bars("BTC", "5m", _anchored_bars(hole_start, 2))
    _set_md(env, {"fetch": False})
    r = _range(client, hole_start, hole_start + 10 * MS5, fill=1)
    assert r.status_code == 503
    assert "fetch:true" in r.json()["detail"]
    assert not [c for c in env["calls"] if c.get("type") == "candleSnapshot"]


def test_candles_range_fill_reports_unrecoverable_old_hole(client, env):
    now = int(time.time() * 1000)
    base = (now // MS5) * MS5
    # 25 days back: past the 5m retention tier (17 days) => HL returns []
    hole_start = base - 25 * 86_400_000
    hole_end = hole_start + 100 * MS5
    cs.get_store().upsert_bars("BTC", "5m", _anchored_bars(hole_end, 5))
    _set_md(env, {"fetch": True})
    body = _range(client, hole_start, hole_end + 5 * MS5, fill=1).json()
    assert body["missing_bars"] == 100
    assert body["unrecoverable"] == [[hole_start, hole_end]]
    assert body["fill"]["chunks"] == 0 and body["fill"]["weight"] == 0
    assert not [c for c in env["calls"] if c.get("type") == "candleSnapshot"]


def test_candles_range_fill_chunk_budget_refuses_loud(client, env):
    now = int(time.time() * 1000)
    base = (now // 60_000) * 60_000
    # 1m retention = 3.5 days = 5,040 bars; full-tier hole needs 2 windows
    hole_start = base - 5_040 * 60_000
    hole_end = base - 60_000
    _set_md(env, {"fetch": True, "max_fill_chunks": 1})
    r = _range(client, hole_start, hole_end, interval="1m", fill=1)
    assert r.status_code == 400
    assert "max_fill_chunks" in r.json()["detail"]
    assert not [c for c in env["calls"] if c.get("type") == "candleSnapshot"
                and c.get("req", {}).get("interval") == "1m"]


def test_candles_range_persist_needs_writer_posture(client, env):
    now = int(time.time() * 1000)
    base = (now // MS5) * MS5
    hole_start = base - 40 * MS5
    st = cs.get_store()
    st.upsert_bars("BTC", "5m", _anchored_bars(hole_start, 3))
    _set_md(env, {"fetch": True})            # store_write absent => false
    r = _range(client, hole_start, hole_start + 10 * MS5, fill=1, persist=1)
    assert r.status_code == 503
    assert "store_write" in r.json()["detail"]
    # posture is checked BEFORE weight is spent
    assert not [c for c in env["calls"] if c.get("type") == "candleSnapshot"]


def test_candles_range_persist_stores_fill_under_store_write(client, env):
    now = int(time.time() * 1000)
    base = (now // MS5) * MS5
    hole_start = base - 40 * MS5
    hole_end = hole_start + 4 * MS5
    st = cs.get_store()
    st.upsert_bars("BTC", "5m", _anchored_bars(hole_start - 10 * MS5, 10))
    st.upsert_bars("BTC", "5m", _anchored_bars(hole_end, 5))
    before = st.count_bars("BTC", "5m")
    _set_md(env, {"fetch": True, "store_write": True,
                  "writer_ack": "p2"})
    md.STATS.reset()
    body = _range(client, hole_start - 10 * MS5, hole_end + 5 * MS5,
                  fill=1, persist=1).json()
    assert body["missing_bars"] == 0
    assert body["fill"]["persisted"] is True
    assert body["fill"]["stored_bars"] == 4
    # fill persists are marketd writes too: rows land in /stats store_writes
    # (round-3 R3-1), and row counts never inflate the HL weight rows (R3-2).
    assert md.STATS.snapshot()["store_writes"] == 4
    assert md.STATS.snapshot()["weight_per_consumer"].get("analysis") == \
        body["fill"]["weight"]
    # the interior hole is now HEALED in the shared store (main is not the
    # only writer for these bars; INSERT OR IGNORE keeps existing rows)
    assert st.count_bars("BTC", "5m") == before + 4
    healed = st.series("BTC", "5m", t0_ms=hole_start, t1_ms=hole_end)
    assert [b["t"] for b in healed] == [hole_start + i * MS5 for i in range(4)]


# ── store_write: marketd as the SOLE candle writer (t_ee05f12f / t_cf84c1a1) ──
#   Intent: bot + backtest request marketd; marketd answers from cache, fetches
#   missing chunks, FILLS THE CACHE, returns. The store must therefore grow from
#   demand — not from a separate harvest pass inside the bot process.

def test_candles_write_through_off_by_default(client, env):
    _set_md(env, {"fetch": True})            # store_write absent => false
    st = cs.get_store()
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 100},
                   headers={"X-Consumer": "main"})
    assert r.status_code == 200
    assert r.json()["source"] == "live"
    assert r.json()["stored_bars"] == 0
    assert st.count_bars("BTC", "5m") == 0


def test_candles_write_through_persists_served_fetch(client, env):
    _set_md(env, {"fetch": True, "store_write": True,
                  "writer_ack": "p2"})
    st = cs.get_store()
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 100},
                   headers={"X-Consumer": "main"})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "live"
    assert body["stored_bars"] == 99          # 100 fetched; forming dropped
    assert st.count_bars("BTC", "5m") == 99
    # idempotent re-serve: window hit persists nothing new
    r2 = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                        "count": 100},
                    headers={"X-Consumer": "main"})
    assert r2.json()["source"] == "window"
    assert r2.json()["stored_bars"] == 0
    assert st.count_bars("BTC", "5m") == 99


def test_candles_historical_passthrough_persists_under_store_write(client, env):
    _set_md(env, {"fetch": True, "store_write": True,
                  "writer_ack": "p2"})
    now = int(time.time() * 1000)
    end = now - 10 * MS5                       # historical => passthrough branch
    r = client.post("/info",
                    json={"type": "candleSnapshot",
                          "req": {"coin": "ETH", "interval": "5m",
                                  "startTime": end - 10 * MS5, "endTime": end}},
                    headers={"X-Consumer": "main"})
    assert r.status_code == 200
    assert r.headers["X-Marketd-Source"] == "passthrough"
    assert cs.get_store().count_bars("ETH", "5m") == 99


# ── audit round-2 pins (F1 caps, F2 writer ack, F3 persist fail-open,
#    F9 cap headroom, F10 healthz, F11 grid alignment) ──────────────────

def test_caps_false_or_zero_fall_to_the_default_not_uncapped(client, env):
    # F1: int(False)==0 used to DISABLE a restrictive cap (probe: 100,000
    # slots served under {"max_range_bars": false}). A cap must never bind
    # looser than configured.
    now = int(time.time() * 1000)
    t0 = (now // 60_000)*60_000 - 100_000*60_000
    for val in (False, 0):
        _set_md(env, {"fetch": False, "max_range_bars": val})
        r = _range(client, t0, now, interval="1m")
        assert r.status_code == 400, (val, r.text)
        assert "max_range_bars=50000" in r.json()["detail"]

    # max_fill_chunks: 20 one-slot holes => 20 windows > default 8.
    base = (now // 60_000)*60_000
    st = cs.get_store()
    grid = [base - 40*60_000 + i*60_000 for i in range(0, 40, 2)]
    st.upsert_bars("BTC", "1m", [{"t": t, "o": 1.0, "h": 1.0, "l": 1.0,
                                  "c": 1.0, "v": 1.0} for t in grid])
    for val in (False, 0):
        _set_md(env, {"fetch": True, "max_fill_chunks": val})
        r = _range(client, base - 40*60_000, base, interval="1m", fill=1)
        assert r.status_code == 400, (val, r.text)
        assert "max_fill_chunks=8" in r.json()["detail"]
        assert not [c for c in env["calls"]
                    if c.get("type") == "candleSnapshot"]


def test_store_write_strict_values_and_writer_ack(client, env):
    # F2 + P8: only a real JSON true -- and the P2 writer ack -- arms the
    # writer role. Typed/malformed values must refuse BEFORE any weight.
    now = int(time.time() * 1000)
    hole_start = (now // MS5)*MS5 - 40*MS5
    cs.get_store().upsert_bars("BTC", "5m", _anchored_bars(hole_start, 3))
    for sw in ("true", 1, "false", {}, True):
        _set_md(env, {"fetch": True, "store_write": sw})       # no ack
        r = _range(client, hole_start, hole_start + 10*MS5, fill=1, persist=1)
        assert r.status_code == 503, (sw, r.text)
        assert "writer_ack" in r.json()["detail"]
    # store_write true + a wrong ack still refuses
    _set_md(env, {"fetch": True, "store_write": True,
                  "writer_ack": "yes"})
    r = _range(client, hole_start, hole_start + 10*MS5, fill=1, persist=1)
    assert r.status_code == 503
    assert not [c for c in env["calls"]
                if c.get("type") == "candleSnapshot"]


def test_writer_guard_extends_to_store_write(env):
    # F2: the boot guard now covers the store_write writer role too.
    with pytest.raises(RuntimeError):
        md.check_writer_guard({"store_write": True})
    md.check_writer_guard({"store_write": True, "writer_ack": "p2"})
    md.check_writer_guard({"store_write": False, "writer_ack": None})


def test_write_through_store_open_failure_never_raises(client, env,
                                                       monkeypatch):
    # F3: candlestore.get_store() used to sit OUTSIDE _persist_confirmed's
    # try and could raise into the serve/decision path.
    _set_md(env, {"fetch": True, "store_write": True,
                  "writer_ack": "p2"})

    def boom():
        raise RuntimeError("sqlite: disk I/O error")

    monkeypatch.setattr(cs, "get_store", boom)
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 100},
                   headers={"X-Consumer": "main"})
    assert r.status_code == 200, r.text
    assert r.json()["stored_bars"] == 0


def test_healthz_exposes_store_write_posture(client, env):
    # F10: write-through posture must be visible from /healthz.
    _set_md(env, {"fetch": False})
    body = client.get("/healthz").json()
    assert body["store_write"] is False
    assert body["store_write_acked"] is None
    _set_md(env, {"fetch": False, "store_write": True})
    body = client.get("/healthz").json()
    assert body["store_write"] is True
    assert body["store_write_acked"] is False
    _set_md(env, {"fetch": False, "store_write": True, "writer_ack": "p2"})
    body = client.get("/healthz").json()
    assert body["store_write_acked"] is True


def test_candles_range_corrupt_store_is_loud_503(client, env, monkeypatch):
    # P12/I5: silent [] passed every marketd pin; corrupt reads must be loud.
    now = int(time.time() * 1000)
    _set_md(env, {"fetch": False})

    class _Boom:
        def series(self, *a, **k):
            raise RuntimeError("database disk image is malformed")

    monkeypatch.setattr(cs, "get_store", lambda: _Boom())
    r = _range(client, now - 10*MS5, now)
    assert r.status_code == 503
    assert "read failed" in r.json()["detail"]


def test_fill_cap_headroom_precheck_refuses_before_spend(client, env):
    # F9: a consumer cap below len(plans)*20 used to refuse MID-loop after
    # reserving weight; now it refuses loudly BEFORE any spend.
    now = int(time.time() * 1000)
    base = (now // 60_000)*60_000
    st = cs.get_store()
    slot = lambda i: base - 10*60_000 + i*60_000
    st.upsert_bars("BTC", "1m",
                   [{"t": slot(i), "o": 1.0, "h": 1.0, "l": 1.0,
                     "c": 1.0, "v": 1.0} for i in (0, 5, 9)])
    _set_md(env, {"fetch": True, "consumer_caps": {"analysis": 20}})
    r = _range(client, slot(0), slot(9) + 60_000, interval="1m", fill=1)
    assert r.status_code == 503, r.text
    assert "refusing to spend" in r.json()["detail"]
    assert not [c for c in env["calls"]
                if c.get("type") == "candleSnapshot"]


def test_range_holes_grid_aligned_for_unaligned_bounds(client, env):
    # F11: unaligned t0 inherited the raw offset and undercounted the
    # leading slot (probe: missing=5 vs 6 true grid slots).
    now = int(time.time() * 1000)
    origin = (now // 300_000)*300_000      # aligned grid origin
    slot0 = origin - 4*300_000
    st = cs.get_store()
    # bars on slots 0 and 2 only; window starts 60s off-grid at slot1+
    bars = [{"t": slot0 + i*300_000, "o": 1.0, "h": 1.0,
             "l": 1.0, "c": 1.0, "v": 1.0} for i in (0, 2)]
    st.upsert_bars("BTC", "5m", bars)
    t0 = slot0 + 60_000                    # off-grid: slots 1..3 eligible
    t1 = slot0 + 5*300_000                 # slot4 starts exactly at s1
    _set_md(env, {"fetch": False})
    body = _range(client, t0, t1).json()
    slot1, slot2 = slot0 + 300_000, slot0 + 600_000
    slot3 = slot0 + 900_000
    # slots 1 and 3 are missing (slot2 has a bar); the raw-offset scan used
    # to count only one.
    assert body["missing_bars"] == 2
    assert body["holes"] == [[slot1, slot2], [slot3, slot0 + 4*300_000]]


# ── audit round-3 pins (aligned cap slots, OverflowError/ceiling, serve-path
#    writer ack, stats rows/capped, store-open 503, aborted/persist_error) ──

def test_cap_counts_aligned_slots_and_absurd_values_fail_default(client, env):
    # Round-3: raw floor slots let an off-grid pair pass at raw==cap while the
    # aligned scan served cap+1 slots. Also json 1e999 -> inf -> OverflowError
    # used to 500 the route, and 10**18 defeated the ceiling's purpose.
    now = int(time.time() * 1000)
    origin = (now // MS5)*MS5
    dur = MS5
    t0 = origin - 10*dur + 100_000          # off-grid leading edge
    t1 = t0 + 8*dur + 250_000               # raw slots 8, aligned slots 9
    _set_md(env, {"fetch": False, "max_range_bars": 8})
    r = _range(client, t0, t1)
    assert r.status_code == 400, r.text
    assert "9 slots > max_range_bars=8" in r.json()["detail"]   # aligned, not raw 8
    # absurd cap values must fall to the compiled default (50000), never
    # OverflowError -> 500 and never an effectively uncapped 10**18.
    t0w = origin - 60_001*dur                 # aligned slots 60001 > default 50000
    for cfg in ({"fetch": False, "max_range_bars": 1e999},
                {"fetch": False, "max_range_bars": float("inf")},
                {"fetch": False, "max_range_bars": float("nan")},
                {"fetch": False, "max_range_bars": 10**18}):
        _set_md(env, cfg)
        r = _range(client, t0w, origin)
        assert r.status_code == 400, (cfg, r.text)
        assert "max_range_bars=50000" in r.json()["detail"], r.text
    _set_md(env, {"fetch": False})           # default: the pair is served
    assert _range(client, t0, t1).status_code == 200


def test_serve_write_through_needs_ack(client, env):
    # Round-3 P-B: deleting the serve-path ack branch left 67 pins green while
    # a hot-flip persisted without ack. Pin both serve paths at HEAD.
    _set_md(env, {"fetch": True, "store_write": True})     # no ack
    st = cs.get_store()
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 100},
                   headers={"X-Consumer": "main"})
    assert r.status_code == 200
    assert r.json()["stored_bars"] == 0
    assert st.count_bars("BTC", "5m") == 0
    now = int(time.time() * 1000)
    end = now - 10*MS5
    r = client.post("/info", json={"type": "candleSnapshot",
                                   "req": {"coin": "ETH", "interval": "5m",
                                           "startTime": end - 10*MS5,
                                           "endTime": end}},
                    headers={"X-Consumer": "main"})
    assert r.status_code == 200
    assert st.count_bars("ETH", "5m") == 0


def test_stats_store_writes_counts_rows_not_attempts(client, env):
    # Round-3 P-G/P-L: unconditional STATS.record kept 67 pins green while
    # zero-row re-upserts inflated store_writes. Pin rows-inserted semantics.
    _set_md(env, {"fetch": True, "store_write": True, "writer_ack": "p2"})
    md.STATS.reset()
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 100},
                   headers={"X-Consumer": "main"})
    assert r.status_code == 200
    assert r.json()["stored_bars"] == 99
    assert md.STATS.snapshot()["store_writes"] == 99
    # store_write rows are NOT HL demand: weight rows stay the serve's 20 w
    # and the persist adds no call (round-3 R3-2 conflation pin).
    snap = md.STATS.snapshot()
    assert snap["weight_per_consumer"].get("main") == 20.0, snap
    assert snap["total_calls"] == 1, snap
    # window hit re-serves; upsert inserts 0 new rows -> no inflation
    r2 = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                        "count": 100},
                    headers={"X-Consumer": "main"})
    assert r2.json()["stored_bars"] == 0
    assert md.STATS.snapshot()["store_writes"] == 99
    # two serves = two calls; the 0-row re-upsert adds NO third call row
    assert md.STATS.snapshot()["total_calls"] == 2


def test_headroom_refusal_records_capped_tally(client, env):
    # Round-3: headroom 503 was log-only; /stats must count the refusal.
    now = int(time.time() * 1000)
    base = (now // 60_000)*60_000
    st = cs.get_store()
    slot = lambda i: base - 10*60_000 + i*60_000
    st.upsert_bars("BTC", "1m",
                   [{"t": slot(i), "o": 1.0, "h": 1.0, "l": 1.0,
                     "c": 1.0, "v": 1.0} for i in (0, 5, 9)])
    _set_md(env, {"fetch": True, "consumer_caps": {"analysis": 20}})
    md.STATS.reset()
    r = _range(client, slot(0), slot(9) + 60_000, interval="1m", fill=1)
    assert r.status_code == 503
    assert md.STATS.snapshot()["capped"] >= 1


def test_candles_range_store_open_failure_is_503(client, env, monkeypatch):
    # Round-3: get_store() outside any try raised PermissionError -> route 500.
    now = int(time.time() * 1000)
    _set_md(env, {"fetch": False})

    def boom():
        raise PermissionError("open denied")

    monkeypatch.setattr(cs, "get_store", boom)
    r = _range(client, now - 10*MS5, now)
    assert r.status_code == 503
    assert "open failed" in r.json()["detail"]


def test_serve_candles_corrupt_store_is_503(client, env, monkeypatch):
    # Round-3: fetch:false serve read raised RuntimeError into /candles (500).
    _set_md(env, {"fetch": False})

    class _Boom:
        def series(self, *a, **k):
            raise RuntimeError("database disk image is malformed")

    monkeypatch.setattr(cs, "get_store", lambda: _Boom())
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 100},
                   headers={"X-Consumer": "main"})
    assert r.status_code == 503
    assert "read failed" in r.json()["detail"]


def _two_hole_range(client, env, monkeypatch, spots=(0, 5, 9)):
    now = int(time.time() * 1000)
    base = (now // 60_000)*60_000
    st = cs.get_store()
    slot = lambda i: base - 10*60_000 + i*60_000
    st.upsert_bars("BTC", "1m",
                   [{"t": slot(i), "o": 1.0, "h": 1.0, "l": 1.0,
                     "c": 1.0, "v": 1.0} for i in spots])
    calls = {"n": 0}

    def bars_for(payload, consumer, write_through=True):
        calls["n"] += 1
        cs_ms = int(payload["req"]["startTime"])
        return [{"t": cs_ms, "o": "1", "h": "1", "l": "1", "c": "1", "v": "1"}]

    monkeypatch.setattr(md, "_historical_candles", bars_for)
    return slot(0), slot(max(spots)) + 60_000, calls


def test_fill_late_refusal_keeps_paid_fills(client, env, monkeypatch):
    # Round-3: no pin exercised the aborted path (F9's 'keeps metered data').
    t0, t1, calls = _two_hole_range(client, env, monkeypatch)
    real = md._historical_candles
    state = {"n": 0}

    def flaky(payload, consumer, write_through=True):
        state["n"] += 1
        if state["n"] >= 2:
            raise md.HTTPException(status_code=503,
                                   detail="late cap refusal")
        return real(payload, consumer, write_through)

    monkeypatch.setattr(md, "_historical_candles", flaky)
    _set_md(env, {"fetch": True})
    body = _range(client, t0, t1, interval="1m", fill=1).json()
    assert body["fill"]["chunks"] == 1
    assert body["fill"]["aborted"] == "late cap refusal"
    assert body["fill"]["filled_bars"] >= 1


def test_fill_persist_failure_served_with_error(client, env, monkeypatch):
    # Round-3: persist_error path (docs claim) had no pin.
    t0, t1, _ = _two_hole_range(client, env, monkeypatch)
    _set_md(env, {"fetch": True, "store_write": True, "writer_ack": "p2"})
    st = cs.get_store()

    def boom(*a, **k):
        raise RuntimeError("sqlite disk I/O")

    monkeypatch.setattr(st, "upsert_bars", boom)
    body = _range(client, t0, t1, interval="1m", fill=1, persist=1).json()
    assert body["fill"]["persisted"] is False
    assert body["fill"]["persist_error"] == "sqlite disk I/O"
    assert body["fill"]["filled_bars"] >= 1


def test_store_write_strict_true_with_ack_persists_nothing(client, env):
    # Round-3 R3-3: the strict-True rule (single-writer safety) was unpinned;
    # bool() mutation made "false"/1/0 configs a store writer.
    st = cs.get_store()
    assert st is not None
    for val in ("false", "true", 1, 0, 2.0):
        _set_md(env, {"fetch": True, "store_write": val,
                      "writer_ack": "p2"})
        r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                           "count": 100},
                       headers={"X-Consumer": "main"})
        assert r.status_code == 200
        assert r.json()["stored_bars"] == 0, val
        assert st.count_bars("BTC", "5m") == 0, val
        h = client.get("/healthz").json()
        assert h["store_write"] is False, val
    _set_md(env, {"fetch": True, "store_write": True, "writer_ack": "p2"})
    assert client.get("/healthz").json()["store_write"] is True


def test_fill_late_refusal_stops_the_loop(client, env, monkeypatch):
    # Round-3 coverage: break->continue survived the 2-chunk pin; a 3-hole
    # fixture proves no chunk AFTER the refusal is ever issued.
    t0, t1, _ = _two_hole_range(client, env, monkeypatch, spots=(0, 4, 8, 12))
    real = md._historical_candles
    state = {"n": 0}

    def flaky(payload, consumer, write_through=True):
        state["n"] += 1
        if state["n"] >= 2:
            raise md.HTTPException(status_code=503, detail="late cap refusal")
        return real(payload, consumer, write_through)

    monkeypatch.setattr(md, "_historical_candles", flaky)
    _set_md(env, {"fetch": True})
    body = _range(client, t0, t1, interval="1m", fill=1).json()
    assert body["fill"]["chunks"] == 1
    assert body["fill"]["aborted"] == "late cap refusal"
    assert body["fill"]["filled_bars"] == 1
    assert state["n"] == 2          # chunk 2 refused; chunk 3 NEVER issued


def test_cap_reserve_keeps_exact_boundary_reservation(client, env, monkeypatch):
    # Round-3 coverage: _cap_reserve's `t < now-60` eviction was unpinned;
    # `<=` would silently drop an exact-boundary reservation from the sum.
    import collections
    fixed = 1_000_000.0
    monkeypatch.setattr(md.time, "time", lambda: fixed)
    md._RESERVE.clear()
    md._RESERVE["analysis"] = collections.deque([(fixed - 60.0, 60.0, 1)])
    with pytest.raises(md.HTTPException) as exc:
        md._cap_reserve("analysis", "candleSnapshot", 1,
                        {"consumer_caps": {"analysis": 60}})
    assert exc.value.status_code == 503
    assert "61.0>60" in exc.value.detail
    assert md._cap_used("analysis") == 60.0   # boundary entry retained
    md._RESERVE.clear()


def test_cap_used_counts_exact_window_boundary(client, env, monkeypatch):
    # Round-3 P-K: the 60s cap-window boundary had no pin; a strict-> swap
    # would silently drop an exact-boundary reservation's weight.
    import collections
    fixed = 1_000_000.0
    monkeypatch.setattr(md.time, "time", lambda: fixed)
    md._RESERVE.clear()
    md._RESERVE["analysis"] = collections.deque(
        [(fixed - 60.0, 40.0, 1), (fixed - 59.999, 20.0, 2)])
    assert md._cap_used("analysis") == 60.0          # boundary counted
    md._RESERVE.clear()


# ── retention: marketd owns pruning under the sole-writer posture (flip prep) ──

def test_retention_caps_defaults_and_malformed(env):
    assert md._retention_caps({}) == ({"1m": 7.0}, 1024.0)
    days, mb = md._retention_caps({"candle_store": {"prune_max_days": {"15m": 30}}})
    assert days == {"15m": 30} and mb == 1024.0
    assert md._retention_caps({"candle_store": {"max_store_mb": "bad"}})[1] == 1024.0
    assert md._retention_caps({"candle_store": {"max_store_mb": True}})[1] == 1024.0
    assert md._retention_caps({"candle_store": {"max_store_mb": 512}})[1] == 512.0
    # round-4 F1/F2/F4/F6 matrix: bad block shape, 0/-5, 'nan', NaN, inf
    assert md._retention_caps({"candle_store": "on"}) == ({"1m": 7.0}, 1024.0)
    assert md._retention_caps({"candle_store": {"max_store_mb": 0}})[1] == 1024.0
    assert md._retention_caps({"candle_store": {"max_store_mb": -5}})[1] == 1024.0
    assert md._retention_caps({"candle_store": {"max_store_mb": "nan"}})[1] == 1024.0
    assert md._retention_caps({"candle_store": {"max_store_mb": float("nan")}})[1] == 1024.0
    assert md._retention_caps({"candle_store": {"max_store_mb": float("inf")}})[1] == 1024.0
    assert md._retention_caps({"candle_store": {"prune_max_days": ["1m"]}})[0] == {"1m": 7.0}


def test_store_write_owns_retention_hard_caps(client, env):
    # Flip prep: main's candle_store cycle (the prune owner) is OFF once
    # store_write is armed — marketd must prune or the store grows unbounded.
    now = int(time.time() * 1000)
    st = cs.get_store()
    old = now - 8*86_400_000
    assert st.upsert_bars("BTC", "1m",
                          [{"t": old + i*60_000, "o": 1.0, "h": 1.0,
                            "l": 1.0, "c": 1.0, "v": 1.0} for i in range(10)]) == 10
    assert st.count_bars("BTC", "1m") == 10
    _set_md(env, {"fetch": True, "store_write": True, "writer_ack": "p2",
                  "candle_store": {"prune_max_days": {"1m": 7}}})
    md._RETENTION_AT["at"] = 0.0
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 100},
                   headers={"X-Consumer": "main"})
    assert r.status_code == 200
    assert r.json()["stored_bars"] == 99
    assert st.count_bars("BTC", "1m") == 0     # hard 1m@7d cap enforced


def test_retention_gated_by_store_write_and_throttled(client, env, monkeypatch):
    st = cs.get_store()
    calls = {"n": 0}
    real = st.prune_hard_caps

    def spy(now_ms, days):
        calls["n"] += 1
        return real(now_ms, days)

    monkeypatch.setattr(st, "prune_hard_caps", spy)
    _set_md(env, {"fetch": True, "store_write": False, "writer_ack": "p2"})
    md._RETENTION_AT["at"] = 0.0
    client.get("/candles", params={"coin": "BTC", "interval": "5m", "count": 100},
               headers={"X-Consumer": "main"})
    assert calls["n"] == 0                    # reader posture never prunes
    _set_md(env, {"fetch": True, "store_write": True, "writer_ack": "p2"})
    md._RETENTION_AT["at"] = 0.0
    client.get("/candles", params={"coin": "BTC", "interval": "5m", "count": 100},
               headers={"X-Consumer": "main"})
    client.get("/candles", params={"coin": "BTC", "interval": "5m", "count": 100},
               headers={"X-Consumer": "main"})
    assert calls["n"] == 1                    # ONE pass per 300s window


def test_retention_failure_fails_open(client, env, monkeypatch, caplog):
    st = cs.get_store()

    def boom(*a, **k):
        raise RuntimeError("sqlite disk I/O")

    monkeypatch.setattr(st, "prune_hard_caps", boom)
    _set_md(env, {"fetch": True, "store_write": True, "writer_ack": "p2"})
    md._RETENTION_AT["at"] = 0.0
    with caplog.at_level(logging.WARNING):
        r = client.get("/candles",
                       params={"coin": "BTC", "interval": "5m", "count": 100},
                       headers={"X-Consumer": "main"})
    assert r.status_code == 200
    assert r.json()["stored_bars"] == 99       # paid data still served
    assert "retention prune failed (fail-open)" in caplog.text


class _SpyStore:
    """Retention spy: records call order and the size-cap argument."""
    def __init__(self):
        self.calls = []

    def prune_hard_caps(self, now_ms, days):
        self.calls.append("hard")
        return 0

    def prune_to_size(self, max_bytes, now_ms=None, batch_rows=50_000):
        self.calls.append(("size", max_bytes))
        return 0


def test_retention_gate_both_halves_at_function_layer(env):
    # Round-4 F3: deleting _maybe_prune's gate (or dropping the ack half) kept
    # every route-level retention pin green. Pin the FUNCTION layer: reader
    # posture and no-ack must prune nothing; armed posture must prune.
    spy = _SpyStore()
    md._RETENTION_AT["at"] = 0.0
    assert md._maybe_prune(spy, {"store_write": True, "writer_ack": None}) == 0
    md._RETENTION_AT["at"] = 0.0
    assert md._maybe_prune(spy, {"store_write": False, "writer_ack": "p2"}) == 0
    assert spy.calls == []
    md._RETENTION_AT["at"] = 0.0
    md._maybe_prune(spy, {"store_write": True, "writer_ack": "p2"})
    assert spy.calls == ["hard", ("size", 1_024_000_000.0)]   # candlestore MB units


def test_malformed_candle_store_block_fails_open(client, env):
    # Round-4 F1: candle_store:"on" made _retention_caps raise OUTSIDE the
    # fail-open try -> every paid /candles serve 500'd once store_write armed.
    _set_md(env, {"fetch": True, "store_write": True, "writer_ack": "p2",
                  "candle_store": "on"})
    md._RETENTION_AT["at"] = 0.0
    r = client.get("/candles", params={"coin": "BTC", "interval": "5m",
                                       "count": 100},
                   headers={"X-Consumer": "main"})
    assert r.status_code == 200
    assert r.json()["stored_bars"] == 99


def test_fill_persist_prunes_even_with_no_new_rows(client, env, monkeypatch):
    # Round-4 F8: the fill hook lived inside `if persist and new:`, so a
    # replay-only persist=1 workload with duplicate fills paused retention.
    t0, t1, _ = _two_hole_range(client, env, monkeypatch)
    _set_md(env, {"fetch": True, "store_write": True, "writer_ack": "p2"})
    monkeypatch.setattr(md, "_historical_candles", lambda *a, **k: [])
    st = cs.get_store()
    calls = []
    monkeypatch.setattr(st, "prune_hard_caps",
                        lambda now_ms, days: calls.append("hard") or 0)
    md._RETENTION_AT["at"] = 0.0
    body = _range(client, t0, t1, interval="1m", fill=1, persist=1).json()
    assert body["fill"]["persisted"] is False
    assert body["fill"].get("stored_bars", 0) == 0
    assert calls == ["hard"]
