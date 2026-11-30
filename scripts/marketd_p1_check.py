#!/usr/bin/env python3
"""W4 / P1 equivalence harness for marketd (docs/MARKETD.md, t_4745c540).

Phase A (ALWAYS; zero HL weight): what the shared candlestore says (sqlite
read-only, host side) must equal what marketd serves over HTTP, bar for bar,
field for field — wire/serialization fidelity + confirmed-bar-only rule.

Phase B (--live only; spends real weight, spaced): the SAME window fetched
DIRECT (host hl_client -> HL) vs served by marketd (POST /info
candleSnapshot). Same underlying HL response and same parse path must yield
identical floats. Also probes window-hit accounting (repeat = zero weight)
and the marketd-only `fresh` extension (bypasses the window read, re-charged).

Weight discipline: Phase B defaults to 1m + 1d + one fresh repeat = 3 HL
hits (3x w20) spread by --gap seconds. Run when trader.log skips are calm.
"""
import argparse
import json
import sqlite3
import struct
import sys
import time
import urllib.request

STORE_DB = "candlestore/candles.db"
MARKETD = "http://127.0.0.1:8300"
MS_PER = {"1m": 60_000, "5m": 300_000, "15m": 900_000,
          "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
FIELDS = ("t", "o", "h", "l", "c", "v")


def http_json(url, payload=None, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode() if payload else None,
        headers={"Content-Type": "application/json", "X-Consumer": "p1-check"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def store_bars(db, coin, interval, count, now_ms):
    dur = MS_PER[interval]
    cur = db.execute(
        "SELECT t,ohlcv FROM bars WHERE coin=? AND interval=? AND t+?<=? "
        "ORDER BY t DESC LIMIT ?", (coin, interval, dur, now_ms, count))
    rows = [{"t": t, **dict(zip(("o", "h", "l", "c", "v"),
                                struct.unpack("<5f", blob)))}
            for t, blob in cur.fetchall()]
    return sorted(rows, key=lambda b: b["t"])


def compare(label, want, got, sparse_ok=False):
    """Exact field-for-field equality on the common t set; report deltas.

    sparse_ok=True downgrades 'served fewer bars than requested' to a PASS
    when every served bar matches AND the served set is the newest part of
    want: that is the documented confirmed-only window property of
    _store_served (it windows at end-count*interval and cannot see past a
    stale/sparse interval, e.g. 1m for an unharvested coin). It is recorded
    as a COVERAGE caveat, never as a fidelity failure.
    """
    wt = {b["t"] for b in want}
    gt = {b["t"] for b in got}
    missing, extra = wt - gt, gt - wt
    bad = 0
    gw = {b["t"]: b for b in want}
    for b in got:
        if b["t"] in gw and any(b[f] != gw[b["t"]][f] for f in FIELDS):
            bad += 1
    if not missing and not extra and not bad:
        print(f"  PASS {label}: want={len(want)} got={len(got)} (exact)")
        return True
    if bad:
        print(f"  FAIL {label}: FIELD MISMATCH={bad} (serialization/parity break)")
        return False
    if extra:
        print(f"  FAIL {label}: served bars the store does not have: {sorted(extra)[:3]}")
        return False
    # missing only — legit iff served == the NEWEST tail of want and the
    # unserved bars all predate marketd's reachable window (end-count*iv).
    tail = [b["t"] for b in want][-len(got):] if got else []
    contiguous_tail = got and [b["t"] for b in got] == tail
    window_ms = (len(want) + 5) * _iv_ms(label)
    oldest_unserved_newer_than_window = (
        time.time() * 1000 - max(missing) < window_ms)
    if sparse_ok and contiguous_tail and not oldest_unserved_newer_than_window:
        oldest_served_age = (time.time() * 1000 - got[0]["t"]) / 60000
        print(f"  PASS {label}: got={len(got)}/{len(want)} exact; {len(missing)} older "
              f"bars predate the count-window (served reaches {oldest_served_age:.0f}min "
              f"back) — COVERAGE only")
        return True
    if sparse_ok and not got and not oldest_unserved_newer_than_window:
        age = (time.time() * 1000 - want[-1]["t"]) / 60000
        print(f"  PASS {label}: 0/{len(want)} served — store's newest {label.split('/')[1]} "
              f"bar is ~{age:.0f}min back, outside the count-window "
              f"— COVERAGE only (needs live path / harvest)")
        return True
    print(f"  FAIL {label}: missing={sorted(missing)[:3]} "
          f"(contig_tail={contiguous_tail} within-window={oldest_unserved_newer_than_window})")
    return False


def _iv_ms(label: str) -> int:
    return MS_PER[label.split("/")[1].split()[0]]


def phase_a(db, coins, intervals, count):
    print(f"PHASE A — store truth vs marketd wire (zero HL weight), count={count}")
    ok = True
    for coin in coins:
        for iv in intervals:
            n = db.execute("SELECT count(*) FROM bars WHERE coin=? AND interval=?",
                           (coin, iv)).fetchone()[0]
            if n < 5:
                continue
            now_ms = int(time.time() * 1000)
            # boundary: bars CLOSED at least 2 min before our clock read;
            # both sides then truncate to the newest `count` bars under it
            # (kills any marketd-clock race on the edge bar).
            boundary = now_ms - 120_000 - MS_PER[iv]
            want = store_bars(db, coin, iv, count, boundary + MS_PER[iv])[-count:]
            served = http_json(f"{MARKETD}/candles?coin={coin}&interval={iv}&count={count + 5}")
            if served.get("source") != "store-confirmed" or served.get("partial"):
                print(f"  FAIL {coin}/{iv}: source={served.get('source')} partial={served.get('partial')}")
                ok = False
                continue
            got = [b for b in served["bars"] if b["t"] <= boundary][-count:]
            # confirmed-only rule: every served bar must be closed vs live clock
            now2 = int(time.time() * 1000)
            unconfirmed = [b["t"] for b in served["bars"] if b["t"] + MS_PER[iv] > now2]
            if unconfirmed:
                print(f"  FAIL {coin}/{iv}: served unconfirmed bars {unconfirmed}")
                ok = False
            ok &= compare(f"{coin}/{iv}", want, got, sparse_ok=True)
    return ok


def norm_bars(raw):
    """Accept both wire shapes: POST /info = HL raw list (string fields),
    GET /candles = marketd envelope dict (float fields)."""
    if isinstance(raw, dict):
        raw = raw.get("bars", [])
    out = []
    for b in raw:
        row: dict[str, float] = {"t": float(int(b["t"]))}
        for f in ("o", "h", "l", "c", "v"):
            row[f] = float(b[f])
        out.append(row)
    return out


def phase_b(coin, intervals, count, gap):
    print(f"PHASE B — direct vs proxy paired live fetch ({coin}, count={count}, gap={gap}s)")
    from hermes_trader.client import hl_client  # repo direct path, host process
    ok = True
    before = http_json(f"{MARKETD}/stats")
    # window/fresh probes need the SAME payload seconds after its own priming
    # fetch: the coverage check is real semantics (a shifted window legitimately
    # re-fetches), so probe coverage with an unchanged req, immediately.
    iv0 = intervals[0]
    t0 = int(time.time() * 1000)
    req0 = {"type": "candleSnapshot",
            "req": {"coin": coin, "interval": iv0,
                    "startTime": t0 - count * MS_PER[iv0], "endTime": t0}}
    probes: dict[str, bool] = {}
    for idx, iv in enumerate(intervals):
        t_read_direct = int(time.time() * 1000)
        direct = hl_client.fetch_hl_candles(coin, iv, count)
        d = [{f: getattr(c, f) for f in FIELDS} for c in direct]
        time.sleep(gap)
        if iv == iv0:
            req = req0
        else:
            now = int(time.time() * 1000)
            req = {"type": "candleSnapshot",
                   "req": {"coin": coin, "interval": iv,
                           "startTime": now - count * MS_PER[iv], "endTime": now}}
        prox_raw = http_json(f"{MARKETD}/info", req)
        p = norm_bars(prox_raw)
        cutoff = min(t_read_direct, int(time.time() * 1000)) - MS_PER[iv]
        dc = [b for b in d if b["t"] <= cutoff]
        pc = [b for b in p if b["t"] <= cutoff]
        print(f"  (proxy_wire={'raw-list' if isinstance(prox_raw, list) else 'envelope'} "
              f"direct_tail={d[-1]['t'] if d else None} "
              f"proxy_tail={p[-1]['t'] if p else None} confirmed_compared={len(dc)})")
        ok &= compare(f"{coin}/{iv} direct-vs-proxy (confirmed)", dc, pc)
        if iv == iv0:
            # window hit: identical req seconds after priming = zero weight
            time.sleep(2)
            s1 = http_json(f"{MARKETD}/stats")
            http_json(f"{MARKETD}/info", req)
            s2 = http_json(f"{MARKETD}/stats")
            w1, w2 = sum(s1.get("weight_per_type", {}).values()), sum(s2.get("weight_per_type", {}).values())
            hit_delta = s2.get("window_hits", 0) - s1.get("window_hits", 0)
            probes["window_hit"] = (w2 == w1 and hit_delta > 0)
            print(f"  {'PASS' if probes['window_hit'] else 'FAIL'} identical-req repeat "
                  f"=> weight+{w2 - w1} window_hits+{hit_delta} (expect +0, +1)")
            ok &= probes["window_hit"]
            # fresh=True: must bypass the window and re-charge
            http_json(f"{MARKETD}/info", {**req, "fresh": True})
            s3 = http_json(f"{MARKETD}/stats")
            fresh_delta = sum(s3.get("weight_per_type", {}).values()) - w2
            print(f"  {'PASS' if fresh_delta == 20 else 'FAIL'} fresh=True => weight+{fresh_delta} (expect +20)")
            ok &= fresh_delta == 20
        else:
            time.sleep(gap)
    after = http_json(f"{MARKETD}/stats")
    print(f"  marketd calls during run: {after.get('total_calls', 0) - before.get('total_calls', 0)}; "
          f"weight_per_type={after.get('weight_per_type', {})}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", nargs="+", default=["BTC", "ETH", "SOL", "HYPE"])
    ap.add_argument("--intervals", nargs="+", default=list(MS_PER))
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--live", action="store_true", help="run Phase B (spends HL weight)")
    ap.add_argument("--skip-a", action="store_true",
                    help="skip Phase A (use when fetch is enabled — Phase A asserts store-confirmed)")
    ap.add_argument("--live-coin", default="HYPE")
    ap.add_argument("--live-intervals", nargs="+", default=["1m", "1d"])
    ap.add_argument("--gap", type=int, default=20)
    a = ap.parse_args()

    db = sqlite3.connect(f"file:{STORE_DB}?mode=ro", uri=True, timeout=10)
    ok = True
    if not a.skip_a:
        ok = phase_a(db, a.coins, a.intervals, a.count)
    if a.live:
        ok &= phase_b(a.live_coin, a.live_intervals, a.count, a.gap)
    print("OVERALL:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
