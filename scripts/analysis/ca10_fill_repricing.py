#!/usr/bin/env python3
"""CA-10 repricing harness — replay ledger trades under the conservative fill.

`--fill level` reproduces the old optimistic model (stop fills at the level,
floor fills at the floor); `--fill gap` is the CA-10 fix: a bar that opened
through the level fills at the worse of the level and the bar open.

Mirrors the live DSL exit (dsl_exit.py) on 5m bars: effective stop =
min(max_loss_pct, max_loss_roe_pct/lev); phase-2 trailing floor armed at
peak >= protect_pct with tiered retrace (8% -> .35, 15% -> .40); breakeven
lock at peak >= 2.5% (0.05%); consecutive floor breaches required 2 with a
90s post-entry grace; entry-dated stale_flat (240 -> 360 @2026-10-16T11:19Z ->
720 @2026-10-18T07:15Z) gated by book contention (min_positions 3 -> 5
@2026-10-21T09:33Z); hard timeout 1800 min.

Candles: scratch/candlestore JSON per coin (repo candlestore/candles.db is
malformed as of 2026-12-02 — read-only quick_check fails). Ledger:
trader-logs/trades.jsonl OPEN->CLOSE pairs.

Usage:
  python3 scripts/analysis/ca10_fill_repricing.py --from 2026-10-09 --to 2026-10-26
  python3 scripts/analysis/ca10_fill_repricing.py --from 2026-10-09 --to 2026-10-26 --arms
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
from datetime import datetime, timezone

REPO = os.path.expanduser("~/src/hermes-trader")
STORE = os.path.join(REPO, "scratch/candlestore")
LEDGER = os.path.join(REPO, "trader-logs/trades.jsonl")
CFG = os.path.join(REPO, ".agent-config.json")

POL = dict(max_loss=5.0, roe=30.0, protect=1.0, tiers=[(8.0, 0.35), (15.0, 0.40)],
           retrace=0.25, be_trig=2.5, be_lock=0.05, consec=2, grace=90.0,
           hard_min=1800.0, fee_bps=2.5)

_BAR = {}


def _iso(s: str) -> datetime:
    return datetime.fromisoformat(s if "T" in s else s.replace(" ", "T")).replace(tzinfo=timezone.utc)


def bars_for(coin: str):
    if coin in _BAR:
        return _BAR[coin]
    out = {}
    for f in glob.glob(os.path.join(STORE, coin, "5m", "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        arr = d if isinstance(d, list) else d.get("candles", [])
        for b in arr:
            if not isinstance(b, dict):
                continue
            out[int(b["t"])] = (float(b["o"]), float(b["h"]), float(b["l"]), float(b["c"]))
    bars = sorted((t, *v) for t, v in out.items())
    _BAR[coin] = bars
    return bars


def ledger_pairs(from_dt: datetime, to_dt: datetime):
    opens_by = {}
    pairs = []
    for ln in open(LEDGER, errors="replace"):
        try:
            e = json.loads(ln)
        except Exception:
            continue
        if e.get("event") == "OPEN":
            opens_by[(e.get("coin"), e.get("side"), e.get("entry_px"))] = e
        elif e.get("event") == "CLOSE":
            k = (e.get("coin"), e.get("side"), e.get("entry_px"))
            o = opens_by.pop(k, None)
            if o:
                pairs.append((o, e))
    # unresolved opens -> leave them out (no future bars to replay past NOW)
    trades = []
    for o, c in pairs:
        t0 = int(o.get("ts") or 0)
        if not (from_dt.timestamp() * 1000 <= t0 < to_dt.timestamp() * 1000):
            continue
        trades.append(dict(coin=o["coin"], side=o["side"], entry_px=float(o["entry_px"]),
                           t0=t0, lev=int(o.get("leverage") or 5),
                           notional=float(o.get("notional_usd") or 0.0),
                           actual=float(c.get("realized_pnl_usd") or 0.0),
                           actual_spot=float(c.get("spot_pct") or 0.0),
                           exit_type=c.get("exit_type"),
                           close_ts=int(c.get("ts") or 0)))
    trades.sort(key=lambda t: t["t0"])
    return trades


def book_bookends(pairs_all):
    starts, ends = [], []
    ob = {}
    for ln in open(LEDGER, errors="replace"):
        try:
            e = json.loads(ln)
        except Exception:
            continue
        if e.get("event") == "OPEN":
            ob[(e.get("coin"), e.get("side"), e.get("entry_px"))] = int(e.get("ts") or 0)
        elif e.get("event") == "CLOSE":
            k = (e.get("coin"), e.get("side"), e.get("entry_px"))
            t0 = ob.pop(k, None)
            if t0:
                starts.append(t0)
                ends.append(int(e.get("ts") or 0))
    starts.extend(ob.values())  # still-open positions run to now
    ends.extend([9_999_999_999_999] * len(ob))
    starts.sort()
    ends.sort()
    return starts, ends


def policy_for(t0_ms: int) -> dict:
    dt = datetime.fromtimestamp(t0_ms / 1000, tz=timezone.utc)
    p = dict(POL)
    stale = 240.0
    if dt >= _iso("2026-10-16T11:19Z"):
        stale = 360.0
    if dt >= _iso("2026-10-18T07:15Z"):
        stale = 720.0
    min_pos = 3
    if dt >= _iso("2026-10-21T09:33Z"):
        min_pos = 5
    p["stale_minutes"] = stale
    p["min_positions"] = min_pos
    return p


def replay(t: dict, bars, policy: dict, fill: str, book_at) -> dict:
    is_long = t["side"] == "long"
    entry = t["entry_px"]
    lev = max(1, t["lev"])
    times = [b[0] for b in bars]
    i = bisect.bisect_right(times, t["t0"])  # entry bar skipped
    eff = min(policy["max_loss"], policy["roe"] / lev)
    stop_px = entry * (1 - eff / 100) if is_long else entry * (1 + eff / 100)
    floor = stop_px
    peak = entry
    armed = False
    consec = 0

    def fill_px(level, bar_open):
        if fill == "gap":
            return min(level, bar_open) if is_long else max(level, bar_open)
        return level

    for j in range(i, len(bars)):
        bt, o, h, l, c = bars[j]
        elapsed_min = (bt - t["t0"]) / 60_000.0
        # stop first (deeper level), then floor
        if (is_long and l <= stop_px) or (not is_long and h >= stop_px):
            px = fill_px(stop_px, o)
            spot = ((px - entry) / entry * 100) if is_long else ((entry - px) / entry * 100)
            return dict(exit="max_loss", spot=spot, px=px, t=bt, j=j)
        # peak from bar extremes (after entry bar)
        peak = max(peak, h) if is_long else min(peak, l)
        pct = ((peak - entry) / entry * 100) if is_long else ((entry - peak) / entry * 100)
        if pct >= policy["protect"]:
            armed = True
            rt = policy["retrace"]
            for tp, tr in policy["tiers"]:
                if pct >= tp:
                    rt = tr
            f = entry + ((peak - entry) * (1 - rt)) if is_long else entry - ((entry - peak) * (1 - rt))
            floor = max(floor, f) if is_long else min(floor, f)
        if armed and pct >= policy["be_trig"]:
            be = entry * (1 + policy["be_lock"] / 100) if is_long else entry * (1 - policy["be_lock"] / 100)
            floor = max(floor, be) if is_long else min(floor, be)
        # floor breach: range touch; consec counted on close beyond the floor
        if armed:
            breached = (c < floor) if is_long else (c > floor)
            consec = consec + 1 if breached else 0
            if consec >= policy["consec"] and elapsed_min * 60 >= policy["grace"]:
                px = fill_px(floor, o)
                spot = ((px - entry) / entry * 100) if is_long else ((entry - px) / entry * 100)
                return dict(exit="floor_breach", spot=spot, px=px, t=bt, j=j)
        if elapsed_min >= policy["stale_minutes"] and pct < policy["protect"] \
                and book_at(bt) >= policy["min_positions"]:
            spot = ((c - entry) / entry * 100) if is_long else ((entry - c) / entry * 100)
            return dict(exit="stale_flat", spot=spot, px=c, t=bt, j=j)
        if elapsed_min >= policy["hard_min"]:
            spot = ((c - entry) / entry * 100) if is_long else ((entry - c) / entry * 100)
            return dict(exit="hard_timeout", spot=spot, px=c, t=bt, j=j)
    last = bars[-1]
    spot = ((last[4] - entry) / entry * 100) if is_long else ((entry - last[4]) / entry * 100)
    return dict(exit="end_of_window", spot=spot, px=last[4], t=last[0], j=len(bars) - 1)


def run(trades, fill: str, arms: dict | None, book_at):
    res = []
    for t in trades:
        bars = bars_for(t["coin"])
        p = policy_for(t["t0"])
        if arms:
            p.update(arms.get("policy", {}))
        r = replay(t, bars, p, fill, book_at)
        pnl = t["notional"] * r["spot"] / 100 - t["notional"] * 0.0005
        res.append(dict(coin=t["coin"], side=t["side"], t0=t["t0"], actual=t["actual"],
                        pnl=pnl, spot=r["spot"], exit=r["exit"], lev=t["lev"],
                        exit_type=t.get("exit_type"), actual_spot=t.get("actual_spot")))
    return res


def agg(res):
    n = len(res)
    net = sum(r["pnl"] for r in res)
    wins = sum(1 for r in res if r["pnl"] > 0)
    return dict(n=n, net=net, wr=wins / n * 100 if n else 0.0)


def validation(res):
    diffs = [abs(r["pnl"] - r["actual"]) for r in res]
    med = sorted(diffs)[len(diffs) // 2] if diffs else 0.0
    mean = sum(r["pnl"] - r["actual"] for r in res) / len(res) if res else 0.0
    return dict(median_abs_diff=med, mean_diff=mean)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="from_dt", default="2026-10-09")
    ap.add_argument("--to", dest="to_dt", default="2026-10-26")
    ap.add_argument("--arms", action="store_true")
    ap.add_argument("--detail", action="store_true",
                    help="mean replay-vs-ledger spot diff grouped by ledger exit_type")
    args = ap.parse_args()
    fdt, tdt = _iso(args.from_dt + "T00:00:00Z"), _iso(args.to_dt + "T23:59:59Z")
    trades = ledger_pairs(fdt, tdt)
    starts, ends = book_bookends([])

    def book_at(ts):
        return bisect.bisect_right(starts, ts) - bisect.bisect_right(ends, ts)

    base = None
    print(f"# window {args.from_dt} -> {args.to_dt}: {len(trades)} paired trades, "
          f"notional median ${sorted(t['notional'] for t in trades)[len(trades)//2]:.2f}; "
          f"ledger actual net ${sum(t['actual'] for t in trades):+.2f}")
    level_res = None
    gap_res = None
    for fill in ("level", "gap"):
        res = run(trades, fill, None, book_at)
        a = agg(res)
        v = validation(res)
        mix = {}
        for r in res:
            mix[r["exit"]] = mix.get(r["exit"], 0) + 1
        print(f"  {fill:<5} base(live policy): net ${a['net']:+7.2f}  WR {a['wr']:.0f}%  n={a['n']}"
              f"  | vs ledger: mean diff ${v['mean_diff']:+.2f}, median |diff| ${v['median_abs_diff']:.2f}"
              f"  mix {mix}")
        if fill == "level":
            base_level = a
            level_res = res
            base_level_h = (sum(r["pnl"] for r in res if r["t0"] < trades[len(trades)//2]["t0"]),
                            sum(r["pnl"] for r in res if r["t0"] >= trades[len(trades)//2]["t0"]))
        else:
            base = a
            base_h = (sum(r["pnl"] for r in res if r["t0"] < trades[len(trades)//2]["t0"]),
                      sum(r["pnl"] for r in res if r["t0"] >= trades[len(trades)//2]["t0"]))
            gap_res = res

    if args.detail:
        def cls_mean(res):
            groups = {}
            for r in res:
                if r["actual_spot"] is None:
                    continue
                groups.setdefault(r["exit_type"] or "none", []).append(r["spot"] - r["actual_spot"])
            return {k: (len(v), sum(v) / len(v)) for k, v in sorted(groups.items())}
        print("\n  replay-minus-ledger spot diff (%) by ledger exit class")
        lm, gm = cls_mean(level_res), cls_mean(gap_res)
        for k in sorted(set(lm) | set(gm)):
            ln_, lv = lm.get(k, (0, 0.0))
            gn_, gv = gm.get(k, (0, 0.0))
            print(f"    {k:<18} level n={ln_:>3} {lv:+.3f}%/tr | gap n={gn_:>3} {gv:+.3f}%/tr")

    if not args.arms:
        return 0

    arm_defs = {
        "stop4.0": dict(policy=dict(max_loss=4.0)),
        "stop3.0": dict(policy=dict(max_loss=3.0)),
        "stop6.0": dict(policy=dict(max_loss=6.0)),
        "J_s4_r0.30": dict(policy=dict(max_loss=4.0, retrace=0.30)),
        "be3.0": dict(policy=dict(be_trig=3.0)),
    }
    mid_ts = trades[len(trades) // 2]["t0"]
    d3_ts = _iso("2026-10-20T20:39Z").timestamp() * 1000

    def halves(res):
        h1 = sum(r["pnl"] for r in res if r["t0"] < mid_ts)
        h2 = sum(r["pnl"] for r in res if r["t0"] >= mid_ts)
        d3 = sum(r["pnl"] for r in res if r["t0"] >= d3_ts)
        return h1, h2, d3

    print(f"\n  base halves: level H1 {base_level_h[0]:+.2f}/H2 {base_level_h[1]:+.2f} | "
          f"gap H1 {base_h[0]:+.2f}/H2 {base_h[1]:+.2f}")
    print("\n  arm                           fill=level                     fill=gap (CA-10)")
    for name, arm in arm_defs.items():
        lres = run(trades, "level", arm, book_at)
        gres = run(trades, "gap", arm, book_at)
        la, ga = agg(lres), agg(gres)
        lh1, lh2, ld3 = halves(lres)
        gh1, gh2, gd3 = halves(gres)
        print(f"  {name:<27} net ${la['net']:+7.2f} ({la['net']-base_level['net']:+.2f} vs base)"
              f"  H1 {lh1:+.2f}/H2 {lh2:+.2f} d3 {ld3:+.2f}"
              f" | net ${ga['net']:+7.2f} ({ga['net']-base['net']:+.2f} vs base)"
              f"  H1 {gh1:+.2f}/H2 {gh2:+.2f} d3 {gd3:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
