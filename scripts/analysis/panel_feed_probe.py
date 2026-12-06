"""Does the PANEL feed help chronos-2 on OUR bars? (de-risk probe, read-only)

ANSWER (2026-12-06): partly — see RESULT below. The point-accuracy edge is real
but small; the calibration story that motivated this probe did NOT reproduce.

Origin: the multivariate gain measured on chronos-3-base (C.01 / t_ea55b577) read
as a CALIBRATION win — solo bands ~34% over-wide (90.9% coverage vs nominal 80),
the 16-coin panel landing at nominal with a 32% narrower band. chronos-2 is the
model the bot actually runs, and its predict() takes a 2-d (n_variates, history)
tensor for multivariate inference natively -- so the same feed could be A/B'd
against the LIVE `[chronos]` accrual lines with zero new dependency.

This probe answered that question before any module got written: does feeding the
aligned basket change chronos-2's band width / coverage / direction on our own 5m
closes? It does change them, but NOT in the direction the chronos-3 result
implied — so the premise was corrected before the module shipped rather than
carried forward as a justification.

Source: candlestore (ZERO HL weight -- the candle budget is chronically
exhausted; marketd is the sole writer since PR #188). Opened mode=ro.

Policy under test (the same one the module will ship):
  * align every basket coin onto the 5m slot grid anchored at the newest bar
  * forward-fill gaps up to `max_gap` slots (a missing bar is not a zero)
  * DROP a coin whose coverage inside the context window is below
    `min_coverage`, or whose newest bar is older than `max_stale_slots`
  * ONE predict() per window for the whole basket

Usage: .venv/bin/python scripts/analysis/panel_feed_probe.py [n_windows] [stride]

RESULT (2026-12-06, n=860 per arm, 60 windows): the calibration premise did NOT
transfer to chronos-2. Solo MAE 1.0153 -> panel 0.9897 (-2.5%), RMSE -2.2%, but
the band got +2.6% WIDER (3.0939 -> 3.1754) and coverage rose only 73.40% ->
75.70% against a nominal 80 — i.e. BOTH arms are under-wide, and the chronos-3
"narrower band at nominal coverage" story belongs to chronos-3, not here. What
the panel does buy on chronos-2 is a small point-accuracy edge plus ~5.9x cheaper
per coin (295.7ms per basket pass over ~14.7 variates = ~20.2ms/coin amortized,
vs 119.3ms for a solo pass).

CAVEAT on the `dir` column: an earlier revision of this probe compared the signs
of price-as-%-of-last, which are always positive, so it reported 100.0% direction
accuracy in BOTH arms. It now compares the move from the anchor close. Numbers
from the corrected version are the only valid ones.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import struct
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB = os.path.join(REPO, "candlestore", "candles.db")
INTERVAL = "5m"
SLOT_MS = 300_000
CTX = 50
HORIZON = 12
# The basket that inner-joined cleanly on 2026-12-06 (C.01 evidence).
BASKET = ["BTC", "ETH", "SOL", "DOGE", "XRP", "ADA", "LINK", "AVAX",
          "DOT", "LTC", "BNB", "SUI", "APT", "OP", "ARB", "NEAR"]
MAX_GAP = 3          # slots a coin may miss before its bar is treated as absent
MIN_COVERAGE = 0.80  # fraction of the context window a coin must hold
MAX_STALE = 6        # slots past the grid anchor before a coin is dropped


def load_closes(coin: str) -> dict[int, float]:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT t, ohlcv FROM bars WHERE coin=? AND interval=? ORDER BY t",
        (coin, INTERVAL)).fetchall()
    con.close()
    out = {}
    for t, blob in rows:
        out[int(t)] = struct.unpack("<5f", blob)[3]
    return out


def align(panel: dict[str, dict[int, float]], anchor: int, ctx: int):
    """Build the (n_variates, ctx) matrix at `anchor`, or None if too thin.

    Returns (matrix, kept_coins, target_index, dropped) -- target_index is the
    row of the coin whose forecast we read (the loop sets it per window).
    """
    slots = [anchor - i * SLOT_MS for i in range(ctx - 1, -1, -1)]
    kept: list[str] = []
    rows: list[list[float]] = []
    dropped: dict[str, str] = {}
    for coin, series in panel.items():
        newest = max(series) if series else 0
        if newest < anchor - MAX_STALE * SLOT_MS:
            dropped[coin] = "stale"
            continue
        filled: list[float] = []
        last = None
        gap = 0
        for s in slots:
            v = series.get(s)
            if v is not None:
                last, gap = v, 0
                filled.append(v)
            elif last is not None and gap < MAX_GAP:
                gap += 1
                filled.append(last)          # forward-fill: a gap is not a zero
            else:
                filled.append(float("nan"))
        have = sum(1 for v in filled if not math.isnan(v))
        if have / ctx < MIN_COVERAGE:
            dropped[coin] = f"coverage {have}/{ctx}"
            continue
        # A residual NaN (head of the window before the first real bar) is
        # back-filled from the first known value so the model never sees NaN.
        first = next((v for v in filled if not math.isnan(v)), None)
        if first is None:
            dropped[coin] = "empty"
            continue
        filled = [first if math.isnan(v) else v for v in filled]
        kept.append(coin)
        rows.append(filled)
    if not kept:
        return None, kept, -1, dropped
    import torch
    return torch.tensor(rows, dtype=torch.float32), kept, kept.index("_TARGET_") if "_TARGET_" in kept else -1, dropped


def metrics(truth: list[float], med: list[float], lo: list[float], hi: list[float], last: float):
    """Path MAE/RMSE in %, direction hit, q10-q90 coverage, band width."""
    if not truth or last <= 0:
        return None
    tp = [t / last * 100 for t in truth]
    mp = [m / last * 100 for m in med]
    ae = [abs(a - b) for a, b in zip(tp, mp)]
    se = [(a - b) ** 2 for a, b in zip(tp, mp)]
    # Coverage = the fraction of horizon steps where the REALISED path lands
    # inside the model's own q10-q90 band. Nominal 80% for a calibrated model.
    # (First draft compared med<=lo<=hi, which is never true and read 0.0%.)
    lp = [l / last * 100 for l in lo]
    hp = [h / last * 100 for h in hi]
    cov = sum(1 for t, l, h in zip(tp, lp, hp) if l <= t <= h) / len(med)
    band = sum((c - b) / last * 100 for b, c in zip(lo, hi)) / len(lo)
    # Direction compares MOVES from the anchor close, not levels. tp/mp are
    # price-as-%-of-last (both ~100 and always positive), so testing their signs
    # asked "is a price positive" and read 100.0% on every sample -- the first
    # draft's bug. MAE/RMSE/cov/band are unaffected: they all compare on the
    # same scale, so only this one line was wrong.
    d_med = (med[-1] - last) > 0
    d_true = (truth[-1] - last) > 0
    return {
        "mae": sum(ae) / len(ae),
        "rmse": math.sqrt(sum(se) / len(se)),
        "dir": 1 if d_med == d_true else 0,
        "cov": cov,
        "band": band,
    }


def main() -> int:
    n_windows = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    stride = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    print(f"loading {len(BASKET)} coins from candlestore (read-only) ...", flush=True)
    t0 = time.time()
    panel = {c: load_closes(c) for c in BASKET}
    for c, s in panel.items():
        print(f"  {c:6} {len(s):7} bars", flush=True)
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    # Grid anchor: the newest slot every healthy coin shares. Use the median of
    # the per-coin newest bars so one dead coin cannot drag the anchor back.
    newest = sorted(max(s) for s in panel.values() if s)
    anchor = newest[len(newest) // 2]
    anchor -= anchor % SLOT_MS
    print(f"anchor slot {anchor} ({time.strftime('%Y-%m-%d %H:%M', time.gmtime(anchor/1000))} UTC)", flush=True)

    from chronos import Chronos2Pipeline
    print("loading chronos-2 ...", flush=True)
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    levels = [float(q) for q in pipe.quantiles]
    print(f"quantiles ({len(levels)}): {levels}", flush=True)
    i_lo = min(range(len(levels)), key=lambda i: abs(levels[i] - 0.1))
    i_med = min(range(len(levels)), key=lambda i: abs(levels[i] - 0.5))
    i_hi = min(range(len(levels)), key=lambda i: abs(levels[i] - 0.9))

    # Walk the grid backwards so the newest window is the first scored one.
    targets = [c for c in BASKET if panel.get(c)]
    acc: dict[str, list] = {"solo": [], "panel": []}
    drops: dict[str, int] = {}
    n_panels: list[int] = []
    solo_ms: list[float] = []
    panel_ms: list[float] = []

    for w in range(n_windows):
        a = anchor - w * stride * SLOT_MS
        # ---- build the aligned panel at this anchor ----
        # Re-use one align() call: the matrix holds every basket coin; the
        # target rotates so each coin gets scored on its own row.
        mat, kept, _, dropped = align(panel, a, CTX)
        if mat is None or mat.shape[0] < 2:
            continue
        for c, why in dropped.items():
            drops[why.split()[0]] = drops.get(why.split()[0], 0) + 1
        n_panels.append(mat.shape[0])

        # ---- ONE predict() for the whole basket (cross-learning over variates) ----
        t = time.time()
        fc = pipe.predict([mat], prediction_length=HORIZON)[0]
        panel_ms.append((time.time() - t) * 1000)
        # fc: (n_variates, n_quantiles, horizon)

        for ri, coin in enumerate(kept):
            series = panel[coin]
            fut = [a + (k + 1) * SLOT_MS for k in range(HORIZON)]
            truth = [series.get(s) for s in fut]
            if any(v is None for v in truth):
                continue
            last = float(mat[ri, -1])
            f = fc[ri]
            m = metrics(truth,
                        [float(f[i_med, k]) for k in range(HORIZON)],
                        [float(f[i_lo, k]) for k in range(HORIZON)],
                        [float(f[i_hi, k]) for k in range(HORIZON)],
                        last)
            if m:
                acc["panel"].append((coin, m))

            # ---- solo arm: same candles, one variate, same call ----
            t = time.time()
            fs = pipe.predict([mat[ri]], prediction_length=HORIZON)[0]
            solo_ms.append((time.time() - t) * 1000)
            ms = metrics(truth,
                         [float(fs[0, i_med, k]) for k in range(HORIZON)],
                         [float(fs[0, i_lo, k]) for k in range(HORIZON)],
                         [float(fs[0, i_hi, k]) for k in range(HORIZON)],
                         last)
            if ms:
                acc["solo"].append((coin, ms))

        if (w + 1) % 5 == 0:
            print(f"  window {w+1}/{n_windows}  scored solo={len(acc['solo'])} panel={len(acc['panel'])}", flush=True)

    def agg(rows):
        if not rows:
            return None
        n = len(rows)
        return {
            "n": n,
            "mae": sum(r[1]["mae"] for r in rows) / n,
            "rmse": sum(r[1]["rmse"] for r in rows) / n,
            "dir": sum(r[1]["dir"] for r in rows) / n * 100,
            "cov": sum(r[1]["cov"] for r in rows) / n * 100,
            "band": sum(r[1]["band"] for r in rows) / n,
        }

    # Per-coin solo-vs-panel deltas: the C.01 finding was that the gain
    # concentrates in the ALTS, not the majors, so the aggregate alone hides the
    # thing worth acting on. Keyed by coin; only coins scored in BOTH arms.
    solo_by, panel_by = {}, {}
    for c, m in acc["solo"]:
        solo_by.setdefault(c, []).append(m)
    for c, m in acc["panel"]:
        panel_by.setdefault(c, []).append(m)
    per_coin = {}
    for c in sorted(set(solo_by) & set(panel_by)):
        s, p = solo_by[c], panel_by[c]
        ns, np_ = len(s), len(p)
        per_coin[c] = {
            "n_solo": ns, "n_panel": np_,
            "mae_solo": sum(x["mae"] for x in s) / ns,
            "mae_panel": sum(x["mae"] for x in p) / np_,
            "cov_solo": sum(x["cov"] for x in s) / ns * 100,
            "cov_panel": sum(x["cov"] for x in p) / np_ * 100,
            "band_solo": sum(x["band"] for x in s) / ns,
            "band_panel": sum(x["band"] for x in p) / np_,
            "dir_solo": sum(x["dir"] for x in s) / ns * 100,
            "dir_panel": sum(x["dir"] for x in p) / np_ * 100,
        }
        per_coin[c]["mae_delta_pct"] = (
            (per_coin[c]["mae_panel"] - per_coin[c]["mae_solo"])
            / per_coin[c]["mae_solo"] * 100 if per_coin[c]["mae_solo"] else 0.0)

    out = {
        "model": "amazon/chronos-2",
        "ctx": CTX, "horizon": HORIZON, "stride": stride,
        "basket": len(BASKET),
        "mean_panel_variates": sum(n_panels) / len(n_panels) if n_panels else 0,
        "drop_reasons": drops,
        "solo_ms_median": sorted(solo_ms)[len(solo_ms) // 2] if solo_ms else 0,
        "panel_ms_median": sorted(panel_ms)[len(panel_ms) // 2] if panel_ms else 0,
        "solo": agg(acc["solo"]),
        "panel": agg(acc["panel"]),
        "per_coin": per_coin,
    }
    print("\n" + json.dumps(out, indent=2), flush=True)
    with open(os.path.join(REPO, "scratch", "_panel_feed_probe.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
