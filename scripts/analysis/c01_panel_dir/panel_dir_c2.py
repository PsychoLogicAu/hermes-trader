"""chronos-2 solo vs panel A/B — the measurement behind the C.01 direction claim.

Why this exists
---------------
Two earlier attempts left direction accuracy unmeasured:

  * `scripts/analysis/panel_feed_probe.py` (sauna, candlestore) had a `dir` bug —
    it compared the signs of price-as-%-of-last, which are always positive, so it
    reported 100.0% in BOTH arms. Its two re-runs then died under host load
    (one timeout, one manual kill) on a box at load ~45 running the live trader.
  * `mv_16.py`, the original multivariate experiment, is hardwired to
    Chronos3Pipeline and feeds a 3-d batched tensor — so the PANEL arm was never
    measured on chronos-2 at all, which is the model the committed shadow signal
    actually runs.

This script closes both gaps. It ran on an idle off-box GPU (16 GB, 0% util) so
it costs the live trader nothing.

Method
------
Mirrors production `chronos_panel._panel_rows` exactly: ONE list-wrapped 2-d
`(n_variates, ctx)` tensor per `predict()` call, output sliced as
`(n_variates, n_quantiles, horizon)`. chronos-2 resolves 1-d elements as
univariate and 2-d as multivariate; we ALWAYS pass 2-d (V=1 for solo) so both
arms share one code path and the only difference is the variate count.

Direction logic is the corrected one: predicted MOVE and actual MOVE are both
taken relative to the anchor close and their signs compared — never the signs of
the prices themselves.

Cross-check: the solo arm here (MAE 0.5634, dir 51.44, cov 72.28, band 1.5199)
lands on the earlier independent `mv_solo.py` chronos-2 baseline (0.563 / 51.4 /
72.3 / 1.520). Two scripts, same numbers — that agreement is what makes the
`dir` column trustworthy.

Result (200 windows, stride 12, ctx 50, horizon 12, n=3200 per arm, cuda fp16)
------------------------------------------------------------------------------
    arm      MAE     RMSE    dir      cov     band    ms/call
    solo     0.5634  0.8879  51.44%   72.28%  1.5199  13.16
    majors   0.5586  0.8808  51.50%   74.62%  1.5656  11.61
    panel    0.5567  0.8790  53.16%   73.47%  1.5450  11.48

    dir solo vs panel: +1.72pp, z=1.376, p=0.169, 95% CI [-0.73pp, +4.17pp]
    -> NOT significant. Do not quote a direction gain.

    MAE improved on 11/16 coins, dir on 13/16 — the effect SIGN replicates from
    the sauna probe (MAE -2.5%, band +2.6% wider, cov +2.3pp) at smaller
    magnitude, across two independent datasets. Magnitude does not replicate;
    sign does. That is the honest summary.

    Latency: one 16-variates pass (11.48ms) replaces 16 solo calls (210.6ms) —
    18.3x amortization, 275 MB peak. This is the durable argument for the feed.

Inputs
------
`panel.csv`: the aligned 16-coin 5m close grid (header `t,BTC,ETH,...`), exported
from the candlestore. Not committed (3.4 MB of derived data); regenerate from
`candlestore/candles.db` or point PANEL_CSV at an existing export.

Usage: PANEL_CSV=/work/panel.csv OUT_JSON=/work/out.json \
       python panel_dir_c2.py <model_id> <device> <dtype> <nwin> <stride>
"""
import os, sys, time, json, csv, math, statistics as st
import torch
from collections import defaultdict

MODEL, DEVICE, DTYPE, NWIN, STRIDE = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
CTX, H = 50, 12
PANEL_CSV = os.environ.get("PANEL_CSV", "/work/panel.csv")
OUT_JSON = os.environ.get("OUT_JSON", "/work/mv_c2.json")
os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", "/work/hf"))
torch.set_num_threads(8)

coins = None
rows = []
with open(PANEL_CSV) as f:
    r = csv.reader(f)
    coins = next(r)[1:]
    for row in r:
        rows.append([float(x) for x in row[1:]])
P = torch.tensor(rows, dtype=torch.float32)          # (T, n_coins)
T, N = P.shape
print(json.dumps({"panel": [T, N], "coins": coins, "model": MODEL}), flush=True)


def idx_q(qs, target):
    return min(range(len(qs)), key=lambda i: abs(qs[i] - target))


from chronos import Chronos2Pipeline, Chronos3Pipeline
cls = Chronos2Pipeline if "chronos-2" in MODEL else Chronos3Pipeline
dt = {"float32": torch.float32, "float16": torch.float16,
      "bfloat16": torch.bfloat16}[DTYPE]
t0 = time.time()
p = cls.from_pretrained(MODEL, device_map=("cpu" if DEVICE == "cpu" else "cuda"),
                        dtype=dt)
load_s = round(time.time() - t0, 1)
qs = [float(q) for q in p.quantiles]
i10, i50, i90 = idx_q(qs, 0.1), idx_q(qs, 0.5), idx_q(qs, 0.9)
print(json.dumps({"load_s": load_s, "n_quantiles": len(qs),
                  "i10": i10, "i50": i50, "i90": i90}), flush=True)

VARIANTS = {
    "solo":   lambda ti: [ti],
    "majors": lambda ti: sorted({0, 1, 2, ti}),      # BTC, ETH, SOL + target
    "panel":  lambda ti: list(range(N)),
}

agg = {v: defaultdict(lambda: {"n": 0, "mae": 0.0, "rmse": 0.0, "dir_ok": 0,
                               "dir_n": 0, "cov": 0, "band": 0.0})
       for v in VARIANTS}
lat = {v: [] for v in VARIANTS}
nwin_done = 0

for w in range(NWIN):
    end = T - H - w * STRIDE
    if end - CTX < 1:
        break
    nwin_done += 1
    cache = {}

    def run(idxs):
        """One predict() per DISTINCT variate set, shared across target coins."""
        key = tuple(idxs)
        if key not in cache:
            # production shape: (n_variates, ctx), list-wrapped
            mat = P[end - CTX:end, list(idxs)].t().contiguous()
            t = time.time()
            out = p.predict([mat], prediction_length=H)
            cache[key] = (out[0], (time.time() - t) * 1000)
        return cache[key]

    preds = {}
    for vname, selector in VARIANTS.items():
        for ti in range(N):
            idxs = selector(ti)
            f, ms = run(idxs)
            pos = list(idxs).index(ti)
            preds[(vname, ti)] = (float(f[pos, i50, -1]),
                                  float(f[pos, i10, -1]),
                                  float(f[pos, i90, -1]))
            lat[vname].append(ms)

    for ti in range(N):
        last = float(P[end - 1, ti])
        act = float(P[end - 1 + H, ti])
        if last <= 0:
            continue
        for vname in VARIANTS:
            med, lo, hi = preds[(vname, ti)]
            a = agg[vname][ti]
            pm, pa = (med - last) / last * 100, (act - last) / last * 100
            err = abs(pm - pa)
            a["n"] += 1
            a["mae"] += err
            a["rmse"] += err * err
            a["band"] += (hi - lo) / last * 100
            # CORRECTED dir: compare the signs of the MOVES, not of prices.
            if abs(pm) > 1e-9:
                a["dir_n"] += 1
                a["dir_ok"] += int((pm > 0) == (pa > 0))
            a["cov"] += int(lo <= act <= hi)
    if w % 10 == 0:
        print(f"  window {w}/{NWIN}", flush=True)


def roll(a):
    n = a["n"] or 1
    return {"n": a["n"],
            "mae": round(a["mae"] / n, 4),
            "rmse": round(math.sqrt(a["rmse"] / n), 4),
            "dir": round(a["dir_ok"] / max(a["dir_n"], 1) * 100, 2),
            "cov": round(a["cov"] / max(a["n"], 1) * 100, 2),
            "band": round(a["band"] / n, 4),
            "dir_n": a["dir_n"]}


def pooled(vname):
    """Pool every (window, coin) sample -- the statistic that matters."""
    tot = {"n": 0, "mae": 0.0, "rmse": 0.0, "dir_ok": 0, "dir_n": 0,
           "cov": 0, "band": 0.0}
    for ti in range(N):
        a = agg[vname][ti]
        for k in ("n", "mae", "rmse", "dir_ok", "dir_n", "cov", "band"):
            tot[k] += a[k]
    n = tot["n"] or 1
    return {"n": tot["n"],
            "mae": round(tot["mae"] / n, 4),
            "rmse": round(math.sqrt(tot["rmse"] / n), 4),
            "dir": round(tot["dir_ok"] / max(tot["dir_n"], 1) * 100, 2),
            "cov": round(tot["cov"] / max(tot["n"], 1) * 100, 2),
            "band": round(tot["band"] / n, 4),
            "dir_n": tot["dir_n"]}


out = {"model": MODEL, "device": DEVICE, "dtype": DTYPE, "ctx": CTX,
       "horizon": H, "stride": STRIDE, "windows_done": nwin_done,
       "load_s": load_s,
       "mean_variates": {v: round(st.mean([len(VARIANTS[v](ti)) for ti in range(N)]), 3)
                         for v in VARIANTS},
       "pooled": {v: pooled(v) for v in VARIANTS},
       "per_coin_mean": {v: round(st.mean([roll(agg[v][ti])["mae"] for ti in range(N)]), 4)
                         for v in VARIANTS},
       "lat_ms_median": {v: round(sorted(lat[v])[len(lat[v]) // 2], 2)
                         for v in VARIANTS if lat[v]},
       "per_coin": {v: {coins[ti]: roll(agg[v][ti]) for ti in range(N)}
                    for v in VARIANTS}}
if DEVICE == "cuda":
    out["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 1e6)

with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({k: out[k] for k in
                  ("model", "device", "windows_done", "mean_variates",
                   "pooled", "lat_ms_median", "peak_alloc_mb")}, indent=1),
      flush=True)