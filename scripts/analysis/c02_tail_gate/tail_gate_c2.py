"""TAIL-GATE geometry: does the panel feed change what the tail gate does?

The question this answers
-------------------------
`chronos_tail_trigger_gate` (risk_gates.py:2077-2083) does NOT read the
endpoint. It reads the ADVERSE QUANTILE PATH:

    path = q10_path if long else q90_path
    window = path[:k]                       # k = window_steps = 6
    tail = min(window) if long else max(window)
    breached = tail <= -x  (long)  /  tail >= +x  (short)

Every prior measurement (panel_feed_probe.py, panel_dir_c2.py) scored the
HORIZON-12 ENDPOINT -- MAE/dir/band/coverage at step 12. None of those touch
the quantity the gate actually consumes. So "is the panel feed a better or
worse tail-gate input than solo chronos-2?" was genuinely UNMEASURED.

This script measures it. Same production convention as panel_dir_c2.py:
ONE list-wrapped 2-d (n_variates, ctx) tensor per predict(), output sliced as
(n_variates, n_quantiles, horizon), paths taken as pct-move from the anchor
close -- identical to how chronos_panel.py emits q10_path_pct / q90_path_pct
(chronos_panel.py:607-611).

What we report
--------------
1. BREACH RATE at fixed x for solo vs panel, per side, at the live constants
   (chronos gate x=3.0 k=6; tirex gate x=4.0 k=6; tail_spread_comparator
   x=2.5 k=6). If the panel's adverse path is wider, the SAME constant fires
   MORE often -- the gate gets re-sited without any number changing.
2. EQUIVALENT-X: the constant at which the panel would reproduce the SOLO
   breach rate. That is the number an owner would have to hand-edit to keep
   firing rate unchanged, and it is the whole calibration-hazard question
   quantified instead of argued.
3. Tail-statistic distribution (mean/p50/p90) per arm so the threshold's
   position relative to the path is visible, not inferred.

Scope note: solo vs panel only. TiRex is a different model with its own
calibrated constant (4.0) and is not installed on this box; a cross-model
tail comparison would not be apples-to-apples anyway.

Usage: PANEL_CSV=... OUT_JSON=... python tail_gate_c2.py <model> <device> <dtype> <nwin> <stride>
"""
import os, sys, time, json, csv, math, statistics as st
import torch
from collections import defaultdict

MODEL, DEVICE, DTYPE, NWIN, STRIDE = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
CTX, H = 50, 12
K = 6                                   # window_steps, as shipped
PANEL_CSV = os.environ.get("PANEL_CSV", "/work/panel.csv")
OUT_JSON = os.environ.get("OUT_JSON", "/work/tail_gate.json")
os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", "/work/hf"))
torch.set_num_threads(8)

# live constants read from .agent-config.json on 2026-12-06
LIVE_X = {
    "chronos_tail_trigger_gate": 3.0,
    "tirex_tail_trigger_gate": 4.0,
    "tail_spread_comparator": 2.5,
    "timesfm_tail_trigger_gate": 2.4,   # k=12 there, reported at k=6 for parity
}

coins, rows = None, []
with open(PANEL_CSV) as f:
    r = csv.reader(f)
    coins = next(r)[1:]
    for row in r:
        rows.append([float(x) for x in row[1:]])
P = torch.tensor(rows, dtype=torch.float32)
T, N = P.shape
print(json.dumps({"panel": [T, N], "model": MODEL, "k": K}), flush=True)


def idx_q(qs, target):
    return min(range(len(qs)), key=lambda i: abs(qs[i] - target))


from chronos import Chronos2Pipeline, Chronos3Pipeline
cls = Chronos2Pipeline if "chronos-2" in MODEL else Chronos3Pipeline
dt = {"float32": torch.float32, "float16": torch.float16,
      "bfloat16": torch.bfloat16}[DTYPE]
t0 = time.time()
p = cls.from_pretrained(MODEL, device_map=("cpu" if DEVICE == "cpu" else "cuda"),
                        dtype=dt)
qs = [float(q) for q in p.quantiles]
i10, i90 = idx_q(qs, 0.1), idx_q(qs, 0.9)
print(json.dumps({"load_s": round(time.time() - t0, 1), "n_q": len(qs),
                  "i10": i10, "i90": i90}), flush=True)

VARIANTS = {"solo": lambda ti: [ti], "panel": lambda ti: list(range(N))}

# collect the tail statistic per (variant, side): list of floats
tails = {v: {"long": [], "short": []} for v in VARIANTS}
# full path magnitude stats for context
pathmag = {v: {"long": [], "short": []} for v in VARIANTS}
lat = {v: [] for v in VARIANTS}
nwin_done = 0

for w in range(NWIN):
    end = T - H - w * STRIDE
    if end - CTX < 1:
        break
    nwin_done += 1
    cache = {}

    def run(idxs):
        key = tuple(idxs)
        if key not in cache:
            mat = P[end - CTX:end, list(idxs)].t().contiguous()
            t = time.time()
            out = p.predict([mat], prediction_length=H)
            cache[key] = (out[0], (time.time() - t) * 1000)
        return cache[key]

    for vname, selector in VARIANTS.items():
        for ti in range(N):
            idxs = selector(ti)
            f, ms = run(idxs)
            lat[vname].append(ms)
            pos = list(idxs).index(ti)
            last = float(P[end - 1, ti])
            if last <= 0:
                continue
            # pct-move paths across the horizon, as production emits them
            q10 = ((f[pos, i10, :].float() - last) / last * 100).tolist()
            q90 = ((f[pos, i90, :].float() - last) / last * 100).tolist()
            if len(q10) < K:
                continue
            # LONG: adverse is the downside -> q10, min over first k
            tails[vname]["long"].append(min(q10[:K]))
            pathmag[vname]["long"].append(min(q10[:K]))
            # SHORT: adverse is the upside -> q90, max over first k
            tails[vname]["short"].append(max(q90[:K]))
            pathmag[vname]["short"].append(max(q90[:K]))
    if w % 25 == 0:
        print(f"  window {w}/{NWIN}", flush=True)


def breach_rate(vals, x, side):
    """Fraction of samples the gate would veto at constant x."""
    if not vals:
        return 0.0, 0
    if side == "long":
        hit = sum(1 for v in vals if v <= -x)
    else:
        hit = sum(1 for v in vals if v >= x)
    return hit / len(vals) * 100, hit


def dist(vals):
    if not vals:
        return {}
    s = sorted(vals)
    q = lambda f: s[min(int(f * len(s)), len(s) - 1)]
    return {"n": len(s), "mean": round(st.mean(s), 4), "p10": round(q(.10), 4),
            "p50": round(q(.50), 4), "p90": round(q(.90), 4),
            "min": round(s[0], 4), "max": round(s[-1], 4)}


def equivalent_x(panel_vals, solo_rate, side):
    """The x at which the PANEL reproduces the SOLO breach rate.

    Solved over a fine grid; returns None if unreachable. This is the constant
    an owner would have to set to keep the gate's firing rate unchanged when
    swapping the feed.
    """
    if not panel_vals or solo_rate <= 0:
        return None
    lo, hi = 0.05, 25.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate, _ = breach_rate(panel_vals, mid, side)
        if rate > solo_rate:
            lo = mid          # need a LARGER threshold to fire less
        else:
            hi = mid
    return round((lo + hi) / 2, 3)


out = {"model": MODEL, "device": DEVICE, "dtype": DTYPE, "k": K,
       "windows_done": nwin_done, "load_s": round(time.time() - t0, 1)}

print("\n=== tail-statistic distribution (pct-move from anchor, first 6 steps) ===")
for side in ("long", "short"):
    print(f"  -- {side.upper()} --")
    for v in VARIANTS:
        out.setdefault("tail_dist", {}).setdefault(side, {})[v] = dist(tails[v][side])
        d = out["tail_dist"][side][v]
        print(f"    {v:6s} n={d['n']:5d} mean={d['mean']:+.3f} "
              f"p10={d['p10']:+.3f} p50={d['p50']:+.3f} min={d['min']:+.3f}")

print("\n=== BREACH RATE at the live constants (%% of samples vetoed) ===")
out["breach"] = {}
for name, x in LIVE_X.items():
    out["breach"][name] = {"x": x}
    print(f"  {name} (x={x}, k={K})")
    for side in ("long", "short"):
        rs, hs = breach_rate(tails["solo"][side], x, side)
        rp, hp = breach_rate(tails["panel"][side], x, side)
        eqx = equivalent_x(tails["panel"][side], rs, side)
        out["breach"][name][side] = {
            "solo_pct": round(rs, 3), "solo_hits": hs,
            "panel_pct": round(rp, 3), "panel_hits": hp,
            "ratio": round(rp / rs, 3) if rs else None,
            "equivalent_x_for_panel": eqx,
        }
        r = out["breach"][name][side]
        print(f"    {side:6s} solo {rs:6.3f}% ({hs:5d})   panel {rp:6.3f}% ({hp:5d})"
              f"   ratio {r['ratio'] if r['ratio'] else 'n/a':>6}"
              f"   equiv-x {eqx}")

out["lat_ms_median"] = {v: round(sorted(lat[v])[len(lat[v]) // 2], 2)
                        for v in VARIANTS if lat[v]}
if DEVICE == "cuda":
    out["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 1e6)

with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=1)
print("\n" + json.dumps({k: out[k] for k in
                        ("model", "windows_done", "breach", "lat_ms_median",
                         "peak_alloc_mb")}, indent=1), flush=True)