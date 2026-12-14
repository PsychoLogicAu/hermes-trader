#!/usr/bin/env python3
"""Which forecaster priced the live chronos_mismatch gate? (version join)

The gate's own source read one median field; this scan proves WHICH model's
median each emitted would-block line carried, by joining every
`[gate][SHADOW] chronos_mismatch WOULD HAVE BLOCKED` line to the nearest
preceding same-coin signal line of EACH model:

  * chronos-2  emitter: `[chronos] COIN (side) median=… (+X.XX%) …`
    (log prefix `[chronos]`, module hermes_trader.agents.chronos_signal)
  * chronos-3  emitter: `[chronos-3] COIN (side) median=… (+X.XX%) …`
    (log prefix `[chronos-3]`, module hermes_trader.agents.chronos3_signal)

Definition (reproducible):
  - MISMATCH window: all lines matching the anchored signature above across
    trader-logs/trader.log* (rotated segments included), NOT the chronos-3
    lines (the anchor excludes them by construction).
  - nearest signal = latest signal line for the SAME coin whose timestamp is
    <= the mismatch line's timestamp; no age cap applies, but each row reports
    the age in seconds so a stale join is visible.
  - match = |gate forecast - model median| < 0.01 percentage points.

Outcome recorded 2026-12-14: 14/14 of the LAST 14 mismatch lines matched the
chronos-2 median (1,431/1,442 corpus-wide); 0 matched chronos-3. Run:
`python3 scan.py` — writes chronos3_mismatch_version.json in scratch, NOT the
checkout; pass `--out _chronos3_mismatch_version.json` to refresh the committed
evidence deliberately.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

REPO = "/home/oknight/src/hermes-trader"
LOGS_GLOB = os.path.join(REPO, "trader-logs", "trader.log*")
MISMATCH_RE = re.compile(
    r"^\[(?P<coin>[A-Za-z0-9:]+)\] (?P<ts>\d{4}-\d{2}-\d{2} "
    r"\d{2}:\d{2}:\d{2}),\d+ .*\[gate\]\[SHADOW\] chronos_mismatch "
    r"WOULD HAVE BLOCKED \S+ (?P<side>[A-Z]+) \(.*?forecast (?P<fc>[+-][\d.]+)%")
SIGNAL_RE = re.compile(
    r"^\[(?P<coin>[A-Za-z0-9:]+)\] (?P<ts>\d{4}-\d{2}-\d{2} "
    r"\d{2}:\d{2}:\d{2}),\d+ .*\[(?P<tag>chronos-3|chronos)\] \S+ "
    r"\((?P<side>\w+)\) median=\S+ \((?P<med>[+-][\d.]+)%\)")


def _secs(ts: str) -> int:
    import datetime
    return int(datetime.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp())


def scan(logs_glob: str = LOGS_GLOB, last_n: int = 14) -> dict:
    mismatches = []
    signals = defaultdict(list)  # (coin, tag) -> [(secs, median)]
    for path in sorted(glob.glob(logs_glob)):
        with open(path, errors="ignore") as fh:
            for line in fh:
                m = SIGNAL_RE.match(line)
                if m:
                    signals[(m["coin"], m["tag"])].append(
                        (_secs(m["ts"]), float(m["med"])))
                    continue
                m = MISMATCH_RE.match(line)
                if m:
                    mismatches.append({
                        "coin": m["coin"], "ts": m["ts"],
                        "epoch": _secs(m["ts"]),
                        "side": m["side"], "gate_fc": float(m["fc"]),
                    })
    mismatches.sort(key=lambda r: r["epoch"])
    for (coin, tag), rows in signals.items():
        rows.sort(key=lambda r: r[0])

    def nearest(coin: str, epoch: int, tag: str):
        best = None
        for secs, med in signals.get((coin, tag), []):
            if secs <= epoch and (best is None or epoch - secs < best[1]):
                best = (med, epoch - secs)
        return best

    joined = []
    for r in mismatches:
        c2 = nearest(r["coin"], r["epoch"], "chronos")
        c3 = nearest(r["coin"], r["epoch"], "chronos-3")
        joined.append(dict(
            r,
            chronos2=c2[0] if c2 else None,
            chronos2_age_s=c2[1] if c2 else None,
            chronos3=c3[0] if c3 else None,
            chronos3_age_s=c3[1] if c3 else None,
        ))

    def _matches(row, key):
        v = row.get(key)
        return v is not None and abs(row["gate_fc"] - v) < 0.01

    summary = {
        "definition": {
            "mismatch_anchor": "[gate][SHADOW] chronos_mismatch WOULD HAVE BLOCKED",
            "signal_anchors": ["[chronos]", "[chronos-3]"],
            "logs_glob": logs_glob,
            "match_tolerance_pp": 0.01,
            "last_n": last_n,
        },
        "total_mismatch_lines": len(joined),
        "priced_by_chronos2": sum(1 for r in joined if _matches(r, "chronos2")),
        "priced_by_chronos3": sum(1 for r in joined if _matches(r, "chronos3")),
        "both_signals_available": sum(
            1 for r in joined
            if r["chronos2"] is not None and r["chronos3"] is not None),
    }
    tail = joined[-last_n:]
    summary["last_n_rows"] = tail
    summary["last_n"] = {
        "n": len(tail),
        "priced_by_chronos2": sum(1 for r in tail if _matches(r, "chronos2")),
        "priced_by_chronos3": sum(1 for r in tail if _matches(r, "chronos3")),
        "both_signals_available": sum(
            1 for r in tail
            if r["chronos2"] is not None and r["chronos3"] is not None),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=LOGS_GLOB)
    ap.add_argument("--last-n", type=int, default=14)
    ap.add_argument("--out", default=os.path.join(
        os.environ.get("HERMES_SCRATCH_DIR")
        or os.path.expanduser("~/.hermes/cache/scratch"),
        "chronos3_mismatch_version.json"),
        help="result JSON path; default is scratch (pass "
             "_chronos3_mismatch_version.json to refresh committed evidence)")
    args = ap.parse_args()
    res = scan(args.logs, args.last_n)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res["last_n"], indent=2))
    print(json.dumps({k: v for k, v in res.items()
                      if k in ("total_mismatch_lines", "priced_by_chronos2",
                               "priced_by_chronos3", "both_signals_available")},
                     indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
