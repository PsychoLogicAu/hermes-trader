# Chronos panel-feed — measured results and retracted claims

**Status: DROPPED (owner decision, 2026-12-06, board C.01 / t_ea55b577).**

The multivariate panel feed was evaluated on real data and rejected. This file is
the durable record of what was measured and which claims were retracted. The
implementation (`chronos_panel.py`, executor/trading_loop wiring, its test suite)
was pruned from this branch; what remains is the measurement evidence under
`scripts/analysis/`.

## Retracted claims

1. **"The panel feed is a calibration win." — RETRACTED.**
   The calibration story came from a chronos-3 replay: there a solo feed's q10–q90
   band ran ~34% over-wide (90.9% coverage against a nominal 80), and the aligned
   basket landed at nominal with a ~32% narrower band (2.68% → 1.81% mean).
   **That premise did not transfer to chronos-2.** On our own candlestore bars
   (n=860 per arm) the incumbent's solo band is already **UNDER-wide**
   (73.4% coverage against nominal 80), and the panel nudged it only to 75.7% —
   still short of nominal — while making the band **+2.6% WIDER**, not narrower.

2. **"Direction accuracy is a gain." — RETRACTED.**
   solo 51.44% vs panel 53.16% (+1.72pp) is **NOT significant**: z=1.38, p=0.17,
   95% CI [−0.73pp, +4.17pp], n=3200/arm (`scripts/analysis/c01_panel_dir/`).
   Do not quote a direction gain for this feed.

3. **"A +2.6% wider band would re-site every width-thresholded gate." — RETRACTED.**
   Band width is an **endpoint** spread at step 12; the tail gate reads the near
   path over steps 1–6. Measured at n=9600 coin-windows/arm
   (`scripts/analysis/c02_tail_gate/`), **no breach-rate difference is significant**
   at any live constant (p 0.25–0.91). Widening the far tail of the horizon does not
   widen the near path the gate consumes.

4. **"TiRex winning AUC argues for/against this feed." — WITHDRAWN (owner ruling).**
   That repo evidence is a **model-vs-model** comparison (TiRex vs
   chronos-2/timesfm/timestral) and is irrelevant to any chronos-3 / panel
   question. It was cited in error and is withdrawn.

## Measured tables

### Direction / point accuracy — n=3200 per arm (200 windows, chronos-2, cuda fp16)

| arm | n | MAE % | RMSE % | dir | cov % | band % | ms/call |
|---|---|---|---|---|---|---|---|
| solo  | 3200 | 0.5634 | 0.8879 | **51.44%** | 72.28 | 1.5199 | 13.16 |
| panel | 3200 | 0.5567 | 0.8790 | **53.16%** | 73.47 | 1.5450 | 11.48 |

Direction +1.72pp, **z=1.376, p=0.1687, CI [−0.73pp, +4.17pp] — NOT significant.**
(z/p/CI are recomputed from the artifact's `n` and `dir` counts; they are NOT
stored as fields in the JSON. Recomputed values agree within rounding.)
Solo arm reproduces an earlier independent chronos-2 baseline to 3 decimals
(MAE 0.563, dir 51.4, cov 72.3, band 1.520). That cross-check script is external
and NOT retained on this branch — treat the 3-decimal matchup as a reported check,
not a re-runnable one.

### Tail-gate quantity — n=9600 coin-windows per arm (600 windows, chronos-2, cuda fp16)

Breach rate at the live constants (solo / panel, ratio, equivalent-x for panel):

| gate | side | solo | panel | ratio | equiv-x | z | p |
|---|---|---|---|---|---|---|---|
| `chronos_tail` x=3.0 k=6 | long  | 0.365% (35) | 0.375% (36) | 1.029 | 3.029 | 0.12  | 0.91 |
| `chronos_tail` x=3.0 k=6 | short | 0.448% (43) | 0.344% (33) | 0.767 | 2.714 | −1.15 | 0.25 |
| `tirex_tail`  x=4.0 k=6 | long  | 0.073% (7)  | 0.083% (8)  | 1.143 | 4.003 | 0.26  | 0.80 |
| `tirex_tail`  x=4.0 k=6 | short | 0.073% (7)  | 0.062% (6)  | 0.857 | 3.875 | −0.28 | 0.78 |
| `tail_spread` x=2.5 k=6 | long  | 0.719% (69) | 0.781% (75) | 1.087 | 2.560 | 0.50  | 0.62 |
| `tail_spread` x=2.5 k=6 | short | 0.781% (75) | 0.667% (64) | 0.853 | 2.392 | −0.94 | 0.35 |

Adverse-path distributions near-identical: LONG mean −0.548 solo vs −0.562 panel;
SHORT +0.573 vs +0.574. **Nothing significant at 95%.**

## Audited gate posture (2026-12-06, against live config + risk_gates.py)

- `chronos_tail_trigger_gate` — `enabled: false` (off entirely at audit time;
  re-armed SHADOW-only later the same day under board C.24 / `t_61f50d1e`).
- `tail_spread_comparator` — CONTRACT is **"never blocks — always returns
  pass=True"** (`risk_gates.py:2248`); the body confirms zero blocking returns.
- The one **blocking** tail gate is `tirex_tail_trigger_gate` (`enabled: true`,
  `shadow_mode: false`, x=4.0, k=6) and it reads the **TIREX** adverse path, not
  this one. At x=4.0 / k=6 it is nearly inert: ~7 vetoable samples per 9600
  coin-windows (0.073%).
- `chronos_panel_spread_pct` was written by `executor.py` only on the pre-prune
  commit (`2b384f0a`, reverted in `cc9f5927`) and **never shipped** — the field is
  absent from HEAD and from the deployed image. Even where it existed it was read
  by **NO gate** — only log/ledger fields.

## What the panel actually bought (why it was still arguable)

- Small point-accuracy edge: MAE −1.2% / RMSE −1.0% at n=3200; MAE −2.5% /
  RMSE −2.2% at n=860. Sign replicates across two datasets; magnitude does not.
- Latency amortization: one basket pass serves every candidate in the scan —
  **CPU** (production) 119.3 ms/coin solo vs 295.7 ms/pass over 14.67 variates
  ≈ 20.2 ms/coin = **5.9× cheaper per coin**. GPU (offline bench only) 18.3×.
- It is **NOT** a band-calibration fix, and **NOT** a direction edge.

## Evidence (retained on this branch)

- `scripts/analysis/c01_panel_dir/panel_dir_c2.py` + `_c01_panel_dir_c2.json` —
  direction A/B, n=3200/arm.
- `scripts/analysis/c02_tail_gate/tail_gate_c2.py` + `_c02_tail_gate_c2.json` —
  the gate's actual quantity, n=9600/arm.
- `scripts/analysis/panel_feed_probe.py` — the original probe. Its **first draft**
  carried a `dir` bug (compared signs of price-as-%-of-last, always positive →
  100.0% in both arms). The **committed source already carries the fix**
  (`d_med = (med[-1] - last) > 0`, lines 143-149), so the bug survives only in the
  untracked scratch outputs (`dir:100.0`), not in the code. Superseded by
  `c01_panel_dir/`.
