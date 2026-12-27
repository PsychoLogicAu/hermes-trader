# marketd — fleet HL market-data proxy (scoped, PROPOSED)

Branch: `feat/marketd` · cut 2026-11-30 · board `t_4745c540` (M card) · owner decision trail: `t_29ed57ad`

Owner rulings baked into this scope (2026-11-30):
- **Both bots deploy on sauna** (the ".16 gets its own budget" idea is dead —
  .16 shares the internet connection; and it was hypothetical anyway).
- GPU seat is **not** a constraint (owner graph <50% util; scan wall =
  rate-budget + network waits). One seat (`:13305`), same model, shared.
- Proxy owns the persistent store and caches **partials** (owner's design steer).

## 1. Why

Hyperliquid meters **1,200 aggregated REST weight/minute per egress IP**
(docs; mirrored in `client/rate_limit.py`). sauna is one egress IP for the
whole fleet, and today every consumer meters itself blind:

- the live loop's `HL_LIMITER` is **per-process** (`rate_limit.py:77-82`
  admits the per-process vs per-IP mismatch) and self-capped at exactly
  1200/min — chronically exhausted (`[hl] rate budget exhausted` baseline:
  9,474 skips on 2026-10-22 alone);
- the dashboard/server process draws from the same IP pool unaccounted;
- agent analysis runs (replays, backtests, board scans) draw unaccounted too.

The planned autonomous variant bot (t_29ed57ad) must be a **proxy consumer by
construction**: a second full fetcher on one egress IP doubles the 429s the
live bot already eats. Centralizing fetch also gives fleet-wide fairness and
one honest rate counter.

## 2. What marketd is

One small FastAPI service (stack already in the image: fastapi/uvicorn —
**zero new deps**) running as its own compose service on sauna:

- **The fleet's only candleSnapshot fetcher.** Owns one `TokenBucket`
  (reuse `rate_limit.TokenBucket` + `endpoint_weight`).
- **Sole writer of `candles.db`** at the cutover phase: `harvest` + the paced
  backfill thread (`candlestore.start_backfill_thread`) move from
  `trading_loop` into marketd. Until then marketd runs posture-off on writes
  (see phases).
- **Partial cache**: forming candles served from RAM, never persisted. The
  confirmed-bar guard already lives in `candlestore.upsert_bars`; marketd
  applies the same "last row is forming" rule on the serve side so live
  consumers keep today's exact `fetch_hl_candles` semantics (series WITH
  forming bar), while replays read confirmed-only off the store.
- **Window cache with today's semantics**: per (coin, interval), longest
  series kept, slices served for shorter counts without extending TTL,
  refetch = max(requested, stored) at same weight-20, per-interval TTLs
  (`hl_client._WINDOW_TTL_S`). This is the same logic already proven
  in-process; it just moves behind HTTP.
- **Cheap snapshot serving**: `allMids` (w2) and `metaAndAssetCtxs` (w20)
  served from a ~60s shared refresh — the scan pre-filter stops paying
  weight-20 per process.

Out of scope forever: **`/exchange`, signing, keys.** marketd is read-only
market data; order placement + account auth stay in each consumer process
(`client/exchange.py` env keys unchanged). Bind to `llama-net` only; no
public port; no auth (LAN-trust, same as llama-net seats).

## 3. API surface

- `POST /info` — whitelisted (14 types: allMids, candleSnapshot, clearinghouseState,
  fundingHistory, l2Book, meta, metaAndAssetCtxs, openOrders, perpDexs,
  spotClearinghouseState, spotMeta, spotMetaAndAssetCtxs, userFills,
  userNonFundingLedgerUpdates). Weight is assessed
  server-side by the proxy's bucket; unknown types → 400. Non-candle types
  answered from shared-TTL cache when fresh. NOT raw passthrough (audit
  2026-11-30): candle bars come back as model-dumped **floats**, and
  store-served bars carry float32 rounding — W2 consumer parsing MUST not
  assume HL's string fields.
  **Historical candleSnapshot windows** (`endTime < now − 2×interval`, i.e.
  backfill) are EXACT-payload passthrough (`X-Marketd-Source: passthrough`) —
  metered, waited, posture-gated — because the store/window cache are
  latest-N and can never fill a historical gap (round-4: serving latest-N for
  a historical request made backfill plans unfillable = the sustained
  exhausted-503 storm measured 2026-11-30).
- `GET /candles?coin=&interval=&count=&fresh=1` — window-cache + store
  fallback (`fresh` bypasses the read-side window like `fetch_hl_candles`).
  Returns an OBJECT `{coin,interval,source,partial,bars}`; POST /info
  candleSnapshot returns the bare bars list with `X-Marketd-Source` header.
- `GET /candles_range?coin=&interval=&t0=&t1=` (epoch ms) — CONFIRMED bars
  over an EXACT `[t0,t1)` window read from the store: **zero HL weight and
  posture-independent** (serves under `fetch:false` AND `fetch:true`), the
  backtest/replay surface that replaces scripts opening
  `candlestore/candles.db` themselves. Response
  `{coin,interval,t0,t1,source:"store-range",partial:false,bars,holes,missing_bars,unrecoverable,fill}`
  — holes are reported explicitly (a missing slot is a real gap, never masked
  as flat; the store's confirmed-bar guard means no forming candle rides it).
  `missing_bars`/`holes` count GRID slots: unaligned `t0`/`t1` are rounded to
  the interval grid and the forming-bar boundary is excluded, so an off-grid
  request can neither undercount the leading slot nor count the forming candle
  as missing. The `max_range_bars` cap counts ALIGNED slots too — an off-grid
  pair can never pass at raw slots == cap while the scan serves cap+1.
  Per-request cap `max_range_bars` (default 50,000 slots) → 400 beyond; absent,
  `false`, `0` and malformed values fall to that default — a restrictive cap
  never binds looser than configured. Accepted values are sane-bounded
  (`max_range_bars` <= 1,000,000; `max_fill_chunks` <= 100); a non-finite value
  (`inf`/`nan`/`1e999` via json.load) falls to the default — never an
  OverflowError 500 and never an effectively-uncapped 10**18.
  400 on `t1 <= t0` / unknown interval; 503 LOUD on a corrupt or unopenable
  store (both `candles_range` and the `fetch:false` serve path), never a silent
  empty series and never a route 500. Zero-weight reads never reserve a
  consumer cap.
  `fill=1` fills recoverable holes by METERED candleSnapshot windows through
  marketd (w20/call, bucket wait, consumer cap; ceiling `max_fill_chunks`,
  default 8 => <=160 weight, refused 400 past it — same false/0/malformed parse
  rule). Only holes inside HL's retention tier for the interval are fillable;
  older slots are returned in `unrecoverable` (HL silently returns [] there —
  the store is the only copy of that tape). A fill whose total budget
  (`windows × 20`) exceeds the consumer's remaining cap headroom is refused
  503 BEFORE any spend; if a late per-chunk refusal still lands, the fills
  already paid for are kept and served with `fill.aborted` set (metered data
  is never discarded). NOTE fill=1 is a SYNC route (anyio threadpool) that runs
  up to `max_fill_chunks` sequential windows, each with a bounded bucket wait:
  a worst-case fill can hold one pool thread for minutes (audit I10) — use it
  for backtests/replays, not from the scan path.

  `persist=1` (with fill) additionally upserts the fills
  into the shared store under the opt-in `store_write` writer posture AND the
  `writer_ack:"p2"` cutover ack (default false => 503, checked before weight
  is spent); fills are INSERT OR IGNORE / confirmed-only, and a write/open
  failure serves the metered fills with `persist_error` instead of discarding
  them. Persisting is the ONLY way interior holes ever heal: `candlestore.gap_plan`
  starts at `MAX(t)` (tail gap), so mid-history holes are invisible to main's
  backfill planner.
  `store_write:true` also makes marketd persist EVERY confirmed bar it fetches
  (served latest-N, historical passthrough, fill windows): the store grows from
  real consumer demand. It requires `writer_ack:"p2"`: without the ack marketd
  refuses to boot with the writer role armed and the serve paths persist
  nothing (loud ERROR). Flip it ONLY after main's `candle_store`
  harvest/backfill are OFF — the cross-container pairing is not code-enforced,
  so the ack is the deliberate cutover signal.
  **Retention ownership moves with the writer:** main's candle_store cycle
  (`prune_hard_caps`/`prune_to_size`) stops with harvest/backfill OFF, so under
  `store_write:true` marketd runs the SAME pruning itself after each
  write-through/fill upsert — throttled to one pass per 300s, reading
  `candle_store.prune_max_days`/`max_store_mb` from its own config (defaults
  1m@7d / 1024MB, same defaults as candlestore; the size cap converts MB with
  `× 1,000,000` for candlestore parity, not MiB), fail-open (a prune fault logs
  `[marketd] retention prune failed (fail-open)` and still serves the paid
  data). marketd logs its own `[marketd] retention: hard=… sized=…` line on
  every pass; `prune_to_size`'s `[candlestore] pruned …` line can appear in the
  marketd log post-flip (same helper), attribute by container, not prefix.
  Reader posture (`store_write` off) never prunes.
- `GET /stats` — per-consumer (header `X-Consumer: main|variant|analysis`),
  per-endpoint weight/min (zero-weight reads suppressed), bucket counters,
  cache hit/window_hit/store_read tallies; `capped` counts consumer-cap
  refusals (incl. fill headroom), so a refusal is visible without the log.
- `GET /healthz` — bucket state + postures + store presence. `store_write`
  (write-through armed) and `store_write_acked` (writer ack present) are
  reported so an operator can see the writer posture without grepping config;
  `/stats` `store_writes` counts ROWS actually inserted — serve, historical and
  fill persists alike (window hits re-upsert nothing and do not inflate it);
  these persist rows piggyback on a serve call, so they add no weight row and no
  call count — `weight_per_consumer`/`weight_per_type` stay HL demand.
  /healthz are event-loop routes + upstream inflight is semaphore-bounded
  (`HERMES_MARKETD_MAX_INFLIGHT`, default 4) so they stay answering under a
  stalled HL (audit I4).
- 503s emit a throttled greppable WARNING (`[marketd] 503 <type> ...`, max
  one line / 60s + suppressed count) — W3 backlog: 429 counters, store size,
  per-interval staleness, newest confirmed bar age, fairness enforcement.

Budget-exhaustion contract mirrors today's: proxy returns **503** where
`_http_post` would return `None`; the consumer's existing retry/backoff
handles it unchanged. Exhaustion is now WAIT-then-refuse (round-4 parity):
every upstream path polls the bucket up to `HERMES_HL_RATE_MAX_WAIT_S`
(default 30, hot-read, CLAMPED to [0,30], waiter-capped at 32 fail-fast)
before 503 — direct mode's chronic 30s waits at 0 data-gaps WAS the
tolerance being reproduced; fast-refusal silently converted chronic skip
into scan data-gaps (P2 incident, 2026-11-30).

`clearinghouseState` (t_a25c1123) has a bounded marketd-side retry ladder:
three attempts total, 0.3s then 0.6s backoff, and `budget_wait=0` after the
first refill preflight. A failed initial preflight is retried too. A valid
empty account response is not retried. Each real POST reserves its own weight
and uses the no-retry HTTP/HTTPS adapters, so urllib3 cannot add hidden wire
POSTs beyond the ladder. Dry retries and post-preflight bucket-acquire refusals
send no bytes, refund their reservation, and do not inflate upstream call/weight
telemetry; a real HTTP failure may have reached HL and holds its reservation.
Other `/info` types retain the single-attempt path, and a final 503 keeps the
consumer seam semantics above. Waiting same-key followers share the leader's
upstream failure; flight leadership is claimed atomically, and existing waiters
drain before a later sequential request may retry. The flight registry admits at
most `_FLIGHT_MAX` entries: idle locks are evicted first, and a new key gets a
bounded 503 if every entry is active or waiting. Failure outcomes are tied to
the flight lock as well as the bounded key map, so evicting a key cannot make a
registered waiter run another ladder. The executor skips its extra main/target-dex
retries for failed reads, while genuine zero-equity responses retain the legacy
retries even when an unrelated dex failed. Main perp/spot numeric fields are
also checked for finite values; malformed main data is marked `main_fetch_failed`.
HIP-3 dex margin fields are required, finite, and non-negative; positions require a
non-empty `coin` and finite `szi`, and present `entryPx`/`unrealizedPnl` values must
also be finite. A failed target preflight refuses entry without substituting spot
or another account's equity. Any failed dex makes the aggregate book incomplete,
so entry refuses after the legacy zero-equity retries; malformed later aggregation
responses do not trigger another target-dex ladder. Non-finite aggregate arithmetic
is marked `aggregate_invalid` and is rechecked after every retry. Post-close reads
with failed/partial data keep the tracker and bracket instead of declaring flat.
The proxy transport-error direct fallback described below is unchanged, and the legacy HIP-3 fan-out
retains its normal budget waits; this is
a marketd-side bound, not an end-to-end wall-clock bound across either path.

## 4. Consumer seam (implemented W2; default-off)

In `hl_client._http_post` — the SINGLE choke point every /info call already
shares (verified W2: candles, `fetch_all_mids`, universe ctx, hyperfeed
account reads, and exchange.py's lone `openOrders` read all route through
it). Residuals that stay direct: `_fetch_meta_sync` bootstrap (2×w20 per
container start) and `ws_client` (own limits; out of scope).
- `HERMES_HL_SOURCE=direct|proxy` (default **direct** = byte-identical
  today's fetch path; deploy ships it that way),
- `HERMES_MARKETD_URL=http://marketd:8300` (live on llama-net since P2),
  `HERMES_MARKETD_TIMEOUT_S` default 45 — **compose sets 60** (round-4:
  default sat BELOW marketd's worst-case internal hold; a seam timeout is a
  meters leak via direct fallback),
- per-call **fallback to direct** on proxy transport error/timeout for `main`
  (the live decision path never gains a hard dependency); but a proxy **503**
  is treated as local budget exhaustion with NO direct fallback (marketd
  just metered the shared per-IP budget dry — firing at HL directly is the
  429 the meter exists to prevent); proxy 4xx drops the retry (contract bug).
- Local bucket NOT consumed on proxy-served calls (marketd meters); consumed
  normally on the fallback path. Pinned in `tests/test_hl_proxy_seam.py`.
- marketd whitelist carries `openOrders` (exchange.py parity) and a
  marketd-only `fresh` extension on candleSnapshot so fast-exit read
  semantics survive the hop.
- Variant will be proxy-only by construction (fallback pointless — no keys;
  skip cycle on proxy-down, its staleness/data-gap gates treat it degraded).

## 5. Phases (each independently shippable, default-off until flipped)

- **P0 — shadow accrual.** marketd service up, backfill/harvest posture OFF
  (zero weight except its own `/stats`-visible probes), serving
  `GET /candles` from the WAL store read-only. Nothing live consumes it.
  Verifies process hygiene: healthz, stats, WAL reader co-existence with
  main-as-writer.
- **P1 — equivalence proof.** On an analysis/replay path, compare
  proxy-served series vs direct series over sampled cycles (shape, TTL,
  partial handling). Gate to cutover: zero decision-relevant diffs +
  measured weight delta on `/stats`.
- **P2 — main cutover. EXECUTED live 2026-11-30 02:51 UTC** (PRs #175/#176,
  main @ `5be70a1b`). Main flips `HERMES_HL_SOURCE=proxy` +
  `HERMES_MARKETD_TIMEOUT_S=60` (round-4 sizing; default 45 < marketd's
  worst-case internal hold → meter leak). DEVIATION from the original plan,
  deliberate: marketd stays a candlestore READER (`writer_ack` null) — main
  remains sole writer; harvest/backfill did NOT move behind marketd's config.
  Sole exception now coded: `store_write:true` turns marketd from reader into
  the SOLE candle writer (write-through of every confirmed bar it fetches +
  fill persist), with main's harvest/backfill OFF (opt-in lever, default false;
  INSERT OR IGNORE confirmed bars — interior holes are never planned by main's
  backfill).
  Same-day incident + fix: fast-refusal on the candle preflight starved scan
  reads (18–39 data-gaps/scan vs 0 baseline); fixed by wait-parity on ALL
  upstream paths + historical-window passthrough (`fix/marketd-wait-parity`,
  round-4 audit `deleg_9ebef7eb`). Rollback = hot-edit `fetch:false`
  (P0 posture) or env flip + one recreate (~15s, no rebuild of code).
  Expected win: dedupe of the known ~9-10-fetches-for-4-series pattern
  (`hl_client.py:170-181`) across consumers + no more blind cross-process
  draw.
- **P3 — variant on.** Variant compose service (separate card, t_29ed57ad):
  its own config/state/ledger mounts, no key in env (structurally
  paper-only, `executor.py:2076`), `HERMES_HL_SOURCE=proxy`,
  `candle_store` harvest/backfill OFF.

## 6. Config

marketd reads its own small config (`/app/marketd-config.json`, hot ~5s like
`candle_store._cfg`) — knobs mirror existing names so ops muscle memory
holds: `bucket_capacity` / `refill_per_sec`, `ttl_s` per interval,
`snapshot_ttl_s` (mids/ctx), `candle_store.backfill_interval_min`,
`backfill_max_weight_per_min`, `max_store_mb`, `max_candle_bars` (latest-N
serve cap, 5000), `max_range_bars` (candles_range window cap, 50,000 slots;
absent/`false`/`0`/malformed/non-finite values fall to the default — a route
must never 500 on a config typo, and a restrictive cap must never bind looser
than configured; values above the sane ceiling (1,000,000 slots) fall to the
default too),
`max_fill_chunks` (candles_range fill window ceiling, default 8, sane ceiling
100; same parse rule), `store_write` (opt-in sole-writer posture: write-through of every
confirmed bar marketd fetches + fill persist=1; default false) and its required
`writer_ack` (`"p2"`). Under `store_write:true` marketd ALSO owns store
retention: `candle_store.prune_max_days` (hard day caps, default 1m@7d) and
`candle_store.max_store_mb` (size cap, default 1024) are enforced from the same
config block by the throttled maintenance pass above. The writer role is armed by EITHER `candle_store.enabled`
OR `store_write:true`; both refuse to boot without `writer_ack:"p2"` — the ack
is the deliberate P2 cutover signal because the cross-container config pairing
(main harvest/backfill OFF) cannot be enforced from inside marketd. The live
bot's `candle_store.enabled` block stops owning harvest/backfill once P2 flips —
until then the **main's posture wins** and marketd's writer stays off.

**Series reads (`HERMES_MARKETD_READS`)**: strict truthy parse (unset/typo =>
legacy direct store read). When on, `decision_voice`/`chase_shadow` annotations
read confirmed bars via zero-weight `GET /candles_range`; any fault fails open
to the direct store read with a capped warning. A failure latch
(`HERMES_MARKETD_READ_FAILS`, default 3 consecutive; `HERMES_MARKETD_READ_SKIP_S`,
default 120s; non-finite/`<=0` values fall back to 120s, so a typo can never
disarm the breaker forever) stops the HTTP attempt once marketd is hanging,
so a 179-coin
scan cannot lose its wall to per-call timeouts (`HERMES_MARKETD_READ_TIMEOUT_S`,
default 4s).

**`consumer_caps` (t_04e1805c option B, owner ruling 2026-12-01)**:
`{"<X-Consumer label>": <weight/min>, "default": 0}` — per-consumer
egress caps enforced at the three metered dispatch points (snapshot/account
upstream, cold candle fetch, historical passthrough). Posture: reserve at
decision time (burst fan-out cannot sail past), REFUSE-only 503
(`reason=consumer_cap` greppable in marketd log; `/stats` gains
`consumer_caps` + `reserved_weight_per_consumer`), zero-weight reads
(window/store/cache hits) are never capped, malformed values fail open.
`0`/absent = uncapped — **the feature is inert until the hot config names
caps**, so deploy = code first, flip by editing this file (no rebuild).
Rationale (measured): HL meters 1,200 w/min per egress IP and `main` ALONE
peaks 1,368 — global cadence throttling cannot bound bursts; only a
per-consumer ceiling can.

## 7. Testing (repo culture: pinned, and suite on the merged tree)

- unit: whitelist + weight assessment, 503-on-exhaustion contract, partial
  served-but-never-persisted, window-cache slice/TTL semantics parity vs
  `hl_client` (table-driven), cache refresh single-flight (N consumers, one
  fetch).
- integration: two fake consumers + one fake HL — assert fetch dedupe and
  per-consumer accounting; WAL reader alongside main-as-writer (P0 shape).
- seam tests: `HERMES_HL_SOURCE=direct` path byte-identical (pin),
  fallback-to-direct on proxy 503/timeout, proxy path returns same types.
- deploy gate per skill: suite run against the **merged** main tree before
  image build; current baseline 2,543 passed / 2 skipped — treat any failure
  as new.

## 8. Work packages

- **W1** marketd service (`hermes_trader/marketd.py` + config) + unit tests.
- **W2** consumer seam in `hl_client` (+ `exchange`/`universe` info calls if
  they bypass it) + seam pins. Default-off.
- **W3** compose service (`marketd`, llama-net, `./candlestore` mount
  dir-preflight in `scripts/build.sh` — remember the t_693367d7 empty-dir
  trap) + P0 shadow deploy.
- **W4** P1 equivalence harness (scratch script, later `scripts/analysis/`)
  + cutover report with numbers.

## 9. Explicitly out of scope (this branch)

Variant bot lifecycle (t_29ed57ad), dashboard migration onto marketd,
retiring in-process buckets for analysis scripts, WS realtime feed, and any
write to main's guarded `.agent-config.json` (config-repo flow unchanged).
