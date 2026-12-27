"""marketd — fleet HL market-data proxy (W1; scope: docs/MARKETD.md, t_4745c540).

One HL relationship per fleet: this process's HL_LIMITER token bucket becomes
the ONLY candleSnapshot fetcher and the meter for all whitelisted /info
calls, because HL limits 1200 weight/min PER EGRESS IP and sauna is one IP
for every consumer. Consumers (main loop now, variant later, then dashboard
and analysis scripts) call this over llama-net instead of each keeping a
blind per-process bucket.

Reuse by import, not by copy:
  * hl_client.fetch_hl_candles — the rolling window cache (per coin+interval,
    upgrade-only write-back, slice-without-TTL-extension) is the FLEET cache
    here; forming candles ride it exactly as today.
  * candlestore — read via get_store() (WAL; safe alongside a writer);
    write posture (harvest inside fetch_hl_candles + backfill thread) is
    gated by the agent-config candle_store block, and the double-writer
    guard below refuses to boot two fleet fetchers/writers at once.

Postures (marketd-config JSON at HERMES_MARKETD_CONFIG, hot ~5s):
  fetch          candles may consume HL weight (default False = store-only,
                 confirmed bars only — the P0 shadow posture)
  writer_ack     must equal "p2" while candle_store.enabled is true in the
                 agent-config this container points at (check_writer_guard)
  snapshot_ttl_s shared-TTL for allMids/meta/ctx snapshot cache
  account_ttl_s  dedup TTL for account reads (0 disables caching)
  max_range_bars per-request slot cap for GET /candles_range (exact-window
                 store reads: ZERO HL weight, posture-independent — the
                 backtest/replay surface; holes reported, never masked)
  max_fill_chunks per-request ceiling on candles_range fill=1 windows (each
                 window is a metered candleSnapshot passthrough at w20; past
                 the cap the fill is refused, never burst-spent)
  store_write    opt-in WRITER posture for marketd's fetched bars: false (default)
                 => nothing is persisted; true => EVERY confirmed bar marketd
                 fetches (served latest-N, historical passthrough, fill windows)
                 is upserted into the shared store (INSERT OR IGNORE, confirmed
                 only). This is the "marketd is the sole candle writer" lever —
                 flip it only AFTER main's candle_store harvest/backfill are OFF
                 (single-writer rule is a config pairing, not hot-enforceable
                 across containers). With the writer role, marketd ALSO owns
                 store retention (prune_hard_caps + prune_to_size after each
                 upsert, throttled/fail-open). It is also why interior holes can heal:
                 the backfill planner starts at MAX(t) (tail gap), so mid-history
                 holes are invisible to main's backfill.

NEVER in scope: /exchange, signing, keys. Read-only market data, bound to
llama-net; consumers are LAN-trusted (same posture as the llama-net seats).
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from hermes_trader.client import candlestore, hl_client
from hermes_trader.client.rate_limit import HL_LIMITER, endpoint_weight

logger = logging.getLogger("marketd")

# ── posture config (hot ~5s, mirrors candlestore._cfg habits) ───────────

_MD_DEFAULTS: Dict[str, Any] = {
    "fetch": False,          # P0 default: never spend candle weight
    "snapshot_ttl_s": 60.0,  # allMids/meta/ctx shared refresh
    "account_ttl_s": 2.0,    # dedup only; 0 = passthrough
    "writer_ack": None,      # must be "p2" while candle_store.enabled
    "max_candle_bars": 5000,  # HL per-fetch cap guard
    # Per-request cap for GET /candles_range (zero-weight store read): bounds
    # one response so a replay cannot ask for a whole-store dump. Absent,
    # false, 0 or malformed => this default: a restrictive cap must never bind
    # LOOSER than configured (audit round-2 F1: int(False)==0 once disabled it).
    "max_range_bars": 50000,
    # Per-request ceiling on fill candleSnapshot windows for candles_range
    # (each window = weight 20): 8 => <=160 weight. Refused loudly (400) past
    # this — a backtest must never burst an unbounded share of the fleet pool.
    # Same parse rule: absent/false/0/malformed => 8, never "uncapped".
    "max_fill_chunks": 8,
    # Writer posture for bars marketd fetches. False (shipped default) => nothing
    # persisted. True => EVERY confirmed bar fetched/served by marketd is
    # upserted into the shared store (INSERT OR IGNORE / confirmed-only). The
    # "marketd is the sole candle writer" lever: flip only after main's
    # candle_store harvest/backfill are OFF, and ONLY with writer_ack="p2" —
    # the ack is what arms the writer role (audit round-2 F2: the store_write
    # key alone used to bypass the single-writer rule into a second writer).
    "store_write": False,
    # Per-consumer weight caps (t_04e1805c option B): {label: weight/min}.
    # Absent label or 0 = uncapped => SHIPS INERT; a cap exists only because
    # the hot config names one (same lever culture as fetch:false).
    "consumer_caps": {},
}
_MD_CACHE: Dict[str, Any] = {"at": 0.0, "val": None}


def marketd_config() -> Dict[str, Any]:
    """Hot posture file. Fail-OPEN to last-good (a typo must not take the
    fleet's data plane down); defaults when the file is absent."""
    now = time.time()
    if _MD_CACHE["val"] is not None and now - _MD_CACHE["at"] < 5.0:
        return _MD_CACHE["val"]
    path = os.environ.get("HERMES_MARKETD_CONFIG", "/app/marketd-config.json")
    try:
        with open(path, "r") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            logger.warning("[marketd] config is not an object — using %s",
                           "last-good" if _MD_CACHE["val"] else "defaults")
            raw = _MD_CACHE["val"] or {}
    except FileNotFoundError:
        raw = {}
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("[marketd] config unreadable (%s) — using %s", e,
                       "last-good" if _MD_CACHE["val"] else "defaults")
        raw = _MD_CACHE["val"] or {}
    val = {**_MD_DEFAULTS, **raw}
    _MD_CACHE.update(at=now, val=val)
    return val


def check_writer_guard(md_cfg: Dict[str, Any]) -> None:
    """Double-writer pin (docs/MARKETD.md §5, t_4745c540).

    The store-writer role is armed by EITHER candle_store.enabled true (which
    would harvest/backfill) or marketd-config store_write true (which would
    persist fetched bars). Both are writers on the shared SQLite store, so both
    require the operator's explicit P2 cutover ack. Refuse to boot without it
    (audit round-2 F2: store_write alone used to skip this guard).
    """
    writer_role = candlestore.enabled() or md_cfg.get("store_write") is True
    if not writer_role:
        return
    ack = str(md_cfg.get("writer_ack") or "").strip().lower()
    if ack != "p2":
        raise RuntimeError(
            "marketd refuses to start: the store-writer role is ARMED "
            "(candle_store.enabled true or marketd-config store_write true) "
            "but marketd-config writer_ack != 'p2'. That means the main loop "
            "may still be the fleet fetcher/writer — running both doubles HL "
            "429s and breaks the single-writer rule on one SQLite store. Set "
            "writer_ack to \"p2\" only at the P2 cutover (docs/MARKETD.md)."
        )


# ── whitelisted /info surface ───────────────────────────────────────────

_SNAPSHOT_TYPES = {
    "allMids", "meta", "spotMeta",
    "metaAndAssetCtxs", "spotMetaAndAssetCtxs", "perpDexs",
}
_ACCOUNT_TYPES = {"clearinghouseState", "spotClearinghouseState", "userFills",
                  "openOrders",   # exchange.py's only _http_post consumer (W2 seam)
                  # audit-2 F1 (2026-11-30): live _http_post types that would
                  # 400->None under source=proxy and silently degrade data —
                  # funding facts in seat prompts (hl_client:692/research.py),
                  # PnL contributions (hl_client:539), dashboard book (server.py:467)
                  "fundingHistory", "userNonFundingLedgerUpdates", "l2Book"}
_ALLOWED_TYPES = _SNAPSHOT_TYPES | _ACCOUNT_TYPES | {"candleSnapshot"}


# ── accounting / stats ──────────────────────────────────────────────────

class _Stats:
    """Observability, not billing: weights are recorded at dispatch; the
    bucket itself stays the truth of what was consumed upstream."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.entries: deque = deque(maxlen=20000)
        self.total_calls = 0
        self.hits = 0            # snapshot/account cache hits
        self.window_hits = 0     # candle window-cache reads (zero weight)
        self.store_reads = 0     # store-confirmed serves (zero weight)
        self.store_writes = 0    # write-through bar persists (store_write posture)
        self.capped = 0          # consumer-cap refusals (incl. fill headroom)
        self.exhausted_503 = 0
        self.upstream_errors = 0

    def record(self, consumer: str, ptype: str, weight: int,
               outcome: str) -> None:
        with self._lock:
            self.entries.append((time.time(), consumer, ptype, weight, outcome))
            if outcome == "store_write":
                # Persists PIGGYBACK on a serve call: `weight` carries ROWS
                # inserted (never HL demand), so it must not add a second call
                # or a weight row (audit round-3 R3-2).
                self.store_writes += int(weight or 0)
                return
            self.total_calls += 1
            if outcome == "hit":
                self.hits += 1
            elif outcome == "window_hit":
                self.window_hits += 1
            elif outcome == "store_read":
                self.store_reads += 1
            elif outcome == "capped":
                self.capped += 1
            elif outcome == "exhausted":
                self.exhausted_503 += 1
            elif outcome == "upstream_error":
                self.upstream_errors += 1

    def reset(self) -> None:  # tests
        with self._lock:
            self.entries.clear()
            self.total_calls = 0
            self.hits = 0
            self.window_hits = 0
            self.store_reads = 0
            self.store_writes = 0
            self.capped = 0
            self.exhausted_503 = 0
            self.upstream_errors = 0

    def snapshot(self, window_s: float = 60.0) -> Dict[str, Any]:
        cutoff = time.time() - window_s
        per_consumer: Dict[str, float] = {}
        per_type: Dict[str, float] = {}
        with self._lock:
            live = [e for e in self.entries if e[0] >= cutoff]
            totals = dict(
                total_calls=self.total_calls, hits=self.hits,
                window_hits=self.window_hits, store_reads=self.store_reads,
                store_writes=self.store_writes,
                capped=self.capped,
                exhausted_503=self.exhausted_503,
                upstream_errors=self.upstream_errors)
        for _t, consumer, ptype, weight, outcome in live:
            # hits, zero-weight reads and store_write rows (ROW counts, not
            # HL demand — round-3 R3-2) must not appear as weight rows.
            if weight <= 0 or outcome in ("hit", "store_write"):
                continue
            per_consumer[consumer] = per_consumer.get(consumer, 0.0) + weight
            per_type[ptype] = per_type.get(ptype, 0.0) + weight
        return {
            "window_s": window_s,
            "weight_per_consumer": per_consumer,
            "weight_per_type": per_type,
            "calls_in_window": len(live),
            **totals,
        }


STATS = _Stats()


# ── per-consumer weight caps (t_04e1805c option B; owner ruling 2026-12-01) ─
# The global bucket is per-egress-IP truth (1,200 w/min); weight_per_consumer
# showed LIVE alone peaks 1,368 > pool, so fleet demand must be bounded PER
# CONSUMER or every consumer starves every other. Posture:
#   * REFUSE-ONLY. A capped consumer fast-503s (same seam semantics as
#     preflight exhaustion); NO new waiter parks (round-4 hold arithmetic
#     applies to the global bucket only).
#   * RESERVE at decision time, not at post-fetch bookkeeping: scan fan-out
#     (32 workers/batch) would sail past a post-hoc counter before any
#     weight is booked. A reserve stands for its whole 60s window even if
#     the upstream later fails — conservative on purpose (a 429'd attempt
#     spent real egress).
#   * Zero-weight reads (window/store/cache hits) NEVER reserve: the cap
#     meters real upstream spend, which is exactly what HL bills per IP.
#   * INERT by default: caps exist only where the hot config names them.
_RESERVE: Dict[str, deque] = {}
_RESERVE_LOCK = threading.Lock()
_RESERVE_NEXT_ID = 0


def _cap_for(consumer: str, cfg: Dict[str, Any]) -> float:
    """Hot per-consumer cap in weight/min; 0 = uncapped. Malformed values
    fail OPEN to uncapped (never raise into the route — same posture as
    the _wait_for_tokens env guard), since the bucket still meters egress."""
    caps = cfg.get("consumer_caps")
    if not isinstance(caps, dict) or not caps:
        return 0.0
    raw = caps.get(consumer, caps.get("default", 0))
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return v if v > 0 else 0.0


def _cap_reserve(consumer: str, ptype: str, weight: int,
                 cfg: Dict[str, Any]) -> Optional[Tuple[str, float, int, int]]:
    """Reserve `weight` against this consumer's 60s window or 503.
    RESERVATION IS UNCONDITIONAL (whenever real weight is about to be
    spent) so a hot-added cap sees the window's TRUE spend and /stats
    shows every consumer's live demand; only the CHECK is conditional.

    Returns a reservation handle (consumer, at, weight, reservation_id) so a
    bucket-timeout refusal (NO bytes sent to HL) can hand it back to
    ``_cap_refund``. The unique ID makes handles distinct even under a frozen
    clock. A zero-egress retry must never hold cap weight for a full 60s
    window (the reserve leak: preflight refusals used to starve the consumer
    for the rest of the window)."""
    global _RESERVE_NEXT_ID
    if weight <= 0:
        return None
    cap = _cap_for(consumer, cfg)
    now = time.time()
    with _RESERVE_LOCK:
        if len(_RESERVE) > 128:  # label-flood guard (labels are header-
            for k in [k for k, v in _RESERVE.items()  # LAN-trusted, but
                      if not v or v[-1][0] < now - 60.0]:
                _RESERVE.pop(k, None)
        dq = _RESERVE.setdefault(consumer, deque())
        while dq and dq[0][0] < now - 60.0:
            dq.popleft()
        if cap > 0:
            used = sum(w for _t, w, _rid in dq)
            if used + weight > cap:
                STATS.record(consumer, ptype, weight, "capped")
                _log_503(consumer, ptype, f"consumer_cap(cap={cap:g}/min)")
                raise HTTPException(
                    status_code=503,
                    detail=f"marketd consumer cap reached: {consumer} "
                           f"{used + weight}>{cap:g} w/min for {ptype}")
        _RESERVE_NEXT_ID += 1
        reservation_id = _RESERVE_NEXT_ID
        dq.append((now, weight, reservation_id))
    return (consumer, now, weight, reservation_id)


def _cap_refund(reservation: Optional[Tuple[str, float, int, int]]) -> None:
    """Release a reservation on the bucket-timeout/preflight-refusal path.

    That path sent NO bytes to HL, so its weight is zero-egress noise; a
    saturated window must not let its own retries fast-refuse for a full
    60s. Real upstream-error paths still HOLD their reservation (bytes may
    have reached HL and been metered). The unique reservation ID makes
    refunds idempotent and prevents a stale handle removing a different live
    entry. The global HL bucket still meters every real upstream POST, so this
    only softens per-consumer fairness (never the per-IP pool safety).
    """
    if not reservation:
        return
    consumer, at, weight, reservation_id = reservation
    with _RESERVE_LOCK:
        dq = _RESERVE.get(consumer)
        if not dq:
            return
        try:
            dq.remove((at, weight, reservation_id))
        except ValueError:
            return
        if not dq:
            _RESERVE.pop(consumer, None)


def cap_reserve_snapshot(window_s: float = 60.0) -> Dict[str, float]:
    """Live per-consumer reserved weight (visible at /stats for W2 to
    verify caps against measured demand)."""
    cutoff = time.time() - window_s
    out: Dict[str, float] = {}
    with _RESERVE_LOCK:
        for consumer, dq in _RESERVE.items():
            s = sum(w for t, w, _rid in dq if t >= cutoff)
            if s:
                out[consumer] = float(s)
    return out


# ── upstream concurrency bound (audit 2026-11-30, I4 starvation) ───────
# A stalled HL must not occupy the whole anyio threadpool: inflight upstream
# calls are capped so /healthz, /stats and other keys keep responding.
# (Full async httpx client is the real fix; this is the P0-safe bound.)
UPSTREAM_MAX_INFLIGHT = int(os.environ.get("HERMES_MARKETD_MAX_INFLIGHT", "4"))
_UPSTREAM_SEM = threading.Semaphore(UPSTREAM_MAX_INFLIGHT)


# ── 503 observability: greppable, throttled (audit: storms were invisible) ──

_LOG503_STATE: Dict[str, Dict[str, float]] = {}


def _log_503(consumer: str, ptype: str, reason: str) -> None:
    """One greppable WARNING per 60s PER PTYPE naming what is being refused,
    plus the suppressed count — a 503 storm at scan scale stays visible
    without becoming scan-scale log spam. Per-ptype slots (round-4 minor):
    a single global slot hid which endpoint was being refused when several
    ptypes storm at once."""
    now = time.time()
    st = _LOG503_STATE.setdefault(ptype, {"at": 0.0, "suppressed": 0})
    if now - st["at"] >= 60.0:
        extra = (f" (+{st['suppressed']} suppressed since last line)"
                 if st["suppressed"] else "")
        logger.warning("[marketd] 503 %s reason=%s consumer=%s%s",
                       ptype, reason, consumer, extra)
        st.update(at=now, suppressed=0)
    else:
        st["suppressed"] += 1


# ── shared caches with single-flight ────────────────────────────────────

_SNAP_CACHE: Dict[str, Tuple[float, Any]] = {}
_ACCT_CACHE: Dict[str, Tuple[float, Any]] = {}
_CACHE_MAX = 512
_CACHE_LOCK = threading.Lock()
_FLIGHT: Dict[str, threading.Lock] = {}
_FLIGHT_MAX = 1024  # audit-3: payload-keyed flights (fundingHistory endTime=now)
                    # are unique per call — evict unlocked locks past the cap
# Waiters are keyed by lock identity so replacing/clearing _FLIGHT cannot leave
# a stale waiter count on a new lock. Protected by _FLIGHT_LOCK.
_FLIGHT_WAITERS: Dict[Any, int] = {}
# Failure outcome tied to the lock/flight, not just the bounded key map. A
# waiter must retain its leader's outcome even if _FAILED_FLIGHT evicts the key.
_FLIGHT_FAILURE: Dict[Any, Tuple[float, str]] = {}
# A waiting follower shares the leader's upstream failure, rather than running
# another full ladder. This is flight-local: a later sequential request may retry.
_FAILED_FLIGHT: Dict[str, Tuple[float, str]] = {}
_FLIGHT_LOCK = threading.Lock()


def _cache_put(cache: Dict[str, Tuple[float, Any]], key: str,
               val: Any) -> None:
    """Bounded cache (audit minor: unbounded growth): over the cap, evict
    the oldest sixth by fetched-at. Callers hold _CACHE_LOCK."""
    cache[key] = (time.time(), val)
    if len(cache) > _CACHE_MAX:
        oldest = sorted(cache.items(), key=lambda kv: kv[1][0])[:_CACHE_MAX // 8]
        for k, _v in oldest:
            del cache[k]


@contextmanager
def _flight(key: str):
    # Claim leadership atomically before releasing _FLIGHT_LOCK. Sampling
    # lock.locked() and then acquiring later lets two callers both become
    # leaders. Waiters also prevent a new caller from barging ahead of an
    # existing follower batch and clearing its failure marker.
    leader = False
    waited = True
    with _FLIGHT_LOCK:
        lock = _FLIGHT.get(key)
        if lock is None:
            # Reclaim idle entries before admitting a new key. If every entry
            # is active/waiting, fail fast instead of growing registry state.
            if len(_FLIGHT) >= _FLIGHT_MAX:
                for k, v in [(k, v) for k, v in _FLIGHT.items()
                             if not v.locked() and not _FLIGHT_WAITERS.get(v, 0)]:
                    _FLIGHT_WAITERS.pop(v, None)
                    _FLIGHT_FAILURE.pop(v, None)
                    _FLIGHT.pop(k, None)
                    if len(_FLIGHT) < _FLIGHT_MAX:
                        break
            if len(_FLIGHT) >= _FLIGHT_MAX:
                raise HTTPException(status_code=503,
                                    detail="marketd flight capacity exhausted")
            lock = threading.Lock()
            _FLIGHT[key] = lock
        waiting = _FLIGHT_WAITERS.get(lock, 0)
        if waiting == 0 and not lock.locked():
            if lock.acquire(blocking=False):
                leader = True
                waited = False
        if waited:
            _FLIGHT_WAITERS[lock] = waiting + 1
        if len(_FLIGHT) > _FLIGHT_MAX:
            over = len(_FLIGHT) - _FLIGHT_MAX
            for k, v in [(k, v) for k, v in _FLIGHT.items()
                         if k != key and not v.locked()
                         and not _FLIGHT_WAITERS.get(v, 0)][:over]:
                _FLIGHT_WAITERS.pop(v, None)
                _FLIGHT_FAILURE.pop(v, None)
                _FLIGHT.pop(k, None)
    if leader:
        try:
            yield waited
        finally:
            lock.release()
            with _FLIGHT_LOCK:
                if not _FLIGHT_WAITERS.get(lock, 0):
                    _FLIGHT_FAILURE.pop(lock, None)
    else:
        try:
            with lock:
                # Existing callers ignore the value; a follower uses it to share
                # the leader's upstream failure without caching failures for
                # later requests.
                yield waited
        finally:
            with _FLIGHT_LOCK:
                remaining = _FLIGHT_WAITERS.get(lock, 0) - 1
                if remaining > 0:
                    _FLIGHT_WAITERS[lock] = remaining
                else:
                    _FLIGHT_WAITERS.pop(lock, None)
                    _FLIGHT_FAILURE.pop(lock, None)


def _cache_key(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


_WAITERS = {"n": 0}
_WAITERS_MAX = 32  # uvicorn anyio pool is ~40; healthz/stats are async-safe


def _wait_for_tokens(weight: int) -> bool:
    """Wait for bucket refill instead of fast-refusing (direct-mode parity).
    Hot-reads HERMES_HL_RATE_MAX_WAIT_S so operators can tune without a
    restart. Beyond the waiter count we fail fast — queued-behind-a-storm is
    the round-1 starvation class, kept out deliberately.

    Guards (round-4 F3/F4): malformed env NEVER raises into the route (500 =
    invisible in /stats + contract-error at the seam); mirror the
    _consumer_name idiom. max_wait is CLAMPED to [0, 30] — an operator
    typo of '3600' must not turn 32 pollers into hour-long holds; the
    end-to-end budget (seam timeout) assumes legs of at most 30s.
    _WAITERS is a SOFT cap: flight-lock followers are uncounted and the
    GIL-implicit += can drift a few — pool headroom (anyio ~40 vs cap 32
    + async control routes) absorbs that by design.

    ROUND-4 BLOCKER (hold arithmetic): the preflight here waits ONCE
    (bounded, waiter-capped); the internal hl_client retry chain inside
    the upstream calls is invoked with budget_wait=0.0 (see serve_candles
    / _historical_candles) so a dry-at-acquire token fails fast on the
    0.3/0.6s backoff instead of stacking 3 more env-sized 30s parks.
    Without that split the candle chain could hold ~135s per request —
    past the consumer seam timeout, which converts to a METERS LEAK
    (direct fallback) and parks the threadpool."""
    raw = os.environ.get("HERMES_HL_RATE_MAX_WAIT_S", "30")
    try:
        max_wait = float(raw)
    except (TypeError, ValueError):
        logger.warning("[marketd] HERMES_HL_RATE_MAX_WAIT_S=%r not numeric "
                       "— using default 30s", str(raw)[:40])
        max_wait = 30.0
    max_wait = max(0.0, min(max_wait, 30.0))
    if max_wait <= 0 or _WAITERS["n"] >= _WAITERS_MAX:
        return False
    _WAITERS["n"] += 1
    try:
        deadline = time.monotonic() + max_wait
        while time.monotonic() < deadline:
            time.sleep(0.5)
            if HL_LIMITER.available() >= weight:
                return True
        return False
    finally:
        _WAITERS["n"] -= 1


_CLEARINGHOUSE_STATE_MAX_ATTEMPTS = 3
_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S = 0.3


class _ClearinghouseUpstreamUnavailable(HTTPException):
    """Upstream/preflight failure that a waiting same-key follower may share."""


def _clearinghouse_state_upstream(payload: Dict[str, Any], consumer: str,
                                  cfg: Dict[str, Any], weight: int) -> Any:
    """Bounded marketd-side retry ladder for clearinghouseState (t_a25c1123).

    The first attempt keeps the normal refill preflight; a failed preflight is
    retried rather than immediately becoming a 503. Later attempts use short
    backoff and ``budget_wait=0`` so they cannot stack another env-sized wait
    inside ``hl_client._http_post``. Each real POST reserves its own weight and
    disables hidden urllib3 retries, so the reservation matches wire demand. A
    dry retry or a post-preflight acquire refusal is zero-egress and refunds its
    reservation; a real HTTP failure may have reached HL and holds it. Valid
    empty responses are real account responses, not retryable upstream failures.
    """
    ptype = "clearinghouseState"
    max_attempts = _CLEARINGHOUSE_STATE_MAX_ATTEMPTS
    for attempt in range(max_attempts):
        if attempt:
            time.sleep(_CLEARINGHOUSE_STATE_RETRY_BACKOFF_S * attempt)
        reservation = None
        zero_egress = False
        if attempt == 0:
            # Keep the normal reserve-before-preflight ordering.
            reservation = _cap_reserve(consumer, ptype, weight, cfg)
            if HL_LIMITER.available() < weight and not _wait_for_tokens(weight):
                # No bytes went to HL; refund and let the ladder try again.
                _cap_refund(reservation)
                zero_egress = True
        else:
            # A dry retry sends no bytes, so do not even reserve against the cap.
            zero_egress = HL_LIMITER.available() < weight
            if not zero_egress:
                reservation = _cap_reserve(consumer, ptype, weight, cfg)

        if zero_egress:
            result = None
        else:
            try:
                with _UPSTREAM_SEM:
                    result = hl_client._http_post(
                        "/info", payload, budget_wait=0.0,
                        retry_transport=False, raise_on_budget=True)
            except hl_client.RateBudgetExhausted:
                # The bucket drained after preflight: no HTTP request was sent.
                _cap_refund(reservation)
                zero_egress = True
                result = None
            except Exception:
                # The real client normally returns None on HTTP errors; keep
                # the same retry/503 contract if a transport fake raises.
                result = None

        if result is not None:
            STATS.record(consumer, ptype, weight, "fetch")
            return result

        if zero_egress:
            if attempt + 1 < max_attempts:
                # Do not inflate upstream call/weight telemetry for a dry retry.
                continue
            STATS.record(consumer, ptype, 0, "exhausted")
            _log_503(consumer, ptype, "preflight")
            raise _ClearinghouseUpstreamUnavailable(
                status_code=503,
                detail=f"marketd rate budget preflight failed for {ptype}")

        # A real HTTP failure may have reached HL. Count every failed attempt,
        # not just the final one, while conservatively holding its reservation.
        STATS.record(consumer, ptype, weight, "upstream_error")
        if attempt + 1 < max_attempts:
            continue
        _log_503(consumer, ptype, "upstream")
        raise _ClearinghouseUpstreamUnavailable(
            status_code=503,
            detail=(f"HL upstream failed for {ptype} (or bucket drained "
                    "between preflight and post)"))
    raise AssertionError("clearinghouseState retry ladder exhausted without return")


def _cached_info_post(payload: Dict[str, Any], consumer: str,
                      ttl_s: float) -> Any:
    """One logical fetch per TTL window no matter how many consumers ask.
    clearinghouseState uses the bounded retry ladder below; other types make
    one upstream attempt. Preflights the bucket so a dry bucket answers 503
    WITHOUT burning _http_post's inner retry budget (which is what produced
    the chronic 'rate budget exhausted ... waited 30s' skips downstream)."""
    ptype = str(payload.get("type") or "")
    key = _cache_key(payload)
    cache = _SNAP_CACHE if ptype in _SNAPSHOT_TYPES else _ACCT_CACHE
    weight = endpoint_weight(ptype)

    def _hit() -> Optional[Any]:
        hit = cache.get(key)
        if hit is not None and (time.time() - hit[0]) < ttl_s:
            return hit[1]
        return None

    if ttl_s > 0:
        with _CACHE_LOCK:
            val = _hit()
        if val is not None:
            STATS.record(consumer, ptype, weight, "hit")
            return val

    if not _fetch_on(marketd_config()):
        # audit-3 (2026-11-30): fetch:false must mean weight-inert for EVERY
        # /info type, not just candles — P0 shadow may not spend egress
        # weight no matter who POSTs. Fresh cache hits above stay free;
        # anything requiring NEW upstream draws answers 503 without touching
        # the bucket or HL.
        STATS.record(consumer, ptype, weight, "posture_closed")
        _log_503(consumer, ptype, "posture(fetch:false)")
        raise HTTPException(
            status_code=503,
            detail=f"marketd posture fetch:false — {ptype} would spend "
                   "upstream weight")
    with _flight(key) as waited:
        if ttl_s > 0:
            with _CACHE_LOCK:
                val = _hit()
            if val is not None:
                STATS.record(consumer, ptype, weight, "hit")
                return val
        with _FLIGHT_LOCK:
            lock = _FLIGHT.get(key)
            failed = _FLIGHT_FAILURE.get(lock) if lock is not None else None
            if failed is None:
                # Compatibility for callers that populate the legacy map directly.
                failed = _FAILED_FLIGHT.get(key)
            if waited:
                if failed is not None and time.time() - failed[0] < 60:
                    raise HTTPException(status_code=503, detail=failed[1])
            else:
                # A new sequential flight is allowed to retry after a failure.
                _FAILED_FLIGHT.pop(key, None)
                if lock is not None:
                    _FLIGHT_FAILURE.pop(lock, None)
        cfg = marketd_config()
        if ptype == "clearinghouseState":
            try:
                result = _clearinghouse_state_upstream(payload, consumer, cfg, weight)
            except _ClearinghouseUpstreamUnavailable as e:
                with _FLIGHT_LOCK:
                    now = time.time()
                    lock = _FLIGHT.get(key)
                    if lock is not None:
                        _FLIGHT_FAILURE[lock] = (now, e.detail)
                    _FAILED_FLIGHT[key] = (now, e.detail)
                    if len(_FAILED_FLIGHT) > _FLIGHT_MAX:
                        over = len(_FAILED_FLIGHT) - _FLIGHT_MAX
                        oldest = sorted(_FAILED_FLIGHT.items(),
                                        key=lambda kv: kv[1][0])[:over]
                        for k, _ in oldest:
                            _FAILED_FLIGHT.pop(k, None)
                raise
            with _CACHE_LOCK:
                _cache_put(cache, key, result)
            return result
        reservation = _cap_reserve(consumer, ptype, weight, cfg)
        if HL_LIMITER.available() < weight:
            # DIRECT PARITY (2026-11-30, P2 finding): the original preflight
            # refused INSTANTLY when the bucket looked dry — but on
            # 10-22-class demand days the bucket hovers near zero all day and
            # direct mode absorbed that via _http_post's up-to-30s waits
            # (chronic 'rate budget exhausted' skips ~197/h, scans stayed
            # 0-gap). Fast-refusal at the proxy silently shifted the cost
            # onto scan reads (37 gaps/scan). Wait for refill up to
            # HERMES_HL_RATE_MAX_WAIT_S, refuse only after the wait; waiter
            # count is capped so the uvicorn thread pool can't starve
            # (round-1 lesson).
            if not _wait_for_tokens(weight):
                # Bucket timeout: NO bytes went to HL. Refund the reservation
                # so a saturated window's retries aren't fast-refused by
                # their own zero-egress reserves (t_4fe2bfa9).
                _cap_refund(reservation)
                STATS.record(consumer, ptype, weight, "exhausted")
                _log_503(consumer, ptype, "preflight")
                raise HTTPException(
                    status_code=503,
                    detail=f"marketd rate budget preflight failed for {ptype}")
        with _UPSTREAM_SEM:
            result = hl_client._http_post("/info", payload)
        if result is None:
            # Real upstream-error path: bytes may have reached HL and been
            # metered, so HOLD the reservation (round-1 posture, t_4fe2bfa9).
            STATS.record(consumer, ptype, weight, "upstream_error")
            _log_503(consumer, ptype, "upstream")
            raise HTTPException(
                status_code=503,
                detail=f"HL upstream failed for {ptype} (or bucket drained "
                       "between preflight and post)")
        with _CACHE_LOCK:
            _cache_put(cache, key, result)
        STATS.record(consumer, ptype, weight, "fetch")
        return result


# ── candle serving ──────────────────────────────────────────────────────

def _window_hit(coin: str, interval: str, count: int) -> bool:
    """REPORTING-only peek at the reused hl_client window cache (decision
    stays in fetch_hl_candles; this only labels the response source)."""
    key = f"{coin}|{interval}"
    ttl = hl_client._window_ttl(interval)
    with hl_client._CANDLE_WINDOWS_LOCK:
        hit = hl_client._CANDLE_WINDOWS.get(key)
    if not hit:
        return False
    fetched_at, bars = hit
    return (time.time() - fetched_at) < ttl and len(bars) >= count


def _store_served(coin: str, interval: str, count: int) -> List[Dict[str, Any]]:
    """Confirmed-only fallback (P0 posture). The forming candle is absent by
    store design (upsert_bars guard) — callers see partial=false.

    A corrupt/unopenable store is a LOUD 503 here too (audit round-3): this
    read path used to raise RuntimeError straight into /candles (route 500).
    """
    ms = candlestore.MS_PER_INTERVAL.get(interval, 300_000)
    end = int(time.time() * 1000)
    try:
        rows = candlestore.series(coin, interval, t0_ms=end - ms * count) or []
    except Exception as e:
        logger.error("[marketd] store-confirmed read failed for %s %s: %s",
                     coin, interval, e)
        raise HTTPException(status_code=503,
                            detail="candlestore read failed (see marketd log)")
    return rows[-count:]


# ── posture: strict booleans ────────────────────────────────────────────

def _fetch_on(cfg: Dict[str, Any]) -> bool:
    """STRICT posture parse (audit 2026-11-30, I1): only a real JSON true
    enables weight-spend. bool("false") == True would let an operator typo
    ({"fetch": "false"}) turn the fleet meter ON — wrong fail-direction for
    an instrument whose whole purpose is metering weight."""
    return cfg.get("fetch") is True


def _store_write_on(cfg: Dict[str, Any]) -> bool:
    """STRICT writer posture: only a real JSON true may persist fetched bars.

    Same fail-direction rule as _fetch_on: bool("false") == True would let an
    operator typo turn marketd into a store writer against the owner's ruling.
    """
    return cfg.get("store_write") is True


def _cap_int(raw: Any, default: int, ceiling: int = 0) -> int:
    """Positive capped-int parse: bad/absurd values => the compiled DEFAULT.

    A restrictive cap must never bind LOOSER than configured (audit round-2
    F1): int(False)==0 and int(0)==0 used to disable the cap entirely, so
    {"max_range_bars": false} removed the whole-store dump ceiling and
    {"max_fill_chunks": false} let a fill spend len(plans) chunks (probe: 10
    chunks / 200 weight). Round-3 additions: json.load turns 1e999/Infinity
    into float('inf'), whose int() raises OverflowError — a config typo must
    never 500 the backtest route; and an explicitly huge cap (10**18) defeats
    the ceiling's purpose, so values above `ceiling` fall to the default too.
    Booleans are malformed here — only real numbers or numeric strings count.
    """
    if isinstance(raw, bool):
        return int(default)
    try:
        v = int(raw)
    except (TypeError, ValueError, OverflowError):
        return int(default)
    if v <= 0 or (ceiling and v > ceiling):
        return int(default)
    return v


_CAP_CEILING_RANGE = 1_000_000   # max_range_bars sane upper bound (slots)
_CAP_CEILING_CHUNKS = 100        # max_fill_chunks sane upper bound (<=2000 w/min)


# ── retention (sole-writer posture only) ────────────────────────────────
# Once main's candle_store harvest/backfill are OFF, marketd is the ONLY candle
# writer — and main's cycle (which owned prune_hard_caps/prune_to_size) no
# longer runs, so marketd must own retention or the demand-fed store grows
# unbounded. Knobs mirror candlestore's names (candle_store block) so ops muscle
# memory holds; the pass is throttled (one per window) and FAIL-OPEN: the caller
# already paid weight, a prune fault must never withhold served data.
_RETENTION_INTERVAL_S = 300.0
_RETENTION_AT: Dict[str, float] = {"at": 0.0}
_RETENTION_LOCK = threading.Lock()
_RETENTION_DEFAULTS: Dict[str, Any] = {"prune_max_days": {"1m": 7.0},
                                       "max_store_mb": 1024.0}


def _retention_caps(cfg: Dict[str, Any]) -> Any:
    """(prune_max_days, max_store_mb) from the candle_store block or defaults."""
    cs = cfg.get("candle_store")
    if not isinstance(cs, dict):        # malformed block shape -> defaults
        cs = {}
    days = cs.get("prune_max_days")
    if not isinstance(days, dict) or not days:
        days = dict(_RETENTION_DEFAULTS["prune_max_days"])
    mb = cs.get("max_store_mb")
    if isinstance(mb, bool):
        mb = None
    try:
        mb = float(mb) if mb is not None else float(_RETENTION_DEFAULTS["max_store_mb"])
    except (TypeError, ValueError):
        mb = float(_RETENTION_DEFAULTS["max_store_mb"])
    if mb <= 0 or not math.isfinite(mb):   # NaN/inf would wipe or stall
        mb = float(_RETENTION_DEFAULTS["max_store_mb"])
    return days, mb


def _maybe_prune(store: Any, cfg: Dict[str, Any]) -> int:
    """One throttled retention pass after a write-through upsert (rows freed)."""
    if not _store_write_allowed(cfg):
        return 0
    now = time.time()
    with _RETENTION_LOCK:
        if now - _RETENTION_AT["at"] < _RETENTION_INTERVAL_S:
            return 0
        _RETENTION_AT["at"] = now      # claim the slot: one pass per window
    days, mb = _retention_caps(cfg)
    now_ms = int(now * 1000)
    hard = sized = 0
    try:
        hard = int(store.prune_hard_caps(now_ms, days))
        sized = int(store.prune_to_size(mb * 1_000_000.0, now_ms=now_ms))
    except Exception as e:  # fail-open: retention is maintenance, not serving
        logger.warning("[marketd] retention prune failed (fail-open): %s", e)
        return 0
    # Log EVERY pass (one line / 300s): ops must be able to attribute prunes
    # to marketd, not to main's stopped candle_store cycle.
    logger.info("[marketd] retention: hard=%d sized=%d (max=%sMB)",
                hard, sized, mb)
    return hard + sized


def _writer_ack_ok(cfg: Dict[str, Any]) -> bool:
    return str(cfg.get("writer_ack") or "").strip().lower() == "p2"


def _store_write_allowed(cfg: Dict[str, Any]) -> bool:
    """store_write is armed ONLY with the P2 writer ack.

    The single-writer rule cannot be enforced across containers (marketd cannot
    see main's candle_store block), so the writer posture itself requires the
    same explicit ack the boot guard demands. Without it a store_write typo
    would silently become a SECOND writer next to main's harvest/backfill
    (audit round-2 F2).
    """
    return _store_write_on(cfg) and _writer_ack_ok(cfg)


def _cap_used(consumer: str) -> float:
    """Weight already reserved for `consumer` in its current 60s window."""
    now = time.time()
    with _RESERVE_LOCK:
        dq = _RESERVE.get(consumer)
        if not dq:
            return 0.0
        return float(sum(w for t, w, _rid in dq if t >= now - 60.0))


def _persist_confirmed(coin: str, interval: str, bars: List[Any],
                       consumer: str) -> int:
    """Write-through: persist confirmed bars a request made marketd fetch.

    Only under the opt-in ``store_write`` writer posture AND the P2 writer ack
    (default false => 0). Fail-open on purpose: a write failure — including a
    store-open failure — must never withhold data the caller already paid
    weight for (audit round-2 F3: get_store() used to sit OUTSIDE the try and
    could raise into the serve/decision path). upsert_bars owns the
    confirmed-bar guard (never the forming candle) and INSERT OR IGNORE
    immutability, so re-serving is idempotent.
    """
    cfg = marketd_config()
    if not _store_write_on(cfg):
        return 0
    if not _writer_ack_ok(cfg):
        logger.error("[marketd] store_write armed without writer_ack='p2' — "
                     "NOT persisting (single-writer rule; boot guard "
                     "semantics, serve path stays fail-open)")
        return 0
    if interval not in candlestore.MS_PER_INTERVAL or not coin:
        return 0
    try:
        store = candlestore.get_store()
        if store is None:
            return 0
        stored = int(store.upsert_bars(coin, interval, bars))
    except Exception as e:  # fail-open: the serve path still answers
        logger.warning("[marketd] store write-through failed for %s %s: %s",
                       coin, interval, e)
        return 0
    # Count ROWS actually inserted, not attempts (audit round-2 F10): every
    # window hit under store_write re-upserts already-stored bars (INSERT OR
    # IGNORE => 0 rows) and must not inflate /stats.
    if stored > 0:
        STATS.record(consumer, "candleSnapshot", stored, "store_write")
    # marketd owns retention under the sole-writer posture (main's candle_store
    # cycle is OFF after the flip): throttled, fail-open maintenance pass.
    _maybe_prune(store, cfg)
    return stored


def _assert_store_reader(cfg: Dict[str, Any]) -> None:
    """Single-writer rule at every store-serving call.

    audit-2 F3: the boot writer-guard is startup-only while the candlestore
    posture is HOT (~5s). Re-assert identical semantics on every serving
    call: if this process's live posture claims the store-writer role
    (candle_store.enabled true) without the ack, refuse loudly. marketd
    carries no harvest/backfill call today; this pins the single-writer rule
    at the join point any future write path (or range read) would hit.
    """
    if (candlestore.enabled()
            and str(cfg.get("writer_ack") or "").strip().lower() != "p2"):
        logger.error("[marketd] candle_store writer posture armed without "
                     "writer_ack='p2' — refusing to serve (boot-guard "
                     "semantics, hot re-assert)")
        raise HTTPException(
            status_code=500,
            detail="writer role armed without writer_ack (single-writer rule)")


def serve_candles(coin: str, interval: str, count: int,
                  consumer: str, fresh: bool = False) -> Dict[str, Any]:
    cfg = marketd_config()
    if count < 1 or count > int(cfg["max_candle_bars"]):
        raise HTTPException(status_code=400,
                            detail=f"count out of range (1..{cfg['max_candle_bars']})")
    if interval not in candlestore.MS_PER_INTERVAL:
        raise HTTPException(status_code=400,
                            detail=f"unknown interval {interval!r}")
    # audit-2 F3: hot re-assert of the single-writer rule on every serving
    # call (shared with the range read below).
    _assert_store_reader(cfg)
    if not _fetch_on(cfg):
        bars = _store_served(coin, interval, count)
        STATS.record(consumer, "candleSnapshot", 0, "store_read")
        return {"coin": coin, "interval": interval, "source": "store-confirmed",
                "partial": False, "bars": bars}
    candles = None
    w = endpoint_weight("candleSnapshot")
    key = f"{coin}|{interval}"
    # Candle single-flight (audit follow-up): N consumers asking the SAME
    # window while it is cold = ONE candleSnapshot. Without this the exact
    # fan-out pattern marketd exists to kill costs N×w20. The double-check
    # inside the lock also collapses the report-vs-decision race: whoever
    # queues behind the flight lock sees the primed window.
    if not fresh and _window_hit(coin, interval, count):
        source = "window"
    else:
        with _flight(key):
            if not fresh and _window_hit(coin, interval, count):
                source = "window"
            else:
                reservation = _cap_reserve(consumer, "candleSnapshot",
                                           w, cfg)
                if HL_LIMITER.available() < w:
                    # F1 (round-4 audit, BLOCKER): this was the INCIDENT path
                    # — scan candleSnapshot POSTs land here, NOT in
                    # _cached_info_post — and it fast-refused while the
                    # snapshot fix waited. Same direct-parity wait now.
                    if not _wait_for_tokens(w):
                        _cap_refund(reservation)
                        STATS.record(consumer, "candleSnapshot", w,
                                     "exhausted")
                        _log_503(consumer, "candleSnapshot", "preflight")
                        raise HTTPException(
                            status_code=503,
                            detail="marketd rate budget preflight failed "
                                   "for candleSnapshot")
                with _UPSTREAM_SEM:
                    # budget_wait=0 (round-4 BLOCKER): preflight already
                    # waited (bounded, waiter-capped). The internal retry
                    # chain must NOT stack more env-sized 30s parks —
                    # that arithmetic put the worst-case hold past the
                    # consumer seam timeout (= meter leak via fallback).
                    candles = hl_client.fetch_hl_candles(coin, interval, count,
                                                         fresh=fresh,
                                                         budget_wait=0.0)
                source = "live"
    if candles is None:
        # window path: reads the shared hl_client window cache (zero weight;
        # the fetch that primed it was charged to whoever ran it)
        candles = hl_client.fetch_hl_candles(coin, interval, count, fresh=False)
    # Window reads cost the consumer ZERO fleet weight (the fetch was paid
    # by whoever primed the window) — accounting must not double-count it.
    STATS.record(consumer, "candleSnapshot",
                 0 if source == "window" else w,
                 "window_hit" if source == "window" else "fetch")
    bars = [c.model_dump() for c in candles]
    # Write-through (store_write posture): marketd persists what it fetched for
    # this request — the store grows from real consumer demand, not a separate
    # harvest pass. Confirmed-only + idempotent; fail-open.
    stored = _persist_confirmed(coin, interval, bars, consumer)
    return {"coin": coin, "interval": interval, "source": source,
            "partial": source in ("live", "window"), "bars": bars,
            "stored_bars": stored}


# ── historical range reads (backtests / replays) ────────────────────────

def _hole_scan(rows: List[Dict[str, Any]], t0_ms: int, dur: int,
               t1_ms: int) -> Tuple[List[List[int]], int]:
    """Holes in a bar series over [t0, t1): [[start_t, end_t]...], missing.

    Bars are open-times on the interval grid; a missing slot is a real gap
    (the store never holds a forming candle), never "flat".
    """
    holes: List[List[int]] = []
    missing = 0
    prev = t0_ms
    for r in rows:
        t = int(r["t"])
        gap = (t - prev) // dur
        if gap > 0:
            missing += gap
            holes.append([prev, t])
        prev = t + dur
    tail = (t1_ms - prev) // dur
    if tail > 0:
        missing += tail
        holes.append([prev, t1_ms])
    return holes, missing


def _norm_fill_bars(raw: Any, cs: int, ce: int, dur: int,
                    now_ms: int) -> List[Dict[str, Any]]:
    """Normalize a candleSnapshot payload into confirmed bars inside [cs, ce).

    HL passthrough payloads carry numeric STRINGS and the store carries
    float32 — callers must never assume one shape, so normalize here. The
    forming bar (t + dur > now) is dropped exactly as the store's upsert
    guard drops it: a backtest may never see an unclosed bar as confirmed.
    """
    out: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return out
    for b in raw:
        if not isinstance(b, dict):
            continue
        try:
            t = int(b["t"])
            o, h, l, c = (float(b["o"]), float(b["h"]),
                          float(b["l"]), float(b["c"]))
            v = float(b.get("v") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if not (cs <= t < ce) or t + dur > now_ms:
            continue
        out.append({"t": t, "o": o, "h": h, "l": l, "c": c, "v": v})
    return out


def _fill_plan(holes: List[List[int]], dur: int, now_ms: int,
               horizon_ms: float, max_bars: int) -> Tuple[List[Tuple[int, int]],
                                                         List[List[int]]]:
    """Chunk recoverable holes into candleSnapshot windows, newest-first.

    Recoverable = inside HL's retention tier (older slots are silently [] at
    HL, so they stay holes and are reported ``unrecoverable``). Windows are
    <= MAX_BARS_PER_FETCH bars (HL truncates past the cap) and stop at the
    last CONFIRMED bar boundary (never the forming candle).
    """
    lo_fill = now_ms - horizon_ms
    confirmed_end = (now_ms // dur) * dur
    plans: List[Tuple[int, int]] = []
    unrecoverable: List[List[int]] = []
    for s, e in holes:
        s2 = max(int(s), int(lo_fill))
        e2 = min(int(e), int(confirmed_end))
        if e2 <= s2:
            unrecoverable.append([int(s), int(e)])
            continue
        if s2 > int(s):
            unrecoverable.append([int(s), s2])
        if int(e) > e2:
            unrecoverable.append([e2, int(e)])
        hi = e2
        while hi > s2:
            start = max(s2, hi - max_bars * dur)
            plans.append((int(start), int(hi)))
            hi = start
    return plans, unrecoverable


def _grid_bounds(t0_ms: int, t1_ms: int, dur: int,
                 now_ms: int) -> Tuple[int, int]:
    """Align a requested [t0, t1) window to the interval grid for hole counting.

    Bars are open-times ON the grid, but callers pass UNALIGNED bounds —
    fetch_confirmed_series builds t0=t1-ms*count with t1=now, so off-grid
    edges are the norm, not an exotic case. Scanning with the raw prev
    inherited the offset and UNDERCOUNTED one leading slot (audit round-2
    F11). Slot k is missing iff k*dur is inside the scan window and no bar has
    t=k*dur; the forming candle boundary is excluded.
    """
    s0 = ((int(t0_ms) + dur - 1) // dur) * dur      # first grid slot >= t0
    e_grid = ((int(t1_ms) + dur - 1) // dur) * dur  # first grid slot >= t1
    confirmed_end = (int(now_ms) // dur) * dur      # start of the forming bar
    return s0, max(s0, min(e_grid, confirmed_end))


def candles_range(coin: str, interval: str, t0_ms: int, t1_ms: int,
                  consumer: str, fill: bool = False,
                  persist: bool = False) -> Dict[str, Any]:
    """Confirmed bars over an EXACT [t0, t1) window, served from the store.

    Zero HL weight by construction (a store read never touches the bucket or
    the caps): this is the backtest/replay surface that replaces scratch
    scripts opening candlestore/candles.db themselves. Posture-independent —
    it serves under fetch:false AND fetch:true, because no weight is spent.
    Holes are reported EXPLICITLY (the store's confirmed-bar guard means a
    missing slot is a real gap, not a forming candle), never masked as full
    coverage: a replay must be able to tell "no data" from "flat".

    ``fill=True``: after the store read, recoverable holes are filled by
    METERED candleSnapshot windows through marketd (the fleet's only HL
    fetch path): weight 20/call, bucket wait, and the consumer's cap apply
    exactly as for any other upstream fetch. Only holes inside HL's retention
    tier for the interval are fillable; older slots stay in ``unrecoverable``
    (HL silently returns [] there — the store is the only copy of that tape).
    Per-request chunk budget ``max_fill_chunks`` (default 8 => <=160 weight)
    refuses loudly rather than spending an unbounded burst from a backtest.

    ``persist=True`` (only with fill): also upsert the filled bars into the
    shared store, under the opt-in ``store_write`` writer posture (default
    false => loud 503). This is the ONLY mechanism that can heal interior
    holes: candlestore.gap_plan starts at MAX(t) (the tail gap), so mid-history
    holes are invisible to main's backfill planner. Bars stay immutable and
    confirmed-only (INSERT OR IGNORE); a write failure serves the fills with
    ``persist_error`` set rather than discarding already-metered data.
    """
    cfg = marketd_config()
    if interval not in candlestore.MS_PER_INTERVAL:
        raise HTTPException(status_code=400,
                            detail=f"unknown interval {interval!r}")
    t0_ms, t1_ms = int(t0_ms), int(t1_ms)
    if t1_ms <= t0_ms:
        raise HTTPException(status_code=400, detail="t1 must be > t0")
    dur = candlestore.MS_PER_INTERVAL[interval]
    now_ms = int(time.time() * 1000)
    # Grid-aligned bounds FIRST: the cap must count ALIGNED slots (audit
    # round-3): with raw floor division an off-grid t0/t1 pair could pass at
    # raw slots == cap while the scan served cap+1 aligned slots — the
    # restrictive knob binding one slot LOOSER than configured.
    s0, s1 = _grid_bounds(t0_ms, t1_ms, dur, now_ms)
    slots = max(0, (s1 - s0) // dur)
    cap = _cap_int(cfg.get("max_range_bars"),
                   _MD_DEFAULTS["max_range_bars"], _CAP_CEILING_RANGE)
    if slots > cap:
        raise HTTPException(
            status_code=400,
            detail=f"window too wide: {slots} slots > max_range_bars={cap}")
    # Single-writer rule re-asserted here too (a read must never ride a
    # writer posture flip — same join-point pin as serve_candles).
    _assert_store_reader(cfg)
    # Store OPEN failures must be a loud 503, never an exception into the
    # route (audit round-3: get_store outside any try -> PermissionError 500).
    try:
        store = candlestore.get_store()
    except Exception as e:
        logger.error("[marketd] candlestore open failed for %s %s: %s",
                     coin, interval, e)
        raise HTTPException(status_code=503,
                            detail="candlestore open failed (see marketd log)")
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="candlestore not mounted (HERMES_CANDLESTORE_DIR unset)")
    try:
        rows = store.series(coin, interval, t0_ms=t0_ms, t1_ms=t1_ms)
    except Exception as e:  # a corrupt store is LOUD, never a silent []
        logger.error("[marketd] candles_range read failed for %s %s "
                     "[%s,%s): %s", coin, interval, t0_ms, t1_ms, e)
        raise HTTPException(status_code=503,
                            detail="candlestore read failed (see marketd log)")
    # Zero-weight accounting: never a weight row, never a cap reservation.
    STATS.record(consumer, "candleSnapshot", 0, "store_read")
    holes, missing = _hole_scan(rows, s0, dur, s1)
    fill_stats = {"requested": bool(fill), "chunks": 0, "weight": 0,
                  "filled_bars": 0, "persisted": False}
    unrecoverable: List[List[int]] = []
    if fill and holes:
        if not _fetch_on(cfg):
            raise HTTPException(
                status_code=503,
                detail="fill needs marketd posture fetch:true — refusing to "
                       "spend upstream weight under fetch:false")
        if persist and not _store_write_allowed(cfg):
            # Writer posture is OPT-IN, STRICT, and ACKED (same fail-direction
            # rule as _fetch_on): a typo must never turn marketd into a store
            # writer, and the writer role requires writer_ack='p2' (audit
            # round-2 F2 — store_write alone used to bypass the single-writer
            # rule). Checked BEFORE weight is spent.
            raise HTTPException(
                status_code=503,
                detail="persist needs marketd posture store_write:true AND "
                       "writer_ack:'p2' — refusing to write the shared "
                       "candle store")
        horizon_ms = candlestore.horizon_days(interval) * candlestore.DAY_MS
        plans, unrecoverable = _fill_plan(
            holes, dur, now_ms, horizon_ms, candlestore.MAX_BARS_PER_FETCH)
        chunks_cap = _cap_int(cfg.get("max_fill_chunks"),
                              _MD_DEFAULTS["max_fill_chunks"],
                              _CAP_CEILING_CHUNKS)
        if len(plans) > chunks_cap:
            raise HTTPException(
                status_code=400,
                detail=f"fill needs {len(plans)} candleSnapshot windows > "
                       f"max_fill_chunks={chunks_cap} — narrow the window or "
                       f"raise the knob")
        w = endpoint_weight("candleSnapshot")
        # Headroom precheck (audit round-2 F9): the chunk budget says "<=8
        # windows" while a consumer cap below len(plans)*w refuses MID-loop
        # after some weight is already reserved. Refuse loudly BEFORE any
        # spend; per-chunk _cap_reserve stays the enforcement point.
        cap = _cap_for(consumer, cfg)
        if cap > 0 and plans:
            used = _cap_used(consumer)
            est = len(plans) * w
            if used + est > cap:
                STATS.record(consumer, "candleSnapshot", 0, "capped")
                _log_503(consumer, "candleSnapshot",
                         f"consumer_cap(cap={cap:g}/min)")
                raise HTTPException(
                    status_code=503,
                    detail=f"fill needs {est} w/min ({len(plans)} windows) "
                           f"> {consumer} cap {cap:g}/min (used {used:g}) — "
                           f"refusing to spend then discard")
        fetched: Dict[int, Dict[str, Any]] = {}
        for cs, ce in plans:
            payload = {"type": "candleSnapshot",
                       "req": {"coin": coin, "interval": interval,
                               "startTime": int(cs), "endTime": int(ce)}}
            try:
                raw = _historical_candles(payload, consumer,
                                          write_through=False)
            except HTTPException as e:
                # Late cap/budget refusal: keep the fills already paid for
                # (audit round-2 F9: never discard metered data).
                fill_stats["aborted"] = str(e.detail)[:200]
                break
            fill_stats["chunks"] += 1
            fill_stats["weight"] += w
            for b in _norm_fill_bars(raw, int(cs), int(ce), dur, now_ms):
                fetched[b["t"]] = b
        if fetched:
            existing = {int(r["t"]): r for r in rows}
            new = [b for b in fetched.values() if b["t"] not in existing]
            rows = sorted(list(existing.values()) + new, key=lambda r: r["t"])
            fill_stats["filled_bars"] = len(new)
            if persist and new:
                try:
                    stored = int(store.upsert_bars(
                        coin, interval, new, now_ms=now_ms))
                    fill_stats["stored_bars"] = stored
                    fill_stats["persisted"] = True
                    # Fill persists are marketd store writes too: count ROWS
                    # in /stats (round-3 R3-1; the serve path records its own).
                    if stored > 0:
                        STATS.record(consumer, "candleSnapshot", stored,
                                     "store_write")
                except Exception as e:  # weight already spent: serve the fill
                    logger.error("[marketd] fill persist failed for %s %s: %s",
                                 coin, interval, e)
                    fill_stats["persist_error"] = str(e)[:200]
        # Sole-writer retention also runs on fill persists — even when no NEW
        # rows landed (a replay-only workload must not pause pruning).
        if persist and _store_write_allowed(cfg):
            _maybe_prune(store, cfg)
    holes, missing = _hole_scan(rows, s0, dur, s1)
    return {"coin": coin, "interval": interval, "t0": t0_ms, "t1": t1_ms,
            "source": "store-range", "partial": False, "bars": rows,
            "holes": holes, "missing_bars": missing,
            "unrecoverable": unrecoverable, "fill": fill_stats}


# ── app ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Fail fast: the writer posture without the cutover ack must never boot.
    check_writer_guard(marketd_config())
    logger.info("[marketd] up: fetch=%s writer_posture=%s bucket_avail=%.0f "
                "store=%s",
                marketd_config().get("fetch"), candlestore.enabled(),
                HL_LIMITER.available(), candlestore.store_dir())
    yield


app = FastAPI(title="marketd", docs_url=None, redoc_url=None,
              lifespan=_lifespan)


def _consumer_of(request: Request) -> str:
    return (request.headers.get("X-Consumer") or "unknown").strip()[:64]


def _historical_candles(payload: dict, consumer: str,
                        write_through: bool = True) -> list:
    """Historical candleSnapshot windows: exact pass-through to HL (metered +
    waited). The store/window cache cannot serve these — see route comment.

    ``write_through`` persists the confirmed bars under ``store_write`` (the
    proxy route's caching path). candles_range sets it False because IT owns
    the persist decision (persist=1) and must report per-request fill counts —
    one write point per bar, never two.
    """
    if hl_client._hl_source() != "direct":
        # marketd consuming its own proxy = self-recursion. compose never
        # sets HERMES_HL_SOURCE for marketd; this fails LOUD if that changes.
        raise HTTPException(
            status_code=503,
            detail="marketd misconfigured: HERMES_HL_SOURCE set on marketd "
                   "itself (self-proxy loop refused)")
    cfg = marketd_config()
    if not _fetch_on(cfg):
        _log_503(consumer, "candleSnapshot", "posture(fetch:false)")
        raise HTTPException(
            status_code=503,
            detail=f"marketd posture fetch:false — candleSnapshot(hist) would "
                   f"spend upstream weight")
    w = endpoint_weight("candleSnapshot")
    reservation = _cap_reserve(consumer, "candleSnapshot", w, cfg)
    if HL_LIMITER.available() < w and not _wait_for_tokens(w):
        _cap_refund(reservation)
        STATS.record(consumer, "candleSnapshot", w, "exhausted")
        _log_503(consumer, "candleSnapshot", "preflight")
        raise HTTPException(status_code=503,
                            detail="marketd rate budget preflight failed "
                                   "for candleSnapshot(hist)")
    with _UPSTREAM_SEM:
        bars = None
        # Preflight waited ONCE; internal acquire is instant (deploy
        # posture: HERMES_HL_RATE_MAX_WAIT_S=0 in this process). A token
        # stolen between available() and acquire() fails fast — retry the
        # cheap way (bounded, sub-second), never a second 30s park.
        for attempt in range(3):
            bars = hl_client._http_post("/info", payload, budget_wait=0.0)
            if isinstance(bars, list):
                break
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    if not isinstance(bars, list):
        # Real upstream-error path: bytes may have reached HL and been
        # metered, so HOLD the reservation (round-1 posture, t_4fe2bfa9).
        STATS.record(consumer, "candleSnapshot", w, "upstream_error")
        _log_503(consumer, "candleSnapshot", "upstream")
        raise HTTPException(status_code=503,
                            detail="upstream candleSnapshot(hist) failed")
    STATS.record(consumer, "candleSnapshot", w, "passthrough")
    req = payload.get("req") if isinstance(payload, dict) else None
    if write_through and isinstance(req, dict) and req.get("coin") \
            and req.get("interval"):
        _persist_confirmed(str(req["coin"]), str(req["interval"]), bars,
                           consumer)
    return bars


@app.post("/info")
async def info(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="body must be JSON")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="body must be an object")
    ptype = str(payload.get("type") or "")
    if ptype not in _ALLOWED_TYPES:
        raise HTTPException(status_code=400,
                            detail=f"type {ptype!r} not whitelisted "
                                   f"(allowed: {sorted(_ALLOWED_TYPES)})")
    consumer = _consumer_of(request)

    if ptype == "candleSnapshot":
        req = payload.get("req") or {}
        coin, interval = str(req.get("coin") or ""), str(req.get("interval") or "")
        start, end = req.get("startTime"), req.get("endTime")
        if not coin or interval not in candlestore.MS_PER_INTERVAL \
                or not isinstance(start, (int, float)) \
                or not isinstance(end, (int, float)) or end <= start:
            raise HTTPException(status_code=400,
                                detail="req needs coin, interval, "
                                       "startTime, endTime (end > start)")
        ms = candlestore.MS_PER_INTERVAL[interval]
        # ROUND-4 OPERATIONAL-GAP (storm generator): the store/window cache are
        # LATEST-N only (harvest + hl_client._CANDLE_WINDOWS). Backfill asks
        # HISTORICAL windows; serving it latest-N means the gap never fills
        # (plans=1162 deferred forever = the sustained saturated-storm source
        # measured 2026-11-30). Historical windows pass through to HL with the
        # EXACT payload — metered + waited like everything else, store
        # untouched (immutable bars; caching them is a later refinement).
        if end < int(time.time() * 1000) - 2 * ms:
            out = await run_in_threadpool(_historical_candles, payload, consumer)
            return JSONResponse(out, headers={"X-Marketd-Source": "passthrough"})
        count = max(1, int(round((end - start) / ms)))
        # Blocking path (requests + bucket waits) OFF the event loop: one
        # upstream fetch must never pin the loop for every other consumer.
        # fresh=True passthrough (W2): fast-exit read semantics — bypass the
        # window READ, still upgrade-only write-back. HL's own payload never
        # carries this key; it is a marketd-only extension.
        out = await run_in_threadpool(serve_candles, coin, interval, count,
                                      consumer, bool(payload.get("fresh")))
        return JSONResponse(out["bars"], headers={"X-Marketd-Source": out["source"]})

    ttl = (float(marketd_config()["snapshot_ttl_s"])
           if ptype in _SNAPSHOT_TYPES else float(marketd_config()["account_ttl_s"]))
    result = await run_in_threadpool(_cached_info_post, payload, consumer, ttl)
    return JSONResponse(result)


@app.get("/candles")
def candles(request: Request, coin: str = Query(...), interval: str = "5m",
            count: int = 100, fresh: int = 0) -> Dict[str, Any]:
    return serve_candles(coin, interval, count, _consumer_of(request),
                         fresh=bool(fresh))


@app.get("/candles_range")
def candles_range_route(request: Request, coin: str = Query(...),
                        interval: str = "5m",
                        t0: int = Query(...), t1: int = Query(...),
                        fill: int = 0, persist: int = 0) -> Dict[str, Any]:
    """Confirmed bars over an exact [t0, t1) window (epoch ms), zero weight.

    Backtest/replay surface: never opens the store file itself, never spends
    HL weight without ``fill=1``, reports holes explicitly. ``fill=1`` fills
    recoverable holes via METERED candleSnapshot windows (w20/call, bucket
    wait, consumer cap; capped by max_fill_chunks); only holes inside HL's
    retention tier are fillable — older slots come back in ``unrecoverable``.
    ``persist=1`` (with fill) also stores the fills, but only under the opt-in
    ``store_write`` writer posture (default false => 503); without it fills are
    returned only and the store's interior holes stay unhealed.
    """
    return candles_range(coin, interval, t0, t1, _consumer_of(request),
                         fill=bool(fill), persist=bool(persist))


@app.get("/healthz")
async def healthz() -> Dict[str, Any]:
    # async ON PURPOSE: event-loop routes stay responsive when the sync
    # threadpool is saturated by stalled upstreams (audit I4).
    cfg = marketd_config()
    sd = candlestore.store_dir()
    return {
        "ok": True,
        "fetch": _fetch_on(cfg),
        "writer_posture": candlestore.enabled(),
        "writer_ack_ok": not ((candlestore.enabled() or _store_write_on(cfg))
                              and not _writer_ack_ok(cfg)),
        # audit round-2 F10: write-through posture must be visible from /healthz
        # (rows-inserted counter lives in /stats store_writes).
        "store_write": _store_write_on(cfg),
        "store_write_acked": _store_write_allowed(cfg) if _store_write_on(cfg)
                             else None,
        "bucket_available": HL_LIMITER.available(),
        "upstream_max_inflight": UPSTREAM_MAX_INFLIGHT,
        "store_dir": sd,
        "store_present": bool(sd) and os.path.isfile(
            os.path.join(sd, candlestore.DB_NAME)),
    }


@app.get("/stats")
async def stats(window_s: float = 60.0) -> Dict[str, Any]:
    snap = STATS.snapshot(window_s=window_s)
    snap["consumer_caps"] = marketd_config().get("consumer_caps") or {}
    snap["reserved_weight_per_consumer"] = cap_reserve_snapshot(window_s)
    with hl_client._CANDLE_WINDOWS_LOCK:
        snap["candle_windows"] = len(hl_client._CANDLE_WINDOWS)
    with _CACHE_LOCK:
        snap["snapshot_cache"] = len(_SNAP_CACHE)
        snap["account_cache"] = len(_ACCT_CACHE)
    return snap


def main() -> None:
    import uvicorn
    # Ops visibility: module loggers ("marketd") have no handlers of their own,
    # and uvicorn's log config only covers uvicorn.* — without this our INFO
    # lines (boot, "[marketd] retention: …") are suppressed by lastResort at
    # WARNING. Verify with `docker logs marketd | grep retention`.
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s:%(name)s:%(message)s")
    # Round-4 correction: the P0-era "never block 30s" posture became the
    # P2 incident (fast-refusal starved scan reads on saturated days).
    # One knob: HERMES_HL_RATE_MAX_WAIT_S = the PREFLIGHT patience
    # (clamped [0,30] in _wait_for_tokens, hot-read). The INTERNAL
    # acquire patience is no longer env-driven on marketd's upstream
    # paths — call sites pass budget_wait=0.0 (round-4 BLOCKER: stacked
    # env parks put the worst-case hold past the seam timeout).
    os.environ.setdefault("HERMES_HL_RATE_MAX_WAIT_S", "30")
    port = int(os.environ.get("HERMES_MARKETD_PORT", "8300"))
    # LAN trust boundary is the llama-net attachment itself (same posture
    # as the llama-net LLM seats): bind all interfaces INSIDE that network.
    uvicorn.run("hermes_trader.marketd:app", host="0.0.0.0", port=port,
                reload=False)


if __name__ == "__main__":
    main()
