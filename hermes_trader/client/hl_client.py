"""Hyperliquid API client — HTTP + persistent Info() for REST.

Architecture:
1. Single Info() instance for meta/spot_meta (REST, not WS)
2. All candle/mids/account calls via direct HTTP POST
3. Optional websocket for future realtime features
4. Volume-based pre-filtering to stay under rate limits

Rate limit management:
- metaAndAssetCtxs (weight 20) returns ALL 230 perps with dayNtlVlm
- spotMetaAndAssetCtxs (weight 20) returns ALL 297 spot assets
- candleSnapshot per-coin costs weight 20 each
- Total capacity: 1,200 weight/minute
- Strategy: volume-filter to top N markets, then fetch candles only for those
- Rolling-window candle cache per (coin, interval): longest series stored,
  shorter counts served by slicing; per-interval TTLs (see _WINDOW_TTL_S)
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
import copy
import functools
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import requests

from hermes_trader.client.rate_limit import HL_LIMITER as _HL_LIMITER, endpoint_weight as _endpoint_weight
from hermes_trader.client import candlestore
from hermes_trader.models.types import Candle

if TYPE_CHECKING:
    from hyperliquid.info import Info
    from hermes_trader.client.ws_client import HyperliquidWebSocket

logger = logging.getLogger(__name__)

_READ_ONLY_CANDLE_LOCAL = threading.local()

# Thread-local state alone does not protect a decision from an already-running
# signal worker.  These process-wide depths make every scope a shared barrier;
# worker threads may inspect the flag but cannot inherit a private snapshot.
_DECISION_SCOPE_LOCK = threading.Lock()
_DECISION_READ_ONLY_DEPTH = 0
_DECISION_SNAPSHOT_DEPTH = 0
_DECISION_ACCOUNT_DEPTH = 0
# Side effects already in flight when a scope is requested make that scope
# fail closed.  Registering under the same lock closes the check/enter race;
# waiting for an in-flight request could otherwise deadlock a probe and worker.
_DECISION_INFLIGHT_HTTP = 0
_DECISION_INFLIGHT_MEMORY = 0


def _change_decision_scope_depth(kind: str, delta: int) -> None:
    global _DECISION_READ_ONLY_DEPTH, _DECISION_SNAPSHOT_DEPTH, _DECISION_ACCOUNT_DEPTH
    with _DECISION_SCOPE_LOCK:
        if kind not in ("read_only", "snapshot", "account"):
            raise ValueError(f"unknown decision scope: {kind}")
        current = {
            "read_only": _DECISION_READ_ONLY_DEPTH,
            "snapshot": _DECISION_SNAPSHOT_DEPTH,
            "account": _DECISION_ACCOUNT_DEPTH,
        }[kind]
        if delta > 0 and current:
            raise SnapshotOnlyMarketError(
                f"another thread already owns the {kind} decision barrier")
        if delta < 0 and current + delta < 0:
            raise RuntimeError(f"unbalanced {kind} decision scope exit")
        if delta > 0:
            if kind in ("read_only", "snapshot") and (
                    _DECISION_INFLIGHT_HTTP or _DECISION_INFLIGHT_MEMORY):
                raise SnapshotOnlyMarketError(
                    f"cannot enter {kind} decision scope while a live side effect is in flight")
            if kind == "account" and _DECISION_INFLIGHT_MEMORY:
                raise SnapshotOnlyMarketError(
                    "cannot enter account capture while a memory write is in flight")
        if kind == "read_only":
            _DECISION_READ_ONLY_DEPTH += delta
        elif kind == "snapshot":
            _DECISION_SNAPSHOT_DEPTH += delta
        else:
            _DECISION_ACCOUNT_DEPTH += delta


def _decision_scope_global_active(kind: str) -> bool:
    with _DECISION_SCOPE_LOCK:
        if kind == "read_only":
            return _DECISION_READ_ONLY_DEPTH > 0
        if kind == "snapshot":
            return _DECISION_SNAPSHOT_DEPTH > 0
        if kind == "account":
            return _DECISION_ACCOUNT_DEPTH > 0
    return False


def _decision_side_effect_active_unlocked(kind: str) -> bool:
    """Check scope state while ``_DECISION_SCOPE_LOCK`` is held."""
    local = _READ_ONLY_CANDLE_LOCAL
    read_only = bool(
        getattr(local, "value", False) or _DECISION_READ_ONLY_DEPTH > 0)
    snapshot = bool(
        getattr(local, "snapshot_capture", False) or _DECISION_SNAPSHOT_DEPTH > 0)
    account = bool(
        getattr(local, "account_capture", False) or _DECISION_ACCOUNT_DEPTH > 0)
    if kind == "http":
        return read_only or snapshot
    if kind == "memory":
        return read_only or snapshot or account
    raise ValueError(f"unknown decision side effect: {kind}")


def _begin_decision_side_effect(kind: str) -> None:
    """Atomically reject or register one live HTTP/memory operation."""
    global _DECISION_INFLIGHT_HTTP, _DECISION_INFLIGHT_MEMORY
    with _DECISION_SCOPE_LOCK:
        if _decision_side_effect_active_unlocked(kind):
            raise SnapshotOnlyMarketError(
                f"live {kind} side effect is forbidden in a decision scope")
        if kind == "http":
            _DECISION_INFLIGHT_HTTP += 1
        elif kind == "memory":
            _DECISION_INFLIGHT_MEMORY += 1
        else:
            raise ValueError(f"unknown decision side effect: {kind}")


def _end_decision_side_effect(kind: str) -> None:
    global _DECISION_INFLIGHT_HTTP, _DECISION_INFLIGHT_MEMORY
    with _DECISION_SCOPE_LOCK:
        if kind == "http":
            if _DECISION_INFLIGHT_HTTP <= 0:
                raise RuntimeError("unbalanced decision HTTP side-effect exit")
            _DECISION_INFLIGHT_HTTP -= 1
        elif kind == "memory":
            if _DECISION_INFLIGHT_MEMORY <= 0:
                raise RuntimeError("unbalanced decision memory side-effect exit")
            _DECISION_INFLIGHT_MEMORY -= 1
        else:
            raise ValueError(f"unknown decision side effect: {kind}")


def _decision_side_effect_operation(kind: str):
    """Decorate a live operation with the process-wide side-effect barrier."""
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            _begin_decision_side_effect(kind)
            try:
                return fn(*args, **kwargs)
            finally:
                _end_decision_side_effect(kind)
        return wrapped
    return decorate


class SnapshotOnlyMarketError(RuntimeError):
    """A nested decision requested a market value outside its snapshot."""

    def __init__(self, message: str):
        super().__init__(message)
        local = globals().get("_READ_ONLY_CANDLE_LOCAL")
        errors = getattr(local, "errors", None)
        if isinstance(errors, list):
            errors.append(str(self))


@contextmanager
def _read_only_candle_scope(*, decision_market=None, ledger_open=None,
                            account_state=None, snapshot=None):
    """Capture one decision-local market snapshot and forbid fresh reads.

    The snapshot includes the rolling candle windows and the market-regime,
    tape and funding caches.  The snapshot itself is thread-local and is never
    inherited by signal workers.  A process-wide depth barrier makes existing
    workers fail closed when they reach live fetch/write paths; signal workers
    are also deferred until after the authoritative runner decision.
    Ordinary callers never enter this scope and retain the legacy fetch/cache
    behavior.
    """
    previous = getattr(_READ_ONLY_CANDLE_LOCAL, "value", False)
    previous_snapshot = getattr(_READ_ONLY_CANDLE_LOCAL, "snapshot", None)
    previous_errors = getattr(_READ_ONLY_CANDLE_LOCAL, "errors", None)
    entered_global = False
    try:
        if not previous:
            if _decision_scope_global_active("read_only"):
                raise SnapshotOnlyMarketError(
                    "another thread already owns the decision read-only barrier")
            _change_decision_scope_depth("read_only", 1)
            entered_global = True
            if isinstance(snapshot, dict):
                # The outer decision captured this before the runner.  Reuse that
                # exact decision-local view instead of copying live caches again.
                _READ_ONLY_CANDLE_LOCAL.snapshot = copy.deepcopy(snapshot)
            else:
                with _decision_snapshot_capture_scope():
                    _READ_ONLY_CANDLE_LOCAL.snapshot = _capture_market_snapshot(
                        decision_market=decision_market, ledger_open=ledger_open,
                        account_state=account_state)
            _READ_ONLY_CANDLE_LOCAL.errors = []
        _READ_ONLY_CANDLE_LOCAL.value = True
        yield
    finally:
        _READ_ONLY_CANDLE_LOCAL.value = previous
        _READ_ONLY_CANDLE_LOCAL.snapshot = (
            previous_snapshot if previous else None)
        _READ_ONLY_CANDLE_LOCAL.errors = previous_errors if previous else None
        if entered_global:
            _change_decision_scope_depth("read_only", -1)


def _candle_read_only() -> bool:
    return bool(
        getattr(_READ_ONLY_CANDLE_LOCAL, "value", False)
        or _decision_scope_global_active("read_only"))


@contextmanager
def _decision_account_capture_scope():
    """Allow one pre-scope account handoff without universe cache writes.

    Account clearinghouse reads are captured before the market snapshot scope,
    but HIP-3 metadata must come from the existing persistent cache.  A missing
    or stale dex list is an honest probe error, never a fresh fetch/write.
    """
    previous = getattr(_READ_ONLY_CANDLE_LOCAL, "account_capture", False)
    entered_global = False
    try:
        if not previous:
            if _decision_scope_global_active("account"):
                raise SnapshotOnlyMarketError(
                    "another thread already owns the account capture barrier")
            _change_decision_scope_depth("account", 1)
            entered_global = True
        _READ_ONLY_CANDLE_LOCAL.account_capture = True
        yield
    finally:
        _READ_ONLY_CANDLE_LOCAL.account_capture = previous
        if entered_global:
            _change_decision_scope_depth("account", -1)


def _decision_account_capture_active() -> bool:
    return bool(
        getattr(_READ_ONLY_CANDLE_LOCAL, "account_capture", False)
        or _decision_scope_global_active("account"))


@contextmanager
def _decision_snapshot_capture_scope():
    """Suppress universe initialization writes while copying decision caches."""
    previous = getattr(_READ_ONLY_CANDLE_LOCAL, "snapshot_capture", False)
    entered_global = False
    try:
        if not previous:
            if _decision_scope_global_active("snapshot"):
                raise SnapshotOnlyMarketError(
                    "another thread already owns the snapshot capture barrier")
            _change_decision_scope_depth("snapshot", 1)
            entered_global = True
        _READ_ONLY_CANDLE_LOCAL.snapshot_capture = True
        yield
    finally:
        _READ_ONLY_CANDLE_LOCAL.snapshot_capture = previous
        if entered_global:
            _change_decision_scope_depth("snapshot", -1)


def _decision_snapshot_capture_active() -> bool:
    return bool(
        getattr(_READ_ONLY_CANDLE_LOCAL, "snapshot_capture", False)
        or _decision_scope_global_active("snapshot"))


def _snapshot_error() -> Optional[str]:
    """Return any snapshot violation swallowed by a legacy fail-open reader."""
    errors = getattr(_READ_ONLY_CANDLE_LOCAL, "errors", None) or []
    return "; ".join(str(item) for item in errors) if errors else None


def _capture_market_snapshot(*, decision_market=None, ledger_open=None,
                             account_state=None) -> Dict[str, Any]:
    """Copy existing caches without fetching or writing anything.

    Imports are local to avoid a module-import cycle.  The values are copied so
    a concurrent live reader cannot change the decision's inputs mid-probe.
    """
    from hermes_trader.agents import hyperfeed, market_regime

    with _CANDLE_WINDOWS_LOCK:
        windows = copy.deepcopy(_CANDLE_WINDOWS)
    if ledger_open is None:
        try:
            from hermes_trader import ledger
            state_admission_open = ledger.count_open_with_lane("state_admission")
            if state_admission_open < 0:
                raise ValueError("ledger occupancy is unreadable")
            ledger_snapshot = {"state_admission": state_admission_open}
        except Exception as exc:
            ledger_snapshot = {
                "error": f"{type(exc).__name__}: {exc}",
            }
    else:
        # The outer runner and the nested gate share this map.  In particular,
        # an empty map is intentional: a nested lane read must not silently
        # fall back to a second live ledger read.
        ledger_snapshot = copy.deepcopy(ledger_open)
    return {
        "captured_at": time.time(),
        "candle_windows": windows,
        "decision_market": copy.deepcopy(decision_market or {}),
        "account_state": copy.deepcopy(account_state),
        "regime_cache": copy.deepcopy(market_regime._regime_cache),
        "own_trend_shadow_cache": copy.deepcopy(
            market_regime._own_trend_shadow_cache),
        "tape_cache": copy.deepcopy(market_regime._tape_cache),
        "alt_basket_cache": copy.deepcopy(market_regime._alt_basket_cache),
        "alt_basket_regime_cache": copy.deepcopy(
            market_regime._alt_basket_regime_cache),
        "tape_hist_cache": copy.deepcopy(market_regime._tape_hist_cache),
        "coin_tape_cache": copy.deepcopy(market_regime._coin_tape_cache),
        "crypto_tickers_cache": copy.deepcopy(
            market_regime._crypto_tickers_cache),
        "funding_regime_cache": copy.deepcopy(hyperfeed._funding_regime_cache),
        "alt_basket_cache_provenance": copy.deepcopy(
            getattr(market_regime, "_alt_basket_cache_provenance", None)),
        "ledger_open_with_lane": ledger_snapshot,
    }


_OCCUPANCY_MISSING = object()


@contextmanager
def _decision_occupancy_scope(initial: Optional[Dict[str, Any]] = None):
    """Share one pre-decision lane map with the outer runner and nested gate.

    With an initial map the scope is frozen: later runner-side records cannot
    rewrite decision-time occupancy.  Without one, retain the legacy recording
    scope used by ordinary callers.
    """
    previous = getattr(_READ_ONLY_CANDLE_LOCAL, "occupancy", None)
    previous_frozen = getattr(_READ_ONLY_CANDLE_LOCAL, "occupancy_frozen", False)
    frozen = isinstance(initial, dict)
    values = copy.deepcopy(initial) if frozen else {}
    _READ_ONLY_CANDLE_LOCAL.occupancy = values
    _READ_ONLY_CANDLE_LOCAL.occupancy_frozen = frozen
    try:
        yield values
    finally:
        _READ_ONLY_CANDLE_LOCAL.occupancy = previous
        _READ_ONLY_CANDLE_LOCAL.occupancy_frozen = previous_frozen


def _decision_occupancy_value(tag: str) -> Any:
    values = getattr(_READ_ONLY_CANDLE_LOCAL, "occupancy", None)
    if not isinstance(values, dict):
        return _OCCUPANCY_MISSING
    return values.get(tag, _OCCUPANCY_MISSING)


def _record_decision_occupancy(tag: str, value: Any) -> None:
    values = getattr(_READ_ONLY_CANDLE_LOCAL, "occupancy", None)
    if (isinstance(values, dict)
            and not getattr(_READ_ONLY_CANDLE_LOCAL, "occupancy_frozen", False)):
        values[tag] = value


def _snapshot_cache_value(name: str) -> Any:
    """Return one captured cache value, or fail closed outside a snapshot."""
    snapshot = getattr(_READ_ONLY_CANDLE_LOCAL, "snapshot", None)
    if (not _candle_read_only() or not isinstance(snapshot, dict)
            or name not in snapshot):
        raise SnapshotOnlyMarketError(f"{name} snapshot is not active")
    return snapshot[name]


def _snapshot_cached(
        name: str, ttl: float, label: str, key: Optional[str] = None) -> Any:
    """Read a fresh cached pair from the decision snapshot only.

    Values are captured once for the decision, while freshness is revalidated
    at each nested read.  A value that becomes stale during the probe is an
    explicit error rather than a reason to fetch or write a cache.
    """
    snapshot = getattr(_READ_ONLY_CANDLE_LOCAL, "snapshot", None)
    raw = _snapshot_cache_value(name)
    if key is not None:
        if not isinstance(raw, dict):
            raise SnapshotOnlyMarketError(f"{label} snapshot is not an object")
        raw = raw.get(key)
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise SnapshotOnlyMarketError(f"{label} snapshot is missing")
    value, fetched_at = raw
    try:
        age = time.time() - float(fetched_at)
        ttl_value = float(ttl)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise SnapshotOnlyMarketError(f"{label} snapshot timestamp is invalid") from exc
    if (value is None or not math.isfinite(age) or age < 0
            or not math.isfinite(ttl_value) or ttl_value <= 0
            or age >= ttl_value):
        raise SnapshotOnlyMarketError(f"{label} snapshot is missing or stale")
    return value


def _snapshot_cached_optional(
        name: str, ttl: float, label: str, key: Optional[str] = None) -> Any:
    """Return a fresh cached value or None without recording a snapshot error.

    This is for annotation-only inputs whose legacy contract is fail-open.  It
    deliberately does not call ``SnapshotOnlyMarketError``: a missing optional
    annotation must not turn an otherwise complete nested verdict into an
    observational error.
    """
    snapshot = getattr(_READ_ONLY_CANDLE_LOCAL, "snapshot", None)
    if (not _candle_read_only() or not isinstance(snapshot, dict)
            or name not in snapshot):
        return None
    raw = snapshot[name]
    if key is not None:
        if not isinstance(raw, dict):
            return None
        raw = raw.get(key)
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        return None
    value, fetched_at = raw
    try:
        age = time.time() - float(fetched_at)
        ttl_value = float(ttl)
    except (TypeError, ValueError, OverflowError):
        return None
    if (value is None or not math.isfinite(age) or age < 0
            or not math.isfinite(ttl_value) or ttl_value <= 0
            or age >= ttl_value):
        return None
    return value


def _snapshot_candles(coin: str, interval: str, count: int) -> List[Candle]:
    """Return fresh cached bars, never issuing candleSnapshot HTTP."""
    windows = _snapshot_cache_value("candle_windows")
    if not isinstance(windows, dict):
        raise SnapshotOnlyMarketError("candle window snapshot is not an object")
    hit = windows.get(f"{coin}|{interval}")
    if not isinstance(hit, (tuple, list)) or len(hit) != 2:
        raise SnapshotOnlyMarketError(
            f"candle snapshot {coin}|{interval} is missing")
    # Candle windows use (fetched_at, bars), unlike the regime/tape caches,
    # which use (value, fetched_at).
    fetched_at, bars = hit
    snapshot = getattr(_READ_ONLY_CANDLE_LOCAL, "snapshot", {})
    try:
        age = time.time() - float(fetched_at)
        ttl = float(_window_ttl(interval))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise SnapshotOnlyMarketError(
            f"candle snapshot {coin}|{interval} timestamp is invalid") from exc
    if (not isinstance(bars, (list, tuple)) or not bars
            or not math.isfinite(age) or age < 0
            or not math.isfinite(ttl) or ttl <= 0 or age >= ttl):
        raise SnapshotOnlyMarketError(
            f"candle snapshot {coin}|{interval} is missing or stale")
    if not isinstance(bars, (list, tuple)) or not bars or len(bars) < count:
        raise SnapshotOnlyMarketError(
            f"candle snapshot {coin}|{interval} is incomplete")
    return list(bars[-count:])

HL_API = "https://api.hyperliquid.xyz"
_MS_PER_CANDLE: Dict[str, int] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

# ── Singleton Info client ─────────────────────────────────────────────
# We create Info() ONCE with pre-fetched meta (HTTP, fast, no WS blocking).

_info_instance: "Info | None" = None
_info_lock = threading.Lock()


@_decision_side_effect_operation("http")
def _fetch_meta_sync() -> tuple:
    """Fetch meta and spot_meta via HTTP (fast, no WS needed)."""
    if (_candle_read_only() or _decision_snapshot_capture_active()
            or _decision_account_capture_active()):
        raise SnapshotOnlyMarketError("live metadata fetch is forbidden in a decision snapshot scope")
    try:
        perp = requests.post(f"{HL_API}/info", json={"type": "meta"}, timeout=10)
        perp.raise_for_status()
        perp_meta = perp.json()

        spot = requests.post(f"{HL_API}/info", json={"type": "spotMeta"}, timeout=10)
        spot.raise_for_status()
        spot_meta = spot.json()
        return perp_meta, spot_meta
    except Exception as e:
        logger.error(f"[hl] Meta fetch failed: {e}")
        return {}, {}


def init_info() -> None:
    """Initialize the shared Info client.

    Fast path: fetches meta via HTTP then creates Info with skip_ws=True.
    """
    global _info_instance

    with _info_lock:
        if _info_instance is not None:
            return

        logger.info("[hl] Initializing Info client...")
        perp_meta, spot_meta = _fetch_meta_sync()

        try:
            from hyperliquid.info import Info
            # skip_ws=True prevents blocking WS connect + meta fetch
            # We already have meta from HTTP above
            _info_instance = Info(skip_ws=True, meta=perp_meta, spot_meta=spot_meta)
            logger.info("[hl] Info client initialized (HTTP-only)")
        except Exception as e:
            logger.warning(f"[hl] Failed to create Info: {e}")
            _info_instance = None


# ── HTTP helpers ──────────────────────────────────────────────────────

# Shared connection pool. Every _http_post reuses keep-alive connections
# instead of opening a fresh TCP+TLS handshake per call (~50-200ms each).
# At 60 markets × 2 candle fetches + 8 dex queries per scan, that handshake
# tax dominated. requests.Session is thread-safe for concurrent .post()
# when the adapter pool is sized for our fan-out (8 dex queries + headroom).
_session: "requests.Session | None" = None
_session_no_retry: "requests.Session | None" = None
_session_lock = threading.Lock()


def _get_session() -> "requests.Session":
    global _session
    if _session is None:
        with _session_lock:
            if _session is None:
                s = requests.Session()
                adapter = requests.adapters.HTTPAdapter(
                    pool_connections=16,
                    pool_maxsize=32,
                    max_retries=requests.adapters.Retry(
                        total=2, backoff_factor=0.3,
                        status_forcelist=[502, 503, 504],
                        allowed_methods=["POST"],
                    ),
                )
                s.mount("https://", adapter)
                # The marketd seam rides http:// (2026-11-30): without this
                # mount the seam fell to urllib3's DEFAULT adapter (10-conn
                # pool, "Connection pool is full, discarding connection:
                # marketd"). Sized pools here, but max_retries=0 ON PURPOSE:
                # status_forcelist=[503] retries belong to direct HL traffic;
                # marketd exhaustion 503s are the seam's own 3-retry loop's
                # business — urllib3-level retries would triple marketd hits.
                s.mount("http://", requests.adapters.HTTPAdapter(
                    pool_connections=16,
                    pool_maxsize=32,
                    max_retries=0,
                ))
                _session = s
    return _session


def _get_session_no_retry() -> "requests.Session":
    """Keep-alive pool for callers that own the complete retry ladder."""
    global _session_no_retry
    if _session_no_retry is None:
        with _session_lock:
            if _session_no_retry is None:
                s = requests.Session()
                s.mount("https://", requests.adapters.HTTPAdapter(
                    pool_connections=16, pool_maxsize=32, max_retries=0))
                s.mount("http://", requests.adapters.HTTPAdapter(
                    pool_connections=16, pool_maxsize=32, max_retries=0))
                _session_no_retry = s
    return _session_no_retry


class RateBudgetExhausted(Exception):
    """Local bucket refusal, distinct from an HTTP upstream failure."""


@_decision_side_effect_operation("http")
def _http_post(path: str, payload: Dict[str, Any], timeout: int = 5,
               budget_wait: float | None = None,
               retry_transport: bool = True,
               raise_on_budget: bool = False) -> Any:
    """Direct HTTP POST over the shared keep-alive connection pool.

    Acquires a rate-limit token first (HL: ~1200 weight/min). On budget
    exhaustion, returns None so the caller's existing retry/backoff handles it
    rather than firing into a 429. ``raise_on_budget=True`` instead raises
    ``RateBudgetExhausted`` so a caller can refund a zero-egress reservation;
    ``retry_transport=False`` disables hidden urllib3 retries for a caller-owned
    ladder. Both options default to the legacy behavior.

    W2 consumer seam (docs/MARKETD.md §4): with HERMES_HL_SOURCE=proxy,
    /info calls route through marketd — the fleet's single HL relationship.
    Default (direct) leaves this function byte-identical to its pre-seam form.
    """
    if _candle_read_only() or _decision_snapshot_capture_active():
        raise SnapshotOnlyMarketError("live HTTP is forbidden in a decision snapshot scope")
    if path == "/info" and _hl_source() == "proxy":
        handled, result = _proxy_info_post(payload)
        if handled:
            return result
        # not handled => marketd unreachable => fall through to legacy path
    weight = _endpoint_weight(payload.get("type"))
    if budget_wait is None:
        max_wait = float(os.environ.get("HERMES_HL_RATE_MAX_WAIT_S", "30"))
    else:
        max_wait = float(budget_wait)
    if not _HL_LIMITER.acquire(weight, max_wait=max_wait):
        if raise_on_budget:
            raise RateBudgetExhausted(
                f"rate budget exhausted for {payload.get('type') or 'unknown'}")
        logger.warning(
            f"[hl] rate budget exhausted for {payload.get('type') or 'unknown'} "
            f"(weight={weight}, waited {max_wait:g}s) — skipping request this retry"
        )
        return None
    try:
        session = _get_session() if retry_transport else _get_session_no_retry()
        resp = session.post(f"{HL_API}{path}", json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error(f"[hl] HTTP POST {path} failed: {e}")
        return None


# ── W2 consumer seam: fleet proxy source (docs/MARKETD.md, t_4745c540) ──
# HERMES_HL_SOURCE=direct|proxy (per-process env, read per call),
# HERMES_MARKETD_URL (e.g. http://marketd:8300), HERMES_MARKETD_TIMEOUT_S=45.
# Contract:
#   * ONLY /info is ever proxied; signing and /exchange live in
#     client/exchange.py and never touch this path.
#   * transport failure (refused/timeout/down) => fall back to the legacy
#     direct path: the live decision loop NEVER gains a hard dependency on
#     marketd (P2 rollback posture).
#   * proxy 503 => answer None exactly like local budget exhaustion; NO
#     direct fallback — marketd just metered the shared per-IP budget dry,
#     firing at HL directly is the 429 this meter exists to prevent.
#   * proxy 4xx => None (contract bug; retrying at HL would double-spend).
#   * the local bucket is NOT consumed for proxy-served calls (marketd's
#     bucket meters them); it IS consumed on the fallback path.

def _hl_source() -> str:
    return (os.environ.get("HERMES_HL_SOURCE") or "direct").strip().lower()


_CONSUMER_OK_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


_LOG503_STATE: Dict[str, Dict[str, float]] = {}


def _log_503_capped(ptype: str) -> None:
    """Consumer-side mirror of marketd's _log_503 (owner-spotted spam,
    2026-11-30): a 503 storm is per-call, per-thread — at scan scale that
    is thousands of INFO lines/hour while the bucket is dry. One line per
    60s carrying the suppressed count keeps the signal greppable."""
    now = time.time()
    # per-ptype slot (round-4 minor): one global slot hid WHICH endpoint
    # was storming when several ptypes 503 concurrently.
    st = _LOG503_STATE.setdefault(ptype, {"at": 0.0, "suppressed": 0})
    if now - st["at"] >= 60.0:
        extra = (f" (+{st['suppressed']} suppressed since last line)"
                 if st["suppressed"] else "")
        logger.info(f"[hl] marketd budget/upstream 503 for {ptype} — "
                    f"treated as local exhaustion (no direct fallback){extra}")
        st.update(at=now, suppressed=0)
    else:
        st["suppressed"] += 1


def _consumer_name() -> str:
    """audit-3: X-Consumer must survive operator error. A value with
    newline/control chars makes requests raise InvalidHeader BEFORE the
    socket (no wire injection) but that exception reads like 'marketd
    unreachable' and silently bypasses the fleet meter (direct fallback).
    Validate instead: invalid -> attribute as 'main' + loud ERROR."""
    raw = os.environ.get("HERMES_MARKETD_CONSUMER") or "main"
    if _CONSUMER_OK_RE.fullmatch(raw):
        return raw
    logger.error("[hl] HERMES_MARKETD_CONSUMER=%r invalid "
                 "(allowed: alnum . _ -, max 64) — attributing as 'main'",
                 raw[:40])
    return "main"


_READ_ERR = {"n": 0, "last": None, "at": 0.0}

# Failure latch (audit round-2 I8/F4): decision_voice calls fetch_confirmed_series
# PER COIN (179-coin scan baseline) and chase_shadow twice per short eval. With
# no breaker every call independently waited the full timeout before falling
# back — at the old 10s default a marketd hang cost ~30 min of scan wall
# (~1790s). After N consecutive failures, skip the HTTP attempt for K seconds
# and read the store directly; the first success resets the latch. Thresholds
# are env-overridable so a pin can drive them.
_READ_LATCH = {"fails": 0, "until": 0.0}


def _read_fail_threshold() -> int:
    try:
        return max(1, int(os.environ.get("HERMES_MARKETD_READ_FAILS", "3")))
    except (TypeError, ValueError, OverflowError):
        return 3


def _read_skip_s() -> float:
    try:
        v = float(os.environ.get("HERMES_MARKETD_READ_SKIP_S", "120"))
    except (TypeError, ValueError):
        v = 120.0
    # Round-3: SKIP_S=inf would permanently skip the marketd attempt; a typo
    # must never disarm the lever forever.
    return v if (math.isfinite(v) and v > 0) else 120.0


def _marketd_reads_on() -> bool:
    """STRICT lever parse: only an explicit truthy value routes series reads
    through marketd. Unset/typo => legacy direct store read (shipped inert)."""
    raw = os.environ.get("HERMES_MARKETD_READS")
    return str(raw).strip().lower() in ("1", "true", "on", "yes") if raw else False


def _direct_series(coin: str, interval: str,
                   count: Optional[int] = None) -> List[Dict[str, Any]]:
    """Legacy posture: open the managed store file directly (in-process).

    When ``count`` is supplied, bound the store query to the latest N
    confirmed rows. The unbounded legacy form remains for compatibility with
    direct private callers, but every ``fetch_confirmed_series`` path passes
    count.
    """
    if _candle_read_only():
        raise SnapshotOnlyMarketError(
            f"confirmed-series snapshot {coin}|{interval} is unavailable")
    try:
        if count is None:
            return candlestore.series(coin, interval) or []
        n = int(count)
        if n <= 0:
            return []
        t1 = int(time.time() * 1000)
        rows = candlestore.series(coin, interval, t1_ms=t1, limit=n) or []
        return rows[-n:]
    except Exception as e:  # fail-open, same contract as harvest
        logger.warning("[hl] direct series read failed for %s %s "
                       "(fail-open, no field): %s",
                       coin, interval, e)
        return []


@_decision_side_effect_operation("http")
def fetch_confirmed_series(coin: str, interval: str,
                           count: int = 160) -> List[Dict[str, Any]]:
    """Confirmed 1h/other series for annotation consumers — marketd-first.

    The two direct-store readers (decision_voice ext_position_fields,
    chase_shadow coin/btc features) must stop opening candlestore/candles.db
    once marketd owns the store. Under HERMES_MARKETD_READS this asks marketd's
    ZERO-WEIGHT ``GET /candles_range`` for the last <=count confirmed bars.

    Fail-open by contract: any marketd fault (transport, 5xx, malformed 200
    payload) falls back to the direct store read with a capped WARNING — a
    marketd hiccup must never blank a decision field or a shadow annotation,
    and a malformed payload must never raise out of this helper. After
    HERMES_MARKETD_READ_FAILS consecutive failures (default 3) the HTTP attempt
    is SKIPPED for HERMES_MARKETD_READ_SKIP_S (default 120s) and the store is
    read directly, so a scan cannot stall on per-call timeouts (default 4s).
    The forming candle is dropped on both paths (the store never holds it).
    Returns ascending dicts ``{t,o,h,l,c,v}``.
    """
    if _candle_read_only():
        raise SnapshotOnlyMarketError(
            f"confirmed-series snapshot {coin}|{interval} is unavailable")
    if count is not None:
        try:
            if int(count) <= 0:
                return []
        except (TypeError, ValueError, OverflowError):
            return []
    if not _marketd_reads_on():
        return _direct_series(coin, interval, count)
    url = (os.environ.get("HERMES_MARKETD_URL") or "").rstrip("/")
    if not url:
        return _direct_series(coin, interval, count)
    # Circuit breaker: after N consecutive failures skip the HTTP attempt for
    # K seconds (no per-call timeout stall). A scan must never lose minutes to
    # a hung marketd per coin (audit round-2 I8/F4).
    if time.time() < _READ_LATCH["until"]:
        return _direct_series(coin, interval, count)
    ms = _MS_PER_CANDLE.get(interval, 300_000)
    t1 = int(time.time() * 1000)
    t0 = t1 - ms * int(count)
    try:
        resp = _get_session().get(
            f"{url}/candles_range",
            params={"coin": coin, "interval": interval,
                    "t0": t0, "t1": t1},
            headers={"X-Consumer": _consumer_name()},
            timeout=float(os.environ.get("HERMES_MARKETD_READ_TIMEOUT_S", "4")))
        if resp.status_code != 200:
            raise RuntimeError(f"marketd {resp.status_code}")
        bars = resp.json().get("bars") or []
        # confirmed-only on the marketd path: drop the forming candle. The
        # comprehension sits INSIDE the try (audit round-2 F5): a 200 body with
        # malformed bars must fail open, never raise out of this helper.
        confirmed = [b for b in bars if int(b["t"]) + ms <= t1]
        confirmed = confirmed[-int(count):]
        _READ_LATCH["fails"] = 0
        _READ_LATCH["until"] = 0.0
        return confirmed
    except Exception as e:  # fail-open: direct store read (legacy posture)
        now = time.time()
        _READ_ERR["n"] += 1
        if _READ_ERR["last"] != str(e) or now - _READ_ERR["at"] > 60.0:
            logger.warning("[hl] marketd series read failed (%s) for %s %s — "
                           "direct store fallback (%d in window)",
                           e, coin, interval, _READ_ERR["n"])
            _READ_ERR["last"] = str(e)
            _READ_ERR["at"] = now
            _READ_ERR["n"] = 0
        threshold = _read_fail_threshold()
        _READ_LATCH["fails"] += 1
        if _READ_LATCH["fails"] >= threshold:
            skip = _read_skip_s()
            _READ_LATCH["fails"] = 0
            _READ_LATCH["until"] = now + skip
            logger.warning("[hl] marketd series reads failed %d in a row — "
                           "skipping HTTP attempts for %.0fs (direct store)",
                           threshold, skip)
        return _direct_series(coin, interval, count)


@_decision_side_effect_operation("http")
def _proxy_info_post(payload: Dict[str, Any]) -> tuple:
    """Returns (handled, result). handled=False => caller falls back direct."""
    url = (os.environ.get("HERMES_MARKETD_URL") or "").rstrip("/")
    ptype = payload.get("type") or "unknown"
    if not url:
        logger.warning("[hl] HERMES_HL_SOURCE=proxy but HERMES_MARKETD_URL "
                       "unset — direct fallback (staged config error)")
        return False, None
    ptimeout = float(os.environ.get("HERMES_MARKETD_TIMEOUT_S", "45"))
    try:
        resp = _get_session().post(f"{url}/info", json=payload,
                                   headers={"X-Consumer": _consumer_name()},
                                   timeout=ptimeout)
    except Exception as e:
        logger.warning(f"[hl] marketd unreachable ({e}) — direct fallback "
                       f"for {ptype}")
        return False, None
    if resp.status_code == 503:
        _log_503_capped(ptype)
        return True, None
    try:
        resp.raise_for_status()
        return True, resp.json()
    except Exception as e:
        logger.error(f"[hl] marketd contract error for {ptype}: {e} — "
                     "dropping this retry (no direct retry)")
        return True, None


# ── Public API ────────────────────────────────────────────────────────

def get_info() -> "Info | None":
    """Get the shared Info client instance."""
    global _info_instance
    if _info_instance is None:
        init_info()
    return _info_instance


def resolve_user_address() -> str:
    """Master address if set, else wallet address, else empty string."""
    return os.environ.get("HYPERLIQUID_MASTER_ADDRESS") or os.environ.get("HYPERLIQUID_WALLET_ADDRESS", "")


# Rolling-window candle cache. The old exact-count TTL cache (key
# coin|interval|count) collapsed same-call duplicates but NOT the cross-consumer
# fan-out: because candleSnapshot costs a FLAT weight 20 regardless of bar count
# (rate_limit.py), one candidate coin paid ~4 separate weight-20 fetches for the
# SAME 5m series (×50 chronos/tirex, ×60 rvol, ×100 scan/timesfm, ×290 coin-tape)
# plus 2× for 4h and 2× for 1d — ~9-10 fetches for ~4 distinct series, and that
# duplication is what saturates the 1200 weight/min bucket mid-scan.
#
# The window store keys on (coin, interval) ONLY: it keeps the LONGEST series
# fetched for that pair and serves any count <= stored length by slicing the
# tail (a slice read never extends the TTL — freshness is always measured from
# the original fetch). A refetch on expiry re-fetches max(requested, stored)
# bars at the SAME weight-20 cost, keeping the long window warm for the tape/
# model consumers. Write-back only UPGRADES: a fresh short fetch (fast-exit's
# 1m×3) never shrinks a still-fresh longer window.
#
# Per-interval freshness budgets (the old uniform 90s both wasted freshness on
# 5m tip-readers and starved the slow intervals): a 5m window is refetchable
# after 30s — fresher than the scan already tolerated under the old 90s — while
# 1h/4h/1d bars change once per period, so they cache for minutes. HERMES_CANDLE_
# CACHE_TTL_S, when set, forces a UNIFORM TTL across all intervals (0 disables
# caching entirely) — same kill-switch semantics as the old env var.
_CANDLE_WINDOWS: Dict[str, tuple] = {}
_CANDLE_WINDOWS_LOCK = threading.Lock()
_WINDOW_TTL_S: Dict[str, float] = {
    "1m": 15.0,
    "5m": 30.0,
    "15m": 300.0,
    "1h": 600.0,
    "4h": 1800.0,
    "1d": 1800.0,
}
_WINDOW_TTL_DEFAULT_S = 90.0
_MAX_STORED_BARS = 500  # cap the upgrade ratchet so one odd request can't bloat the window
_CANDLE_TTL_OVERRIDE_S: Optional[float] = (
    float(os.environ["HERMES_CANDLE_CACHE_TTL_S"])
    if os.environ.get("HERMES_CANDLE_CACHE_TTL_S") is not None else None
)


def _window_ttl(interval: str) -> float:
    if _CANDLE_TTL_OVERRIDE_S is not None:
        return _CANDLE_TTL_OVERRIDE_S
    return _WINDOW_TTL_S.get(interval, _WINDOW_TTL_DEFAULT_S)


def fetch_hl_candles(
    coin: str,
    interval: str = "5m",
    count: int = 100,
    fresh: bool = False,
    budget_wait: float | None = None,
) -> List[Candle]:
    """Fetch candles via HTTP (rolling-window cached per coin+interval).

    Serves `count` bars from the stored window when it is fresh and long
    enough; otherwise fetches max(count, stored length) bars — flat weight 20
    either way — and stores the longer series.

    `fresh=True` bypasses the READ-side window (still writes back, upgrade-only),
    so the caller gets the current candle snapshot rather than a sub-TTL cached
    one. The fast-exit pass uses this so a spike in the still-forming last
    candle is seen on the next tick instead of waiting out the window TTL.
    """
    window_key = f"{coin}|{interval}"
    ttl = _window_ttl(interval)
    if _decision_snapshot_capture_active():
        raise SnapshotOnlyMarketError("live candle fetch is forbidden in a decision snapshot scope")
    if _candle_read_only():
        # A nested runner-rejected accrual may consume only the decision-time
        # snapshot.  In particular, `fresh=True` must not bypass that boundary.
        return _snapshot_candles(coin, interval, count)
    fetch_count = count

    if ttl > 0:
        with _CANDLE_WINDOWS_LOCK:
            hit = _CANDLE_WINDOWS.get(window_key)
        if hit:
            fetched_at, bars = hit
            if not fresh and (time.time() - fetched_at) < ttl and len(bars) >= count:
                return bars[-count:]
            # Stale (or too short): the refetch is the same weight-20 price, so
            # keep the stored length warm instead of downgrading it. (The
            # caller's own count is always honored — the cap guards what we
            # STORE, never what a caller asked for.)
            fetch_count = max(count, len(bars))

    ms = _MS_PER_CANDLE.get(interval, 300_000)
    end_time = int(time.time() * 1000)
    start_time = end_time - ms * fetch_count

    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": coin,
            "interval": interval,
            "startTime": start_time,
            "endTime": end_time,
        }
    }
    # A non-list result means a transient failure (429 / timeout), NOT "no
    # candles" — HL returns an empty LIST for a coin with no history. Those are
    # indistinguishable downstream: research treated a 429-blanked fetch as
    # "insufficient history" and emitted stop/tp = 0.0 (which the whale override
    # could then force-execute stopless). So retry a transient failure a few
    # times with backoff before giving up; a genuine empty list returns at once.
    # byte-identical default path (round-2 parity doctrine): the kwarg is
    # ONLY added when a caller opted in (marketd passes 0.0) — every legacy
    # _http_post stand-in keeps its exact signature contract.
    _bw: Dict[str, Any] = {} if budget_wait is None else {"budget_wait": budget_wait}
    raw = _http_post("/info", payload, **_bw)
    attempts = 0
    while not isinstance(raw, list) and attempts < 3:
        attempts += 1
        time.sleep(0.3 * attempts)
        raw = _http_post("/info", payload, **_bw)
    if not isinstance(raw, list):
        # Persisted across retries. Do NOT cache failures/empties — caching a bad
        # read would blank the coin for the whole TTL. Let the next call retry.
        # A non-list AFTER we already retried means a real transient-failure data
        # gap (429/timeout), NOT "no history" — warn so it isn't silently read as
        # "no signal" downstream. (attempts==0 path can't reach here: the first
        # raw was already non-list, so attempts is always >=1 when we land here.)
        logger.warning(
            f"[candles] {coin} {interval}: fetch failed across {attempts} retries "
            f"(transient 429/timeout) — returning EMPTY; this coin reads as "
            f"'no signal' this scan (silent data gap)")
        return []

    candles = [
        Candle(
            t=c["t"], o=float(c["o"]), h=float(c["h"]),
            l=float(c["l"]), c=float(c["c"]), v=float(c.get("v", "0")),
        )
        for c in raw
    ]
    if ttl > 0 and candles and not _candle_read_only():
        # Write-back UPGRADES the window only: replace when there is no entry,
        # the entry is stale, or the new series is at least as long. A fresh
        # short fetch (fast-exit's 1m×3) must never shrink a still-fresh longer
        # window that other consumers slice from. The stored series is capped
        # at _MAX_STORED_BARS (tail kept) so one pathological request can't
        # bloat the window; a caller asking for more still GETS more, it just
        # isn't cached long.
        now = time.time()
        stored = candles[-_MAX_STORED_BARS:]
        if _candle_read_only() or _decision_snapshot_capture_active():
            raise SnapshotOnlyMarketError("candle window write is forbidden in a decision snapshot scope")
        with _CANDLE_WINDOWS_LOCK:
            prev = _CANDLE_WINDOWS.get(window_key)
            if (prev is None
                    or (now - prev[0]) >= ttl
                    or len(stored) >= len(prev[1])):
                _CANDLE_WINDOWS[window_key] = (now, stored)
    # Persistent candle cache (t_18e7517a): persist confirmed bars from every
    # successful fetch — ZERO extra rate weight, decision path untouched
    # (harvest never raises and never alters the returned list; posture-gated,
    # master-off short-circuits before touching the store).
    if not _candle_read_only() and not _decision_snapshot_capture_active():
        candlestore.harvest(coin, interval, candles)
    # The fetch may have been longer than requested (window kept warm) — hand
    # the caller exactly the last `count` bars it asked for.
    return candles[-count:] if len(candles) > count else candles


_ACCOUNT_NUMBER_RE = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_ACCOUNT_MISSING = object()


def _strict_account_number(raw: Any, *, nonnegative: bool = False) -> Optional[float]:
    """Parse a producer number without bool/null/underflow/overflow laundering."""
    if raw is None or isinstance(raw, bool) or isinstance(
            raw, (dict, list, tuple, set, bytes, bytearray)):
        return None
    try:
        if isinstance(raw, str):
            if not raw or not raw.isascii() or not _ACCOUNT_NUMBER_RE.fullmatch(raw):
                return None
            decimal_value = Decimal(raw)
        elif isinstance(raw, int):
            decimal_value = Decimal(raw)
        elif isinstance(raw, float):
            if not math.isfinite(raw):
                return None
            decimal_value = Decimal(str(raw))
        elif isinstance(raw, Decimal):
            decimal_value = raw
        else:
            return None
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        return None
    if not decimal_value.is_finite():
        return None
    if nonnegative and decimal_value < 0:
        return None
    try:
        value = float(decimal_value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    # An exact zero is valid; a nonzero decimal that becomes 0.0 is underflow.
    if value == 0.0 and decimal_value != 0:
        return None
    return value


def _validated_asset_positions(state_resp: Any, *, require_coin: bool = True) -> Optional[list]:
    """Return ``(row, szi, unrealized_pnl)`` tuples after full validation.

    Missing and null ``assetPositions`` are malformed reads, unlike an explicit
    empty list.  The parsed numeric values are returned so aggregation never
    has to coerce an already-bad raw row a second time.
    """
    if not isinstance(state_resp, dict):
        return None
    positions = state_resp.get("assetPositions", _ACCOUNT_MISSING)
    if positions is _ACCOUNT_MISSING or positions is None or not isinstance(positions, list):
        return None
    validated = []
    for row in positions:
        if not isinstance(row, dict):
            return None
        pos = row.get("position", _ACCOUNT_MISSING)
        if not isinstance(pos, dict) or "szi" not in pos:
            return None
        szi = _strict_account_number(pos["szi"])
        if szi is None:
            return None
        coin = pos.get("coin", _ACCOUNT_MISSING)
        if require_coin:
            if not isinstance(coin, str) or not coin:
                return None
        elif coin is not _ACCOUNT_MISSING and (not isinstance(coin, str) or not coin):
            return None
        # Missing optional values retain the legacy aggregation default.  A
        # present null/empty/malformed value is never converted with `or 0`.
        for key in ("entryPx", "unrealizedPnl"):
            if key not in pos:
                continue
            value = _strict_account_number(
                pos[key], nonnegative=(key == "entryPx"))
            if value is None:
                return None
        unrealized_pnl = 0.0
        if "unrealizedPnl" in pos:
            unrealized_pnl = _strict_account_number(pos["unrealizedPnl"])
            if unrealized_pnl is None:
                return None
        validated.append((row, szi, unrealized_pnl))
    return validated


def _parse_dex_clearinghouse_state(state_resp: Any) -> Optional[Dict[str, float]]:
    """Return validated dex margin fields, or None for malformed state data."""
    if not isinstance(state_resp, dict):
        return None
    ms = state_resp.get("marginSummary")
    if not isinstance(ms, dict) or not ms:
        return None

    values: Dict[str, float] = {}
    for key in ("accountValue", "totalNtlPos", "totalMarginUsed"):
        if key not in ms:
            return None
        value = _strict_account_number(ms[key], nonnegative=True)
        if value is None:
            return None
        values[key] = value

    # In particular, None is a failed read, not a valid flat account.
    if _validated_asset_positions(state_resp) is None:
        return None
    return values


def fetch_account_state(user: str, include_hip3: bool = False,
                        prefailed_dexes: Optional[set[str]] = None) -> Dict[str, Any]:
    """Fetch perp + spot account state, optionally aggregating HIP-3 dexes.

    When `include_hip3=True`, queries each HIP-3 perpDex's clearinghouse
    (one POST per dex), sums equity + total_ntl, concatenates asset_positions
    (HIP-3 coins normalized to `<dex>:<coin>`), and returns `dex_equity` +
    `queried_dexes` (the dexes that actually responded — used by the DSL
    rehydrator to avoid dropping trackers when a dex query times out).
    `prefailed_dexes` are already-known failures: skip their requests and keep
    them in `failed_dexes` instead of starting another marketd retry ladder.

    `available` stays main-dex only because HIP-3 free margin only backs
    trades on its own dex; the executor sizes against this for main trades.
    `main_fetch_failed` describes perp/spot failure; `fetch_failed` also
    includes any failed HIP-3 dex, while `failed_dexes` identifies the dexes.
    """
    if _candle_read_only():
        # The executor captures its one account handoff before entering the
        # snapshot scope.  Never start perp/spot/dex aggregation or universe
        # cache writes from inside that scope.
        state = _snapshot_cache_value("account_state")
        if not isinstance(state, dict):
            raise SnapshotOnlyMarketError("account snapshot is unavailable")
        return copy.deepcopy(state)
    perp = _http_post("/info", {"type": "clearinghouseState", "user": user})
    spot = _http_post("/info", {"type": "spotClearinghouseState", "user": user})
    # Distinguish a failed read from a valid empty/zero response. The executor
    # uses this to avoid stacking its zero-equity retries on marketd's ladder.
    perp_transport_failed = perp is None
    spot_transport_failed = spot is None
    main_fetch_failed = perp_transport_failed or spot_transport_failed
    fetch_failed = main_fetch_failed
    main_invalid = False

    def _main_number(raw: Any, default: float = 0.0) -> float:
        nonlocal main_invalid
        value = _strict_account_number(raw)
        if value is None:
            main_invalid = True
            return default
        return value

    # None means a failed transport read.  Other falsey/malformed containers
    # must not be replaced with {} before their shape is checked.
    if perp is None:
        perp = {}
    elif not isinstance(perp, dict):
        main_invalid = True
        perp = {}
    if spot is None:
        spot = {}
    elif not isinstance(spot, dict):
        main_invalid = True
        spot = {}

    margin_summary = perp.get("marginSummary", {})
    if not isinstance(margin_summary, dict):
        main_invalid = True
        margin_summary = {}
    perp_equity = _main_number(margin_summary.get("accountValue", "0"))
    total_ntl = _main_number(margin_summary.get("totalNtlPos", "0"))
    total_margin_used = _main_number(margin_summary.get("totalMarginUsed", "0"))

    raw_balances = spot.get("balances", _ACCOUNT_MISSING)
    if raw_balances is _ACCOUNT_MISSING:
        raw_balances = []
    elif not isinstance(raw_balances, list):
        main_invalid = True
        raw_balances = []
    spot_balances = []
    for balance in raw_balances:
        if not isinstance(balance, dict):
            main_invalid = True
            continue
        if balance.get("coin", "") in ("USDC", "USDT", "USDT0", "USDE", "USDH", "USD"):
            spot_balances.append(balance)
    spot_usdc = sum(_main_number(b.get("total", "0")) for b in spot_balances)

    # Validate the complete position list once.  A missing/null list or any
    # malformed row invalidates the main read instead of becoming a flat book.
    if perp_transport_failed:
        # The transport failure is already marked by main_fetch_failed; do not
        # turn the placeholder {} into a second, differently-flagged read.
        validated_positions = []
    else:
        validated_positions = _validated_asset_positions(perp, require_coin=False)
        if validated_positions is None:
            main_invalid = True
            validated_positions = []
    asset_positions = []
    perp_upnl_values = []
    for p, szi_value, unrealized_pnl in validated_positions:
        if szi_value != 0:
            asset_positions.append(p)
        perp_upnl_values.append(unrealized_pnl)
    spot_held = sum(_main_number(b.get("hold", "0")) for b in spot_balances)
    perp_uPnL = sum(perp_upnl_values)

    # Unified and portfolio-margin responses carry
    # `tokenToAvailableAfterMaintenance` and expose all spot/perp balances and
    # holds in spotClearinghouseState. Hyperliquid explicitly says the
    # individual perp-dex states are not meaningful in those modes: the spot
    # total is the trading account balance across spot and perps. Adding perp
    # uPnL, accountValue, or a deposited-cash estimate on top of it therefore
    # double-counts the perp component and makes equity move with dex-local
    # accounting rather than the account balance.
    spot_backed = "tokenToAvailableAfterMaintenance" in spot
    if spot_backed:
        equity = spot_usdc
    else:
        # Manual/standard mode has separate spot and perp balances. Keep the
        # legacy separate-balance calculation for responses without the
        # unified/portfolio spot marker.
        perp_deposited_cash = max(0.0, perp_equity - perp_uPnL - spot_held)
        equity = spot_usdc + perp_uPnL + perp_deposited_cash

    # Main-dex funding equity is the aggregate BEFORE HIP-3 dex values are
    # added (those are separate clearinghouses).
    main_equity = equity
    # Free initial margin = what HL's UI shows as "Available to Trade" and
    # what HL checks before accepting new orders. `withdrawable` is a
    # different (much tighter) number — the spot-bridgeable amount — and
    # using it gated the executor at ~5% of equity even when ~50% was
    # actually free for new positions.
    available = max(0.0, equity - total_margin_used)

    dex_equity: Dict[str, float] = {"": perp_equity}
    dex_available: Dict[str, float] = {"": available}
    queried_dexes: set = {""}
    failed_dexes: set = set(prefailed_dexes or set())  # known/current failures
    available_aggregated = available  # starts as main; HIP-3 adds in
    aggregate_invalid = False
    main_values_finite = all(math.isfinite(v) for v in (
        perp_equity, total_ntl, total_margin_used, spot_usdc, spot_held,
        perp_uPnL, equity, main_equity, available, available_aggregated))
    if main_invalid or not main_values_finite:
        main_fetch_failed = True
        fetch_failed = True
        # A malformed main response is not a valid zero/flat aggregate.  Keep
        # the numeric fallback values finite, but make the degraded state
        # explicit to every consumer.
        aggregate_invalid = True

    if include_hip3:
        from hermes_trader.client.universe import list_hip3_dexes
        from concurrent.futures import ThreadPoolExecutor, as_completed
        try:
            dexes = list_hip3_dexes()
        except Exception as e:
            if (_decision_account_capture_active()
                    or _decision_snapshot_capture_active()):
                raise
            logger.warning(f"[hl] list_hip3_dexes failed during account aggregation: {e}")
            dexes = []
        if prefailed_dexes:
            # The executor already exhausted this dex's marketd ladder.
            dexes = [d for d in dexes if d not in prefailed_dexes]

        # Fan out the per-dex clearinghouse queries in parallel — serial loop
        # was 8 sequential POSTs × ~150ms each = 1.2s. Parallel finishes in
        # the slowest single call (~200ms), 4-6× speedup on the dashboard.
        def _fetch_dex(dex_name: str) -> tuple[str, Optional[Dict[str, Any]]]:
            try:
                return (dex_name, _http_post("/info", {
                    "type": "clearinghouseState", "user": user, "dex": dex_name,
                }))
            except Exception as e:
                logger.warning(f"[hl] HIP-3 clearinghouseState failed for {dex_name}: {e}")
                return (dex_name, None)

        if dexes:
            with ThreadPoolExecutor(max_workers=min(8, len(dexes)),
                                    thread_name_prefix="hl-dex") as pool:
                for dex, dex_state in pool.map(_fetch_dex, dexes):
                    dex_positions = _validated_asset_positions(dex_state)
                    dex_values = _parse_dex_clearinghouse_state(dex_state)
                    if dex_values is None or dex_positions is None:
                        # Query failed or returned a malformed/non-finite state;
                        # omit its equity and report the degraded aggregate.
                        failed_dexes.add(dex)
                        # A None response is a transport failure already carried
                        # by failed_dexes/fetch_failed; a malformed payload also
                        # makes the numeric aggregate itself invalid.
                        if dex_state is not None:
                            aggregate_invalid = True
                        continue
                    dex_value = dex_values["accountValue"]
                    dex_ntl = dex_values["totalNtlPos"]
                    dex_margin_used = dex_values["totalMarginUsed"]
                    dex_free = max(0.0, dex_value - dex_margin_used)
                    next_equity = equity + dex_value
                    next_total_ntl = total_ntl + dex_ntl
                    next_available = available_aggregated + dex_free
                    if not all(math.isfinite(v) for v in (
                            dex_free, next_equity, next_total_ntl, next_available)):
                        # Do not expose an infinite aggregate or trust a dex
                        # whose addition overflowed. The executor refuses this
                        # state instead of placing an order from bad arithmetic.
                        failed_dexes.add(dex)
                        aggregate_invalid = True
                        continue
                    queried_dexes.add(dex)
                    dex_equity[dex] = dex_value
                    dex_available[dex] = dex_free
                    equity = next_equity
                    total_ntl = next_total_ntl
                    available_aggregated = next_available
                    # Use the values validated by _validated_asset_positions;
                    # never float()-coerce a raw row after a degraded read.
                    for p, szi_value, _unrealized_pnl in dex_positions:
                        if szi_value == 0:
                            continue
                        pos = p["position"]  # validated dict above
                        coin = pos["coin"]  # required by dex validation above
                        # HL HIP-3 endpoints return bare or namespaced — normalize.
                        if ":" not in coin:
                            pos["coin"] = f"{dex}:{coin}"
                        asset_positions.append(p)

    fetch_failed = main_fetch_failed or bool(failed_dexes) or aggregate_invalid
    return {
        "equity": equity,
        "main_equity": main_equity,                   # main-dex funding equity (unified-safe)
        "available": available,                       # main-only — for executor sizing
        "available_aggregated": available_aggregated, # total across all dexes — for display
        "spot_usdc": spot_usdc,
        "total_usdc": equity,
        "total_ntl": total_ntl,
        "spot_balances": spot_balances,
        "asset_positions": asset_positions,
        "dex_equity": dex_equity,
        "dex_available": dex_available,
        "queried_dexes": queried_dexes,
        "failed_dexes": failed_dexes,
        "main_fetch_failed": main_fetch_failed,
        "fetch_failed": fetch_failed,
        "aggregate_invalid": aggregate_invalid,
    }


def fetch_aggregate_contributions_since(user: str, start_ms: int) -> float:
    """Net USDC flowing INTO main + HIP-3 dex clearinghouses since `start_ms`.

    Used by daily-PnL tracking so transfers don't masquerade as trading
    gains: `daily_pnl = equity_now - equity_sod - contributions`. Counts
    deposits/withdrawals + transfers crossing the pool boundary (spot↔perp,
    spot↔HIP-3); treats intra-pool transfers (main↔xyz, xyz↔vntl) as neutral.

    Returns 0.0 on lookup failure to avoid distorting PnL on transient outages.
    """
    if not user or start_ms <= 0:
        return 0.0
    try:
        events = _http_post("/info", {
            "type": "userNonFundingLedgerUpdates",
            "user": user,
            "startTime": int(start_ms),
        }) or []
    except Exception as e:
        logger.warning(f"[hl] ledger fetch failed for contributions: {e}")
        return 0.0
    if not isinstance(events, list):
        return 0.0

    # Pool members: main HL is keyed as "" in HL's `send` schema; HIP-3
    # dexes are keyed by name.
    in_pool = {""}
    try:
        from hermes_trader.client.universe import list_hip3_dexes
        in_pool.update(list_hip3_dexes())
    except Exception:
        pass

    user_lc = (user or "").lower()
    net = 0.0
    for e in events:
        d = e.get("delta") or {}
        t = d.get("type")
        amt = float(d.get("usdcValue", d.get("amount", 0)) or 0)
        if amt == 0:
            continue
        if t == "send":
            src = d.get("sourceDex", "") or ""
            dst = d.get("destinationDex", "") or ""
            sender = (d.get("user") or "").lower()
            receiver = (d.get("destination") or "").lower()
            src_in, dst_in = src in in_pool, dst in in_pool
            if sender == receiver == user_lc:
                if dst_in and not src_in:
                    net += amt
                elif src_in and not dst_in:
                    net -= amt
            elif sender == user_lc and src_in:
                net -= amt
            elif receiver == user_lc and dst_in:
                net += amt
        elif t in ("deposit", "vaultWithdraw"):
            net += amt
        elif t in ("withdraw", "vaultDeposit"):
            net -= amt
        elif t in ("internalTransfer", "subAccountTransfer"):
            sender = (d.get("user") or "").lower()
            net += -amt if sender == user_lc else amt
    return net


# ── WebSocket mids (real-time, low latency) ───────────────────────────
# The persistent WebSocket connection gives sub-second latency for all 500+
# market prices. It's used by the autonomous scanning loop for real-time data.

_ws_mids_instance: "HyperliquidWebSocket | None" = None
_ws_mids_lock = threading.Lock()


def _get_ws_mids_instance() -> "HyperliquidWebSocket | None":
    """Return the active WebSocket mids instance, or None if not started."""
    with _ws_mids_lock:
        return _ws_mids_instance


def _try_ws_mids() -> Dict[str, str] | None:
    """Try to get mids from the persistent WebSocket (non-blocking).

    Returns None immediately if WS isn't running. Caller decides whether
    to fall back to HTTP.
    """
    ws = _get_ws_mids_instance()
    if ws is None:
        return None
    mids = ws.get_all_mids()
    if mids:
        return {k: str(v) for k, v in mids.items()}
    return None


def fetch_all_mids(include_hip3: bool = False) -> Dict[str, str]:
    """Get all mid prices.

    For one-shot commands: uses HTTP POST (reliable, fast).
    For the autonomous loop: use start_ws_mids() to keep a persistent
    WebSocket running, then call ws.get_all_mids() for sub-second data.

    Args:
        include_hip3: when True, also fetches `allMids` for each HIP-3 perpDex
            (one HTTP POST per dex, sequential) and merges results in. Adds
            ~8 small POSTs per call — only enable from contexts that need
            tokenized-equity / commodity prices.
    """
    ws_result = _try_ws_mids()
    if ws_result and not include_hip3:
        # WebSocket only carries the native HL perp mids; if HIP-3 is needed
        # we fall through to per-dex HTTP fetches below.
        return ws_result

    # Native perp + spot mids (one HTTP POST).
    raw = _http_post("/info", {"type": "allMids"})
    out: Dict[str, str] = {}
    if raw and isinstance(raw, dict):
        out = {k: str(v) for k, v in raw.items()}
    elif ws_result:
        out = dict(ws_result)

    if include_hip3:
        # HIP-3 mids live behind a `dex` parameter. Walk the registered dex list
        # and merge — one POST per dex (~8 total, weight ~2 each).
        from hermes_trader.client.universe import list_hip3_dexes
        for dex in list_hip3_dexes():
            r = _http_post("/info", {"type": "allMids", "dex": dex})
            if r and isinstance(r, dict):
                for k, v in r.items():
                    out[k] = str(v)
    return out


def start_ws_mids() -> "HyperliquidWebSocket | None":
    """Start the persistent WebSocket for real-time mids (call once at startup)."""
    global _ws_mids_instance
    with _ws_mids_lock:
        if _ws_mids_instance is None:
            try:
                from hermes_trader.client.ws_client import HyperliquidWebSocket
                ws = HyperliquidWebSocket()
                ws.start()
                _ws_mids_instance = ws
                logger.info("[hl] WebSocket started for real-time mids")
            except Exception as e:
                logger.warning(f"[hl] WebSocket init failed: {e}")
                return None
        return _ws_mids_instance


def stop_ws_mids() -> None:
    """Stop the persistent WebSocket. Call when exiting the scanning loop."""
    global _ws_mids_instance
    with _ws_mids_lock:
        if _ws_mids_instance is not None:
            _ws_mids_instance.stop(timeout=2.0)
            _ws_mids_instance = None
            logger.info("[hl] WebSocket stopped")


def fetch_funding_history(
    coin: str, start_time: int, end_time: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Fetch funding rate history."""
    if end_time is None:
        end_time = int(time.time() * 1000)
    payload = {"type": "fundingHistory", "coin": coin, "startTime": start_time, "endTime": end_time}
    raw = _http_post("/info", payload)
    return raw if isinstance(raw, list) else []
