"""Hyperliquid exchange client — order placement using official SDK.

This module uses the hyperliquid-python-sdk for all authenticated operations:
- ECDSA signing (handled internally by the SDK)
- Order placement, trigger orders, leverage updates, cancel orders
- ATR calculation on HL candles

The SDK handles:
- msgpack encoding of actions
- ECDSA secp256k1 signing with Agent typed-data domain
- Keccak256 hashing for connection IDs
- EIP-712 typed data for Exchange domain signing
"""

from __future__ import annotations

import logging
import math
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Optional, Tuple

# Hyperliquid rejects any order below $10 notional. Target a small buffer above
# it so the IOC price offset and mark-vs-limit rounding can't dip under.
MIN_ORDER_USD = 10.5

from eth_account import Account
from hyperliquid.exchange import Exchange
from hyperliquid.info import Info
from hermes_trader.client.hl_client import (
    HL_API,
    _http_post,
    fetch_hl_candles,
    resolve_user_address,
)

logger = logging.getLogger(__name__)

# ── Environment ────────────────────────────────────────────────────────────────
HL_WALLET = os.environ.get("HYPERLIQUID_WALLET_ADDRESS", "")
HL_MASTER = os.environ.get("HYPERLIQUID_MASTER_ADDRESS", "")
PRIVATE_KEY_HEX = os.environ.get("HYPERLIQUID_PRIVATE_KEY", "")

# Unified account: MASTER holds funds, WALLET signs orders
IS_AGENT = bool(HL_MASTER and HL_WALLET and HL_MASTER.lower() != HL_WALLET.lower())
HL_ACCOUNT = HL_MASTER if IS_AGENT else HL_WALLET

HL_LEVERAGE = 5  # 5x cross margin


def _refuse_decision_exchange_access() -> None:
    from hermes_trader.client import hl_client
    if (hl_client._candle_read_only()
            or hl_client._decision_snapshot_capture_active()
            or hl_client._decision_account_capture_active()):
        raise hl_client.SnapshotOnlyMarketError(
            "live exchange SDK access is forbidden in a decision snapshot scope")


_exchange_instance = None  # Singleton instance

def _resolve_perp_dexs() -> Optional[list]:
    """Discover HIP-3 perpDex names so the SDK can resolve colon-namespaced coins.

    Only invoked when HIP-3 is enabled via .agent-config.json `enable_hip3`.
    Returns None when disabled so the SDK uses its default (main perp dex only).

    CRITICAL: the SDK treats `perp_dexs` as *exclusive* — if you pass a list,
    it loads ONLY those dexes and drops the main perp universe. The empty
    string `""` is the sentinel for the main dex. So we must prepend `""` to
    keep BTC/ETH/etc. resolvable alongside the HIP-3 namespaced coins.
    """
    try:
        from hermes_trader.agents.config_store import read_agent_config
        if not read_agent_config().get("enable_hip3"):
            return None
        from hermes_trader.client.universe import list_hip3_dexes
        hip3 = list_hip3_dexes()
        return [""] + hip3 if hip3 else None
    except Exception as e:
        logger.warning(f"[_resolve_perp_dexs] HIP-3 dex discovery failed: {e}")
        return None


def _make_exchange() -> Exchange:
    """Create or reuse Exchange client singleton (avoids WebSocket connection limit)."""
    _refuse_decision_exchange_access()
    global _exchange_instance
    if _exchange_instance is not None:
        return _exchange_instance

    if not PRIVATE_KEY_HEX:
        raise RuntimeError("HYPERLIQUID_PRIVATE_KEY not set")

    key_hex = PRIVATE_KEY_HEX
    if key_hex.startswith("0x"):
        key_hex = key_hex[2:]

    # The SDK's Exchange(wallet=...) expects an eth_account LocalAccount.
    # Account.from_key() returns exactly that — no wrapper needed.
    acct = Account.from_key(key_hex)

    # For unified accounts with agent wallet:
    # - WALLET signs orders
    # - MASTER holds funds
    account_address = HL_WALLET if IS_AGENT else None

    # perp_dexs= teaches the SDK the HIP-3 dex list at init so name_to_asset
    # can resolve `xyz:NVDA` etc. when enable_hip3 is on. With it None the
    # SDK behaves exactly as before.
    _exchange_instance = Exchange(
        wallet=acct,
        base_url=HL_API,
        account_address=account_address,
        perp_dexs=_resolve_perp_dexs(),
    )
    return _exchange_instance


_info_instance: Optional[Info] = None


def _get_info() -> Info:
    """Get (or lazily create) the shared HTTP-only Info client.

    skip_ws=True: the callers only use REST methods (meta, all_mids, l2,
    fills, ...), so no WebSocket connection is opened.
    """
    _refuse_decision_exchange_access()
    global _info_instance
    if _info_instance is None:
        _info_instance = Info(skip_ws=True, perp_dexs=_resolve_perp_dexs())
    return _info_instance


# Per-dex meta cache. szDecimals / pxDecimals / maxLeverage are static, but
# get_coin_index / get_max_leverage used to call info.meta(dex=...) on EVERY
# order + trigger + leverage-set. Under burst load (several executes in one
# cycle) those uncached HTTP calls 429'd, get_coin_index fell through to
# "Unknown coin: xyz:SMSN", and the HIP-3 backup stop-loss silently failed.
# Cache the meta universe per dex so a transient 429 can't break coin
# resolution and we stop hammering the API. TTL is long — meta rarely changes.
_META_CACHE: Dict[str, Tuple[float, list]] = {}
_META_TTL_S = float(os.environ.get("HERMES_META_TTL_S", "3600"))


def _cached_universe(dex: Optional[str] = None,
                     force_refresh: bool = False) -> list:
    """Return the meta `universe` for a dex (None = main), cached for _META_TTL_S.

    On a fetch failure we serve a stale cached copy if we have one, rather than
    raising — a transient API blip must not break coin resolution mid-execute.

    `force_refresh` bypasses a live cache entry. It exists for the case where the
    cached copy is present but INCOMPLETE — a partial warm after a restart, where
    an entry is missing `maxLeverage`. Serving that quietly is how a 3x book
    opened at 1x on 2026-09-08; see get_max_leverage.
    """
    _refuse_decision_exchange_access()
    import time as _time
    key = dex or ""
    hit = _META_CACHE.get(key)
    now = _time.time()
    if hit and not force_refresh and (now - hit[0]) < _META_TTL_S:
        return hit[1]
    info = _get_info()
    try:
        meta = info.meta(dex=dex) if dex else info.meta()
        universe = meta.get("universe", []) or []
        if universe:
            _META_CACHE[key] = (now, universe)
        return universe
    except Exception as e:
        if hit:  # serve stale rather than fail the lookup
            logger.warning(f"[_cached_universe] meta fetch failed for dex={dex!r}; serving stale: {e}")
            return hit[1]
        raise


def prewarm_meta_cache() -> int:
    """Populate the per-dex meta cache at startup, BEFORE the first scan/execute
    burst hammers the API. Without this the cache is cold on restart, so the
    restart-time 429 storm makes get_coin_index/get_max_leverage fall through to
    'Unknown coin' (killing the HIP-3 backup stop-loss) and candle fetches
    return empty. Best-effort: a dex that 429s now will be retried lazily later.
    Returns the number of dex universes successfully cached.
    """
    dexes: list = [None]  # main perp dex
    try:
        for d in (_resolve_perp_dexs() or []):
            if d and d not in dexes:
                dexes.append(d)
    except Exception:
        pass
    warmed = 0
    for d in dexes:
        try:
            if _cached_universe(dex=d):
                warmed += 1
        except Exception as e:
            logger.warning(f"[prewarm_meta_cache] dex={d!r} failed (will retry lazily): {e}")
    logger.info(f"[prewarm_meta_cache] warmed {warmed}/{len(dexes)} dex meta universes")
    return warmed


def get_coin_index(coin: str) -> Tuple[int, int, int]:
    """Resolve a coin name to (asset_index, sz_decimals, px_decimals) via the SDK meta endpoint.

    Searches the main perp universe first, then (for HIP-3 colon-namespaced
    coins like `xyz:NVDA`) the parent dex's meta. The returned index is the
    coin's position *within its own universe*; downstream callers (the SDK
    `order`/`update_leverage` etc.) translate name → asset ID internally using
    `perp_dexs`, so this helper is only used for sz/px decimals in our own
    rounding code.
    """
    for i, u in enumerate(_cached_universe()):
        if u["name"] == coin:
            return i, u.get("szDecimals", 5), u.get("pxDecimals", 4)
    if ":" in coin:
        dex = coin.split(":", 1)[0]
        try:
            for i, u in enumerate(_cached_universe(dex=dex)):
                if u["name"] == coin:
                    return i, u.get("szDecimals", 5), u.get("pxDecimals", 4)
        except Exception as e:
            logger.warning(f"[get_coin_index] HIP-3 meta lookup failed for dex={dex}: {e}")
    raise ValueError(f"Unknown coin: {coin}")


def get_max_leverage(coin: str) -> int:
    """The coin's maximum allowed leverage, from the SDK meta endpoint.

    Hyperliquid sets this per coin (e.g. BOME 3x, ONDO 10x, BTC 40x); an order
    that tries to exceed it is rejected, so callers cap their leverage here.
    HIP-3 namespaced coins (e.g. `xyz:NVDA`) are looked up in the parent dex's
    metadata when not found in the main perp universe.

    A missing/zero/unparseable `maxLeverage` is treated as MISSING, never as 1:
    callers do `min(requested, get_max_leverage(coin))`, so a 1 here silently
    opens a 1x position where the book asked for 3x (2026-09-08 incident: two
    xyz positions went on at 1x isolated while the config said 3x). On a partial
    cache entry we force one dex refresh and re-read; if the value is still
    unusable after the refresh we RAISE so the caller refuses rather than
    defaulting to a plausible-but-wrong number.
    """
    def _lev(entry: dict) -> Optional[int]:
        try:
            v = int(entry.get("maxLeverage") or 0)
        except (TypeError, ValueError):
            return None
        return v if v >= 1 else None

    def _lookup(dex: Optional[str]) -> Optional[int]:
        """Return the coin's maxLeverage from `dex`'s meta (None = main dex).

        On a present-but-incomplete cached entry (a partial warm after a
        restart) force one refresh and re-read before giving up.
        """
        for refresh in (False, True):
            try:
                universe = _cached_universe(dex=dex, force_refresh=refresh)
            except Exception as e:
                logger.warning(f"[get_max_leverage] meta lookup failed for dex={dex!r} "
                               f"(refresh={refresh}): {e}")
                continue
            entry = next((u for u in universe if u["name"] == coin), None)
            if entry is None:
                return None  # not in this dex — a refresh can't help
            v = _lev(entry)
            if v is not None:
                return v
            if not refresh:
                # found but unusable: the cache is warm-but-partial, so force
                # one refresh before giving up
                logger.warning(
                    f"[get_max_leverage] {coin} has no usable maxLeverage in "
                    f"cached meta (dex={dex!r}) — forcing a refresh")
            else:
                return None  # still unusable after the forced refresh
        return None

    v = _lookup(None)
    if v is not None:
        return v
    # HIP-3: derive dex name from the namespace prefix and consult that dex's meta
    if ":" in coin:
        dex = coin.split(":", 1)[0]
        v = _lookup(dex)
        if v is not None:
            return v
    raise ValueError(
        f"Unknown or unusable maxLeverage for {coin} — refusing rather than "
        f"defaulting to 1x, which would silently mis-size the position")


# ── Market data ────────────────────────────────────────────────────────────────

def get_hl_price(coin: str = "BTC") -> float:
    """Get the current mid price for a coin.

    HIP-3 namespaced coins (e.g. `xyz:NVDA`) live on a separate perpDex and
    aren't returned by the bare `all_mids()` call — that endpoint only
    covers the main HL perp universe. For colon-namespaced names we derive
    the dex from the prefix and call `all_mids(dex=...)`. Without this fix
    the executor was silently aborting HIP-3 trades at
    `if mid_price <= 0: return invalid_price`.
    """
    info = _get_info()
    if ":" in coin:
        dex = coin.split(":", 1)[0]
        try:
            mids = info.all_mids(dex=dex)
            v = mids.get(coin)
            if v is not None:
                return float(v)
        except Exception as e:
            logger.warning(f"[get_hl_price] HIP-3 all_mids failed for dex={dex}: {e}")
        return 0.0
    mids = info.all_mids()
    return float(mids.get(coin, "0"))


def get_all_hl_mids(include_hip3: bool = False) -> Dict[str, float]:
    """Return {coin: mid_price} for every perp — one HTTP call for the whole universe.

    When `include_hip3=True`, also queries each registered HIP-3 perpDex
    (~8 extra POSTs, weight ~2 each) and merges colon-namespaced mids
    (`xyz:MU`, `vntl:NVDA`, ...) into the result. Without this, the DSL
    exit pass receives no mid for any HIP-3 position, every tracker's
    `advance()` short-circuits, peak/floor never update, and the
    dashboard shows "no DSL" indefinitely for those positions.
    """
    info = _get_info()
    raw = info.all_mids() or {}
    # Freshness assertion (Phase-0 hardening): an empty main all_mids() is a
    # degraded read, not an empty market — every perp has a mid. Silently
    # returning {} freezes every DSL tracker (advance() short-circuits on a
    # missing mid) with no trace. Flag it loudly.
    if not raw:
        logger.warning(
            "[get_all_hl_mids] FEED-FRESHNESS: main all_mids() returned EMPTY "
            "(degraded read) — DSL trackers will get no price this pass")
    out: Dict[str, float] = {}
    for k, v in raw.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    if include_hip3:
        try:
            from hermes_trader.client.universe import list_hip3_dexes
            _hip3_dropped = 0
            for dex in list_hip3_dexes():
                try:
                    dex_mids = info.all_mids(dex=dex) or {}
                except Exception as e:
                    _hip3_dropped += 1
                    logger.warning(f"[get_all_hl_mids] HIP-3 all_mids failed for dex={dex}: {e}")
                    continue
                for k, v in dex_mids.items():
                    try:
                        out[k] = float(v)
                    except (TypeError, ValueError):
                        continue
            if _hip3_dropped:
                logger.warning(
                    f"[get_all_hl_mids] FEED-FRESHNESS: {_hip3_dropped} HIP-3 dex(es) "
                    f"dropped from mids this pass — their positions' DSL trackers get "
                    f"no price (peak/floor frozen until next good read)")
        except Exception as e:
            logger.warning(f"[get_all_hl_mids] HIP-3 dex enumeration failed: {e}")
    return out


# ── Order placement ────────────────────────────────────────────────────────────

def _is_isolated_only(coin: str) -> bool:
    """True if the market only supports isolated margin (no cross-margin).

    Most HIP-3 markets are isolated-only (85% of xyz, 100% of vntl, 87% of km,
    etc.) and a small subset of native HL perps too. Calling
    `update_leverage(is_cross=True)` on these silently fails on the exchange,
    after which the next `order()` is rejected with "Insufficient margin to
    place order" — even when the wallet has plenty of free equity, because no
    isolated-margin position was actually opened first.

    Reads the per-market meta (main dex or the namespace-prefix HIP-3 dex)
    and returns the `onlyIsolated` flag. Defaults to False (cross) if lookup
    fails so native crypto behavior is preserved.
    """
    info = _get_info()
    try:
        for m in info.meta().get("universe", []):
            if m["name"] == coin:
                return bool(m.get("onlyIsolated", False))
        if ":" in coin:
            dex = coin.split(":", 1)[0]
            for m in info.meta(dex=dex).get("universe", []):
                if m["name"] == coin:
                    return bool(m.get("onlyIsolated", False))
    except Exception as e:
        logger.warning(f"[_is_isolated_only] meta lookup failed for {coin}: {e}")
    return False


def set_leverage(coin: str, leverage: int) -> Dict[str, Any]:
    """Set leverage for a coin, choosing cross vs isolated based on the market.

    For markets flagged `onlyIsolated: true` (most HIP-3 + ~3% of native HL),
    we send `is_cross=False`. Without this branch the leverage call no-ops
    on isolated-only markets and the order that follows is rejected by HL
    with "Insufficient margin to place order" despite plenty of free margin.

    No-op when no private key is set.
    """
    if not PRIVATE_KEY_HEX:
        return {"ok": False, "error": "no private key"}

    is_cross = not _is_isolated_only(coin)
    try:
        exchange = _make_exchange()
        # SDK: update_leverage(leverage, coin, is_cross). is_cross=False for
        # markets where the dex rejects cross-margin (HIP-3 majority).
        result = exchange.update_leverage(leverage, coin, is_cross=is_cross)
        return {"ok": True, "result": result, "is_cross": is_cross}
    except Exception as e:
        logger.error(f"Failed to set leverage for {coin} (is_cross={is_cross}): {e}")
        return {"ok": False, "error": str(e), "is_cross": is_cross}


def _round_price_for_hl(price: float, sz_decimals: int, is_perp: bool = True,
                        is_buy: Optional[bool] = None) -> str:
    """Round a price to satisfy Hyperliquid's two constraints:

    1. Multiple of the tick size: tick = 10^(-(MAX_DECIMALS - sz_decimals))
       where MAX_DECIMALS = 6 for perps, 8 for spot.
    2. At most 5 significant figures total.

    `is_buy` controls rounding direction so an IOC limit always rounds in
    the direction of MORE aggression (preserves cross-the-book intent):
      * BUY → ROUND_CEILING (round UP; limit stays at/above ask)
      * SELL → ROUND_FLOOR (round DOWN; limit stays at/below bid)
    Without this, a SELL price like 0.00016533 (1% below bid 0.000167)
    half-up-rounds to 0.00017, which is ABOVE the bid → IOC can never
    match → "could not immediately match" rejection. Passing None falls
    back to ROUND_HALF_UP for non-order callsites.
    """
    from decimal import Decimal, ROUND_HALF_UP, ROUND_CEILING, ROUND_FLOOR, getcontext
    getcontext().prec = 28

    if price <= 0:
        return "0"

    MAX_DECIMALS = 6 if is_perp else 8
    px_decimals_by_tick = max(0, MAX_DECIMALS - int(sz_decimals))

    import math
    int_digits = max(0, int(math.floor(math.log10(price))) + 1)
    px_decimals_by_sigfig = max(0, 5 - int_digits)
    px_decimals = min(px_decimals_by_tick, px_decimals_by_sigfig)

    if is_buy is True:
        rounding_mode = ROUND_CEILING
    elif is_buy is False:
        rounding_mode = ROUND_FLOOR
    else:
        rounding_mode = ROUND_HALF_UP

    q = Decimal(10) ** -px_decimals if px_decimals > 0 else Decimal(1)
    rounded = (Decimal(str(price)) / q).quantize(Decimal('1'), rounding=rounding_mode) * q
    if px_decimals > 0:
        return f"{rounded:.{px_decimals}f}"
    return f"{rounded:.0f}"


_ORDER_NUMBER_RE = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_ORDER_MISSING = object()


def _order_number_details(raw: Any) -> Optional[Tuple[float, Decimal]]:
    """Return a finite float and its exact decimal value, or None if invalid.

    Decimal is used before float conversion so a nonzero value that underflows
    to 0.0 cannot be mistaken for an explicit zero.  The lexical check also
    keeps Python's permissive float() spellings (whitespace, Unicode digits,
    NaN/infinity and underscores) out of the SDK boundary.
    """
    if raw is None or isinstance(raw, bool) or isinstance(
            raw, (dict, list, tuple, set, bytes, bytearray)):
        return None
    try:
        if isinstance(raw, str):
            if not raw or not raw.isascii() or not _ORDER_NUMBER_RE.fullmatch(raw):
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
    try:
        value = float(decimal_value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    if value == 0.0 and decimal_value != 0:
        return None
    return value, decimal_value


def _order_id(raw: Any) -> Optional[str]:
    """Validate an opaque SDK order ID with strict ASCII lexical rules."""
    if raw is None or raw is _ORDER_MISSING or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        if raw <= 0:
            return None
        try:
            value = str(raw)
        except (TypeError, ValueError, OverflowError):
            return None
    elif isinstance(raw, str):
        if not raw or not raw.isascii() or any(ch.isspace() for ch in raw):
            return None
        if _ORDER_NUMBER_RE.fullmatch(raw):
            details = _order_number_details(raw)
            if details is None or details[1] <= 0 \
                    or details[1] != details[1].to_integral_value():
                return None
        value = raw
    else:
        return None
    if not value:
        return None
    return value


def _order_error_text(raw: Any) -> str:
    if isinstance(raw, str) and raw:
        return raw
    try:
        return str(raw)
    except Exception:
        return "order response error"


def _parse_order_result(result: Any, accept_resting: bool = False) -> Dict[str, Any]:
    """Normalize a raw SDK order response, failing closed on malformed shapes.

    For `filled` statuses we extract avgPx and totalSz too — downstream uses
    these to compute realized PnL from the actual fill price rather than the
    pre-trade mid (the two differ by spread + slippage, which compounds at
    leverage).  Every nested scope is inspected: an error key, false/zero ok
    flag, or conflicting status/ID/numeric field invalidates the whole result.
    """
    def fail(error: Any = "malformed order response") -> Dict[str, Any]:
        return {"ok": False, "error": error}

    if not isinstance(result, dict):
        return fail(_order_error_text(result))

    # Walk the complete response, rather than trusting the first status.  The
    # walk also catches errors and contradictions hidden in another scope.
    problems: list[str] = []
    error_values: list[Any] = []
    ids: list[str] = []
    numeric_values: Dict[str, list[Decimal]] = {"avg": [], "total": []}
    status_values: list[Any] = []
    stack = [result]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            identity = id(node)
            if identity in seen:
                continue
            seen.add(identity)
            if "error" in node and node["error"] is not None:
                error_values.append(node["error"])
            if "ok" in node and node["ok"] is not True:
                problems.append("contradictory ok")
            if "status" in node:
                if node["status"] not in ("ok", "filled", "resting"):
                    problems.append("contradictory status")
                status_values.append(node["status"])
            outcomes = [key for key in ("filled", "resting", "error")
                        if key in node and (key != "error" or node[key] is not None)]
            if len(outcomes) > 1:
                problems.append("contradictory outcomes")
            for key in ("oid", "order_id", "orderId"):
                if key in node:
                    value = _order_id(node[key])
                    if value is None:
                        problems.append("invalid order id")
                    else:
                        ids.append(value)
            for key in ("avgPx", "avg_px", "totalSz", "total_sz"):
                if key not in node:
                    continue
                details = _order_number_details(node[key])
                if details is None:
                    problems.append("invalid order number")
                elif details[1] <= 0:
                    problems.append("invalid nonpositive order number")
                else:
                    group = "avg" if key in ("avgPx", "avg_px") else "total"
                    numeric_values[group].append(details[1])
            stack.extend(node.values())
        elif isinstance(node, list):
            identity = id(node)
            if identity in seen:
                continue
            seen.add(identity)
            stack.extend(node)

    if error_values:
        return fail(_order_error_text(error_values[0]))
    if any(len(set(values)) > 1 for values in numeric_values.values()):
        problems.append("contradictory numeric fields")
    if problems or len(set(ids)) > 1:
        return fail("contradictory or malformed order response")
    if result.get("status") != "ok":
        return fail(_order_error_text(result))

    response = result.get("response", _ORDER_MISSING)
    if not isinstance(response, dict):
        return fail("missing or malformed response")
    data = response.get("data", _ORDER_MISSING)
    if not isinstance(data, dict):
        return fail("missing or malformed response data")
    # Envelope status/ok fields must agree with the top-level ok status.
    for scope in (response, data):
        if "ok" in scope and scope["ok"] is not True:
            return fail("contradictory nested ok")
        if "status" in scope and scope["status"] != "ok":
            return fail("contradictory nested status")
    statuses = data.get("statuses", _ORDER_MISSING)
    if not isinstance(statuses, list) or not statuses:
        return fail("missing, empty, or malformed statuses")

    records: list[Dict[str, Any]] = []
    for st in statuses:
        if not isinstance(st, dict):
            return fail("malformed status item")
        outcomes = [key for key in ("filled", "resting", "error")
                    if key in st and (key != "error" or st[key] is not None)]
        if len(outcomes) != 1:
            return fail("status item must have one exclusive outcome")
        kind = outcomes[0]
        payload = st[kind]
        if not isinstance(payload, dict):
            return fail("malformed filled/resting payload")
        if any(key in payload for key in ("filled", "resting")):
            return fail("contradictory nested outcome")
        if "status" in payload and payload["status"] not in ("ok", kind):
            return fail("contradictory nested payload status")
        if "status" in st:
            status = st["status"]
            if status not in ("ok", "filled", "resting"):
                return fail("contradictory status item")
            if status in ("filled", "resting") and status != kind:
                return fail("status item outcome disagreement")
        if "ok" in st and st["ok"] is not True:
            return fail("contradictory status item ok")
        order_id = _order_id(payload.get("oid", _ORDER_MISSING))
        if order_id is None:
            return fail("missing or invalid filled/resting id")
        numbers: Dict[str, float] = {}
        if kind == "filled":
            for raw_key, output_key in (("avgPx", "avg_px"), ("totalSz", "total_sz")):
                if raw_key not in payload:
                    continue
                details = _order_number_details(payload[raw_key])
                if details is None or details[1] <= 0:
                    return fail("invalid filled numeric field")
                numbers[output_key] = details[0]
        records.append({"kind": kind, "id": order_id, "numbers": numbers})

    # Multiple statuses are accepted only when they describe the same outcome;
    # otherwise accepting the first one would hide a contradictory producer.
    first = records[0]
    for record in records[1:]:
        if (record["kind"] != first["kind"]
                or record["id"] != first["id"]
                or record["numbers"] != first["numbers"]):
            return fail("contradictory statuses")
    for status in status_values:
        if status in ("filled", "resting") and status != first["kind"]:
            return fail("contradictory status across response scopes")
    if first["kind"] == "resting":
        if not accept_resting:
            return fail("resting order was not accepted")
        return {"ok": True, "order_id": first["id"]}
    out: Dict[str, Any] = {"ok": True, "order_id": first["id"]}
    out.update(first["numbers"])
    return out


def _min_order_size(price: float, sz_decimals: int) -> float:
    """Smallest size at the coin's precision worth at least MIN_ORDER_USD.

    Rounded UP to the size tick (10^-sz_decimals): for integer-size coins
    (sz_decimals=0) a plain round-to-precision would drop a near-$10 size
    under HL's floor. e.g. MEGA at $0.084 needs ~125 coins, not 100.
    """
    tick = 10.0 ** (-sz_decimals)
    return math.ceil((MIN_ORDER_USD / price) / tick) * tick


def min_entry_notional_usd(coin: str, mid_price: float) -> float:
    """Minimum entry notional after HL size precision is applied.

    This is higher than MIN_ORDER_USD on integer-size markets because the
    smallest valid size may overshoot the dollar floor. Executors should compare
    their intended notional to this before gates so the order layer never
    silently up-sizes a trade after risk checks have passed.
    """
    if mid_price <= 0:
        return 0.0
    _, sz_dec, _ = get_coin_index(coin)
    return _min_order_size(mid_price, sz_dec) * mid_price


def entry_size_for_notional(coin: str, notional_usd: float, mid_price: float) -> float:
    """Coin size the entry order will submit for an intended dollar notional.

    Mirrors place_hl_order's size precision and minimum-order logic, without
    placing anything. Callers can feed this into risk gates and SL/TP sizing so
    their bookkeeping matches the order that will actually be sent.
    """
    if notional_usd <= 0 or mid_price <= 0:
        return 0.0
    _, sz_dec, _ = get_coin_index(coin)
    size = max(notional_usd / mid_price, _min_order_size(mid_price, sz_dec))
    return float(f"{size:.{sz_dec}f}")


def _ioc_cross_price(coin: str, is_buy: bool, mid_price: float) -> float:
    """Limit price for an IOC order that reliably crosses the live book.

    Anchors to the current best bid/ask from a *fresh* L2 fetch — the mid
    passed into place_hl_order is stale by the time the order is built
    (set_leverage + get_hl_atr run in between) — and steps 1% past the
    touch. An IOC fills at the resting price, so that 1% is headroom that
    absorbs price moves before the order lands, not slippage. The old
    fixed 0.1%-from-mid offset missed on moving coins ("could not
    immediately match"). Falls back to mid +/- 1% if the L2 fetch fails.
    """
    try:
        levels = _get_info().l2_snapshot(coin).get("levels", [])
        bids, asks = levels[0], levels[1]
        if is_buy and asks:
            return float(asks[0]["px"]) * 1.01
        if not is_buy and bids:
            return float(bids[0]["px"]) * 0.99
    except Exception as e:
        # Best-effort: fall back to mid ±1%. Log so a persistent l2 outage
        # is visible even though execution still succeeds.
        logger.warning(f"[aggressive_limit_px] l2_snapshot failed for {coin}: {e}")
    return mid_price * (1.01 if is_buy else 0.99)


def place_hl_order(
    is_buy: bool,
    size: float,
    mid_price: float,
    coin: str = "BTC",
    reduce_only: bool = False,
) -> Dict[str, Any]:
    """Place an IOC (immediate-or-cancel) limit order on Hyperliquid.

    reduce_only=True for CLOSES: the size floor below bumps small orders to HL's
    $10 minimum, so closing a sub-$10 position (e.g. an illiquid residual) would
    OVERSHOOT and flip the position to the opposite side without this flag. With
    reduce_only, HL fills only up to the live position size and rejects the rest
    → clean flatten, never a flip."""
    if not PRIVATE_KEY_HEX:
        return {"ok": False, "error": "HYPERLIQUID_PRIVATE_KEY not set"}
    if mid_price <= 0:
        return {"ok": False, "error": f"invalid price for {coin}"}

    try:
        # Always get sz_dec from get_coin_index() (px_dec is ignored — we compute it correctly)
        _, sz_dec, _ = get_coin_index(coin)

        # Price the IOC to cross the live book (best bid/ask + 1% headroom).
        price = _ioc_cross_price(coin, is_buy, mid_price)

        # Round price honoring HL's tick + 5-sigfig rules. is_buy tells the
        # rounder which direction preserves IOC-cross aggression.
        price_str = _round_price_for_hl(price, sz_dec, is_perp=True, is_buy=is_buy)

        # Never place below HL's $10 minimum. _min_order_size rounds the floor
        # UP to the coin's size tick, so rounding to sz_dec can't drop it under.
        size = max(size, _min_order_size(mid_price, sz_dec))
        size_str = f"{size:.{sz_dec}f}"
        
        logger.info(f"[place_hl_order] price_str={price_str}, size_str={size_str}, mid={mid_price}, sz_dec={sz_dec}")
        
        exchange = _make_exchange()
        # SDK expects an order_type dict (no longer imported from utils.signing)
        order_type = {"limit": {"tif": "Ioc"}}
        
        logger.info(f"[place_hl_order] Calling exchange.order({coin}, {is_buy}, {float(size_str)}, {float(price_str)}, {order_type})")
        
        # SDK expects float for both size and price (signature: limit_px: float).
        # price_str was already rounded to HL's tick + sigfig rules, so float() is safe.
        result = exchange.order(
            coin,
            is_buy,
            float(size_str),
            float(price_str),
            order_type,
            reduce_only=reduce_only,
        )

        parsed = _parse_order_result(result)
        if not parsed.get("ok"):
            # Surface the HL error + the price/size we sent so future
            # "could not immediately match" failures are diagnosable.
            logger.warning(
                f"[place_hl_order] {coin} {'BUY' if is_buy else 'SELL'} "
                f"size={size_str} px={price_str} REJECTED: {parsed.get('error')}"
            )
        return parsed
    except Exception as e:
        logger.error(f"Failed to place order for {coin}: {e}")
        return {"ok": False, "error": str(e)}


def place_hl_trigger_order(
    is_long_position: bool,
    size: float,
    trigger_px: float,
    kind: str,  # 'sl' or 'tp'
    coin: str = "BTC",
) -> Dict[str, Any]:
    """Place a reduce-only trigger order (stop-loss or take-profit).

    Triggers a market order in the position-closing direction once the
    trigger price is crossed.
    """
    if not PRIVATE_KEY_HEX:
        return {"ok": False, "error": "HYPERLIQUID_PRIVATE_KEY not set"}
    if size <= 0 or trigger_px <= 0:
        return {"ok": False, "error": "invalid size/price"}

    try:
        _, sz_dec, _ = get_coin_index(coin)

        exchange = _make_exchange()

        # Trigger order closes the position: opposite direction, reduce-only.
        # For a long position: sell trigger (is_buy=False).
        # For a short position: buy trigger (is_buy=True).
        is_buy = not is_long_position

        trigger_str = _round_price_for_hl(trigger_px, sz_dec, is_perp=True)
        trigger_f = float(trigger_str)
        size_str = f"{size:.{sz_dec}f}"

        # SDK's order_type_to_wire expects the "trigger" dict with camelCase keys.
        order_type = {
            "trigger": {
                "triggerPx": trigger_f,
                "isMarket": True,
                "tpsl": "sl" if kind == "sl" else "tp"
            }
        }

        logger.info(
            f"[place_hl_trigger_order] {coin} {kind} is_buy={is_buy} "
            f"trigger={trigger_str} size={size_str}"
        )

        # isMarket=True fills at market on trigger; limit_px is a reference.
        result = exchange.order(
            coin,
            is_buy,
            float(size_str),
            trigger_f,
            order_type,
            reduce_only=True,
        )

        return _parse_order_result(result, accept_resting=True)
    except Exception as e:
        logger.error(f"Failed to place trigger order for {coin}: {e}")
        return {"ok": False, "error": str(e)}


def cancel_open_orders_for_coin(coin: str) -> int:
    """Best-effort: cancel all resting orders for `coin` — e.g. the reduce-only
    SL/TP trigger bracket left stranded after a market close. Without this,
    stale triggers accumulate and a later reduce-only order on the same coin is
    rejected ('reduce only order would increase position'). Returns the count
    cancelled. Never raises."""
    try:
        user = resolve_user_address()
        if not user:
            return 0
        orders = _http_post("/info", {"type": "openOrders", "user": user}) or []
        n = 0
        for o in orders:
            if o.get("coin") == coin and o.get("oid") is not None:
                if cancel_orders(int(o["oid"]), coin).get("ok"):
                    n += 1
        if n:
            logger.info(f"[cancel_open_orders_for_coin] cancelled {n} stranded order(s) for {coin}")
        return n
    except Exception as e:
        logger.warning(f"[cancel_open_orders_for_coin] {coin} failed: {e}")
        return 0


def cancel_orders(oid: int, coin: Optional[str] = None, asset_idx: Optional[int] = None) -> Dict[str, Any]:
    """Cancel an order by order ID."""
    if not PRIVATE_KEY_HEX:
        return {"ok": False, "error": "PRIVATE_KEY not set"}
    
    try:
        # Need coin name for cancel - use asset_idx to look it up
        coin_name = coin
        if not coin_name and asset_idx is not None:
            info = _get_info()
            meta = info.meta()
            for u in meta.get("universe", []):
                if u.get("index") == asset_idx:
                    coin_name = u["name"]
                    break
            if not coin_name:
                return {"ok": False, "error": f"unknown asset index {asset_idx}"}
        
        if not coin_name:
            return {"ok": False, "error": "coin name required"}
        
        exchange = _make_exchange()
        result = exchange.cancel(coin_name, oid)
        
        if isinstance(result, dict) and result.get("status") == "ok":
            return {"ok": True}
        return {"ok": False, "error": str(result)}
    except Exception as e:
        logger.error(f"Failed to cancel order: {e}")
        return {"ok": False, "error": str(e)}


# ── ATR ────────────────────────────────────────────────────────────────────────

def get_hl_atr(
    interval: str = "4h",
    period: int = 14,
    coin: str = "BTC",
) -> float:
    """Compute ATR(14) on a given HL interval (defaults to 4h)."""
    candles = fetch_hl_candles(coin, interval, period + 10)
    if len(candles) < period + 1:
        return 0.0
    
    tr = []
    for i in range(1, len(candles)):
        cur, pc = candles[i], candles[i - 1]
        tr.append(max(
            cur.h - cur.l,
            abs(cur.h - pc.c),
            abs(cur.l - pc.c),
        ))
    
    if len(tr) < period:
        return 0.0
    
    atr = sum(tr[:period]) / period
    for i in range(period, len(tr)):
        atr = (atr * (period - 1) + tr[i]) / period

    return atr
