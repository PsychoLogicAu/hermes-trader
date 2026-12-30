"""Per-asset-class market regime detection — feeds the market_regime risk gate.

Classifies each coin into crypto / equity / commodity, then picks the right
trend proxy:

  crypto    → BTC 4h trend (everything in crypto correlates to BTC)
  equity    → NVDA 4h trend (most-liquid HL single-stock perp; proxy for
              risk-on/off in the tradfi single-stock basket; switch via
              EQUITY_PROXY)
  commodity → the coin's own 4h trend (commodities aren't correlated to each
              other — gas, silver, copper, oil all move on their own drivers)

Trend itself is EMA20 vs EMA50 on 4h closes, with a short slope check on the
fast EMA so we don't whipsaw at the cross. Three states: 'up', 'down',
'neutral' (no strong direction → gate stays out of the way).

Regimes are cached per-proxy for `REGIME_TTL_S` (default 10 min) so the gate
doesn't re-fetch candles for every trade attempt in a scan cycle.
"""
from __future__ import annotations

import logging
import math
import statistics
import time
from typing import Any, Dict, Literal, Optional, Tuple

from hermes_trader.client.hl_client import (
    SnapshotOnlyMarketError, _candle_read_only, _snapshot_cache_value,
    _snapshot_cached, fetch_hl_candles,
)
from hermes_trader.indicators.math import ema

logger = logging.getLogger(__name__)

AssetClass = Literal["crypto", "equity", "commodity"]
Regime = Literal["up", "down", "neutral"]

# HL single-stock perps. Curated rather than auto-discovered because the
# universe shifts and we want a stable classifier — adds latency to no new
# coin, just a one-line update when HL lists more.
_EQUITY_COINS = frozenset([
    # Single-name equities
    "TSLA", "NVDA", "AAPL", "MSFT", "GOOGL", "GOOG", "META", "AMZN",
    "NFLX", "AMD", "INTC", "SPY", "QQQ", "COIN", "MSTR", "HOOD", "PLTR",
    "DIS", "JPM", "BA", "WMT", "XOM", "MU", "ARM", "BABA", "SKHX",
    # Broad-market indices (HIP-3: xyz:SP500, xyz:XYZ100, km:US500, km:USTECH, km:SMALL2000)
    "SP500", "US500", "XYZ100", "USTECH", "QQQ", "DJI", "NDX", "SMALL2000", "USENERGY",
])

# HL commodity perps — names vary across the API; cover the obvious aliases
# including HIP-3 namespaced equivalents (xyz:CL = crude, xyz:BRENTOIL, km:USOIL, etc.).
_COMMODITY_COINS = frozenset([
    "NATGAS", "GAS", "NGAS",
    "OIL", "USOIL", "BRENT", "BRENTOIL", "WTI", "CL",
    "GOLD", "SILVER", "COPPER", "PLATINUM", "PALLADIUM", "ALUMINIUM",
])

# Foreign / non-US-correlated stock indices. These trade on their own session
# and drivers (Korea, Japan, HK, Europe, India, Australia) and do NOT track the
# US SP500 proxy — gating them by US equity regime made them perennial losers
# (e.g. xyz:KR200 = KOSPI 200, repeatedly "trend-aligned with US-up" yet falling).
# Classified to use their OWN 4h trend (the commodity/own-trend path) instead.
_FOREIGN_INDICES = frozenset([
    "KR200", "KOSPI", "KOSPI200",
    "JP225", "NIKKEI", "N225",
    "HSI", "HANGSENG", "HK50",
    "DAX", "DAX40", "FTSE", "FTSE100", "CAC", "CAC40", "STOXX", "STOXX50", "ESTX50",
    "ASX", "ASX200", "SENSEX", "NIFTY", "NIFTY50",
])

CRYPTO_PROXY = "BTC"
# HIP-3 tokenized equity perp — xyz:SP500 is the highest-volume broad-market
# proxy ($194M 24h vol). Only resolves when enable_hip3 is on; falls back to
# crypto proxy when the candle fetch returns nothing.
EQUITY_PROXY = "xyz:SP500"

# Trend thresholds on 1h closes — 8 bars = 8h lookback so intraday
# rotations are caught (a slower 4h × 5-bar = 20h window was missing
# every relief rally and pinning regime to BTC's macro drift).
#
# Sensitivity raised 0.2%→0.1% (2026-05): a soft/chop tape was reading
# 'neutral' all day, and a neutral regime is a FREE PASS in market_regime_gate
# — so the gate gave zero trend discipline exactly when the book was filling
# with counter-trend dip-buy longs. A bearish EMA20<EMA50 cross that is only
# gently sloped is still a real downtrend; we want it to register as 'down' so
# counter-trend longs face the gate. Flat (slope≈0) still reads neutral.
_SLOPE_LOOKBACK = 8
_SLOPE_UP = 0.001       # +0.1% over 8 bars → 'up'
_SLOPE_DOWN = -0.001    # -0.1% over 8 bars → 'down'

REGIME_TTL_S = 300  # 5min cache — 1h trends can flip faster than 4h

_regime_cache: Dict[str, Tuple[Regime, float]] = {}

# Bare tickers that trade as native (main-dex) HL perps — authoritatively
# crypto. Built once from the universe and cached; lets `hyna:BTC`, `cash:ETH`,
# `flx:XMR` etc. resolve to crypto by their bare ticker rather than being
# swept into the HIP-3 equity default below.
_crypto_tickers_cache: frozenset[str] | None = None


def _native_crypto_tickers() -> frozenset[str]:
    global _crypto_tickers_cache
    if _crypto_tickers_cache is None:
        try:
            from hermes_trader.client.universe import get_universe
            uni = get_universe()  # main dex only — every perp here is crypto
            tickers = frozenset(
                m["coin"].upper() for m in uni
                if m.get("type") == "perp" and ":" not in m.get("coin", "")
            )
            if tickers:  # only cache a real result; retry next call on failure
                _crypto_tickers_cache = tickers
            return tickers
        except Exception:
            return frozenset()
    return _crypto_tickers_cache


def classify_asset(coin: str) -> AssetClass:
    """Map a coin to its asset class, picking the trend proxy + funding-regime
    bucket. Resolution is by BARE ticker (the dex prefix is stripped), because
    HIP-3 venues are mixed: `xyz:`/`km:` are tokenized stocks/commodities, but
    `hyna:`/`cash:`/`flx:` also list crypto (`hyna:BTC`, `cash:ETH`).

    Order:
      1. commodity allowlist  → commodity
      2. equity allowlist     → equity
      3. native HL perp ticker (e.g. BTC, LINK, FARTCOIN) → crypto, so
         `hyna:LINK` is gated by BTC, not SP500
      4. any OTHER HIP-3 namespaced coin → equity — a tokenized stock the
         allowlist doesn't enumerate (xyz:SNDK, xyz:CBRS). The old code
         defaulted these to crypto and gated SanDisk by BTC's trend.
      5. bare unknown (no dex prefix) → crypto (main dex is all crypto)
    """
    raw = (coin or "")
    namespaced = ":" in raw
    bare = raw.split(":", 1)[-1].upper() if namespaced else raw.upper()
    if bare in _COMMODITY_COINS:
        return "commodity"
    if bare in _FOREIGN_INDICES:
        # Own-trend (commodity path): a foreign index follows its own market, not
        # the US SP500 proxy used for the `equity` class.
        return "commodity"
    if bare in _EQUITY_COINS:
        return "equity"
    # A nested probe must not resolve an unknown ticker through the universe
    # HTTP cache.  BTC is the explicit crypto proxy; every other unresolved
    # name needs the already-captured ticker set or a proven allowlist class.
    if _candle_read_only():
        if bare == CRYPTO_PROXY and not namespaced:
            return "crypto"
        tickers = _snapshot_cache_value("crypto_tickers_cache")
        if tickers is None and namespaced:
            # A namespaced ticker cannot be proven crypto without the captured
            # native-perp set.  Do not guess equity (or fetch the universe).
            raise SnapshotOnlyMarketError(
                f"asset-class snapshot is unavailable for {raw}")
        if tickers is not None and not isinstance(
                tickers, (set, frozenset, list, tuple)):
            raise SnapshotOnlyMarketError(
                f"asset-class snapshot is unavailable for {raw}")
        if tickers and bare in tickers:
            return "crypto"
        if namespaced:
            # An empty/missing captured set is not evidence that an unknown
            # namespaced market is equity.  Only a non-empty captured universe
            # can support the legacy unknown-namespaced fallback.
            if not tickers:
                raise SnapshotOnlyMarketError(
                    f"asset-class snapshot is unavailable for {raw}")
            return "equity"
        # Bare unknown tickers are main-dex crypto by contract.
        return "crypto"
    tickers = _native_crypto_tickers()
    if tickers and bare in tickers:
        return "crypto"
    if namespaced:
        return "equity"
    return "crypto"


def _trend_from_closes(closes: list[float]) -> Regime:
    """EMA20 vs EMA50 + slope. Returns 'neutral' if the series is too short
    or the move isn't clear enough either way (the deliberate sit-out case)."""
    if len(closes) < 50:
        return "neutral"
    fast = ema(closes, 20)
    slow = ema(closes, 50)
    if len(fast) < _SLOPE_LOOKBACK + 1 or len(slow) < 1:
        return "neutral"
    f_now, s_now = fast[-1], slow[-1]
    f_prev = fast[-(_SLOPE_LOOKBACK + 1)]
    if f_prev == 0:
        return "neutral"
    slope = (f_now - f_prev) / abs(f_prev)
    if f_now > s_now and slope > _SLOPE_UP:
        return "up"
    if f_now < s_now and slope < _SLOPE_DOWN:
        return "down"
    return "neutral"


def _detect_for_proxy(proxy: str) -> Regime:
    """Network path — fetch candles for `proxy`, compute trend.
    Wrapped by `detect_regime` for caching."""
    if _candle_read_only():
        raise SnapshotOnlyMarketError(
            f"regime candle snapshot is unavailable for {proxy}")
    try:
        candles = fetch_hl_candles(proxy, interval="1h", count=100)
        if not candles:
            return "neutral"
        closes = [float(c.c) for c in candles]
        return _trend_from_closes(closes)
    except Exception as e:
        logger.warning(f"[regime] candle fetch failed for {proxy}: {e}")
        return "neutral"


def detect_regime(coin: str, *, force: bool = False) -> Regime:
    """Return the regime applicable to a trade in `coin`. Cached for TTL.

    `force=True` bypasses the cache (used by tests + the operator console)."""
    klass = classify_asset(coin)
    if _candle_read_only():
        # `force=True` is a legacy request to bypass the live cache.  It must
        # not turn a nested probe into a fresh market read.
        if klass == "equity":
            own = _snapshot_cached(
                "regime_cache", REGIME_TTL_S,
                f"own regime snapshot {coin}", key=coin)
            if own != "neutral":
                return own
            proxy = EQUITY_PROXY
        elif klass == "commodity":
            proxy = coin if ":" in coin else coin.upper()
        else:
            proxy = CRYPTO_PROXY
        return _snapshot_cached(
            "regime_cache", REGIME_TTL_S,
            f"regime snapshot {proxy}", key=proxy)
    if klass == "commodity":
        # HIP-3 commodity names are case-sensitive (`xyz:GOLD`, never `XYZ:GOLD`).
        # For non-HIP-3 bare names there isn't a working commodity perp on the
        # main dex, but `upper()` on a bare name was the prior convention.
        proxy = coin if ":" in coin else coin.upper()
    elif klass == "equity":
        # FIX #3 (2026-06-02 audit): equities previously ALL inherited one proxy
        # (xyz:SP500). That mis-gated individual names — e.g. a stock ripping while
        # SP500 was flat got "neutral/down" and its long was blocked. Now each
        # equity is gated by ITS OWN trend; SP500 is only the fallback when the
        # name's own candles are missing/thin (off-hours). Best of both: per-name
        # accuracy with a macro safety net.
        now = time.time()
        cached_own = _regime_cache.get(coin)
        if not force and cached_own and (now - cached_own[1]) < REGIME_TTL_S:
            if cached_own[0] != "neutral":
                return cached_own[0]
        else:
            own = _detect_for_proxy(coin)  # the coin's OWN 1h candles
            _regime_cache[coin] = (own, time.time())
            if own != "neutral":
                return own
        proxy = EQUITY_PROXY  # own-trend unclear/thin -> fall back to macro
    else:
        proxy = CRYPTO_PROXY

    now = time.time()
    cached = _regime_cache.get(proxy)
    if not force and cached and (now - cached[1]) < REGIME_TTL_S:
        return cached[0]
    regime = _detect_for_proxy(proxy)
    _regime_cache[proxy] = (regime, now)
    return regime


def regime_snapshot() -> Dict[str, Dict[str, object]]:
    """Operator-facing summary: every cached proxy + its regime + cache age."""
    now = time.time()
    return {
        proxy: {"regime": regime, "age_s": round(now - ts, 1)}
        for proxy, (regime, ts) in _regime_cache.items()
    }


# ---------------------------------------------------------------------------
# Broad-tape activity (quiet-tape entry gate, 2026-09-10)
# ---------------------------------------------------------------------------
# The 09-05/06/07 bleed (−$106.81 = 99% of the 30d loss) hit on the QUIETEST
# broad tape of the month: BTC trailing-24h realized vol 0.76–1.37% vs a
# ~2.0% monthly median, with |24h drift| < 1.6%. On a flat broad tape the
# book's long entries at 5x became coin flips. Per-coin versions of this
# condition were measured and rejected (alt vol median 8.1% vs BTC 2.1% —
# a coin-vol gate never fires; the coin's directional condition is already
# enforced by the LLM/perception pipeline), so BTC is the
# "broad-tape-active" proxy. Consumed by quiet_tape_gate (risk_gates.py);
# initial thresholds from the 2D sweep (scratch/_quiet_tape_sweep.py):
# vol 2.5% / drift 2.0%. WATCHLIST §B.17.
_TAPE_TTL_S = 300  # 5min — same cadence as REGIME_TTL_S
_TAPE_MIN_BARS = 200  # fail-safe: < ~16h of 5m history → no opinion
_TAPE_NET6H_BARS = 72  # 6h of 5m bars — the lane fast-arm window (t_2e23804b)
_TAPE_WINDOW_BARS = 290  # ~24h of 5m bars — the drift/vol window (289 steps)
_TAPE_WHIP_LOOKBACK_BARS = 144  # 12h — trail window of the drift_min12 min (t_59ab9009)
_TAPE_B1H_STEPS = 12  # 12 × 5m bars = 1h — the bounce view (t_59ab9009)
_TAPE_LOW_LOOKBACK_BARS = 48  # 4h of 5m bars — window of the local-low clock
_TAPE_FETCH_BARS = _TAPE_WINDOW_BARS + _TAPE_WHIP_LOOKBACK_BARS  # 434 = 36h
_tape_cache: Tuple[Optional[Dict[str, Any]], float] = (None, 0.0)


# Alt-basket broad-tape defaults (2026-09-11, WATCHLIST §B.17 alt variant).
# The basket = the tape the bot actually trades: main-dex perps (no dex
# prefix), BTC excluded, blocklist excluded, 24h-vol floored, top-N by vol.
# Equal-weight index of the aligned 5m closes, same vol/drift math as BTC.
# Thresholds from scratch/_quiet_tape_alt_sweep_corrected.py (same 516
# pairs / 3 sub-windows as the BTC sweep, with the corrected sub-window
# criterion — the inherited script's `d3 >= 0` check was sign-flipped vs
# its own docstring): the vol axis is the protective lever, vol<4.5 is the
# conservative vol row with a net-negative blocked cohort. Shipped anchor
# vol 4.5 / drift 2.0 is the TIGHTEST drift cell on that row (n=50, blocked
# cohort −$52.20, avg win +$1.04 vs avg loss −$3.48; mid-window blocked P/L
# +$0.18 ≈ noise). Note the BTC cell 2.5/2.0 does NOT survive the corrected
# criterion either (mid-window blocked P/L +$3.62) — pre-existing, logged
# for the owner. The alt variant ships shadow-first regardless.
_ALT_BASKET_DEFAULT_N = 8
_ALT_BASKET_DEFAULT_VOL_FLOOR = 10_000_000.0
_ALT_BASKET_EXCLUDE = frozenset(["BTC"])
_alt_basket_cache: Tuple[Optional[Dict[str, float]], float] = (None, 0.0)
_alt_basket_cache_provenance = None


def alt_basket_tape_activity(
    force: bool = False,
    basket_size: int = _ALT_BASKET_DEFAULT_N,
    vol_floor: float = _ALT_BASKET_DEFAULT_VOL_FLOOR,
    blocklist: Optional[Tuple[str, ...]] = None,
) -> Optional[Dict[str, float]]:
    """Trailing-24h alt-basket broad-tape activity: {"vol": %, "drift": %}.

    Same contract as ``btc_tape_activity`` (vol = pstdev of 5m log-returns
    × sqrt(288) × 100 dailyized; drift = net % over the window) but on an
    EQUAL-WEIGHT index of the top-``basket_size`` main-dex alts by 24h
    volume (BTC excluded, blocklist excluded, vol-floored) — the tape the
    bot actually trades, not BTC. Coins with < 100 bars in the window drop
    out of the index (a thin/delisted name can't move the read); if fewer
    than 2 coins have history the read is None. Lookback-only; a fetch
    failure or data gap returns None and the consuming gate MUST pass with
    no opinion (a gap can never block a trade). Cached for ``_TAPE_TTL_S``;
    ``force=True`` bypasses the cache.
    """
    global _alt_basket_cache, _alt_basket_cache_provenance
    if _candle_read_only():
        # The legacy cache has no basket-size/volume-floor/blocklist provenance.
        # Do not reuse a default-basket value for a different requested basket.
        try:
            requested = (
                int(basket_size), float(vol_floor),
                tuple(str(b).upper() for b in (blocklist or ())),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise SnapshotOnlyMarketError(
                "alt-basket snapshot parameters are invalid") from exc
        provenance = _snapshot_cache_value("alt_basket_cache_provenance")
        if provenance != requested:
            raise SnapshotOnlyMarketError(
                "alt-basket snapshot parameters do not match the cached value")
        return _snapshot_cached(
            "alt_basket_cache", _TAPE_TTL_S, "alt-basket tape snapshot")
    now = time.time()
    cached, ts = _alt_basket_cache
    if not force and cached is not None and (now - ts) < _TAPE_TTL_S:
        return cached
    try:
        from hermes_trader.client.universe import get_universe
        uni = get_universe()
        cands = [
            m for m in uni
            if m.get("type") == "perp"
            and not m.get("dex")
            and m.get("coin") not in _ALT_BASKET_EXCLUDE
            and m.get("coin", "").upper() not in (
                (b or "").upper() for b in (blocklist or ())
            )
            and float(m.get("dayNtlVlm") or 0) >= vol_floor
        ]
        cands.sort(key=lambda m: float(m.get("dayNtlVlm") or 0), reverse=True)
        basket = [m["coin"] for m in cands[: max(1, int(basket_size))]]
        if not basket:
            return None
    except Exception as e:
        logger.warning(f"[regime] alt-basket universe fetch failed: {e}")
        return None
    series = {}
    for coin in basket:
        try:
            candles = fetch_hl_candles(coin, interval="5m", count=290)
        except Exception as e:
            logger.warning(f"[regime] alt-basket tape fetch failed for {coin}: {e}")
            continue
        closes = [float(c.c) for c in candles if float(c.c) > 0]
        if len(closes) >= 100:
            series[coin] = closes
    if len(series) < 2:
        return None
    L = min(len(v) for v in series.values())
    if L < 100:
        return None
    idx = [
        sum(v[-L:][i] / v[-L:][0] for v in series.values()) / len(series)
        for i in range(L)
    ]
    rets = [math.log(idx[i] / idx[i - 1]) for i in range(1, L)]
    vol = statistics.pstdev(rets) * math.sqrt(288) * 100
    drift = (idx[-1] / idx[0] - 1) * 100
    _alt_basket_cache = ({"vol": vol, "drift": drift}, now)
    _alt_basket_cache_provenance = (
        int(basket_size), float(vol_floor),
        tuple(str(b).upper() for b in (blocklist or ())),
    )
    return _alt_basket_cache[0]


# Alt-basket TREND read (2026-09-27, WATCHLIST §C.16 regime-divergence shadow).
# The quiet_tape gate already measures the alt basket's LOUDNESS; this is the
# missing TREND-axis twin: run the same EMA20/50+slope classifier used for BTC
# over the equal-weight basket index (same construction as
# ``alt_basket_tape_activity``). Motivation: crypto coins' regime label comes
# from BTC alone (CRYPTO_PROXY), while the equity class already got per-name
# trending in FIX #3 — in a decoupled tape (BTC flat, alts ripping) every alt
# long carries BTC's "neutral/down" and pays the counter-regime bar. This read
# is ANNOTATION-ONLY for now: it never blocks; the accrual answers whether a
# coin/basket-aware release would have helped before any gate change.
_alt_basket_regime_cache: Tuple[Optional[str], float] = (None, 0.0)


def alt_basket_regime(force: bool = False) -> Optional[str]:
    """EMA20/50+slope trend of the equal-weight alt-basket index (1h).

    Returns 'up'/'down'/'neutral', or None on a data gap (a gap is
    no-opinion, never a verdict). Reuses the basket construction of
    ``alt_basket_tape_activity`` but fetches 1h candles so the classifier
    runs on the same timeframe as ``_detect_for_proxy``. Cached for
    REGIME_TTL_S; ``force=True`` bypasses the cache.
    """
    global _alt_basket_regime_cache
    if _candle_read_only():
        return _snapshot_cached(
            "alt_basket_regime_cache", REGIME_TTL_S,
            "alt-basket regime snapshot")
    now = time.time()
    cached, ts = _alt_basket_regime_cache
    if not force and cached is not None and (now - ts) < REGIME_TTL_S:
        return cached
    try:
        from hermes_trader.client.universe import get_universe
        uni = get_universe()
        cands = [
            m for m in uni
            if m.get("type") == "perp"
            and not m.get("dex")
            and m.get("coin") not in _ALT_BASKET_EXCLUDE
            and float(m.get("dayNtlVlm") or 0) >= _ALT_BASKET_DEFAULT_VOL_FLOOR
        ]
        cands.sort(key=lambda m: float(m.get("dayNtlVlm") or 0), reverse=True)
        basket = [m["coin"] for m in cands[:_ALT_BASKET_DEFAULT_N]]
    except Exception as e:
        logger.warning(f"[regime] alt-basket regime universe fetch failed: {e}")
        return None
    series = {}
    for coin in basket:
        try:
            candles = fetch_hl_candles(coin, interval="1h", count=60)
        except Exception as e:
            logger.warning(f"[regime] alt-basket regime fetch failed for {coin}: {e}")
            continue
        closes = [float(c.c) for c in candles if float(c.c) > 0]
        if len(closes) >= 50:
            series[coin] = closes
    if len(series) < 2:
        return None
    L = min(len(v) for v in series.values())
    idx = [sum(v[-L:][i] / v[-L:][0] for v in series.values()) / len(series)
           for i in range(L)]
    regime = _trend_from_closes(idx)
    _alt_basket_regime_cache = (regime, now)
    return regime


def regime_divergence(coin: str) -> Dict[str, Any]:
    """Shadow annotation: all three trend reads + divergence flags.

    NEVER affects a gate verdict — callers attach the dict to gate results /
    Trade result lines for accrual only (WATCHLIST §C.16). A fetch failure
    yields nulls ("gap"), never an exception path into execution. Fields:
      btc_regime         BTC-proxy trend (what crypto entries are gated by)
      alt_basket_regime  trend of the equal-weight top-alts index
      coin_regime        the coin's OWN 1h EMA trend (mirror of the equity
                         FIX #3 logic; 'n/a' for non-crypto classes, which
                         already gate on their own trend or a macro fallback)
      btc_vs_alt_diverged   up/down disagreement between the two macro reads
      coin_vs_btc_diverged  the trade-relevant divergence: coin's own trend
                         vs the BTC label actually gating it
    """
    snapshot_only = _candle_read_only()
    out: Dict[str, Any] = {"btc_regime": None, "alt_basket_regime": None,
                           "coin_regime": None,
                           "btc_vs_alt_diverged": False,
                           "coin_vs_btc_diverged": False}
    try:
        btc = _detect_cached(CRYPTO_PROXY)
        alt = alt_basket_regime()
        out["btc_regime"] = btc
        out["alt_basket_regime"] = alt
        klass = classify_asset(coin)
        if klass == "crypto":
            # The coin's own 1h trend, cached separately from the proxy cache
            # so this annotation can never poison detect_regime()'s verdict.
            global _own_trend_shadow_cache
            now = time.time()
            if snapshot_only:
                own = _snapshot_cached(
                    "own_trend_shadow_cache", REGIME_TTL_S,
                    f"own-trend snapshot {coin}", key=coin)
            else:
                hit = _own_trend_shadow_cache.get(coin)
                if hit and (now - hit[1]) < REGIME_TTL_S:
                    own = hit[0]
                else:
                    own = _detect_for_proxy(coin if ":" in coin else coin.upper())
                    _own_trend_shadow_cache[coin] = (own, now)
            out["coin_regime"] = own
        else:
            out["coin_regime"] = "n/a"
        trended = {"up", "down"}
        if btc in trended and alt in trended and btc != alt:
            out["btc_vs_alt_diverged"] = True
        own = out["coin_regime"]
        if own in trended and btc in trended and own != btc:
            out["coin_vs_btc_diverged"] = True
    except Exception as e:  # annotation must never break a decision path
        if snapshot_only:
            raise
        logger.debug(f"[regime] divergence annotation failed for {coin}: {e}")
    return out


_own_trend_shadow_cache: Dict[str, Tuple[str, float]] = {}


def _detect_cached(proxy: str) -> Optional[str]:
    """Read the shared proxy regime cache; compute (and cache) on miss."""
    if _candle_read_only():
        return _snapshot_cached(
            "regime_cache", REGIME_TTL_S,
            f"regime snapshot {proxy}", key=proxy)
    now = time.time()
    hit = _regime_cache.get(proxy)
    if hit and (now - hit[1]) < REGIME_TTL_S:
        return hit[0]
    regime = _detect_for_proxy(proxy)
    _regime_cache[proxy] = (regime, now)
    return regime


def btc_tape_activity(force: bool = False) -> Optional[Dict[str, float]]:
    """Trailing-24h BTC broad-tape activity: {"vol", "drift", "net6h",
    "btc1h", "drift_min12", "low4h_age_min"} (%, None where noted).

    vol    = pstdev of 5m log-returns × sqrt(288) × 100 (dailyized %),
    drift  = (last close / first close − 1) × 100 (% over the ~24h window),
    net6h  = (last close / close 72 bars back − 1) × 100 — the SHORT-window
             momentum view of the SAME 290 bars (no extra price call). Added
             2026-10-30 for the aligned-short lane's fast arm (board
             t_2e23804b): the 24h drift is a lagging confirmation that can sit
             9h behind a fresh dump, the 6h net is the onset trigger.
    btc1h  = (last close / close 12 bars back − 1) × 100 — the bounce view
             (whip_bounce tag input, t_59ab9009).
    drift_min12 = min of the SAME 24h-drift reading over the last 12h of
             eval points (drift at k for k in the trailing 144 bars). When
             drift ≈ drift_min12 the tape is at the EXTREME of its own day —
             a crash in progress / flash bottom, the regime where aligned
             shorts stop out on V-rebounds (11-09 cluster, t_1f3114cc); when
             drift sits well above it, the drop is a day old and grinding.
             None if history is shorter than the 36h needed to trail it —
             every pre-existing consumer reads vol/drift (net6h/btc1h/
             drift_min12/low4h_age_min are inert extras), and consumers of the new keys
             must treat None as no-opinion, never as a signal.

    low4h_age_min = minutes since the lowest 5m LOW inside the trailing 4h
             (48 bars) — the FRONT clock of a decline. 0 = printing a new
             local low now (the drop is still advancing); large = the front
             passed hours ago. Consumer: the stale-depth guard on the
             tape-armed short admit (executor). None on a short window.

    All lookback-only (no lookahead beyond the still-forming last 5m bar's
    close, which is the live price). Returns None on a data gap (fetch
    failure or insufficient history) — the consuming gate MUST pass with no
    opinion: a data gap can never block a trade. Cached for `_TAPE_TTL_S`;
    `force=True` bypasses the cache (tests / operator).
    """
    global _tape_cache
    if _candle_read_only():
        return _snapshot_cached("tape_cache", _TAPE_TTL_S, "BTC tape snapshot")
    now = time.time()
    cached, ts = _tape_cache
    if not force and cached is not None and (now - ts) < _TAPE_TTL_S:
        return cached
    try:
        candles = fetch_hl_candles(CRYPTO_PROXY, interval="5m", count=_TAPE_FETCH_BARS)
    except Exception as e:
        logger.warning(f"[regime] tape-activity fetch failed for {CRYPTO_PROXY}: {e}")
        return None
    if not candles:
        return None
    closes = [float(c.c) for c in candles if float(c.c) > 0]
    if len(closes) < _TAPE_MIN_BARS:
        return None
    w = closes[-_TAPE_WINDOW_BARS:] if len(closes) >= _TAPE_WINDOW_BARS else closes
    rets = [math.log(w[i] / w[i - 1]) for i in range(1, len(w))]
    vol = statistics.pstdev(rets) * math.sqrt(288) * 100
    drift = (w[-1] / w[0] - 1) * 100
    net6h = ((w[-1] / w[-_TAPE_NET6H_BARS - 1] - 1) * 100
             if len(w) > _TAPE_NET6H_BARS else None)
    btc1h = ((w[-1] / w[-_TAPE_B1H_STEPS - 1] - 1) * 100
             if len(w) > _TAPE_B1H_STEPS else None)
    # drift at the same 289-step offset, at each eval point in the last 12h
    steps = _TAPE_WINDOW_BARS - 1
    drift_min12 = None
    if len(closes) >= steps + 1 + _TAPE_WHIP_LOOKBACK_BARS:
        drift_min12 = min(
            (closes[k] / closes[k - steps] - 1) * 100
            for k in range(len(closes) - _TAPE_WHIP_LOOKBACK_BARS, len(closes)))
    # Minutes since the lowest 5m LOW of the trailing 4h: the FRONT clock of
    # the decline. 0 = a new local low is printing now; large = nothing has
    # made a new low for hours, so what is left to short is the rebound, not
    # the follow-through. Measured on the 2026-11-21 cohort: the seven
    # pre-dawn shorts entered at low-age 0-10 (all profitable); the nine
    # 05:13-06:14 knives entered at 60-120. Stale+deep+6h-already-realized
    # carries the damage; shallow+stale (the grind) does not — hence this is
    # one input to a three-scalar cell, never a verdict on its own.
    low4h_age_min = None
    try:
        seg = [float(c.l) for c in candles[-_TAPE_LOW_LOOKBACK_BARS:]
               if float(c.c) > 0]
        if len(seg) == _TAPE_LOW_LOOKBACK_BARS:
            k = min(range(len(seg)), key=lambda j: seg[j])
            low4h_age_min = float((len(seg) - 1 - k) * 5)
    except (AttributeError, TypeError, ValueError):
        low4h_age_min = None  # an unreadable LOW column costs this key only
    _tape_cache = ({"vol": vol, "drift": drift, "net6h": net6h,
                    "btc1h": btc1h, "drift_min12": drift_min12,
                    "low4h_age_min": low4h_age_min}, now)
    return _tape_cache[0]


def tape_eval(scalars: Optional[Dict[str, Any]],
              cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Which tape STATE clause fires, evaluated the same way everywhere.

    Pure — no I/O, no config singleton. Takes the scalars from
    ``btc_tape_activity()`` ({"vol","drift","net6h",...}) plus a config sub-block
    and answers the clause questions, so every tape-armed consumer (the
    aligned-short lane arm, board t_2e23804b, and later the state_admission
    band, board t_860f95f8) speaks ONE vocabulary and ONE boundary convention
    while keeping its OWN thresholds, its OWN clause mix and its OWN fail
    policy. Sharing the evaluator is safe; sharing the ARM is not — the lane
    fires in the deep-drift dump that the state_admission short clause exists
    to refuse, so the thresholds must stay apart (measured: that clause's
    cohort below -2% is -84.25/WR 25%, the lane cohort there is +100.48).

    Key vocabulary (shared names, per-consumer values):
      btc24_min_pct   lower bound on trail-24h drift, INCLUSIVE  (>=)
      btc24_max_pct   upper bound on trail-24h drift, EXCLUSIVE  (<)
                      -> the half-open band [min, max) the state_admission
                         clause already uses; unset bound = no bound.
                         This same key ALSO answers a second, WHOLE-ARM
                         question — see ``depth_exceeded`` below. Two
                         readings of one number: band MEMBERSHIP (does this
                         tape sit in my band) vs tape DEPTH (is it deeper
                         than I will ever trade in).
      vol_min_pct     dailyized tape vol must be >= this (vol expansion);
                      unset = the confirmed clause is not configured
      net6h_max_pct   6h net must be <= this (dump ONSET), INCLUSIVE;
                      unset = the fast clause is not configured

    Missing data only ever REMOVES: a bound with no scalar can never be
    satisfied, so no clause arms on a gap. Unset keys mean the clause is not
    in play at all (False), never "unbounded". Returns
      {"drift","vol","net6h","band_hit","confirmed_dump","fast_arm",
       "depth_exceeded","missing":[scalar keys with no read]}.

    ``depth_exceeded`` = the tape is DEEPER than ``btc24_min_pct`` (drift <
    min, INCLUSIVE pass: drift == min is not exceeded). It exists because a
    band bound is not a ceiling: a consumer with two OR'd arm clauses keeps
    firing through the other clause, so a ceiling expressed only as band
    membership is a NO-OP (measured on the aligned-short lane, 2026-10-30:
    sweeping btc24_min_pct −6.0…−3.0 changed nothing while the fast clause
    stayed live, because both clauses co-fire in a real dump). Consumers that
    want the ceiling read this flag and idle the whole arm; consumers that
    want a band read band_hit and ignore the flag. Unset bound = always False,
    so the flag is inert for anyone not configuring the key.
    """
    sc = scalars if isinstance(scalars, dict) else {}
    cf = cfg if isinstance(cfg, dict) else {}

    def _num(src: Dict[str, Any], key: str) -> Optional[float]:
        raw = src.get(key)
        if raw is None:
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    drift = _num(sc, "drift")
    vol = _num(sc, "vol")
    net6h = _num(sc, "net6h")
    mn = _num(cf, "btc24_min_pct")
    mx = _num(cf, "btc24_max_pct")
    vol_min = _num(cf, "vol_min_pct")
    net6h_max = _num(cf, "net6h_max_pct")

    # No band configured at all -> band_hit is False, not "unbounded yes":
    # a consumer that never sets btc24_*_pct must not silently match.
    band_hit = False
    if drift is not None and (mn is not None or mx is not None):
        band_hit = True
        if mn is not None:
            band_hit = drift >= mn
        if band_hit and mx is not None:
            band_hit = drift < mx

    confirmed = (band_hit and vol_min is not None
                 and vol is not None and vol >= vol_min)
    fast = net6h_max is not None and net6h is not None and net6h <= net6h_max
    # Whole-arm reading of btc24_min_pct (see docstring): "is the tape deeper
    # than I will trade at all". Deliberately NOT folded into band_hit — a
    # band consumer must keep its half-open membership test, while an
    # arm consumer needs this to override EVERY OR'd clause (folding it into
    # the band alone leaves the other clauses firing, which measured as a
    # no-op). Missing drift can never trip a ceiling it cannot see.
    depth_exceeded = mn is not None and drift is not None and drift < mn

    return {
        "drift": drift,
        "vol": vol,
        "net6h": net6h,
        "band_hit": band_hit,
        "confirmed_dump": confirmed,
        "fast_arm": fast,
        "depth_exceeded": depth_exceeded,
        "missing": [k for k, v in (("drift", drift), ("vol", vol),
                                   ("net6h", net6h)) if v is None],
    }


# BTC 1h close series for the state_admission tape-state stamp (t_860f95f8,
# 2026-10-30). The underlying fetch_hl_candles keeps a rolling window per
# coin+interval at flat weight 20 — this rides the SAME price call cadence
# as the 5m tape read, so it is a new candle window, not new API budget.
_tape_hist_cache: Tuple[Optional[list], float] = (None, 0.0)
_TAPE_HIST_TTL_S = 300


def btc_tape_history(count: int = 216, force: bool = False) -> Optional[list]:
    """BTC 1h bars as ``[(bar_start_ms, close), ...]`` oldest-first, or None
    on a data gap.

    Consumed by ``risk_gates.tape_state_stamp`` to build the trail-24h drift
    series and the up-crossing clocks for the ``state_admission.short``
    tape-state stamp. 1h granularity by design: a drift-level crossing is a
    slow event and the clocks are 12h/48h, so +/-1h age resolution is ample.
    Fail-open consumer: the stamp degrades to ``no-history`` on a gap —
    tape-state is log-only and can never change a verdict. Gaps are not
    cached (next call retries); ``force=True`` bypasses the cache.
    """
    global _tape_hist_cache
    if _candle_read_only():
        history = _snapshot_cached(
            "tape_hist_cache", _TAPE_HIST_TTL_S,
            "BTC tape-history snapshot")
        if history is None:
            return None
        # Do not let list() turn a malformed mapping/set/scalar into a valid
        # history before the strict admission validator sees it.
        if not isinstance(history, (list, tuple)):
            raise SnapshotOnlyMarketError(
                "BTC tape-history snapshot has an invalid container")
        return list(history)
    now = time.time()
    cached, ts = _tape_hist_cache
    if not force and cached is not None and (now - ts) < _TAPE_HIST_TTL_S:
        return cached
    try:
        candles = fetch_hl_candles(CRYPTO_PROXY, interval="1h", count=count)
    except Exception as e:
        logger.warning(f"[regime] tape-history fetch failed for {CRYPTO_PROXY}: {e}")
        return None
    out = [(int(c.t), float(c.c)) for c in candles if float(c.c) > 0] if candles else None
    if out:
        _tape_hist_cache = (out, now)
    return out


# Per-coin tape cache for the quiet_tape momentum-release clause
# (2026-10-06, WATCHLIST §B.17). Gaps are NOT cached (next call retries).
_coin_tape_cache: Dict[str, Tuple[Optional[Dict[str, float]], float]] = {}


def coin_tape_activity(coin: str, force: bool = False) -> Optional[Dict[str, float]]:
    """Trailing-24h activity for ONE coin: {"vol": %, "drift": %}.

    Identical contract to ``btc_tape_activity`` (vol = pstdev of 5m
    log-returns × sqrt(288) × 100 dailyized; drift = net % over the ~24h
    window; lookback-only; None on a data gap or < ``_TAPE_MIN_BARS`` bars)
    but computed on the coin's own candles. Cached per coin for
    ``_TAPE_TTL_S``; ``force=True`` bypasses the cache (tests / operator).

    Consumed by the quiet_tape gate's momentum-release clause — the rip
    accrual (scratch/_quiet_tape_rip_accrual.py, 16 sole-block episodes /
    13 ripped) showed the gate's blind spot is the COIN's own momentum:
    every ripped episode sat on a coin already moving in the called
    direction while the BTC/alt tape read quiet."""
    if _candle_read_only():
        return _snapshot_cached(
            "coin_tape_cache", _TAPE_TTL_S,
            f"coin tape snapshot {coin}", key=coin)
    now = time.time()
    hit = _coin_tape_cache.get(coin)
    if not force and hit is not None and (now - hit[1]) < _TAPE_TTL_S:
        return hit[0]
    try:
        candles = fetch_hl_candles(coin, interval="5m", count=290)
    except Exception as e:
        logger.warning(f"[regime] coin-tape fetch failed for {coin}: {e}")
        return None
    if not candles:
        return None
    closes = [float(c.c) for c in candles if float(c.c) > 0]
    if len(closes) < _TAPE_MIN_BARS:
        return None
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    vol = statistics.pstdev(rets) * math.sqrt(288) * 100
    drift = (closes[-1] / closes[0] - 1) * 100
    out = {"vol": vol, "drift": drift}
    _coin_tape_cache[coin] = (out, now)
    return out
