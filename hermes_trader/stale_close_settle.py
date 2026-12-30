"""Settle exchange-side closes the moment the DSL drops a stale tracker.

A CLOSE row is written ONLY from the executor's close path
(``close_position_market`` → ``record_close``). When an exit happens WITHOUT
that path running — most importantly an exchange-side SL/TP trigger fill that
the DSL engine later drops as a "stale tracker" (``rehydrate_from_exchange``)
— the ledger keeps the position OPEN forever, no realized outcome is booked,
and NO loss cooldown arms. Observed live 2026-09-13: ZETA long stopped on
exchange at 14:31:28 UTC (−$11.92), tracker dropped as stale at 14:33:47, no
CLOSE row and no cooldown until the next process start ran
``_reconcile_ledger_closes`` — during which FIL-style re-chases on the same
names went unblocked.

The startup reconcile stays as the backstop; this module closes that gap at
the moment of detection instead of waiting for a restart:

1. ``dsl_exit.rehydrate_from_exchange`` reports each dropped tracker's entry
   context (entry px/time/size/leverage — deleted from the registry, so it
   must be captured there).
2. This module pulls the authoritative ``userFills``, attributes ONE closing
   fill to the dropped position, and books a reconcile-style CLOSE through
   the same conventions as the startup backfill (identical PnL formula,
   ``backfilled: true`` marker) plus the outcome-store record so win-rate /
   payoff stats see it immediately.
3. A losing settled close arms the loss cooldown exactly like the executor's
   stop-loss path (``stop_loss_cooldown_min`` for a max_loss-class exit).

Conservative by construction, mirroring the startup reconcile and the
executor's ``no_fill_position_already_flat`` rule:

- NO fill evidence → nothing booked, no cooldown (a close can't be told from
  a flaky position read; the startup backfill stays the catch-all).
- MORE THAN ONE closing fill in the window (split fills) → aggregate them only
  when every fill carries an exchange ``closedPnl`` and sum to a loss;
  otherwise skip booking entirely.
- Any exception → log and move on; settlement must never break the loop.

Kept as a standalone importable module (NOT inside trading_loop.py, which
runs its whole startup sequence at import) so it can be unit-tested offline.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Same 2x-taker-fee estimate as executor.close_position_market and the startup
# _reconcile_ledger_closes backfill (fees_pct = 0.025 × 2 × lev) — stats treat
# all CLOSE rows identically.
FEES_PCT_PER_SIDE = 0.025


def _close_direction(side: str) -> str:
    return "Close Long" if side == "long" else "Close Short"


def _finite_float(value: Any) -> Optional[float]:
    """Return a finite float, rejecting booleans and malformed numerics."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if number == 0.0:
        # Do not turn a nonzero underflow into a valid zero/flat value.
        try:
            if Decimal(str(value)) != 0:
                return None
        except (InvalidOperation, TypeError, ValueError, OverflowError):
            return None
    return number


def _positive_float(value: Any) -> Optional[float]:
    number = _finite_float(value)
    return number if number is not None and number > 0 else None


def _positive_leverage(value: Any) -> Optional[int]:
    """Parse leverage without silently truncating fractional/boolean values."""
    number = _finite_float(value)
    if number is None or number <= 0 or not number.is_integer():
        return None
    return int(number)


def _timestamp_ms(value: Any) -> Optional[int]:
    """Return a positive integer millisecond timestamp without float truncation."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or value <= 0 or not value.is_integer():
            return None
        return int(value)
    if isinstance(value, str):
        if not value.isascii() or not value.isdigit():
            return None
        try:
            number = int(value)
        except ValueError:
            return None
        return number if number > 0 else None
    number = _finite_float(value)
    if number is None or number <= 0 or not number.is_integer():
        return None
    return int(number)


def _entry_time_seconds(rec: Dict[str, Any]) -> Optional[float]:
    """Parse legacy entry time while rejecting present malformed values."""
    if not isinstance(rec, dict):
        return None
    raw = rec.get("entry_time")
    if raw is None or (isinstance(raw, str) and raw == ""):
        return 0.0
    value = _finite_float(raw)
    return value if value is not None and value >= 0 else None


def _fill_list(value: Any) -> Optional[List[Dict[str, Any]]]:
    """Accept only a fill sequence; malformed responses cannot trigger estimates.

    ``None`` is a present response value, not an empty fill list.  Treating it
    as empty would turn a malformed endpoint response into permission to book
    a mid-price estimate.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        return None
    if any(not isinstance(fill, dict) for fill in value):
        return None
    return list(value)


def _fill_sizes_reconcile(fills: List[Dict[str, Any]], expected: Any) -> bool:
    """Reconcile actual fill sizes without a broad absolute epsilon.

    The comparison uses the original numeric lexemes where possible.  A
    fixed 1e-6 tolerance is unsafe for micro-positions: it can accept a fill
    for half the requested size.  Only float-rounding-scale differences are
    tolerated, relative to the expected size with a tiny absolute floor.
    """
    expected_id = _numeric_identity(expected)
    if expected_id is None or expected_id <= 0:
        return False
    total = Decimal(0)
    try:
        for fill in fills:
            value = _numeric_identity(fill.get("sz"))
            if value is None or value <= 0:
                return False
            total += value
        tolerance = max(Decimal("1e-12"), abs(expected_id) * Decimal("1e-9"))
        return abs(total - expected_id) <= tolerance
    except (ArithmeticError, TypeError, ValueError, OverflowError):
        return False


def _validate_ledger_jsonl() -> None:
    """Reject corrupt or incomplete settlement evidence before appending.

    An event label alone is not a usable ledger row.  OPEN/CLOSE/SCALE_OUT rows
    must carry the identity fields used by reconciliation and dedupe; malformed
    numeric fields fail closed rather than being treated as missing evidence.
    """
    from hermes_trader import ledger

    try:
        handle = open(ledger.LEDGER_FILE, "r", encoding="utf-8")
    except FileNotFoundError:
        return
    with handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (TypeError, ValueError) as e:
                raise ValueError(f"malformed ledger row {line_no}") from e
            if not isinstance(row, dict):
                raise ValueError(f"non-object ledger row {line_no}")
            event = row.get("event")
            if not isinstance(event, str) or not event:
                raise ValueError(f"ledger row {line_no} has no event")
            if event not in {"OPEN", "CLOSE", "SCALE_OUT"}:
                continue
            if (not isinstance(row.get("coin"), str) or not row.get("coin")
                    or row.get("side") not in ("long", "short")):
                raise ValueError(f"ledger row {line_no} has invalid coin/side")
            if _positive_float(row.get("entry_px")) is None:
                raise ValueError(f"ledger row {line_no} has invalid entry_px")
            if event in {"CLOSE", "SCALE_OUT"}:
                if _positive_float(row.get("exit_px")) is None:
                    raise ValueError(f"ledger row {line_no} has invalid exit_px")
            if event == "OPEN":
                # An OPEN is settlement evidence only when its complete
                # position/notional/leverage identity is present.  In
                # particular, {"event": "OPEN"} must never authorize an append.
                if _positive_float(row.get("notional_usd")) is None:
                    raise ValueError(f"ledger row {line_no} is incomplete: notional_usd")
                if _positive_leverage(row.get("leverage")) is None:
                    raise ValueError(f"ledger row {line_no} is incomplete: leverage")
            if event == "CLOSE":
                for field in ("notional_usd", "realized_pnl_pct",
                              "realized_pnl_usd", "spot_pct", "leverage"):
                    if _finite_float(row.get(field)) is None:
                        raise ValueError(f"ledger row {line_no} is incomplete: {field}")
                if _positive_float(row.get("notional_usd")) is None:
                    raise ValueError(f"ledger row {line_no} has non-positive notional_usd")
                if _positive_leverage(row.get("leverage")) is None:
                    raise ValueError(f"ledger row {line_no} has invalid leverage")
            if event == "SCALE_OUT":
                if _positive_float(row.get("size_coin")) is None:
                    raise ValueError(f"ledger row {line_no} has invalid size_coin")
                if _positive_leverage(row.get("leverage")) is None:
                    raise ValueError(f"ledger row {line_no} has invalid leverage")
                source = row.get("source")
                if source not in ("tp_scale_out", "tp_scale_out_est"):
                    raise ValueError(f"ledger row {line_no} has invalid source")
                if source == "tp_scale_out" and _timestamp_ms(row.get("fill_ts_ms")) is None:
                    raise ValueError(f"ledger row {line_no} has invalid fill_ts_ms")
                if source == "tp_scale_out_est" and row.get("fill_ts_ms") is not None:
                    if _timestamp_ms(row.get("fill_ts_ms")) is None:
                        raise ValueError(f"ledger row {line_no} has invalid fill_ts_ms")
            # Validate every numeric field that can participate in PnL or
            # identity checks, while retaining nullable legacy optional fields.
            for field in ("leverage", "notional_usd", "realized_pnl_pct",
                          "realized_pnl_usd", "spot_pct", "fee_usd", "hold_minutes"):
                if field not in row or row[field] is None:
                    continue
                number = _finite_float(row[field])
                if number is None:
                    raise ValueError(f"ledger row {line_no} has invalid {field}")
                if field == "leverage" and (number <= 0 or not number.is_integer()):
                    raise ValueError(f"ledger row {line_no} has invalid leverage")
                if field == "notional_usd" and number <= 0:
                    raise ValueError(f"ledger row {line_no} has non-positive notional_usd")
                if field == "fee_usd" and number < 0:
                    raise ValueError(f"ledger row {line_no} has negative fee_usd")
            if event == "SCALE_OUT":
                for field in ("notional_usd", "realized_pnl_pct", "realized_pnl_usd",
                              "spot_pct", "fee_usd"):
                    if _finite_float(row.get(field)) is None:
                        raise ValueError(f"ledger row {line_no} is incomplete: {field}")


def _closed_pnl(f: Dict[str, Any]) -> Optional[float]:
    try:
        v = f.get("closedPnl")
        if v is None:
            return None
        number = _finite_float(v)
        return number
    except (TypeError, ValueError, OverflowError):
        return None


def _validated_scale_out_fills(
        fills: List[Dict[str, Any]], want_coin: str, want_dir: str,
        open_floor_ms: int, now_ms: int, size_delta: float, size_tol: float
) -> Optional[tuple]:
    """Return ``(size_matches, relevant_fills)`` or ``None`` on bad evidence.

    A malformed fill cannot be treated as a missing fill: doing so could make
    an estimate look authoritative and produce a settlement row.  Fills for a
    different coin/direction or outside the time window remain irrelevant.
    Relevant fills are retained even when their size does not match, so a
    partial/mismatched fill cannot silently fall through to an estimate.
    """
    candidates: List[Dict[str, Any]] = []
    relevant: List[Dict[str, Any]] = []
    for fill in fills:
        if not isinstance(fill, dict):
            return None
        fill_coin = fill.get("coin")
        fill_dir = fill.get("dir")
        if fill_coin is None or fill_dir is None:
            return None
        if fill_coin != want_coin or fill_dir != want_dir:
            continue
        fill_time_ms = _timestamp_ms(fill.get("time"))
        if fill_time_ms is None:
            return None
        if not (open_floor_ms < fill_time_ms <= now_ms + 60000):
            continue
        size = _positive_float(fill.get("sz"))
        price = _positive_float(fill.get("px"))
        closed_pnl = fill.get("closedPnl")
        if size is None or price is None:
            return None
        if closed_pnl is not None and _finite_float(closed_pnl) is None:
            return None
        relevant.append(fill)
        if abs(size - size_delta) <= size_tol:
            candidates.append(fill)
    return candidates, relevant


def _has_closed_pnl(fills: List[Dict[str, Any]]) -> bool:
    """True iff EVERY fill carries a parseable exchange closedPnl."""
    return bool(fills) and all(_closed_pnl(f) is not None for f in fills)


def _compute_record(rec: Dict[str, float], fills: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a CLOSE record from the dropped-position context + its fills.

    Identical formula to ``record_close``/the startup backfill (verified
    against live ledger CLOSE rows): leveraged PnL net of a 2x-taker-fee
    estimate. Uses the LAST fill as exit px and sums exchange closedPnl when
    every fill carries one (split-fill case).
    """
    if (not isinstance(rec, dict) or not isinstance(rec.get("coin"), str)
            or not rec.get("coin") or not fills):
        return None
    side = rec.get("side", "")
    if side not in ("long", "short"):
        return None
    entry_px = _positive_float(rec.get("entry_px"))
    leverage_raw = rec.get("leverage", 1)
    if leverage_raw is None or (isinstance(leverage_raw, str) and leverage_raw == ""):
        leverage_raw = 1
    lev = _positive_leverage(leverage_raw)
    raw_size = rec.get("size")
    if isinstance(raw_size, bool):
        return None
    size = (0.0 if raw_size is None or (isinstance(raw_size, str) and raw_size == "")
            else _finite_float(raw_size))
    entry_time_s = _entry_time_seconds(rec)
    if entry_px is None or lev is None or size is None or size < 0:
        return None
    if entry_time_s is None or entry_time_s < 0:
        return None
    for fill in fills:
        if not isinstance(fill, dict):
            return None
        if _positive_float(fill.get("px")) is None:
            return None
        if _positive_float(fill.get("sz")) is None:
            return None
        fill_time_ms = _timestamp_ms(fill.get("time"))
        if fill_time_ms is None:
            return None
        if fill.get("closedPnl") is not None and _finite_float(fill.get("closedPnl")) is None:
            return None
    last = fills[-1]
    exit_px = _positive_float(last["px"])
    ts_ms = _timestamp_ms(last.get("time"))
    if exit_px is None or ts_ms is None:
        return None
    fill_sizes = [_positive_float(f.get("sz")) for f in fills]
    if any(fill_size is None for fill_size in fill_sizes):
        return None
    try:
        fill_total = math.fsum(fill_sizes)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(fill_total) or fill_total <= 0:
        return None
    if size <= 0:
        # Legacy tracker that never synced a size: use the total closed size,
        # but only after every fill has passed the strict numeric checks.
        size = fill_total
    elif not _fill_sizes_reconcile(fills, size):
        # A partial fill is not a full-position close.  Reconcile the summed
        # fill evidence to the dropped tracker size with only a narrow
        # float-rounding tolerance; otherwise fail closed.
        logger.warning(
            f"[stale-settle] {rec.get('coin')}_{side}: fill size sum "
            f"{fill_total:g} does not reconcile to tracker size {size:g}"
        )
        return None
    notional = round(size * entry_px, 4)

    spot_pct = ((exit_px - entry_px) if side == "long"
                else (entry_px - exit_px)) / entry_px * 100.0
    fees_pct = FEES_PCT_PER_SIDE * 2 * lev
    realized_pct = round(spot_pct * lev - fees_pct, 4)
    closed_pnls = [_closed_pnl(f) for f in fills]
    has_closed_pnl = all(c is not None for c in closed_pnls)
    net_usd = None
    if has_closed_pnl:
        # Exchange-reported PnL is the most authoritative number available.
        net_usd = round(sum(closed_pnls), 4)  # type: ignore[arg-type]
    elif notional > 0:
        gross_usd = notional * spot_pct / 100.0
        fee_usd = round(notional * (fees_pct / max(lev, 1)) / 100.0, 4)
        net_usd = round(gross_usd - fee_usd, 4)

    hold_min = (round((ts_ms / 1000.0 - entry_time_s) / 60.0, 1)
                if entry_time_s > 0 else None)
    try:
        record = {
            "coin": rec["coin"],
            "side": side,
            "entry_px": entry_px,
            "exit_px": exit_px,
            "size_coin": size,
            "notional_usd": notional or None,
            "realized_pnl_pct": realized_pct,
            "realized_pnl_usd": net_usd,
            "spot_pct": round(spot_pct, 4),
            "hold_minutes": hold_min,
            "leverage": lev,
            "fee_usd": None,
            "exit_ts_ms": ts_ms,
            "exit_iso": datetime.fromtimestamp(ts_ms / 1000, timezone.utc)
                        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    except (ArithmeticError, TypeError, ValueError, OverflowError, OSError):
        return None
    for field in ("entry_px", "exit_px", "size_coin", "notional_usd",
                  "realized_pnl_pct", "realized_pnl_usd", "spot_pct"):
        value = _finite_float(record.get(field))
        if value is None:
            return None
        if field in ("entry_px", "exit_px", "size_coin", "notional_usd") and value <= 0:
            return None
    if record["hold_minutes"] is not None and _finite_float(record["hold_minutes"]) is None:
        return None
    if _finite_float(record["exit_ts_ms"]) is None or record["exit_ts_ms"] <= 0:
        return None
    return record


def _book_close(outcome, computed: Dict[str, Any], n_fills: int) -> bool:
    """Durably write CLOSE first, then make a best-effort outcome-store write."""
    from hermes_trader.ledger import record_close
    exit_reason = ("exchange_close: SL/TP trigger filled on exchange; "
                   "tracker dropped as stale")
    try:
        _validate_ledger_jsonl()
        booked = record_close(
            coin=computed["coin"], side=computed["side"],
            entry_px=computed["entry_px"], exit_px=computed["exit_px"],
            notional_usd=computed.get("notional_usd") or 0.0,
            realized_pnl_pct=computed["realized_pnl_pct"],
            realized_pnl_usd=computed.get("realized_pnl_usd") or 0.0,
            spot_pct=computed["spot_pct"],
            hold_minutes=computed.get("hold_minutes"),
            leverage=computed["leverage"],
            fee_usd=computed.get("fee_usd"),
            exit_reason=exit_reason,
            exit_type="exchange_close",
            size_coin=computed.get("size_coin"),
            # A single fill has a stable fill identity.  Split fills use the
            # final fill timestamp plus aggregate size as the retry identity.
            fill_ts_ms=(computed.get("exit_ts_ms") if n_fills == 1 else None),
            exit_ts_ms=computed.get("exit_ts_ms"),
        )
    except Exception as e:
        logger.warning(f"[stale-settle] ledger record_close failed for "
                       f"{computed['coin']}: {e}")
        return False
    if booked is not True:
        logger.warning(f"[stale-settle] ledger append failed for "
                       f"{computed['coin']}; no settlement booked")
        return False
    try:
        outcome.record_close({
            "coin": computed["coin"], "side": computed["side"],
            "entry_px": computed["entry_px"], "exit_px": computed["exit_px"],
            "notional_usd": computed.get("notional_usd"),
            "spot_pct": computed["spot_pct"],
            "realized_pnl_pct": computed["realized_pnl_pct"],
            "realized_pnl_usd": computed.get("realized_pnl_usd"),
            "fee_usd": computed.get("fee_usd"),
            "leverage": computed["leverage"],
            "closed_at": computed["exit_ts_ms"],
            "exit_reason": exit_reason,
            "exit_type": "exchange_close",
            "hold_minutes": computed.get("hold_minutes"),
        })
    except Exception as e:  # outcome store must never block the ledger row
        logger.warning(f"[stale-settle] outcome-store record failed for "
                       f"{computed['coin']}: {e}")
    return True


def _acknowledge_reconciliation(rec: Dict[str, Any]) -> bool:
    """Acknowledge journaled evidence after a durable close is present."""
    try:
        from hermes_trader.agents import dsl_exit
        return dsl_exit.acknowledge_reconciliation(rec)
    except Exception as e:
        logger.warning(f"[stale-settle] reconciliation acknowledgement failed "
                       f"for {rec.get('coin', 'unknown')}: {e}")
        return False


def _arm_loss_cooldown(memory, read_agent_config, coin: str,
                       realized_pct: float) -> None:
    """Arm the loss cooldown exactly like executor.close_position_market.

    max_loss-class exits take the LONGER ``stop_loss_cooldown_min`` window; an
    exchange-side trigger stop is that case. Log format matches the executor's
    line so ledger-query grep patterns keep working.
    """
    try:
        cfg = read_agent_config()
        lc_min = float(cfg.get("loss_cooldown_min", 0) or 0)
        lc_min = max(lc_min, float(cfg.get("stop_loss_cooldown_min", 0) or 0))
        if lc_min > 0:
            until = int(time.time() * 1000 + lc_min * 60_000)
            memory.set_loss_cooldown(coin, until)
            logger.info(f"[executor] loss cooldown armed on {coin}: "
                        f"{lc_min:.0f}min (closed {realized_pct:.2f}%)")
    except Exception as e:
        logger.warning(f"[stale-settle] loss-cooldown arm failed for {coin}: {e}")


class _MalformedFillResponse(ValueError):
    """The fills endpoint returned a shape that cannot be interpreted safely."""


def _fetch_user_fills(resolve_user_address) -> List[Dict[str, Any]]:
    # Route account state through the shared HL client seam (direct or marketd
    # proxy); do not add a second direct requests consumer here.
    from hermes_trader.client.hl_client import _http_post

    user = resolve_user_address()
    if not user:
        return []
    data = _http_post("/info", {"type": "userFills", "user": user}, timeout=15)
    if not isinstance(data, list):
        raise _MalformedFillResponse("userFills response is not a list")
    return data


def settle_stale_closes(stale_recs: List[Dict[str, Any]], *,
                        fetch_fills: Optional[Callable[[], List[Dict[str, Any]]]] = None,
                        resolve_user_address=None,
                        memory=None,
                        read_agent_config=None,
                        log_event: Optional[Callable[[Dict[str, Any]], None]] = None,
                        now_ms: Optional[int] = None) -> List[Dict[str, Any]]:
    """Book CLOSEs + arm cooldowns for trackers dropped as stale.

    ``stale_recs``: entries from ``dsl_exit.take_stale_close_records()`` —
    each {coin, side, entry_px, size, leverage, entry_time}. Returns the list
    of settled CLOSE records (empty when nothing could be attributed).
    Fail-safe: any error is logged; the caller's loop never sees an exception.
    """
    if not stale_recs:
        return []
    try:
        records = list(stale_recs)
    except Exception as e:
        logger.warning(f"[stale-settle] malformed stale-record sequence: {e}")
        return []
    if any(not isinstance(rec, dict) for rec in records):
        logger.warning("[stale-settle] malformed stale record; skipping settlement")
        return []
    # Scale-out records (live position, size shrink) ride the same list from
    # rehydrate_from_exchange but are settled by settle_scale_outs below.
    stale_recs = [r for r in records if r.get("kind", "stale_close") != "scale_out"]
    if not stale_recs:
        return []
    try:
        if fetch_fills is None:
            if resolve_user_address is None:
                from hermes_trader.client.hl_client import resolve_user_address \
                    as resolve_user_address  # type: ignore[no-redef]
            fetch_fills = lambda: _fetch_user_fills(resolve_user_address)  # noqa: E731
        if memory is None:
            from hermes_trader.agents.memory import memory as memory  # type: ignore[no-redef]
        if read_agent_config is None:
            from hermes_trader.agents.config_store import read_agent_config \
                as read_agent_config  # type: ignore[no-redef]

        try:
            raw_fills = fetch_fills()
        except Exception as e:
            logger.warning(f"[stale-settle] userFills fetch failed ({e}); "
                           f"{len(stale_recs)} stale close(s) deferred to "
                           f"startup reconcile")
            return []
        fills = _fill_list(raw_fills)
        if fills is None:
            logger.warning("[stale-settle] malformed userFills response; nothing booked")
            return []

        settled: List[Dict[str, Any]] = []
        for rec in stale_recs:
            coin, side = rec.get("coin"), rec.get("side")
            if (not isinstance(coin, str) or not coin
                    or side not in ("long", "short")):
                logger.warning("[stale-settle] malformed record coin/side; skipping")
                continue
            want_dir = _close_direction(side)
            entry_time_s = _entry_time_seconds(rec)
            if entry_time_s is None:
                logger.warning(f"[stale-settle] {coin}_{side} has invalid entry time; skipping")
                continue
            open_floor_ms = int(entry_time_s * 1000) - 1000
            if now_ms is None:
                upper_ms = time.time() * 1000 + 60_000
            else:
                now_value = _finite_float(now_ms)
                if now_value is None or now_value < 0:
                    logger.warning("[stale-settle] invalid now_ms; skipping settlement")
                    continue
                upper_ms = now_value + 60_000
            cands: List[Dict[str, Any]] = []
            invalid_fill = False
            for fill in fills:
                if fill.get("coin") is None or fill.get("dir") is None:
                    invalid_fill = True
                    break
                if fill.get("coin") != coin or fill.get("dir") != want_dir:
                    continue
                fill_time_ms = _timestamp_ms(fill.get("time"))
                if fill_time_ms is None:
                    invalid_fill = True
                    break
                if open_floor_ms < fill_time_ms <= upper_ms:
                    cands.append(fill)
            if invalid_fill:
                logger.warning(f"[stale-settle] {coin}_{side} has malformed fill evidence; skipping")
                continue
            # HL userFills is newest-first; sort ascending so _compute_record's
            # "last fill" is the chronologically-final exit.
            cands.sort(key=lambda f: _timestamp_ms(f.get("time")))
            if not cands:
                logger.warning(
                    f"[stale-settle] {coin}_{side} dropped as stale but no "
                    f"closing fill found since entry — nothing booked "
                    f"(startup reconcile stays the backstop)")
                continue
            computed = _compute_record(rec, cands)
            if computed is None:
                logger.warning(f"[stale-settle] {coin}_{side} has invalid settlement evidence; skipping")
                continue
            # B.36 double-book guard: if the executor's close path already
            # BOOKED this exact position's close within its dedupe window
            # (e.g. a killswitch flatten), the fill we just attributed is the
            # SAME fill — booking it again as exchange_close double-counts
            # realized PnL (2026-10-03 MON: killswitch booked 20:12:20,
            # stale-settle booked the same fill 20:17:42).
            try:
                from hermes_trader.agents.executor import was_recently_booked_close
                if was_recently_booked_close(coin, side, rec.get("entry_px") or 0):
                    logger.info(
                        f"[stale-settle] {coin}_{side} closing fill already "
                        f"booked by the executor close path — skipping "
                        f"(B.36 double-book guard)")
                    _acknowledge_reconciliation(rec)
                    continue
            except Exception as _dg_e:  # guard must never break settlement
                logger.warning(f"[stale-settle] dedupe guard failed for "
                               f"{coin}_{side} (non-fatal): {_dg_e}")
            if len(cands) > 1:
                # Split fills: only trustworthy when every fill carries an
                # exchange closedPnl AND the aggregate is a loss (the gate we
                # want is anti-revenge on losers; ambiguous winners can wait).
                if not _has_closed_pnl(cands):
                    logger.warning(
                        f"[stale-settle] {coin}_{side} has {len(cands)} closing "
                        f"fills without complete closedPnl — ambiguous, skipping")
                    continue
                if (computed.get("realized_pnl_usd") or 0.0) >= 0:
                    logger.info(
                        f"[stale-settle] {coin}_{side} split fills net "
                        f"{computed['realized_pnl_usd']:+.2f} (winner) — skipping "
                        f"booking, leaving to startup reconcile")
                    continue
            if not _book_close(memory, computed, len(cands)):
                logger.warning(f"[stale-settle] {coin}_{side} CLOSE was not "
                               "durably booked; skipping outcome/cooldown updates")
                continue
            if not _acknowledge_reconciliation(rec):
                logger.warning(
                    f"[stale-settle] {coin}_{side} CLOSE is durable but its "
                    "retry journal could not be acknowledged")
            logger.warning(
                f"[stale-settle] booked CLOSE for stale-dropped {coin}_{side}: "
                f"exit {computed['exit_px']} @ {computed['exit_iso']} "
                f"({computed['realized_pnl_pct']:+.2f}% leveraged, "
                f"{(computed.get('realized_pnl_usd') or 0.0):+.4f} USDC, "
                f"{len(cands)} fill(s))")
            if (computed["realized_pnl_pct"] < 0
                    or (computed.get("realized_pnl_usd") or 0.0) < 0):
                _arm_loss_cooldown(memory, read_agent_config, coin,
                                   computed["realized_pnl_pct"])
            settled.append(computed)
            if log_event is not None:
                try:
                    log_event({"event": "stale_close_settled", **{
                        k: v for k, v in computed.items()}})
                except Exception:
                    pass
        return settled
    except Exception as e:  # absolute last line of defence — never break the loop
        logger.warning(f"[stale-settle] unexpected failure (non-fatal): "
                       f"{type(e).__name__}: {e}")
        return []


# ── Scale-out settlement (exchange-side TP half) ─────────────────────────────
# The TP scale-out trigger placed at entry (`tp_scale_fraction`, default 0.5)
# fills on the exchange with NO bot code running. rehydrate_from_exchange now
# reports the size shrink as a kind="scale_out" record; this function books it
# as a SCALE_OUT ledger event so the banked half is no
# longer invisible (pre-fix: 39 CLOSE rows booked on ~half their OPEN's
# notional — every TP-scaled winner under-reported, bias systematically
# DOWNWARD on net P/L since the TP half is a winner by construction).
#
# Fill attribution mirrors settle_stale_closes but keyed on SIZE (the shrink
# delta) rather than "position gone": direction matches the closing side, size
# within 5% of the delta, timestamp between entry and detection. Exchange
# closedPnl wins when present; a single unattributable fill is booked at its
# px; no fill found → estimate at the caller's current mid with
# source="tp_scale_out_est" (the shrink is always detected within one loop
# cycle, so mid error is bounded). Multiple candidate fills → skip (ambiguous;
# the position is still tracked and the final CLOSE keeps the remainder —
# worst case we under-report exactly like before the fix, never double-book:
# SCALE_OUT is not a CLOSE, so no reconciler can match it against an OPEN).

# Only float-rounding noise is acceptable.  The old 5% window accepted a
# genuinely partial fill as a complete scale-out, and the old 1e-6 absolute
# floor accepted micro-partial fills.  Keep a tiny floor for subnormal float
# arithmetic while reconciling the original decimal lexemes as well.
SCALE_OUT_SIZE_TOL = 1e-9
SCALE_OUT_SIZE_EPS = 1e-12


def _compute_scale_out(rec: Dict[str, Any], fills: List[Dict[str, Any]],
                       est_px: Optional[float], now_ms: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Build one SCALE_OUT record from the shrink record + candidate fills/mid.

    Returns None when nothing trustworthy can be attributed.
    """
    if (not isinstance(rec, dict) or not isinstance(rec.get("coin"), str)
            or not rec.get("coin")):
        return None
    side = rec.get("side", "")
    if side not in ("long", "short"):
        return None
    entry_px = _positive_float(rec.get("entry_px"))
    delta = _positive_float(rec.get("size_delta"))
    leverage_raw = rec.get("leverage", 1)
    if leverage_raw is None or (isinstance(leverage_raw, str) and leverage_raw == ""):
        leverage_raw = 1
    lev = _positive_leverage(leverage_raw)
    entry_time_s = _entry_time_seconds(rec)
    if entry_px is None or delta is None or lev is None:
        return None
    if entry_time_s is None or entry_time_s < 0:
        return None
    # Validate every supplied size, including fields not used by the PnL formula.
    for size_key in ("old_size", "new_size"):
        if size_key in rec and _positive_float(rec[size_key]) is None:
            return None
    entry_time_ms = entry_time_s * 1000
    if not math.isfinite(entry_time_ms):
        return None
    coin = rec["coin"]
    want_dir = _close_direction(side)
    open_floor_ms = int(entry_time_ms) - 1000
    if now_ms is None:
        now_value = time.time() * 1000
    else:
        now_value = _finite_float(now_ms)
        if now_value is None or now_value < 0:
            return None
    if not math.isfinite(now_value):
        return None
    now_ms_int = int(now_value)
    size_tol = max(SCALE_OUT_SIZE_TOL * delta, SCALE_OUT_SIZE_EPS)
    if not math.isfinite(size_tol):
        return None
    if "old_size" in rec or "new_size" in rec:
        old_size = _positive_float(rec.get("old_size"))
        new_size = _positive_float(rec.get("new_size"))
        if old_size is None or new_size is None or old_size <= new_size:
            return None
        if abs((old_size - new_size) - delta) > max(SCALE_OUT_SIZE_EPS, delta * 1e-9):
            return None
    evidence = _validated_scale_out_fills(
        fills, coin, want_dir, open_floor_ms, now_ms_int, delta, size_tol)
    if evidence is None:
        return None
    cands, relevant = evidence
    if relevant and len(cands) != len(relevant):
        logger.warning(
            f"[scale-out] {coin}_{side}: relevant fill size does not match "
            "the shrink delta; no estimate fallback"
        )
        return None

    exit_px: Optional[float] = None
    net_usd: Optional[float] = None
    fee_usd: Optional[float] = None
    fill_ts_ms: Optional[int] = None
    source = "tp_scale_out"

    if len(cands) == 1:
        f = cands[0]
        exit_px = float(f["px"])
        fill_ts_ms = _timestamp_ms(f.get("time"))
        if fill_ts_ms is None:
            return None
        cpnl = _closed_pnl(f)
        fees_pct = FEES_PCT_PER_SIDE * 2 * lev
        notional = delta * entry_px
        spot_pct = ((exit_px - entry_px) if side == "long"
                    else (entry_px - exit_px)) / entry_px * 100.0
        fee_usd = round(notional * (fees_pct / max(lev, 1)) / 100.0, 4)
        # Exchange-reported closedPnl is authoritative when present; otherwise
        # the same gross-minus-estimate-fees formula as every other close path.
        net_usd = round(cpnl, 4) if cpnl is not None else \
            round(notional * spot_pct / 100.0 - fee_usd, 4)
    elif not relevant and _positive_float(est_px) is not None:
        # No relevant fill attributable (fills feed unavailable/rotated) — estimate at
        # the current mid. Detected within one loop cycle of the fill, so the
        # error is the intra-cycle drift; flagged in `source` for auditors.
        exit_px = _positive_float(est_px)
        fees_pct = FEES_PCT_PER_SIDE * 2 * lev
        notional = delta * entry_px
        spot_pct = ((exit_px - entry_px) if side == "long"
                    else (entry_px - exit_px)) / entry_px * 100.0
        fee_usd = round(notional * (fees_pct / max(lev, 1)) / 100.0, 4)
        net_usd = round(notional * spot_pct / 100.0 - fee_usd, 4)
        source = "tp_scale_out_est"
    else:
        logger.warning(
            f"[scale-out] {rec['coin']}_{side} shrink {rec.get('old_size')} -> "
            f"{rec.get('new_size')}: {len(cands)} candidate fills — ambiguous, "
            f"skipping (under-report as pre-fix behaviour, never double-book)")
        return None

    spot_pct = ((exit_px - entry_px) if side == "long"
                else (entry_px - exit_px)) / entry_px * 100.0
    fees_pct = FEES_PCT_PER_SIDE * 2 * lev
    ts_for_hold = fill_ts_ms if fill_ts_ms is not None else now_ms_int
    record = {
        "coin": str(rec["coin"]), "side": side,
        "entry_px": entry_px, "exit_px": round(exit_px, 8),
        "size_coin": delta,
        "notional_usd": round(delta * entry_px, 4),
        "realized_pnl_pct": round(spot_pct * lev - fees_pct, 4),
        "realized_pnl_usd": net_usd,
        "spot_pct": round(spot_pct, 4),
        "leverage": lev,
        "fee_usd": fee_usd,
        "hold_minutes": (round((ts_for_hold / 1000.0 - entry_time_s) / 60.0, 1)
                         if entry_time_s > 0 else None),
        "fill_ts_ms": fill_ts_ms,
        "source": source,
    }
    # Do not let overflow or malformed arithmetic produce a plausible-looking
    # ledger row.  PnL may be negative, but all position/price/notional fields
    # must remain finite and positive and all derived values must be finite.
    for field in ("entry_px", "exit_px", "size_coin", "notional_usd",
                  "realized_pnl_pct", "realized_pnl_usd", "spot_pct", "fee_usd"):
        value = _finite_float(record[field])
        if value is None:
            return None
        if field in ("entry_px", "exit_px", "size_coin", "notional_usd") and value <= 0:
            return None
        if field == "fee_usd" and value < 0:
            return None
    if record["hold_minutes"] is not None and _finite_float(record["hold_minutes"]) is None:
        return None
    if record["fill_ts_ms"] is not None and _timestamp_ms(record["fill_ts_ms"]) is None:
        return None
    if source == "tp_scale_out" and record["fill_ts_ms"] is None:
        return None
    return record


_SCALE_OUT_DEDUPE_LOCK = threading.Lock()


@contextmanager
def _scale_out_file_lock():
    """Serialize the ledger check and append across processes sharing a ledger."""
    from hermes_trader import ledger

    if not ledger.LEDGER_FILE:
        raise ValueError("ledger path is required for scale-out dedupe")
    try:
        import fcntl
    except ImportError as e:
        raise OSError("cross-process scale-out locking is unavailable") from e
    lock_path = f"{ledger.LEDGER_FILE}.scale-out.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _numeric_identity(value: Any) -> Optional[Decimal]:
    """Exact numeric identity for dedupe comparisons; reject malformed values."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str) and (not value.isascii() or value.strip() != value):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        return None
    return number if number.is_finite() else None


def _scale_out_already_booked(computed: Dict[str, Any]) -> bool:
    """Check the durable ledger for the same scale-out event.

    Fill timestamp distinguishes ordinary repeated fills.  Estimate fallback
    rows have no fill timestamp, so their position/scale identity is the
    conservative dedupe key; a repeated detection must not append twice even
    if the mid price moves between processes.  A missing ledger is the normal
    bootstrap case; unreadable or malformed ledger evidence fails closed.
    """
    from hermes_trader import ledger

    try:
        handle = open(ledger.LEDGER_FILE, "r", encoding="utf-8")
    except FileNotFoundError:
        return False
    with handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (TypeError, ValueError) as e:
                raise ValueError(f"malformed ledger row {line_no}") from e
            if not isinstance(row, dict):
                raise ValueError(f"non-object ledger row {line_no}")
            event = row.get("event")
            if not isinstance(event, str) or not event:
                raise ValueError(f"ledger row {line_no} has no event")
            if event != "SCALE_OUT":
                continue
            for field in ("coin", "side", "source"):
                if not isinstance(row.get(field), str) or not row.get(field):
                    raise ValueError(f"ledger row {line_no} has invalid {field}")
            numeric_fields = ["entry_px", "exit_px", "size_coin", "leverage"]
            old_ids: Dict[str, Decimal] = {}
            for field in numeric_fields:
                identity = _numeric_identity(row.get(field))
                if identity is None:
                    raise ValueError(f"ledger row {line_no} has invalid {field}")
                old_ids[field] = identity
            for field in ("entry_px", "exit_px", "size_coin"):
                if old_ids[field] <= 0:
                    raise ValueError(f"ledger row {line_no} has non-positive {field}")
            if (old_ids["leverage"] <= 0
                    or old_ids["leverage"] != old_ids["leverage"].to_integral_value()):
                raise ValueError(f"ledger row {line_no} has invalid leverage")
            old_fill_raw = row.get("fill_ts_ms")
            old_fill_ts = None if old_fill_raw is None else _timestamp_ms(old_fill_raw)
            if old_fill_raw is not None and old_fill_ts is None:
                raise ValueError(f"ledger row {line_no} has invalid fill_ts_ms")
            if any(row.get(field) != computed.get(field)
                   for field in ("coin", "side")):
                continue
            old_source = row.get("source")
            new_source = computed.get("source")
            if old_source not in ("tp_scale_out", "tp_scale_out_est"):
                raise ValueError(f"ledger row {line_no} has invalid source")
            if new_source not in ("tp_scale_out", "tp_scale_out_est"):
                raise ValueError("computed scale-out record has invalid source")
            new_ids = {field: _numeric_identity(computed.get(field))
                       for field in numeric_fields}
            if any(identity is None for identity in new_ids.values()):
                raise ValueError("computed scale-out record has invalid numeric identity")
            if any(old_ids[field] != new_ids[field]
                   for field in ("entry_px", "size_coin", "leverage")):
                continue
            new_fill_raw = computed.get("fill_ts_ms")
            new_fill_ts = None if new_fill_raw is None else _timestamp_ms(new_fill_raw)
            if new_fill_raw is not None and new_fill_ts is None:
                raise ValueError("computed scale-out record has invalid fill_ts_ms")
            if old_source == new_source == "tp_scale_out":
                # Two actual fills are distinct unless they have the same fill
                # identity.  Contradictory prices for that same fill are not
                # permission to append another settlement row.
                if old_fill_ts is None or new_fill_ts is None:
                    raise ValueError("actual scale-out row is missing fill_ts_ms")
                if old_fill_ts != new_fill_ts:
                    continue
                if old_ids["exit_px"] != new_ids["exit_px"]:
                    raise ValueError("conflicting actual fills for one scale-out")
                return True
            # Estimate/actual transitions (in either order) and repeated
            # estimates share the stable position/scale identity above.  A mid
            # or exit-price movement must not create a second booking for the
            # same event; actual/actual distinct fills remain distinct above.
            return True
    return False


def _scale_out_tracker_parts(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Validate the tracker identity needed for post-booking size adoption."""
    if not isinstance(rec, dict):
        return None
    from hermes_trader.agents import dsl_exit
    coin, side = rec.get("coin"), rec.get("side")
    if not isinstance(coin, str) or not coin or side not in ("long", "short"):
        return None
    old_size = dsl_exit._position_finite_float(rec.get("old_size"))
    new_size = dsl_exit._position_finite_float(rec.get("new_size"))
    delta = dsl_exit._position_finite_float(rec.get("size_delta"))
    entry_px = dsl_exit._position_finite_float_or_zero(rec.get("entry_px"))
    leverage = dsl_exit._position_leverage(rec.get("leverage", 1), 1)
    entry_time = dsl_exit._position_finite_float_or_zero(rec.get("entry_time", 0))
    if (old_size is None or new_size is None or delta is None
            or old_size <= new_size or delta <= 0
            or abs((old_size - new_size) - delta) > max(1e-12, delta * 1e-9)
            or entry_px is None or entry_px <= 0 or leverage is None
            or entry_time is None or entry_time < 0):
        return None
    return {"coin": coin, "side": side, "old_size": old_size,
            "new_size": new_size, "entry_px": entry_px}


def _scale_out_tracker_for(rec: Dict[str, Any], expected_size: float):
    """Return the matching active tracker only at the expected scale."""
    from hermes_trader.agents import dsl_exit
    parts = _scale_out_tracker_parts(rec)
    if parts is None:
        return None, None
    expected = dsl_exit._position_finite_float(expected_size)
    if expected is None:
        return parts, None
    key = f"{parts['coin']}_{parts['side']}"
    with dsl_exit._registry_lock:
        tracker = dsl_exit._active_positions.get(key)
        if tracker is None:
            return parts, None
        current_size = dsl_exit._position_finite_float_or_zero(getattr(tracker, "size", 0))
        current_entry = dsl_exit._position_finite_float_or_zero(getattr(tracker, "entry_px", 0))
        if (current_size is None or current_entry is None
                or current_size != expected or current_entry != parts["entry_px"]):
            return parts, None
        return parts, tracker


def _adopt_scale_out_tracker(rec: Dict[str, Any]) -> None:
    """Adopt a shrink only after its durable ledger row exists."""
    from hermes_trader.agents import dsl_exit
    try:
        parts, tracker = _scale_out_tracker_for(rec, rec.get("old_size"))
        if tracker is None:
            # rehydrate may already have adopted the new size; accept that
            # exact state too, but never overwrite a different scale.
            parts, tracker = _scale_out_tracker_for(rec, rec.get("new_size"))
        if tracker is None:
            return
        with dsl_exit._registry_lock:
            if dsl_exit._active_positions.get(f"{parts['coin']}_{parts['side']}") is not tracker:
                return
            tracker.size = parts["new_size"]
            dsl_exit._save_state()
    except Exception as e:
        logger.warning(f"[scale-out] tracker size adoption failed for {rec.get('coin')}: {e}")


def _restore_scale_out_tracker(rec: Dict[str, Any]) -> None:
    """Undo a rehydrate pre-adoption when settlement did not become durable."""
    from hermes_trader.agents import dsl_exit
    try:
        parts, tracker = _scale_out_tracker_for(rec, rec.get("new_size"))
        if tracker is None:
            return
        with dsl_exit._registry_lock:
            if dsl_exit._active_positions.get(f"{parts['coin']}_{parts['side']}") is not tracker:
                return
            tracker.size = parts["old_size"]
            dsl_exit._save_state()
    except Exception as e:
        logger.warning(f"[scale-out] tracker size restore failed for {rec.get('coin')}: {e}")


def settle_scale_outs(scale_recs: List[Dict[str, Any]], *,
                      fetch_fills: Optional[Callable[[], List[Dict[str, Any]]]] = None,
                      resolve_user_address=None,
                      mids: Optional[Dict[str, float]] = None,
                      log_event: Optional[Callable[[Dict[str, Any]], None]] = None,
                      now_ms: Optional[int] = None) -> List[Dict[str, Any]]:
    """Book SCALE_OUT events for exchange-side TP fills detected as size shrinks.

    ``scale_recs``: kind="scale_out" entries from rehydrate_from_exchange —
    each {coin, side, entry_px, size_delta, old_size, new_size, leverage,
    entry_time}. Mirrors settle_stale_closes' fail-safe contract: any error is
    logged, the caller's loop never sees an exception. Ledger-only by design
    (the outcome store stays one-row-per-TRADE) and no loss cooldown arms —
    a TP half is a realized WIN by construction (trigger at +1 ATR); arming
    anti-revenge on a winner would be wrong.
    """
    if not scale_recs:
        return []
    try:
        records = list(scale_recs)
    except Exception as e:
        logger.warning(f"[scale-out] malformed scale-record sequence: {e}")
        return []
    if any(not isinstance(rec, dict) for rec in records):
        logger.warning("[scale-out] malformed scale record; skipping settlement")
        return []
    scale_recs = [r for r in records if r.get("kind") == "scale_out"]
    if not scale_recs:
        return []
    if mids is not None and not isinstance(mids, dict):
        logger.warning("[scale-out] malformed mid-price mapping; skipping settlement")
        return []
    try:
        from hermes_trader.ledger import record_scale_out
        fills: List[Dict[str, Any]] = []
        fills_valid = True
        if fetch_fills is not None:
            try:
                raw_fills = fetch_fills()
            except _MalformedFillResponse as e:
                logger.warning(f"[scale-out] malformed userFills response: {e}")
                fills_valid = False
            except Exception as e:
                logger.warning(f"[scale-out] userFills fetch failed ({e}); "
                               f"falling back to mid-price estimates")
            else:
                fills = _fill_list(raw_fills)
                if fills is None:
                    logger.warning("[scale-out] malformed userFills response; no fallback")
                    fills_valid = False
        else:
            try:
                if resolve_user_address is None:
                    from hermes_trader.client.hl_client import resolve_user_address \
                        as _rua  # type: ignore[no-redef]
                    resolve_user_address = _rua
                fills = _fetch_user_fills(resolve_user_address)
            except _MalformedFillResponse as e:
                logger.warning(f"[scale-out] malformed userFills response: {e}")
                fills_valid = False
            except Exception as e:
                logger.warning(f"[scale-out] userFills fetch failed ({e}); "
                               f"falling back to mid-price estimates")
            else:
                fills = _fill_list(fills)
                if fills is None:
                    logger.warning("[scale-out] malformed userFills response; no fallback")
                    fills_valid = False
        if not fills_valid:
            # Rehydrate may already have adopted the new size.  A malformed
            # response is not settlement evidence; restore every affected
            # tracker so the next reconciliation can regenerate and retry it.
            for rec in scale_recs:
                _restore_scale_out_tracker(rec)
            return []
        settled: List[Dict[str, Any]] = []
        for rec in scale_recs:
            if not isinstance(rec.get("coin"), str) or not rec.get("coin"):
                logger.warning("[scale-out] malformed record coin; skipping")
                _restore_scale_out_tracker(rec)
                continue
            est_px = (mids or {}).get(rec["coin"])
            computed = _compute_scale_out(rec, fills, est_px, now_ms=now_ms)
            if not computed:
                # A rehydrate may have adopted the live size already.  If no
                # durable row was produced, restore the old size so the next
                # cycle can regenerate and retry the same shrink evidence.
                _restore_scale_out_tracker(rec)
                continue
            # LEDGER ONLY — deliberately NOT memory.record_close. The outcome
            # store is the per-TRADE realized source (duel_store._model_stats /
            # pnl_deep_dive / signal_backtest iterate it as one row per trade);
            # a half-row there would double-count TP-scaled trades in win-rate
            # and halve avg_pnl. The SCALE_OUT ledger event is the complete
            # record; net P/L = sum(CLOSE) + sum(SCALE_OUT).
            durable = False
            already_booked = False
            try:
                with _SCALE_OUT_DEDUPE_LOCK:
                    with _scale_out_file_lock():
                        _validate_ledger_jsonl()
                        if _scale_out_already_booked(computed):
                            durable = True
                            already_booked = True
                            logger.info(f"[scale-out] {computed['coin']}_{computed['side']} "
                                        "already booked; skipping duplicate")
                        else:
                            try:
                                booked = record_scale_out(**computed)
                            except Exception as e:
                                logger.warning(f"[scale-out] ledger append failed for "
                                               f"{computed['coin']}: {e}")
                                booked = False
                            if booked is not True:
                                raise OSError("ledger append reported failure")
                            # Do not report settlement as booked unless the
                            # durable row can actually be read back.
                            if not _scale_out_already_booked(computed):
                                raise OSError("ledger append was not verified")
                            durable = True
            except Exception as e:
                durable = False
                logger.warning(f"[scale-out] ledger dedupe/append failed for "
                               f"{computed.get('coin', 'unknown')}: {e}")
            if not durable:
                _restore_scale_out_tracker(rec)
                continue
            # Adoption happens only after the durable check/append.  If the
            # row already existed, this also prevents a retry loop after a
            # process restart; if the append failed, the old size was restored.
            _adopt_scale_out_tracker(rec)
            if not _acknowledge_reconciliation(rec):
                logger.warning(
                    f"[scale-out] {computed['coin']}_{computed['side']} is durable "
                    "but its retry journal could not be acknowledged")
            if already_booked:
                # Preserve the legacy API: only newly appended rows are
                # returned, while an existing durable row still lets the
                # tracker adopt the new scale.
                continue
            logger.warning(
                f"[scale-out] booked SCALE_OUT {computed['coin']}_{computed['side']}: "
                f"{computed['size_coin']:g} @ {computed['exit_px']} "
                f"({computed['realized_pnl_usd']:+.4f} USDC, {computed['source']})")
            if log_event is not None:
                try:
                    log_event({"event": "scale_out_settled", **computed})
                except Exception:
                    pass
            settled.append(computed)
        return settled
    except Exception as e:  # last line of defence — never break the loop
        logger.warning(f"[scale-out] unexpected failure (non-fatal): "
                       f"{type(e).__name__}: {e}")
        return []
