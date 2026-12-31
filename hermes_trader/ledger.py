"""Append-only trade ledger — JSONL format, one line per trade event.

Separate from .agent-memory.json (which is operational state). The ledger is:
- Append-only, never truncated
- Human-readable JSONL for easy parsing/backtesting
- Written on every OPEN and CLOSE event (single chokepoints)

Usage:
  # Query with grep/jq:
  grep '"event":"CLOSE"' trades.jsonl | jq -s '.[] | {coin, realized_pnl_pct, hold_minutes}'
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional

import fcntl

logger = logging.getLogger(__name__)

_LOG_DIR = "/app/log"
# Override with HERMES_LEDGER_FILE when the default is not the live ledger.
# Tests MUST set this (tests/conftest.py): the 2026-06-15 incident pattern —
# memory/config/DSL state got env overrides after a pytest run clobbered live
# state files — was applied to the ledger late: on 2026-08-23 a pytest run in
# the container wrote fixture OPEN/CLOSE rows (order_id OID1, ARB short @
# 0.11684) into the live /app/log/trades.jsonl because this path was the only
# state file with no test isolation.
LEDGER_FILE = os.environ.get(
    "HERMES_LEDGER_FILE",
    os.path.join(_LOG_DIR, "trades.jsonl"),
)


_JSON_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")


def _ledger_number(value: Any, *, positive: bool = False,
                   integer: bool = False) -> Optional[Decimal]:
    """Return a finite JSON-number value without truthiness/coercion."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        if not value.isascii() or not _JSON_NUMBER.fullmatch(value):
            return None
        try:
            number = Decimal(value)
        except (InvalidOperation, ValueError, OverflowError):
            return None
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, (float, Decimal)):
        try:
            number = Decimal(str(value))
        except (InvalidOperation, ValueError, OverflowError):
            return None
    else:
        return None
    if not number.is_finite() or (positive and number <= 0):
        return None
    if integer and number != number.to_integral_value():
        return None
    return number


def _finite_number_float(value: Any) -> Optional[float]:
    """Parse an ASCII numeric lexeme, then reject overflow/underflow to float."""
    number = _ledger_number(value)
    if number is None:
        return None
    try:
        result = float(number)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(result):
        return None
    if result == 0.0 and number != 0:
        return None
    return result


def _ledger_typed_number(value: Any, *, positive: bool = False,
                        integer: bool = False) -> Optional[Decimal]:
    """Validate ledger identity numeric types (int/float, not strings or bools)."""
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return None
    if isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            return None
        number = Decimal(str(value))
    else:
        return None
    if not number.is_finite() or (positive and number <= 0):
        return None
    if integer and number != number.to_integral_value():
        return None
    return number


def _validate_ledger_record(row: Any) -> None:
    """Validate the required identity/evidence fields for one ledger event."""
    if not isinstance(row, dict):
        raise ValueError("ledger row is not an object")
    event = row.get("event")
    if event not in {"OPEN", "CLOSE", "SCALE_OUT"}:
        raise ValueError("unknown ledger event")
    if not isinstance(row.get("coin"), str) or not row.get("coin"):
        raise ValueError("ledger row has invalid coin")
    if row.get("side") not in {"long", "short"}:
        raise ValueError("ledger row has invalid side")
    if _ledger_typed_number(row.get("leverage"), positive=True, integer=True) is None:
        raise ValueError("ledger row has invalid leverage")
    if _ledger_typed_number(row.get("notional_usd"), positive=True) is None:
        raise ValueError("ledger row has invalid notional_usd")
    if event in {"CLOSE", "SCALE_OUT"}:
        if _ledger_typed_number(row.get("entry_px"), positive=True) is None:
            raise ValueError("ledger row has invalid entry_px")
        if _ledger_typed_number(row.get("exit_px"), positive=True) is None:
            raise ValueError("ledger row has invalid exit_px")
        for field in ("realized_pnl_pct", "realized_pnl_usd", "spot_pct"):
            if _ledger_typed_number(row.get(field)) is None:
                raise ValueError(f"ledger row has invalid {field}")
        for field in ("fee_usd", "funding_cost_usd", "hold_minutes"):
            if field in row and row[field] is not None and \
                    _ledger_typed_number(row[field]) is None:
                raise ValueError(f"ledger row has invalid {field}")
    else:
        if _ledger_typed_number(row.get("entry_px"), positive=True) is None:
            raise ValueError("ledger row has invalid entry_px")
    if event == "SCALE_OUT":
        if _ledger_typed_number(row.get("size_coin"), positive=True) is None:
            raise ValueError("ledger row has invalid size_coin")
        source = row.get("source")
        if source not in {"tp_scale_out", "tp_scale_out_est"}:
            raise ValueError("ledger row has invalid scale-out source")
        if "fill_ts_ms" in row:
            if _ledger_typed_number(row.get("fill_ts_ms"), positive=True,
                                   integer=True) is None:
                raise ValueError("ledger row has invalid fill_ts_ms")
        if source == "tp_scale_out" and row.get("fill_ts_ms") is None:
            raise ValueError("actual scale-out row requires fill_ts_ms")
    if event == "CLOSE":
        # These fields are optional for legacy rows, but when present they are
        # part of the durable retry identity and must not be malformed/null.
        if "size_coin" in row and _ledger_typed_number(
                row.get("size_coin"), positive=True) is None:
            raise ValueError("ledger row has invalid size_coin")
        for field in ("fill_ts_ms", "exit_ts_ms"):
            if field in row and _ledger_typed_number(
                    row.get(field), positive=True, integer=True) is None:
                raise ValueError(f"ledger row has invalid {field}")
    for field in ("order_id",):
        if field in row and row[field] is not None:
            value = row[field]
            if (not isinstance(value, str) or not value or not value.isascii()
                    or value.strip() != value):
                raise ValueError("ledger row has invalid order_id")


def validate_ledger_jsonl() -> List[Dict[str, Any]]:
    """Read and validate the complete ledger, or raise on corrupt contents."""
    rows: List[Dict[str, Any]] = []
    try:
        with open(LEDGER_FILE, "r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"invalid ledger JSON at line {line_no}") from exc
                try:
                    _validate_ledger_record(row)
                except ValueError as exc:
                    raise ValueError(f"invalid ledger row at line {line_no}: {exc}") from exc
                rows.append(row)
    except FileNotFoundError:
        return []
    return rows


@contextmanager
def _ledger_lock():
    """Serialize ledger check/append transactions across processes."""
    lock_path = LEDGER_FILE + ".lock"
    with open(lock_path, "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _close_rows_agree(old: Dict[str, Any], new: Dict[str, Any]) -> bool:
    """Reject a same-identity row carrying contradictory financial evidence.

    Missing optional fields on a legacy row are tolerated; a field present in
    both rows must agree numerically (or exactly for non-numeric fields).
    """
    numeric_fields = {
        "entry_px", "exit_px", "size_coin", "notional_usd",
        "realized_pnl_pct", "realized_pnl_usd", "spot_pct", "leverage",
        "fee_usd", "funding_cost_usd", "hold_minutes", "fill_ts_ms",
        "exit_ts_ms",
    }
    for field in numeric_fields | {"coin", "side", "order_id"}:
        if field not in old or field not in new:
            continue
        if field in numeric_fields:
            if old[field] is None or new[field] is None:
                if old[field] is not None or new[field] is not None:
                    return False
                continue
            old_number = _ledger_typed_number(old[field])
            new_number = _ledger_typed_number(new[field])
            if old_number is None or new_number is None or old_number != new_number:
                return False
        elif old[field] != new[field]:
            return False
    return True


def _append_event_locked(event_type: str, data: Dict[str, Any]) -> bool:
    record = {
        "event": event_type,
        "ts": int(time.time() * 1000),
        "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **data,
    }
    try:
        _validate_ledger_record(record)
        # Never append on top of a corrupt or schema-incomplete ledger.
        existing_rows = validate_ledger_jsonl()
        if event_type == "CLOSE":
            identity = _close_identity(record)
            matching = [row for row in existing_rows
                        if identity is not None and _close_identity(row) == identity]
            if matching:
                if all(_close_rows_agree(row, record) for row in matching):
                    return True
                logger.warning("[ledger] conflicting CLOSE evidence for one identity")
                return False
        line = json.dumps(record)
        with open(LEDGER_FILE, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Confirm the durable row, not just a successful write syscall.
        with open(LEDGER_FILE, "r", encoding="utf-8") as handle:
            lines = [json.loads(item) for item in handle if item.strip()]
        if not lines or lines[-1] != record:
            return False
        return True
    except Exception as exc:
        logger.warning(f"[ledger] append failed (non-fatal): {exc}")
        return False


def _append_event(event_type: str, data: Dict[str, Any]) -> bool:
    """Write one event and report whether the append actually succeeded."""
    try:
        with _ledger_lock():
            return _append_event_locked(event_type, data)
    except Exception as exc:
        logger.warning(f"[ledger] append lock failed (non-fatal): {exc}")
        return False


def record_open(
    coin: str,
    side: str,
    entry_px: float,
    notional_usd: float,
    order_id: str | None,
    leverage: int,
    analysis_id: str | None = None,
    perception_id: str | None = None,
    config_snapshot: Dict[str, Any] | None = None,
) -> None:
    """Record an opening trade.

    perception_id is the join key to the duel perception log
    (duel-logs/hermes-trader-duel.jsonl) — the A/B LLM evaluation artifact.
    Without it, ledger rows could only be mapped to duel rows via the capped,
    ephemeral analyses[] bridge in .agent-memory.json, which decays after
    MAX_ANALYSES rollover and makes old rows permanently unjoinable.
    """
    _append_event("OPEN", {
        "coin": coin,
        "side": side,
        "entry_px": entry_px,
        "notional_usd": notional_usd,
        "order_id": order_id,
        "leverage": leverage,
        "analysis_id": analysis_id,
        "perception_id": perception_id,
        "config_snapshot": config_snapshot,
    })


def record_scale_out(
    coin: str,
    side: str,
    entry_px: float,
    exit_px: float,
    size_coin: float,
    notional_usd: float,
    realized_pnl_pct: float,
    realized_pnl_usd: float,
    spot_pct: float,
    leverage: int,
    fee_usd: float | None = None,
    hold_minutes: float | None = None,
    fill_ts_ms: int | None = None,
    source: str = "tp_scale_out",
) -> bool:
    """Record a partial (scale-out) close — the TP half taken server-side.

    The exchange-side TP trigger (`tp_scale_fraction`, executor entry bracket)
    fills WITHOUT any bot code running; the DSL tracker only notices the size
    shrink one rehydrate cycle later. Before 2026-09-22 that banked half never
    reached the ledger at all: the final CLOSE row books P/L on the *remaining*
    size only (close_position_market reads current exchange szi), so every
    TP-scaled winner was under-reported by roughly one half (39 such rows in
    the pre-fix ledger — TAO 2026-09-21 booked +$0.44 with ~+$0.54 invisible).

    Deliberately NOT a CLOSE event: the OPEN↔CLOSE stack pairing in
    `_reconcile_ledger_closes` (and every ledger analysis script) must keep
    seeing exactly one CLOSE per OPEN, so this rides as its own event type.
    Consumers summing net P/L should add SCALE_OUT.realized_pnl_usd to the
    CLOSE sum.
    """
    fill_ts_int: Optional[int] = None
    if fill_ts_ms is not None:
        typed = _ledger_typed_number(fill_ts_ms, positive=True, integer=True)
        if typed is None:
            logger.warning("[ledger] invalid scale-out fill timestamp")
            return False
        fill_ts_int = int(typed)
    else:
        if source == "tp_scale_out":
            logger.warning("[ledger] actual scale-out requires fill_ts_ms")
            return False
    rec = {
        "coin": coin,
        "side": side,
        "entry_px": entry_px,
        "exit_px": exit_px,
        "size_coin": size_coin,
        "notional_usd": notional_usd,
        "realized_pnl_pct": realized_pnl_pct,
        "realized_pnl_usd": realized_pnl_usd,
        "spot_pct": spot_pct,
        "leverage": leverage,
        "fee_usd": fee_usd,
        "hold_minutes": hold_minutes,
        "source": source,
    }
    if fill_ts_int is not None:
        rec["fill_ts_ms"] = fill_ts_int
        try:
            rec["fill_ts_iso"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(fill_ts_int / 1000))
        except (TypeError, ValueError, OverflowError, OSError):
            logger.warning("[ledger] invalid scale-out fill timestamp range")
            return False
    return _append_event("SCALE_OUT", rec)


def _close_identity(row: Dict[str, Any]) -> Optional[tuple]:
    """Stable identity for a confirmed close, when the writer supplied it."""
    if row.get("event") != "CLOSE":
        return None
    base = (row.get("coin"), row.get("side"), row.get("entry_px"))
    order_id = row.get("order_id")
    if isinstance(order_id, str) and order_id:
        return ("order", *base, order_id)
    fill_ts = row.get("fill_ts_ms")
    if fill_ts is not None:
        return ("fill", *base, row.get("exit_px"), row.get("size_coin"), fill_ts)
    exit_ts = row.get("exit_ts_ms")
    if exit_ts is not None:
        return ("exit", *base, row.get("exit_px"), row.get("size_coin"), exit_ts)
    return None


def record_close(
    coin: str,
    side: str,
    entry_px: float,
    exit_px: float,
    notional_usd: float,
    realized_pnl_pct: float,
    realized_pnl_usd: float,
    spot_pct: float,
    hold_minutes: float | None,
    leverage: int,
    fee_usd: float | None = None,
    funding_cost_usd: float | None = None,
    exit_reason: str | None = None,
    exit_type: str | None = None,
    perception_id: str | None = None,
    size_coin: float | None = None,
    order_id: str | None = None,
    fill_ts_ms: int | None = None,
    exit_ts_ms: int | None = None,
) -> bool:
    """Record a closing trade with full realized details.

    perception_id carries the join key back to the duel perception log so
    closed rows can be mapped to the paired A/B verdict directly (no
    .agent-memory.json bridge).
    """
    size_value: Optional[float] = None
    if size_coin is not None:
        if _ledger_typed_number(size_coin, positive=True) is None:
            logger.warning("[ledger] invalid close size identity")
            return False
        size_value = size_coin
    fill_ts_int: Optional[int] = None
    if fill_ts_ms is not None:
        typed = _ledger_typed_number(fill_ts_ms, positive=True, integer=True)
        if typed is None:
            logger.warning("[ledger] invalid close fill timestamp")
            return False
        fill_ts_int = int(typed)
    exit_ts_int: Optional[int] = None
    if exit_ts_ms is not None:
        typed = _ledger_typed_number(exit_ts_ms, positive=True, integer=True)
        if typed is None:
            logger.warning("[ledger] invalid close exit timestamp")
            return False
        exit_ts_int = int(typed)
    rec = {
        "coin": coin,
        "side": side,
        "entry_px": entry_px,
        "exit_px": exit_px,
        "notional_usd": notional_usd,
        "realized_pnl_pct": realized_pnl_pct,
        "realized_pnl_usd": realized_pnl_usd,
        "spot_pct": spot_pct,
        "hold_minutes": hold_minutes,
        "leverage": leverage,
        "fee_usd": fee_usd,
        "funding_cost_usd": funding_cost_usd,
        "exit_reason": exit_reason,
        "exit_type": exit_type,
        "perception_id": perception_id,
    }
    if size_value is not None:
        rec["size_coin"] = size_value
    if order_id is not None:
        rec["order_id"] = order_id
    if fill_ts_int is not None:
        rec["fill_ts_ms"] = fill_ts_int
        try:
            rec["fill_ts_iso"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(fill_ts_int / 1000))
        except (TypeError, ValueError, OverflowError, OSError):
            logger.warning("[ledger] invalid close fill timestamp range")
            return False
    if exit_ts_int is not None:
        rec["exit_ts_ms"] = exit_ts_int
    return _append_event("CLOSE", rec)


def _pair_key(ev: Dict[str, Any]) -> tuple | None:
    """(coin, side, entry_px) identity used to pair an OPEN with its CLOSE.

    Returns None for a row too malformed to pair — callers skip those rather
    than guessing, so a corrupt line can never close (or resurrect) a position.
    """
    try:
        coin = str(ev.get("coin") or "")
        side = str(ev.get("side") or "").strip().lower()
        px_raw = ev.get("entry_px")
        if px_raw is None:
            return None
        px = round(float(px_raw), 10)
    except (TypeError, ValueError):
        return None
    if not coin or not side:
        return None
    return coin, side, px


# Warn once per process: the missing-ledger read returns 0 by design
# (bootstrap), but silence would hide a lost volume with live positions.
_LANE_LEDGER_MISSING_WARNED = False


def count_open_with_lane(lane_tag: str) -> int:
    """OPEN rows tagged config_snapshot.lane == lane_tag with no CLOSE yet.

    This is the aligned-short lane's LIVE slot occupancy (board t_2e23804b
    experiment, owner call 2026-10-30). Read off the append-only ledger rather
    than the in-process DSL trackers so the count survives a container
    recreate — the same restart-safety discipline the daily-PnL and cooldown
    reads use. House pairing: (coin, side, entry_px) as a MULTISET — per key,
    live = max(0, opens - closes). Set-based pairing was the pre-fix bug
    (go-live review 2026-10-31): one historical CLOSE at a key poisoned every
    later OPEN at the same price, so a same-price re-entry read 0 and the lane
    could exceed its slot budget — an over-admit fail direction. Multiset
    pairing fixes same-subsystem re-entries; a close from a DIFFERENT
    subsystem at an identical float entry_px could still misattribute, but
    float-precision px makes cross-subsystem collisions vanishingly rare and
    it is strictly rarer than the bug this replaces. Missing file degrades to
    0 (a genuinely fresh ledger has no file; blocking there would deadlock the
    lane's first entry) but logs a WARNING, because a missing ledger with
    live positions is a bookkeeping incident. Unreadable -> -1: a lane that
    cannot prove its own occupancy must not over-admit.
    """
    tag = str(lane_tag or "").strip().lower()
    if not tag:
        return 0
    opens: Dict[tuple, int] = {}
    closes: Dict[tuple, int] = {}
    try:
        with open(LEDGER_FILE, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                key = _pair_key(ev)
                if key is None:
                    continue
                event = str(ev.get("event") or "").upper()
                if event == "OPEN":
                    snap = ev.get("config_snapshot")
                    if isinstance(snap, dict) and \
                            str(snap.get("lane") or "").strip().lower() == tag:
                        opens[key] = opens.get(key, 0) + 1
                elif event == "CLOSE":
                    closes[key] = closes.get(key, 0) + 1
    except FileNotFoundError:
        global _LANE_LEDGER_MISSING_WARNED
        if not _LANE_LEDGER_MISSING_WARNED:
            _LANE_LEDGER_MISSING_WARNED = True
            logger.warning(
                f"[ledger] count_open_with_lane({tag}): LEDGER FILE MISSING "
                f"({LEDGER_FILE}) — reading 0 occupancy. If any lane "
                f"positions are live this is a bookkeeping incident.")
        return 0
    except Exception as exc:  # unreadable ledger -> assume full, not empty
        logger.warning(f"[ledger] count_open_with_lane({tag}) failed: {exc}")
        return -1
    return sum(max(0, n - closes.get(k, 0)) for k, n in opens.items())
