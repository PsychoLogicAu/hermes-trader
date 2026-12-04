"""Conservative gap-through fill model for bar-based exit replays.

A bar whose range pierces an exit level (hard stop or trailing floor) does not
necessarily fill *at* that level: if the bar OPENED already beyond it, the fill
lands at the worse of the level and the bar open. Pricing every replay exit at
the level ("fill-at-floor", or filling the stop exactly at -cap) is optimistic
and inflated every replay-priced ruling on the board (CA-10, 2026-12-01: the
copilot replays filled stops AT the floor through gaps; corrected versions
filled at the open).

Rule, from the position's point of view:
  * long exits sell  -> a bar that gapped DOWN through the level fills LOWER,
                        i.e. min(level, bar_open) is the worse price.
  * short exits buy back -> a bar that gapped UP through the level fills HIGHER,
                        i.e. max(level, bar_open) is the worse price.

The helpers only decide the PRICE; the caller still owns the breach test
(long: bar.low <= level, short: bar.high >= level). The entry bar must be
skipped by the caller: its open precedes the fill, so its wick carries
pre-fill price action.
"""
from __future__ import annotations

__all__ = ["exit_fill_px", "exit_spot_pct", "exit_roe_pct"]


def exit_fill_px(level_px: float, bar_open: float, side: str) -> float:
    """Worse-of-level/open fill price for a long/short position exit."""
    side = side.lower()
    if side == "long":
        return min(level_px, bar_open)
    if side == "short":
        return max(level_px, bar_open)
    raise ValueError(f"side must be 'long' or 'short', got {side!r}")


def exit_spot_pct(entry_px: float, level_px: float, bar_open: float, side: str) -> float:
    """Signed (trade-direction) spot move % at the conservative fill.

    Positive = favourable (profit), negative = adverse (loss), matching the
    spot_pct convention used by the replay scripts and the ledger.
    """
    fill = exit_fill_px(level_px, bar_open, side)
    if side.lower() == "long":
        return (fill - entry_px) / entry_px * 100.0
    return (entry_px - fill) / entry_px * 100.0


def exit_roe_pct(entry_px: float, level_px: float, bar_open: float,
                 side: str, leverage: float) -> float:
    """exit_spot_pct x leverage (unlevered margin ROE %)."""
    return exit_spot_pct(entry_px, level_px, bar_open, side) * max(1.0, float(leverage))
