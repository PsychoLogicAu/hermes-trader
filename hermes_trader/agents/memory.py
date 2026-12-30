"""Persistent agent memory — a disk-backed singleton loaded from .agent-memory.json."""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _decision_memory_mutation(fn):
    """Serialize memory mutations with the process-wide decision barrier."""
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        if getattr(self, "_decision_pure_computation", False):
            return fn(self, *args, **kwargs)
        from hermes_trader.client.hl_client import (
            _begin_decision_side_effect, _end_decision_side_effect)
        _begin_decision_side_effect("memory")
        try:
            return fn(self, *args, **kwargs)
        finally:
            _end_decision_side_effect("memory")
    return wrapped


# Anchored to the repo root (mirrors config_store.py), not os.getcwd() — so the
# MCP server and the trading loop always share one .agent-memory.json regardless
# of which directory each was launched from.
# Override with HERMES_AGENT_MEMORY_FILE when deploying behind a mounted volume.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MEMORY_FILE = os.environ.get(
    "HERMES_AGENT_MEMORY_FILE",
    os.path.join(_REPO_ROOT, ".agent-memory.json"),
)

MAX_PERCEPTIONS = 500
MAX_ANALYSES = 200
MAX_TRADES = 100
MAX_CLOSES = 500  # realized trade outcomes — backs win-rate / payoff / risk-of-ruin / Phase-3 stats


class AgentMemory:
    """Singleton — persistent in-memory state + disk persistence."""

    _instance: Optional["AgentMemory"] = None

    def __init__(self) -> None:
        self._perceptions: List[Dict[str, Any]] = []
        self._analyses: List[Dict[str, Any]] = []
        self._trades: List[Dict[str, Any]] = []
        self._closes: List[Dict[str, Any]] = []  # realized exits (the trade-outcome store)
        # Entry context keyed by "COIN_side" — entry time + the signal snapshot at
        # entry, so the matching close can carry it for the forward signal backtest.
        self._entry_ctx: Dict[str, Dict[str, Any]] = {}
        self._cooldowns: Dict[str, int] = {}
        self._equity: float = 0
        self._daily_pnl: float = 0
        self._peak_daily_pnl: float = 0  # high-water mark of daily_pnl (intraday, resets at UTC roll)
        self._start_of_day_equity: float = 0
        # Contribution level at the instant SOD equity was stamped —
        # track_daily_pnl subtracts only contributions since then.
        self._sod_contrib_baseline: float = 0.0
        self._day_start_ts: int = 0
        self._daily_halt_until: int = 0  # epoch ms; daily-halt timer (see arm_daily_halt)
        self._daily_halt_day: str = ""   # UTC day the active halt was armed on
        # Equity plausibility filter state (see track_daily_pnl): the divergent
        # reading under sustained-reassertion evaluation, when it was first
        # seen, and whether the LAST tick was rejected as implausible.
        self._suspect_reading: float = 0.0
        self._suspect_first_ts: float = 0.0
        self._last_read_suspect: bool = False
        self._open_positions: List[Dict[str, Any]] = []
        self._initialized = False
        # Guards every mutation of the in-memory lists/dicts AND flush(). The
        # research phase can run on multiple worker threads (research_max_workers
        # > 1), and flush() snapshots the state then writes it via a tmp file +
        # os.replace — two concurrent flushes can interleave and corrupt the
        # JSON. RLock (not Lock) because the mutating methods call flush() while
        # already holding this same lock.
        self._lock = threading.RLock()

    @classmethod
    def get_instance(cls) -> "AgentMemory":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── Persistence ─────────────────────────────────────────────────────────

    @_decision_memory_mutation
    def load(self) -> None:
        """Load state from disk."""
        if self._initialized:
            return
        try:
            with open(MEMORY_FILE, "r") as f:
                data = json.load(f)

            self._perceptions = (data.get("perceptions") or [])[:MAX_PERCEPTIONS]
            self._analyses = (data.get("analyses") or [])[:MAX_ANALYSES]
            self._trades = (data.get("trades") or [])[:MAX_TRADES]
            self._closes = (data.get("closes") or [])[:MAX_CLOSES]
            self._entry_ctx = data.get("entryCtx") or {}

            # Rebuild cooldowns
            self._cooldowns.clear()
            now = int(time.time() * 1000)
            for c in (data.get("cooldowns") or []):
                if c.get("expires", 0) > now:
                    self._cooldowns[c["coin"]] = c["expires"]

            self._equity = data.get("equity", 0)
            self._daily_pnl = data.get("dailyPnl", 0)
            self._start_of_day_equity = data.get("startOfDayEquity", 0)
            self._day_start_ts = data.get("dayStartTs", 0)
            self._sod_contrib_baseline = data.get("sodContribBaseline", 0.0)
            _dh = int(data.get("dailyHaltUntil", 0) or 0)
            self._daily_halt_until = _dh if _dh > now else 0
            self._daily_halt_day = str(data.get("dailyHaltDay", "") or "") if self._daily_halt_until else ""
            self._open_positions = data.get("openPositions", [])

            logger.info(
                f"[memory] loaded {len(self._perceptions)} perceptions, "
                f"{len(self._analyses)} analyses, {len(self._trades)} trades from {MEMORY_FILE}"
            )
        except FileNotFoundError:
            logger.info("[memory] no existing memory file found, starting fresh")
        except Exception as e:
            logger.error(f"[memory] load failed: {e}")

        self._initialized = True

    @_decision_memory_mutation
    def flush(self) -> None:
        """Save current state to disk.

        GUARD: never flush from an un-hydrated singleton. A process that imports
        memory but didn't call load() (a test, the dashboard server, an MCP tool)
        has empty in-memory state; flushing it would TRUNCATE the live
        .agent-memory.json over good data (observed 2026-06-15: a pytest run wiped
        92 trades + the day's SOD baseline, forcing a SOD re-baseline on restart).
        Only the loaded owner (the trading loop) may persist.
        """
        if not self._initialized:
            return
        try:
            with self._lock:
                data = {
                    "perceptions": self._perceptions,
                    "analyses": self._analyses,
                    "trades": self._trades,
                    "closes": self._closes,
                    "entryCtx": self._entry_ctx,
                    "cooldowns": [{"coin": coin, "expires": exp} for coin, exp in self._cooldowns.items()],
                    "equity": self._equity,
                    "dailyPnl": self._daily_pnl,
                    "startOfDayEquity": self._start_of_day_equity,
                    "dayStartTs": self._day_start_ts,
                    "sodContribBaseline": self._sod_contrib_baseline,
                    "dailyHaltUntil": self._daily_halt_until,
                    "dailyHaltDay": self._daily_halt_day,
                    "openPositions": self._open_positions,
                }
                tmp = MEMORY_FILE + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp, MEMORY_FILE)
        except Exception as e:
            logger.error(f"[memory] save failed: {e}")

    # ── Write operations ────────────────────────────────────────────────────

    @_decision_memory_mutation
    def record_perception(self, p: Dict[str, Any]) -> None:
        with self._lock:
            self._perceptions.append(p)
            if len(self._perceptions) > MAX_PERCEPTIONS:
                self._perceptions.pop(0)

    @_decision_memory_mutation
    def record_analysis(self, a: Dict[str, Any]) -> None:
        with self._lock:
            self._analyses.append(a)
            if len(self._analyses) > MAX_ANALYSES:
                self._analyses.pop(0)

    @_decision_memory_mutation
    def record_trade(self, t: Dict[str, Any]) -> None:
        with self._lock:
            self._trades.append(t)
            if len(self._trades) > MAX_TRADES:
                self._trades.pop(0)

    @_decision_memory_mutation
    def record_entry_context(self, coin: str, side: str, ctx: Dict[str, Any]) -> None:
        """Stash entry time + signal snapshot for an opening position, so its close
        can carry it into the outcome store (forward signal backtest)."""
        self._entry_ctx[f"{coin}_{side}"] = ctx
        self.flush()

    @_decision_memory_mutation
    def pop_entry_context(self, coin: str, side: str) -> Dict[str, Any]:
        """Retrieve + clear the entry context for a closing position (or {})."""
        ctx = self._entry_ctx.pop(f"{coin}_{side}", {})
        if ctx:
            self.flush()
        return ctx

    @_decision_memory_mutation
    def record_close(self, c: Dict[str, Any]) -> None:
        """Append a realized exit to the outcome store and persist.

        This is THE source of realized PnL — previously outcomes only existed in
        log text (trades[].pnl was never populated), so win-rate / payoff / RoR /
        Phase-3 stats had nothing to read. Called from close_position_market so a
        single chokepoint covers DSL, AI-close, and kill-switch exits.
        Expected keys: coin, side, entry_px, exit_px, spot_pct, realized_pnl_pct
        (leveraged, net fees), realized_pnl_usd (net USD), leverage, closed_at.
        """
        self._closes.append(c)
        if len(self._closes) > MAX_CLOSES:
            self._closes.pop(0)
        self.flush()

    @_decision_memory_mutation
    def update_equity(self, eq: float) -> None:
        self._equity = eq

    @_decision_memory_mutation
    def track_daily_pnl(self, current_equity: float, net_contributions: float = 0.0) -> None:
        """Reset baseline at UTC midnight so dailyPnl reflects today's gains.

        `net_contributions` is the cumulative USDC flow into the tradeable
        equity pool since `_day_start_ts` (positive = money came in,
        negative = money left). Subtracting it makes daily PnL invariant
        to deposits, withdrawals, and spot↔perp transfers — otherwise a
        $50 spot→perp transfer looks like $50 of trading profit. Callers
        that don't have a ledger source should pass 0 (degrades to the
        old behavior).
        """
        from datetime import datetime, timezone
        import time as _time
        # ── Partial-dex degraded-read filter ────────────────────────────
        # A flaky per-dex query can drop a whole clearinghouse from the
        # aggregate (observed 2026-06-12 08:06: aggregate momentarily read
        # xyz-only $59.7 vs true $98.7 → dailyPnl printed −$39 and tripped
        # the daily-loss gate; had it landed in the heartbeat instead, the
        # HARD kill-switch would have flattened the whole book on fiction).
        # A real >25% equity move inside 3 minutes is impossible at ~2x
        # gross book without liquidation, so reject fast spikes and keep
        # the prior reading; a SUSTAINED move re-asserts itself after 180s
        # and is then accepted (genuine crash detection delayed ≤3min).
        #
        # 2026-10-03 fix: the comparison is against the last ACCEPTED
        # reading NO MATTER how stale. The old filter skipped the 25% check
        # when prev was >180s old — but a 429 storm's failed fetches skip
        # memory updates WITHOUT updating _last_eq_reading_ts, so the gap
        # went stale and a partial-dex $6.19 read vs the true $954 was
        # accepted unconditionally (phantom −$948 daily PnL, first-ever
        # HARD killswitch fire). Sustained re-assertion (same divergent
        # reading for ≥180s) is the ONLY way a big swing gets in.
        now_s = _time.time()
        prev_eq = getattr(self, "_last_eq_reading", 0.0)
        if (prev_eq > 0 and current_equity > 0
                and abs(current_equity - prev_eq) / prev_eq > 0.25):
            suspect_reading = getattr(self, "_suspect_reading", 0.0)
            suspect_first = getattr(self, "_suspect_first_ts", 0.0)
            if (suspect_first
                    and (now_s - suspect_first) >= 180
                    and abs(current_equity - suspect_reading) / prev_eq < 0.05):
                logger.warning(
                    f"[memory] equity swing ${prev_eq:.2f} -> "
                    f"${current_equity:.2f} sustained >=180s — accepting "
                    f"(real move)."
                )
            else:
                if (not suspect_first
                        or abs(current_equity - suspect_reading) / prev_eq >= 0.05):
                    self._suspect_reading = current_equity
                    self._suspect_first_ts = now_s
                self._last_read_suspect = True
                logger.error(
                    f"[memory] IMPLAUSIBLE equity swing ${prev_eq:.2f} -> "
                    f"${current_equity:.2f} — suspected partial-dex degraded "
                    f"read; IGNORING this tick (kill-switch protected). "
                    f"Sustained re-assertion after 180s is accepted."
                )
                return
        self._suspect_reading = 0.0
        self._suspect_first_ts = 0.0
        self._last_read_suspect = False
        self._last_eq_reading = current_equity
        self._last_eq_reading_ts = now_s

        today_utc = int(datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        ).timestamp())
        if self._day_start_ts < today_utc or self._start_of_day_equity == 0:
            self._start_of_day_equity = current_equity
            self._day_start_ts = today_utc
            # Stamp the contribution level at the SAME instant as the equity.
            # A mid-day restart would otherwise double-count every transfer
            # already sitting in the balance: SOD equity is stamped at the
            # CURRENT balance (which contains them) while net_contributions is
            # measured from the UTC boundary (which also contains them), so the
            # deposit is subtracted from an equity figure that already includes
            # it and reads as a phantom loss — jamming the kill switch.
            # Re-baselining SOD equity is NOT the fix: it launders a real
            # drawdown out of the kill switch (the 2026-07-09 restart incident).
            # Keeping the equity baseline and offsetting only post-baseline
            # contributions handles both.
            self._sod_contrib_baseline = float(net_contributions or 0.0)
            self._daily_pnl = 0
            self._peak_daily_pnl = 0  # reset high-water mark at the UTC day roll
            # NOTE: the daily-halt timer deliberately SURVIVES the UTC roll —
            # a halt armed at 23:55 must not be laundered by midnight (the
            # fresh day's PnL≈0 would falsely read as "recovered"). It runs to
            # its own timer expiry; early-release only applies on the armed day
            # (see daily_halt_armed_day).
        else:
            # Subtract only contributions SINCE the SOD baseline was stamped,
            # not the full day-boundary delta — a pre-baseline transfer is
            # already in the SOD equity figure (counting it again reads as a
            # phantom loss). getattr so a pre-fix state file or a __new__-built
            # object degrades to the old behaviour instead of raising inside
            # the kill-switch path.
            contrib_since_baseline = (float(net_contributions or 0.0)
                                      - getattr(self, "_sod_contrib_baseline", 0.0))
            self._daily_pnl = (current_equity - self._start_of_day_equity
                               - contrib_since_baseline)
        # Track the day's peak PnL so a give-back breaker can lock in green days.
        self._peak_daily_pnl = max(self._peak_daily_pnl, self._daily_pnl)
        self._equity = current_equity

    def peak_daily_pnl(self) -> float:
        """Intraday high-water mark of daily PnL (resets at UTC midnight)."""
        return self._peak_daily_pnl

    def last_read_suspect(self) -> bool:
        """True when the most recent track_daily_pnl tick was REJECTED as an
        implausible equity swing (suspected partial-dex degraded read). The
        HARD kill-switch refuses to flatten while this is set — a degraded
        aggregate can fabricate a catastrophic daily PnL (2026-10-03: a
        429'd HIP-3 dex query dropped ~$948 of idle equity from the
        aggregate; the phantom -$948.16 fired the first-ever HARD fire and
        flattened the book on fiction)."""
        return getattr(self, "_last_read_suspect", False)

    # ── Daily-halt timer (equity-relative kill switch) ──────────────────────
    # When daily PnL breaches the equity-relative kill threshold, new entries
    # are blocked for `halt_min` (a TIMER, not a UTC-rollover lock): it lifts
    # on expiry, or early once the day's PnL recovers past the release band
    # (the regime changed back). Persisted so a restart can't launder the halt.

    def daily_halt_remaining_min(self) -> float:
        exp = getattr(self, "_daily_halt_until", 0) or 0
        remaining = (exp - int(time.time() * 1000)) / 60_000
        return remaining if remaining > 0 else 0.0

    def daily_halt_armed_day(self) -> str:
        """UTC day ('YYYY-MM-DD') the ACTIVE halt was armed on ('' if none).
        The early-release path only applies on that day: after a UTC roll the
        fresh day's PnL (≈0) says nothing about the old day's regime, and a
        halt armed near midnight must not be laundered by the day rolling."""
        if self.daily_halt_remaining_min() <= 0:
            return ""
        return getattr(self, "_daily_halt_day", "") or ""

    @_decision_memory_mutation
    def arm_daily_halt(self, minutes: float, utc_day: str = "") -> None:
        """Extend-or-set the halt timer (never shortens an active halt)."""
        until = int(time.time() * 1000 + minutes * 60_000)
        if until > (getattr(self, "_daily_halt_until", 0) or 0):
            self._daily_halt_until = until
            self._daily_halt_day = utc_day
            self.flush()

    @_decision_memory_mutation
    def clear_daily_halt(self) -> None:
        if getattr(self, "_daily_halt_until", 0):
            self._daily_halt_until = 0
            self._daily_halt_day = ""
            self.flush()

    # ── Loss cooldown (anti-revenge re-entry) ───────────────────────────────
    # Backed by the persisted `_cooldowns` dict (coin -> expires_ms), which was
    # serialized but never written/read until 2026-06-11 — wired up after TON
    # was churned 3x in one day (-1.4%, -0.9%, -6.5% ROE): the AI re-bought the
    # same falling name as soon as the standard 60min cooldown expired.

    @_decision_memory_mutation
    def set_loss_cooldown(self, coin: str, until_ms: int) -> None:
        """Block re-entry on `coin` until `until_ms` (epoch ms)."""
        self._cooldowns[coin] = int(until_ms)
        self.flush()

    def loss_cooldown_remaining_min(self, coin: str) -> float:
        """Minutes left on `coin`'s loss cooldown (0 when expired/absent)."""
        exp = self._cooldowns.get(coin)
        if not exp:
            return 0.0
        import time as _t
        remaining = (int(exp) - int(_t.time() * 1000)) / 60_000
        if remaining <= 0.0:
            # This getter is also called inside read-only decision snapshots.
            # Expired entries are harmless history; never mutate persistent
            # state from a read-only getter (the normal mutation paths own
            # cleanup).
            return 0.0
        return remaining

    @_decision_memory_mutation
    def update_open_positions(self, pos: List[Dict[str, Any]]) -> None:
        self._open_positions = list(pos)

    def open_position_coins(self) -> set:
        """Set of coins with a live (non-zero) open position. The loop exempts
        these from the pre-research cooldown so the AI can still issue a CLOSE
        on something we already hold — AI-driven exits must never be starved by
        the re-entry cooldown."""
        coins = set()
        for p in self._open_positions:
            if not isinstance(p, dict):
                continue
            pos = p.get("position", p)
            coin = pos.get("coin")
            try:
                if coin and float(pos.get("szi", 0) or 0) != 0:
                    coins.add(coin)
            except (TypeError, ValueError):
                continue
        return coins

    # ── Read operations ─────────────────────────────────────────────────────

    def get_recent_perceptions(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._perceptions[-limit:]

    def get_recent_analyses(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._analyses[-limit:]

    def get_recent_trades(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._trades[-limit:]

    def latest_trade_ts_by_coin(self, limit: int = 20) -> Dict[str, int]:
        """Map each coin to its NEWEST executed_at within the last `limit`
        trades. Backs the loop's pre-research cooldown — must be the newest,
        not the oldest, or a coin traded twice in the window keeps paying for
        redundant LLM research while it's still inside its cooldown."""
        out: Dict[str, int] = {}
        for t in self.get_recent_trades(limit):  # chronological → newest wins
            if t.get("coin") and t.get("executed_at"):
                out[t["coin"]] = t["executed_at"]
        return out

    def count_entries_since(self, coin: str, since_ms: int, limit: int = 100) -> int:
        """Count this coin's executed ENTRIES with executed_at >= since_ms.

        Backs the per-coin re-entry cap preflight (upstream 6181322895ab). Trade
        records are written only on successful entries (executor.record_trade),
        so this counts real fills, not blocked candidates. `limit` is the recent
        trade window to scan (MAX_TRADES=100 covers the default 24h window at
        this book's churn)."""
        n = 0
        for t in self.get_recent_trades(limit):
            if t.get("coin") == coin and (t.get("executed_at") or 0) >= since_ms:
                n += 1
        return n

    def latest_close_ts_by_coin(self, limit: int = 200) -> Dict[str, int]:
        """Map each coin to its NEWEST realized close (closed_at ms)."""
        out: Dict[str, int] = {}
        for c in self.get_closes(limit):  # chronological → newest wins
            if c.get("coin") and c.get("closed_at"):
                out[c["coin"]] = int(c["closed_at"])
        return out

    def cooldown_floor_ts_by_coin(self, trade_limit: int = 50,
                                  close_limit: int = 200) -> Dict[str, int]:
        """Per coin: max(newest open fill, newest close) — the timestamp the
        standard `cooldown_min` counts from (2026-09-02: close-armed).

        Arming at OPEN meant a position held longer than `cooldown_min` had
        already burned its cooldown mid-trade, so the instant it exited it was
        re-enterable with zero breathing room. Taking the max of the two
        timestamps arms the window from whichever came later — a live
        position's open fill still counts as the floor, so nothing changes
        for coins we are holding."""
        out = self.latest_trade_ts_by_coin(trade_limit)
        for coin, ts in self.latest_close_ts_by_coin(close_limit).items():
            if ts > out.get(coin, 0):
                out[coin] = ts
        return out

    def get_all_trades(self) -> List[Dict[str, Any]]:
        return list(self._trades)

    def get_all_analyses(self) -> List[Dict[str, Any]]:
        return list(self._analyses)

    def get_analysis_by_id(self, id: str) -> Optional[Dict[str, Any]]:
        for a in self._analyses:
            if a["id"] == id:
                return a
        return None

    def get_win_rate(self) -> Dict[str, float]:
        # Prefer the realized outcome store; fall back to the legacy (never-
        # populated) trades[].pnl shape for backward compat.
        if self._closes:
            wins = sum(1 for c in self._closes if (c.get("realized_pnl_pct") or 0) > 0)
            total = len(self._closes)
            return {"wins": wins, "total": total, "rate": wins / total if total else 0}
        closed = [t for t in self._trades if t.get("exitPx") is not None and t.get("pnl") is not None]
        wins = sum(1 for t in closed if (t.get("pnl") or 0) > 0)
        total = len(closed)
        return {"wins": wins, "total": total, "rate": wins / total if total > 0 else 0}

    def get_payoff_stats(self, limit: int = 200) -> Dict[str, float]:
        """Realized win-rate + payoff ratio (avg win / avg loss) from the outcome
        store — the inputs to risk-of-ruin and the Phase-3 report. Uses leveraged
        realized_pnl_pct (net fees). Returns zeros when there are no closes yet."""
        rows = self._closes[-limit:]
        wins = [float(c.get("realized_pnl_pct") or 0) for c in rows if (c.get("realized_pnl_pct") or 0) > 0]
        losses = [abs(float(c.get("realized_pnl_pct") or 0)) for c in rows if (c.get("realized_pnl_pct") or 0) <= 0]
        n = len(rows)
        win_rate = len(wins) / n if n else 0.0
        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        payoff = (avg_win / avg_loss) if avg_loss > 0 else 0.0
        return {
            "n": n, "win_rate": win_rate, "avg_win_pct": avg_win,
            "avg_loss_pct": avg_loss, "payoff_ratio": payoff,
        }

    def last_close_for(self, coin: str) -> Optional[Dict[str, Any]]:
        """Most recent realized close for `coin` (for momentum re-entry: the
        stop-out price to compare against). None if never closed."""
        for c in reversed(self._closes):
            if c.get("coin") == coin:
                return c
        return None

    def get_closes(self, limit: int = 200) -> List[Dict[str, Any]]:
        return self._closes[-limit:]

    def get_daily_pnl(self) -> float:
        return self._daily_pnl

    def get_day_start_ts(self) -> int:
        """UTC-midnight unix-seconds timestamp for the in-progress trading day."""
        return self._day_start_ts

    def get_full_state(self) -> Dict[str, Any]:
        return {
            "recent_perceptions": self.get_recent_perceptions(),
            "recent_analyses": self.get_recent_analyses(),
            "recent_trades": self.get_recent_trades(),
            "win_rate": self.get_win_rate(),
            "equity": self._equity,
            "daily_pnl": self._daily_pnl,
            "start_of_day_equity": self._start_of_day_equity,
            "open_positions": self._open_positions,
        }


# Module-level singleton.
memory = AgentMemory.get_instance()
