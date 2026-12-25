"""Equity-relative daily kill + halt timer, and stop-specific loss cooldown."""
import time

import pytest

from hermes_trader.agents.risk_gates import (
    GateContext, daily_loss_kill_switch, effective_daily_kill_usd,
    flatten_daily_kill_usd, hard_killswitch_should_fire)


def _ctx(daily_pnl=0.0, equity=100.0):
    return GateContext(
        confidence=0.9, current_positions=[], trade_notional_usd=30,
        daily_pnl=daily_pnl, market_volume_24h_usd=1e8, coin="ETH",
        trade_side="long", has_binary_news_risk=False, equity=equity,
        total_open_notional=0.0)


# ── effective_daily_kill_usd ────────────────────────────────────────────────

def test_pct_of_equity_basic():
    cfg = {"daily_kill_pct_of_equity": 0.10, "daily_kill_cap_usd": 100,
           "daily_kill_min_usd": 8}
    assert effective_daily_kill_usd(cfg, 90.0) == pytest.approx(9.0)
    assert effective_daily_kill_usd(cfg, 500.0) == pytest.approx(50.0)


def test_cap_binds_on_big_equity():
    cfg = {"daily_kill_pct_of_equity": 0.10, "daily_kill_cap_usd": 100,
           "daily_kill_min_usd": 8}
    # 10% of $1M = $100k but the cap holds it at $100
    assert effective_daily_kill_usd(cfg, 1_000_000.0) == 100.0


def test_floor_binds_on_small_equity():
    cfg = {"daily_kill_pct_of_equity": 0.10, "daily_kill_cap_usd": 100,
           "daily_kill_min_usd": 8}
    # 10% of $30 = $3 but the floor keeps the brake at $8 (noise guard)
    assert effective_daily_kill_usd(cfg, 30.0) == 8.0


def test_disabled_when_pct_unset_or_zero():
    assert effective_daily_kill_usd({"daily_kill_pct_of_equity": 0}, 500.0) == 0.0
    assert effective_daily_kill_usd({}, 500.0) == 0.0  # pct unset → disabled
    # gate passes outright when the kill is disabled, even deep in the red
    r = daily_loss_kill_switch(_ctx(daily_pnl=-25.0), 0.0)
    assert r["pass"] is True


# ── flatten_daily_kill_usd (hard flatten = mult × halt threshold) ──────────

def test_flatten_is_125x_the_halt_threshold_by_default():
    base = {"daily_kill_pct_of_equity": 0.20}
    assert effective_daily_kill_usd(base, 100.0) == 20.0
    assert flatten_daily_kill_usd(base, 100.0) == 25.0  # 1.25 × 20


def test_flatten_mult_overridable():
    cfg = {"daily_kill_pct_of_equity": 0.20, "daily_kill_flatten_mult": 1.5}
    assert flatten_daily_kill_usd(cfg, 100.0) == 30.0


def test_flatten_mult_one_restores_flat_behaviour():
    cfg = {"daily_kill_pct_of_equity": 0.20, "daily_kill_flatten_mult": 1.0}
    assert flatten_daily_kill_usd(cfg, 100.0) == effective_daily_kill_usd(cfg, 100.0)


def test_flatten_disabled_with_kill_switch():
    assert flatten_daily_kill_usd({}, 500.0) == 0.0
    assert flatten_daily_kill_usd({"daily_kill_pct_of_equity": 0}, 500.0) == 0.0


def test_flatten_respects_cap_and_floor():
    # base clamps to the $100 cap on a big account; flatten = 1.25 × capped
    cfg = {"daily_kill_pct_of_equity": 0.20, "daily_kill_cap_usd": 100}
    assert flatten_daily_kill_usd(cfg, 10_000.0) == 125.0
    # floor binds on a tiny account; flatten = 1.25 × floored
    cfg = {"daily_kill_pct_of_equity": 0.20, "daily_kill_min_usd": 8}
    assert flatten_daily_kill_usd(cfg, 10.0) == 10.0  # 8 × 1.25


# ── daily_loss_kill_switch ──────────────────────────────────────────────────

def test_equity_relative_positive_shape_blocks():
    # threshold +9 means block when day PnL <= -9
    assert daily_loss_kill_switch(_ctx(daily_pnl=-9.5), 9.0)["pass"] is False
    assert daily_loss_kill_switch(_ctx(daily_pnl=-8.9), 9.0)["pass"] is True


def test_halt_timer_blocks_even_after_partial_recovery():
    # day recovered to -4 (above the -9 block line) but the halt timer set
    # at the breach still runs -> entries stay blocked
    r = daily_loss_kill_switch(_ctx(daily_pnl=-4.0), 9.0, halt_remaining_min=120)
    assert r["pass"] is False
    assert "halt active" in r["reason"]


# ── hard_killswitch_should_fire (heartbeat HARD flatten decision) ───────────

def test_hard_killswitch_fires_on_clean_breach():
    cfg = {"daily_kill_pct_of_equity": 0.20, "daily_kill_cap_usd": 20.0,
           "daily_kill_min_usd": 8}
    # equity 954 -> base clamp $20, flatten thr 25; pnl -30 breaches
    fire, thr = hard_killswitch_should_fire(cfg, 954.0, [{"position": {}}],
                                            -30.0, clean_read=True)
    assert fire is True and thr == 25.0


def test_hard_killswitch_no_fire_on_suspect_read():
    """2026-10-03 replay: phantom -$948.16 from a degraded aggregate read.
    With the plausibility filter rejecting the read (clean_read=False), the
    HARD flatten must NOT fire no matter how deep the phantom PnL is."""
    cfg = {"daily_kill_pct_of_equity": 0.20, "daily_kill_cap_usd": 20.0,
           "daily_kill_min_usd": 8}
    fire, thr = hard_killswitch_should_fire(cfg, 6.19, [{"position": {}}],
                                            -948.16, clean_read=False)
    assert fire is False


def test_hard_killswitch_no_fire_when_disabled_or_flat():
    assert hard_killswitch_should_fire({}, 954.0, [{"position": {}}],
                                       -999.0, clean_read=True)[0] is False
    # no open positions -> nothing to flatten (idempotence after a fire)
    cfg = {"daily_kill_pct_of_equity": 0.20}
    assert hard_killswitch_should_fire(cfg, 954.0, [], -999.0,
                                       clean_read=True)[0] is False
    # degraded equity<=0 read -> never fires (existing guard preserved)
    assert hard_killswitch_should_fire(cfg, 0.0, [{"position": {}}], -999.0,
                                       clean_read=True)[0] is False


def test_hard_killswitch_no_fire_above_threshold():
    cfg = {"daily_kill_pct_of_equity": 0.20, "daily_kill_cap_usd": 20.0}
    fire, thr = hard_killswitch_should_fire(cfg, 954.0, [{"position": {}}],
                                            -24.0, clean_read=True)
    assert fire is False and thr == 25.0


# ── close-booking dedupe (B.36 double-book class) ──────────────────────────

def _dedupe_close_env(monkeypatch, coin="MON", entry_px="0.033503", szi="1000"):
    """Stub the close path so close_position_market sees an OPEN position and
    a full fill every call (the 2026-10-03 shape: killswitch flattened MON,
    the same-tick rehydrate re-synthesized the tracker, and the second
    flatten booked a SECOND CLOSE row)."""
    from hermes_trader.agents import executor
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(executor, "fetch_account_state", lambda u, **kw: {
        "equity": 954.0,
        "asset_positions": [{"position": {"coin": coin, "szi": szi,
                                          "entryPx": entry_px}}],
    })
    monkeypatch.setattr(executor, "get_hl_price", lambda c: float(entry_px))
    monkeypatch.setattr(executor, "place_hl_order",
                        lambda is_buy, size, mid_price, coin, **kw: {
                            "ok": True, "order_id": "x",
                            "avg_px": float(entry_px), "total_sz": float(szi)})
    monkeypatch.setattr(executor, "cancel_open_orders_for_coin", lambda c: 0)
    monkeypatch.setattr(executor.memory, "pop_entry_context",
                        lambda coin, side: {})
    rows = []
    monkeypatch.setattr(executor, "record_close", lambda **kw: rows.append(kw))
    monkeypatch.setattr(executor.memory, "record_close", lambda c: None)
    return executor, rows


def test_duplicate_close_within_window_books_once(monkeypatch):
    """Two booked closes of the SAME coin/side/entry within 10min book
    exactly ONE ledger row (the 2026-10-03 MON double-CLOSE, §B.36)."""
    from hermes_trader.agents import executor
    executor._recently_closed_full.clear()
    executor, rows = _dedupe_close_env(monkeypatch)
    try:
        r1 = executor.close_position_market("MON", "killswitch_daily_loss")
        assert r1.get("noop") is None and rows and len(rows) == 1
        r2 = executor.close_position_market("MON", "killswitch_daily_loss")
        assert r2.get("noop") == "duplicate_close_recent"
        assert len(rows) == 1, "second close must NOT book a second row"
        assert "realized_pnl_pct" not in r2  # nothing booked on the dup
    finally:
        executor._recently_closed_full.clear()


def test_dedupe_key_includes_entry_px_so_reentry_books(monkeypatch):
    """A legitimate re-entry (different entryPx) is NOT swallowed by the
    dedupe — the key is coin+side+entry_px, not coin alone."""
    from hermes_trader.agents import executor
    executor._recently_closed_full.clear()
    executor, rows = _dedupe_close_env(monkeypatch, entry_px="0.033503")
    try:
        executor.close_position_market("MON", "dsl")
        assert len(rows) == 1
        # re-opened at a different entry price -> books normally
        executor.fetch_account_state = lambda u, **kw: {
            "equity": 954.0,
            "asset_positions": [{"position": {"coin": "MON", "szi": "900",
                                              "entryPx": "0.0341"}}],
        }
        monkeypatch.setattr(executor, "place_hl_order",
                            lambda is_buy, size, mid_price, coin, **kw: {
                                "ok": True, "order_id": "y",
                                "avg_px": 0.0341, "total_sz": 900.0})
        r2 = executor.close_position_market("MON", "dsl")
        assert r2.get("noop") is None
        assert len(rows) == 2
    finally:
        executor._recently_closed_full.clear()


def test_dedupe_window_expiry_allows_booking(monkeypatch):
    """After the window passes, a same-key close books again (the guard is a
    window, not a permanent block)."""
    from hermes_trader.agents import executor
    executor._recently_closed_full.clear()
    executor, rows = _dedupe_close_env(monkeypatch)
    try:
        executor.close_position_market("MON", "dsl")
        assert len(rows) == 1
        for k in executor._recently_closed_full:
            executor._recently_closed_full[k] -= 601.0  # age the stamp out
        r2 = executor.close_position_market("MON", "dsl")
        assert r2.get("noop") is None
        assert len(rows) == 2
    finally:
        executor._recently_closed_full.clear()


@pytest.mark.parametrize("total_sz,expected_noop,expect_booking", [
    (400.0, "partial_fill_position_still_open", True),
    (0.0, "fill_size_unconfirmed", False),
    (None, "fill_size_unconfirmed", False),
    ("bad", "fill_size_unconfirmed", False),
])
def test_partial_or_unknown_fill_classification(
        monkeypatch, total_sz, expected_noop, expect_booking):
    """A partial close must not be mistaken for a confirmed flat book."""
    from hermes_trader.agents import executor
    executor._recently_closed_full.clear()
    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(executor, "fetch_account_state", lambda u, **kw: {
        "asset_positions": [{"position": {"coin": "ARB", "szi": "-1000",
                                          "entryPx": "0.11684"}}],
    })
    monkeypatch.setattr(executor, "get_hl_price", lambda c: 0.10522)
    monkeypatch.setattr(executor, "place_hl_order",
                        lambda is_buy, size, mid_price, coin, **kw: {
                            "ok": True, "order_id": "999",
                            "avg_px": 0.10522, "total_sz": total_sz})
    monkeypatch.setattr(executor.memory, "record_close", lambda c: None)
    monkeypatch.setattr(executor.memory, "pop_entry_context",
                        lambda coin, side: {})
    ledger_rows = []
    monkeypatch.setattr(executor, "record_close", lambda **kw: ledger_rows.append(kw))
    deregistered = []
    monkeypatch.setattr(executor, "deregister_position",
                        lambda coin, side: deregistered.append((coin, side)))
    cancelled = []
    monkeypatch.setattr(executor, "cancel_open_orders_for_coin", lambda c: cancelled.append(c))
    try:
        r1 = executor.close_position_market("ARB")
        assert r1.get("noop") == expected_noop
        assert len(ledger_rows) == (1 if expect_booking else 0)
        if expect_booking:
            assert ledger_rows[0]["notional_usd"] == round(400.0 * 0.11684, 4)
        assert deregistered == []
        assert cancelled == []
        assert executor._recently_closed_full == {}
    finally:
        executor._recently_closed_full.clear()


# ── halt timer arm / clear / expiry (memory) ───────────────────────────────

def test_halt_timer_arm_extend_clear(monkeypatch):
    from hermes_trader.agents.memory import AgentMemory
    m = AgentMemory.__new__(AgentMemory)
    m._daily_halt_until = 0
    monkeypatch.setattr(m, "flush", lambda: None)
    assert m.daily_halt_remaining_min() == 0.0
    m.arm_daily_halt(360)
    assert m.daily_halt_remaining_min() == pytest.approx(360, abs=1)
    # extend-or-set never shortens
    m.arm_daily_halt(60)
    assert m.daily_halt_remaining_min() > 300
    m.clear_daily_halt()
    assert m.daily_halt_remaining_min() == 0.0
    # expired timers read as 0
    m._daily_halt_until = int(time.time() * 1000) - 1000
    assert m.daily_halt_remaining_min() == 0.0


# ── stop-specific cooldown arming (close path) ─────────────────────────────

def test_max_loss_arms_longer_cooldown(monkeypatch):
    """close_position_market-equivalent arm logic: max_loss close picks
    max(loss_cooldown_min, stop_loss_cooldown_min); other exits keep the plain."""
    from hermes_trader.agents import executor as ex
    cfg = {"loss_cooldown_min": 180, "stop_loss_cooldown_min": 360}
    for reason, want in (("max_loss (5.2% spot / 15.6% ROE)", 360.0),
                         ("floor_breach", 180.0),
                         ("stale_flat_timeout", 180.0)):
        lc = float(cfg["loss_cooldown_min"])
        if ex._exit_type(reason) == "max_loss":
            lc = max(lc, float(cfg["stop_loss_cooldown_min"]))
        assert lc == want


def test_stop_cooldown_blocks_reentry(monkeypatch):
    """An armed stop cooldown blocks re-entry the same way the plain one does.

    Stubs the cooldown READ (not the singleton dict) so the test is immune to
    the suite-order memory.load() pollution that makes the TON twin flaky."""
    from hermes_trader.agents import executor as ex
    monkeypatch.setattr(
        ex, "read_agent_config",
        lambda: {"mode": "LIVE", "enable_crypto": True, "loss_cooldown_min": 180,
                 "stop_loss_cooldown_min": 360})
    monkeypatch.setattr(ex.memory, "flush", lambda: None)
    monkeypatch.setattr(ex.memory, "loss_cooldown_remaining_min",
                        lambda coin: 300.0 if coin == "PURR" else 0.0)
    monkeypatch.setattr(ex.memory, "last_close_for", lambda coin: {})
    res = ex.maybe_execute({"id": "t9", "coin": "PURR", "verdict": "LONG",
                            "side": "long", "confidence": 0.9})
    assert res["executed"] is False
    assert "loss_cooldown" in res["reason"]
    assert "300min" in res["reason"]  # remaining time reported


# ── close-armed standard cooldown (cooldown_floor_ts_by_coin) ───────────────

def _floor_mem():
    from hermes_trader.agents.memory import AgentMemory
    m = AgentMemory.__new__(AgentMemory)
    m._trades = []
    m._closes = []
    return m


def test_floor_map_prefers_close_when_later():
    m = _floor_mem()
    m._trades = [{"coin": "ETH", "executed_at": 1_000_000}]
    m._closes = [{"coin": "ETH", "closed_at": 5_000_000}]
    assert m.cooldown_floor_ts_by_coin()["ETH"] == 5_000_000


def test_floor_map_prefers_open_fill_when_position_still_hot():
    m = _floor_mem()
    m._trades = [{"coin": "ETH", "executed_at": 9_000_000}]
    m._closes = [{"coin": "ETH", "closed_at": 5_000_000}]  # older close
    assert m.cooldown_floor_ts_by_coin()["ETH"] == 9_000_000


def test_floor_map_includes_open_only_and_close_only_coins():
    m = _floor_mem()
    m._trades = [{"coin": "OPENX", "executed_at": 3_000_000}]
    m._closes = [{"coin": "CLOSEX", "closed_at": 4_000_000}]
    out = m.cooldown_floor_ts_by_coin()
    assert out["OPENX"] == 3_000_000 and out["CLOSEX"] == 4_000_000


# ── halt survives the UTC roll; early-release only on the armed day ─────────

def test_halt_day_recorded_and_cleared(monkeypatch):
    from hermes_trader.agents.memory import AgentMemory
    m = AgentMemory.__new__(AgentMemory)
    m._daily_halt_until = 0
    m._daily_halt_day = ""
    monkeypatch.setattr(m, "flush", lambda: None)
    m.arm_daily_halt(360, utc_day="2026-09-02")
    assert m.daily_halt_armed_day() == "2026-09-02"
    m.clear_daily_halt()
    assert m.daily_halt_armed_day() == ""


def test_expired_halt_has_no_armed_day(monkeypatch):
    from hermes_trader.agents.memory import AgentMemory
    m = AgentMemory.__new__(AgentMemory)
    m._daily_halt_until = int(time.time() * 1000) - 60_000
    m._daily_halt_day = "2026-09-01"
    assert m.daily_halt_armed_day() == ""


def test_utc_roll_no_longer_clears_halt_until():
    """The 23:55-breach case: a halt must run to its own expiry, NOT be
    laundered by the UTC day rolling. track_daily_pnl's roll branch must
    leave _daily_halt_until untouched."""
    import datetime as _d
    from hermes_trader.agents.memory import AgentMemory
    m = AgentMemory.__new__(AgentMemory)
    m._daily_halt_until = int(time.time() * 1000) + 3600_000
    m._daily_halt_day = "2026-09-01"
    m._last_eq_reading = 0.0
    m._last_eq_reading_ts = 0.0
    m._start_of_day_equity = 100.0
    m._day_start_ts = 0            # ancient → forces the roll branch
    m._daily_pnl = -99.0
    m._peak_daily_pnl = 0.0
    m._equity = 0.0
    m.flush = lambda: None
    m.track_daily_pnl(91.0)        # new UTC day begins
    assert m._daily_halt_until > int(time.time() * 1000)  # halt SURVIVED
    assert m._daily_pnl == 0.0                            # day pnl did reset


# ── contribution baseline: deposits must not read as losses ───────────────

def test_mid_day_restart_after_deposit_does_not_invent_a_loss(monkeypatch):
    """Observed 2026-09-06 on the live account. $21.77 was moved onto the
    xyz dex while the loop was down; on restart track_daily_pnl stamped
    start-of-day equity at the CURRENT balance (which already contained the
    transfer) while net_contributions were still measured from the UTC
    boundary (which also contained it). The deposit was subtracted from an
    equity figure that already included it: daily PnL read -$21.77 on an
    account with zero fills, the kill switch read 100% to floor, and every
    entry was refused — correct behaviour on a wrong input.
    """
    from hermes_trader.agents.memory import AgentMemory
    m = AgentMemory()
    monkeypatch.setattr(m, "flush", lambda: None)

    # Day rolled with the loop DOWN; the first tick after restart already
    # contains the transfer in BOTH equity and the contribution ledger.
    m.track_daily_pnl(34.70, net_contributions=21.77)
    assert m.get_daily_pnl() == 0.0  # first tick of a new day is always flat

    # (1) A transfer BEFORE the baseline must NOT read as a loss — nothing
    # has traded since the restart (old code: 34.71-34.70-21.77 = -21.76).
    m.track_daily_pnl(34.71, net_contributions=21.77)
    assert abs(m.get_daily_pnl() - 0.01) < 0.02, (
        f"a transfer was counted as a trading loss: {m.get_daily_pnl()}")

    # (2) A REAL drawdown after the baseline still registers — the guard
    # must not launder a loss out of the kill switch (2026-07-09 failure
    # in the other direction: five restarts, kill never saw a -$75 night).
    m.track_daily_pnl(30.00, net_contributions=21.77)
    assert m.get_daily_pnl() < -4.0, "a genuine drawdown stopped being visible"

    # (3) Money arriving AFTER the baseline stamp is contribution-neutral:
    # a +$20 deposit moves equity, not PnL (old code: 50-34.70-41.77 = -26.47).
    # The +66% jump trips the plausibility filter on its first tick (a jump
    # this size is indistinguishable from a partial-dex read); it is accepted
    # once sustained (same reading re-asserted >=180s — 2026-10-03 filter
    # redesign: staleness of the PREVIOUS read no longer bypasses the check).
    m.track_daily_pnl(50.00, net_contributions=41.77)   # first tick: ignored
    assert m.last_read_suspect() is True
    assert abs(m.get_daily_pnl() - (-4.70)) < 0.02       # unchanged by the jump
    m._suspect_first_ts -= 200  # pretend the 50.00 re-asserted for 200s
    m.track_daily_pnl(50.00, net_contributions=41.77)   # sustained -> accepted
    assert m.last_read_suspect() is False
    assert abs(m.get_daily_pnl() - (50.00 - 34.70 - 20.0)) < 0.01


def test_restart_preserves_sod_baseline_and_contrib_level(tmp_path, monkeypatch):
    """(4) A mid-day restart must NOT re-baseline SOD equity to the current
    balance — that would launder a real drawdown out of the kill switch.
    The equity baseline AND the contribution baseline persist across the
    restart, so a pre-restart deposit stays neutral and the day's loss
    stays visible."""
    from hermes_trader.agents import memory as mem_mod
    from hermes_trader.agents.memory import AgentMemory
    monkeypatch.setattr(mem_mod, "MEMORY_FILE", str(tmp_path / "mem.json"))

    # Before the restart: baseline the day ($5 transfer already in the
    # balance), then take a real -$8 drawdown.
    m1 = AgentMemory()
    m1._initialized = True
    m1.track_daily_pnl(100.0, net_contributions=5.0)
    m1.track_daily_pnl(92.0, net_contributions=5.0)
    assert abs(m1.get_daily_pnl() - (-8.0)) < 1e-6
    m1.flush()

    # Restart: a fresh instance loads the persisted state.
    m2 = AgentMemory()
    m2.load()
    assert m2._start_of_day_equity == 100.0   # NOT re-stamped to 92
    assert m2._sod_contrib_baseline == 5.0    # contribution level persisted
    assert abs(m2.get_daily_pnl() - (-8.0)) < 1e-6

    # Post-restart tick: the drawdown is still visible to the kill switch
    # AND the pre-restart deposit is not subtracted a second time.
    m2.track_daily_pnl(91.5, net_contributions=5.0)
    assert m2.get_daily_pnl() < -8.0, "a restart laundered a real drawdown"
