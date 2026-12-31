"""Exchange-side closes detected inside close_position_market's flat branches.

UNI 2026-10-15 incident: the exchange-side SL trigger bracket filled at
14:47:49Z, 42s BEFORE the dsl-fast max_loss close ran. The close hit the
`already_flat` branch, DROPPED the live DSL tracker and booked nothing —
deregistering destroyed the only evidence, so rehydrate_from_exchange's
stale-tracker net (settle_stale_closes) never saw it: ghost OPEN, no CLOSE
row, no loss cooldown until a restart's reconcile.

The fix: every flat branch (already_flat / zero_szi /
no_fill_position_already_flat) consults _settle_exchange_side_flat BEFORE
touching the tracker — flat read + live tracker = an exchange-side close,
settled through the same stale-close path (fill attribution, CLOSE row,
outcome store, cooldown, B.36 guard). Unsettled trackers are KEPT for the
next-cycle retry, never silently dropped.

Offline: fills fetch, account state, memory and config are all injected.
"""
import json
import time

import pytest

from hermes_trader import ledger
from hermes_trader.agents import dsl_exit, executor
from hermes_trader import stale_close_settle


@pytest.fixture
def ledger_file(tmp_path):
    path = tmp_path / "trades.jsonl"
    old = ledger.LEDGER_FILE
    ledger.LEDGER_FILE = str(path)
    yield path
    ledger.LEDGER_FILE = old


@pytest.fixture
def clean_state(tmp_path, monkeypatch):
    """Isolate the tracker registry, its state file, and the B.36 dedupe map."""
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl-state.json"))
    saved = dict(dsl_exit._active_positions)
    dsl_exit._active_positions.clear()
    saved_dedupe = dict(executor._recently_closed_full)
    executor._recently_closed_full.clear()
    yield
    dsl_exit._active_positions.clear()
    dsl_exit._active_positions.update(saved)
    executor._recently_closed_full.clear()
    executor._recently_closed_full.update(saved_dedupe)


class FakeMemory:
    def __init__(self):
        self.closes = []
        self.cooldowns = {}

    def record_close(self, c):
        self.closes.append(c)

    def set_loss_cooldown(self, coin, until_ms):
        self.cooldowns[coin] = int(until_ms)

    def pop_entry_context(self, coin, side):
        return {}


@pytest.fixture
def fakes(monkeypatch, clean_state):
    """Patch executor's exchange/memory/config seams. Returns a handle bag."""
    class Bag:
        orders = []
        states = []
        fills = []
        fills_calls = 0
        cancels = []
        memory: object = None
    bag = Bag()
    bag.orders, bag.states, bag.fills, bag.cancels = [], [], [], []

    monkeypatch.setattr(executor, "resolve_user_address", lambda: "0xUSER")
    monkeypatch.setattr(executor, "fetch_account_state",
                        lambda u, **kw: bag.states.pop(0))
    monkeypatch.setattr(executor, "get_hl_price", lambda c: 7.30)
    monkeypatch.setattr(executor, "place_hl_order",
                        lambda **kw: bag.orders.append(kw) or dict(_ORDER_RESULT))
    monkeypatch.setattr(executor, "cancel_open_orders_for_coin",
                        lambda c: bag.cancels.append(c))
    fake_mem = FakeMemory()
    monkeypatch.setattr(executor, "memory", fake_mem)
    monkeypatch.setattr(executor, "read_agent_config",
                        lambda: {"loss_cooldown_min": 180,
                                 "stop_loss_cooldown_min": 360})

    def fake_fetch(resolve_user_address):
        bag.fills_calls += 1
        return list(bag.fills)
    monkeypatch.setattr(stale_close_settle, "_fetch_user_fills", fake_fetch)

    bag.memory = fake_mem
    return bag


_ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 5.6, "order_id": "999"}


def _tracker(coin="UNI", side="short", entry_px=6.9493, size=5.6,
             leverage=5, entry_time=None):
    t = dsl_exit.DSLTracker(coin, side, entry_px,
                            entry_time or (time.time() - 3600),
                            dsl_exit.ExitPolicy(), leverage=leverage)
    t.size = size
    dsl_exit._active_positions[f"{coin}_{side}"] = t
    return t


def _flat_state(equity="150.0"):
    return {"asset_positions": [], "equity": equity}


def _pos_state(coin="UNI", szi="-5.6", entry_px="6.9493", equity="150.0"):
    return {"asset_positions": [{"position": {"coin": coin, "szi": szi,
                                              "entryPx": entry_px}}],
            "equity": equity}


def _close_fill(coin="UNI", dirn="Close Short", px=7.3084, sz=5.6,
                closed_pnl="-2.01096", ts=None):
    return {"coin": coin, "dir": dirn, "px": str(px), "sz": str(sz),
            "time": int((ts or time.time()) * 1000), "closedPnl": closed_pnl}


def _rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def test_already_flat_with_tracker_and_fill_books_close(fakes, ledger_file):
    """THE UNI SHAPE: flat read + live tracker + attributable fill →
    CLOSE booked, tracker deregistered, loss cooldown armed, no order sent."""
    _tracker()
    fakes.states.append(_flat_state())
    fakes.fills.append(_close_fill())

    res = executor.close_position_market("UNI", "max_loss (5.35% spot)")

    assert res["noop"] == "already_flat"
    assert fakes.orders == [], "flat branch must never send an order"
    rows = _rows(ledger_file)
    assert len(rows) == 1 and rows[0]["event"] == "CLOSE"
    assert rows[0]["coin"] == "UNI" and rows[0]["side"] == "short"
    assert rows[0]["exit_type"] == "exchange_close"
    assert rows[0]["realized_pnl_usd"] == pytest.approx(-2.011, abs=1e-4)
    assert "UNI_short" not in dsl_exit._active_positions
    assert "UNI" in fakes.memory.cooldowns, "losing exchange close arms cooldown"
    assert len(fakes.memory.closes) == 1, "outcome store booked"


def test_already_flat_with_tracker_no_fill_keeps_tracker(fakes, ledger_file):
    """No fill evidence yet → book NOTHING and KEEP the tracker so
    rehydrate_from_exchange retries next cycle (never destroy evidence)."""
    _tracker(coin="ZRO")
    fakes.states.append(_flat_state())
    fakes.fills = []  # fill not propagated to userFills yet

    res = executor.close_position_market("ZRO", "max_loss (5.05% spot)")

    assert res["noop"] == "already_flat_settle_pending"
    assert "ZRO_short" in dsl_exit._active_positions, "tracker must survive"
    assert not ledger_file.exists() or _rows(ledger_file) == []
    assert fakes.memory.closes == []


def test_already_flat_no_tracker_legacy_behaviour(fakes, ledger_file):
    """No live tracker (e.g. a duplicate close after the booked one) →
    legacy no-op, settle path never touched."""
    fakes.states.append(_flat_state())

    res = executor.close_position_market("ARB")

    assert res["noop"] == "already_flat"
    assert fakes.fills_calls == 0, "settle path must not run without a tracker"


def test_already_flat_untrusted_read_keeps_tracker(fakes, ledger_file):
    """equity <= 0 = a failed read looks exactly like a flat account —
    trackers KEPT, no settle attempt (same rule as the no-fill branch)."""
    _tracker(coin="PONS")
    fakes.states.append(_flat_state(equity="0"))

    res = executor.close_position_market("PONS", "max_loss")

    assert res["noop"] == "already_flat_settle_pending"
    assert "PONS_short" in dsl_exit._active_positions
    assert fakes.fills_calls == 0, "untrusted read must not hit userFills"


def test_zero_szi_with_tracker_books_close(fakes, ledger_file):
    """Position entry present but szi==0 (closed, basis lingering) — same
    settle treatment as `not pos`."""
    _tracker(coin="LIT", entry_px=1.0, size=10.0)
    fakes.states.append(_pos_state(coin="LIT", szi="0", entry_px="1.0"))
    fakes.fills.append(_close_fill(coin="LIT", px=1.05, sz=10.0,
                                   closed_pnl="-0.5"))

    res = executor.close_position_market("LIT", "max_loss")

    assert res["noop"] == "zero_szi"
    rows = _rows(ledger_file)
    assert len(rows) == 1 and rows[0]["coin"] == "LIT"
    assert "LIT_short" not in dsl_exit._active_positions


def test_no_fill_already_flat_branch_with_tracker_books_close(fakes, ledger_file):
    """Reduce-only order matched nothing + confirmed-flat positive-equity
    read + live tracker → settle BEFORE deregistering (the fill was the
    exchange-side trigger, not our order)."""
    _tracker(coin="MON")
    fakes.states.append(_pos_state(coin="MON"))   # pre-order: still open
    fakes.states.append(_flat_state())            # post-order verify: flat
    fakes.fills.append(_close_fill(coin="MON"))
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True}  # no avg_px → no-fill verification branch

    res = executor.close_position_market("MON", "max_loss")

    assert res["noop"] == "no_fill_position_already_flat"
    rows = _rows(ledger_file)
    assert len(rows) == 1 and rows[0]["coin"] == "MON"
    assert rows[0]["exit_type"] == "exchange_close"
    assert "MON_short" not in dsl_exit._active_positions
    assert "MON" in fakes.cancels, "stranded bracket still cancelled"


def test_no_double_book_when_executor_already_booked(fakes, ledger_file):
    """Executor books a full close (fill path) → tracker gone → a second
    close call is the legacy already_flat no-op, never a second row."""
    _tracker(coin="ETH")
    fakes.states.append(_pos_state(coin="ETH", szi="-5.6", entry_px="6.9493"))
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 5.6,
                     "order_id": "1"}
    res1 = executor.close_position_market("ETH", "max_loss")
    assert res1.get("noop") is None and res1["ok"]

    fakes.states.append(_flat_state())
    fakes.fills.append(_close_fill(coin="ETH"))
    res2 = executor.close_position_market("ETH", "max_loss")

    assert res2["noop"] == "already_flat"
    rows = _rows(ledger_file)
    assert len(rows) == 1, "exactly one CLOSE row — no double-book"


def test_fast_exit_half_close_books_scale_out_before_remainder(
        fakes, ledger_file, monkeypatch):
    """A tracker still at full size must not lose the exchange TP half when
    the remainder is closed before rehydrate. The order fake adds the final
    fill, so settling AFTER the order would be ambiguous and fail this test."""
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 5.6,
                     "order_id": "half-close"}
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=11.2,
             leverage=5)
    fakes.states.append(_pos_state(coin="UNI", szi="-5.6", entry_px="6.9493"))
    fakes.fills.append(_close_fill(coin="UNI", dirn="Close Short", px=6.8,
                                   sz=5.6, closed_pnl="1.2",
                                   ts=time.time() - 60))

    def order_then_final_fill(**kw):
        fakes.orders.append(kw)
        fakes.fills.append(_close_fill(coin="UNI", dirn="Close Short",
                                       px=7.3084, sz=5.6,
                                       closed_pnl="-2.0"))
        return dict(_ORDER_RESULT)

    monkeypatch.setattr(executor, "place_hl_order", order_then_final_fill)
    res = executor.close_position_market("UNI", "max_loss")

    assert res["ok"] is True
    rows = _rows(ledger_file)
    assert [r["event"] for r in rows] == ["SCALE_OUT", "CLOSE"]
    scale = rows[0]
    assert scale["coin"] == "UNI" and scale["side"] == "short"
    assert scale["size_coin"] == pytest.approx(5.6)
    assert scale["exit_px"] == pytest.approx(6.8)
    assert scale["realized_pnl_usd"] == pytest.approx(1.2)
    assert scale["source"] == "tp_scale_out"
    close = rows[1]
    assert close["notional_usd"] == pytest.approx(5.6 * 6.9493, abs=0.01)
    assert len(fakes.memory.closes) == 1
    assert fakes.memory.closes[0]["size_coin"] == pytest.approx(5.6)
    assert "UNI_short" not in dsl_exit._active_positions
    assert fakes.fills_calls == 1


def test_preclose_reconciles_entry_basis_and_leverage_before_settlement(
        fakes, ledger_file):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 5.6,
                     "order_id": "basis-close"}
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=11.2,
             leverage=5)
    state = _pos_state(coin="UNI", szi="-5.6", entry_px="10.0")
    state["asset_positions"][0]["position"]["leverage"] = {"value": "3"}
    fakes.states.append(state)
    fakes.fills.append(_close_fill(coin="UNI", dirn="Close Short", px=6.8,
                                   sz=5.6, closed_pnl="1.2",
                                   ts=time.time() - 60))

    res = executor.close_position_market("UNI", "max_loss")

    assert res["ok"] is True and res["leverage"] == 3
    rows = _rows(ledger_file)
    assert [r["event"] for r in rows] == ["SCALE_OUT", "CLOSE"]
    assert rows[0]["entry_px"] == pytest.approx(10.0)
    assert rows[1]["entry_px"] == pytest.approx(10.0)
    assert rows[0]["notional_usd"] == pytest.approx(56.0)
    assert rows[1]["notional_usd"] == pytest.approx(56.0)
    assert rows[0]["leverage"] == 3 and rows[1]["leverage"] == 3
    assert fakes.fills_calls == 1


def test_close_reconciles_same_size_entry_without_scale_out(
        fakes, ledger_file):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 5.6,
                     "order_id": "reentry-close"}
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=5.6,
             leverage=5)
    state = _pos_state(coin="UNI", szi="-5.6", entry_px="10.0")
    state["asset_positions"][0]["position"]["leverage"] = {"value": "3"}
    fakes.states.append(state)

    res = executor.close_position_market("UNI", "max_loss")

    assert res["ok"] is True and res["leverage"] == 3
    assert fakes.fills_calls == 0, "same-size entry drift is not a scale-out"
    rows = _rows(ledger_file)
    assert [r["event"] for r in rows] == ["CLOSE"]
    assert rows[0]["entry_px"] == pytest.approx(10.0)
    assert rows[0]["notional_usd"] == pytest.approx(56.0)
    assert rows[0]["leverage"] == 3


def test_close_reconciles_position_add_without_scale_out(
        fakes, ledger_file):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 11.2,
                     "order_id": "add-close"}
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=5.6,
             leverage=5)
    state = _pos_state(coin="UNI", szi="-11.2", entry_px="10.0")
    state["asset_positions"][0]["position"]["leverage"] = {"value": "3"}
    fakes.states.append(state)

    res = executor.close_position_market("UNI", "max_loss")

    assert res["ok"] is True and res["leverage"] == 3
    assert fakes.fills_calls == 0, "an add is not an exchange-side scale-out"
    rows = _rows(ledger_file)
    assert [r["event"] for r in rows] == ["CLOSE"]
    assert rows[0]["entry_px"] == pytest.approx(10.0)
    assert rows[0]["notional_usd"] == pytest.approx(112.0)
    assert rows[0]["leverage"] == 3


def test_regular_full_close_does_not_attempt_scale_out_settlement(
        fakes, ledger_file):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 5.6,
                     "order_id": "regular-close"}
    _tracker(coin="ETH", side="short", entry_px=6.9493, size=5.6)
    fakes.states.append(_pos_state(coin="ETH", szi="-5.6", entry_px="6.9493"))

    res = executor.close_position_market("ETH", "max_loss")

    assert res["ok"] is True
    assert fakes.fills_calls == 0, "unchanged size must not hit userFills"
    rows = _rows(ledger_file)
    assert [r["event"] for r in rows] == ["CLOSE"]


def test_half_close_noop_retry_does_not_duplicate_scale_out(
        fakes, ledger_file):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True}  # no fill evidence: position remains open
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=11.2,
             leverage=5)
    state = _pos_state(coin="UNI", szi="-5.6", entry_px="6.9493")
    fakes.states.extend([state, state, state, state])
    fakes.fills.append(_close_fill(coin="UNI", dirn="Close Short", px=6.8,
                                   sz=5.6, closed_pnl="1.2",
                                   ts=time.time() - 60))

    first = executor.close_position_market("UNI", "max_loss")
    second = executor.close_position_market("UNI", "max_loss")

    assert first["noop"] == "no_fill_position_still_open"
    assert second["noop"] == "no_fill_position_still_open"
    assert fakes.fills_calls == 1, "updated tracker size must suppress retry"
    rows = _rows(ledger_file)
    assert [r["event"] for r in rows] == ["SCALE_OUT"]
    tracker = dsl_exit._active_positions["UNI_short"]
    assert tracker.size == pytest.approx(5.6)
    assert fakes.memory.closes == []


def test_partial_close_consumes_fill_before_next_preclose(
        fakes, ledger_file, monkeypatch):
    """A partial remainder close is not settled again as a scale-out."""
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=11.2,
             leverage=5)
    fakes.states.extend([
        _pos_state(coin="UNI", szi="-5.6", entry_px="6.9493"),
        _pos_state(coin="UNI", szi="-3.6", entry_px="6.9493"),
        _pos_state(coin="UNI", szi="-3.6", entry_px="6.9493"),
        _pos_state(coin="UNI", szi="-3.6", entry_px="6.9493"),
        _pos_state(coin="UNI", szi="-3.6", entry_px="6.9493"),
    ])
    fakes.fills.append(_close_fill(coin="UNI", dirn="Close Short", px=6.8,
                                   sz=5.6, closed_pnl="1.2",
                                   ts=time.time() - 60))
    order_results = [
        {"ok": True, "avg_px": 7.3084, "total_sz": 2.0,
         "order_id": "partial-close"},
        {"ok": True},
    ]

    def place_order(**kw):
        fakes.orders.append(kw)
        return dict(order_results.pop(0))

    monkeypatch.setattr(executor, "place_hl_order", place_order)
    first = executor.close_position_market("UNI", "max_loss")
    second = executor.close_position_market("UNI", "max_loss")

    assert first["ok"] is True
    assert dsl_exit._active_positions["UNI_short"].size == pytest.approx(3.6)
    assert second["noop"] == "no_fill_position_still_open"
    assert fakes.fills_calls == 1, "the partial fill must not be fetched again"
    rows = _rows(ledger_file)
    assert [r["event"] for r in rows] == ["SCALE_OUT", "CLOSE"]
    assert rows[0]["size_coin"] == pytest.approx(5.6)
    assert len(fakes.memory.closes) == 1
    assert fakes.memory.closes[0]["size_coin"] == pytest.approx(2.0)


@pytest.mark.parametrize("bad_size", [-10.0, float("inf"), float("nan"), 0.0])
def test_preclose_invalid_tracker_size_never_books_scale_out(
        fakes, ledger_file, bad_size):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 5.6,
                     "order_id": "invalid-size"}
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=bad_size,
             leverage=5)
    fakes.states.append(_pos_state(coin="UNI", szi="-5.6", entry_px="6.9493"))
    fakes.fills.append(_close_fill(coin="UNI", dirn="Close Short", px=6.8,
                                   sz=5.6, closed_pnl="1.2"))

    res = executor.close_position_market("UNI", "max_loss")

    # Invalid tracker evidence is unresolved, not permission for a remainder
    # order or a full-close booking.  Preserve it for the next reconciliation.
    assert res["ok"] is False
    assert res["error"] == "scale_out_settlement_failed"
    assert fakes.fills_calls == 0, "invalid sizes must not reach fill attribution"
    assert fakes.orders == []
    assert "UNI_short" in dsl_exit._active_positions
    assert not ledger_file.exists() or _rows(ledger_file) == []


@pytest.mark.parametrize("tracker_size,szi,expected_events,expected_calls", [
    (1.0, "-0.995", ["CLOSE"], 0),
    (1.0, "-0.994", ["SCALE_OUT", "CLOSE"], 1),
    (0.003, "-0.002985", ["CLOSE"], 0),
    (0.006, "-0.00597", ["CLOSE"], 0),
    (0.003, "-0.002984", ["SCALE_OUT", "CLOSE"], 1),
])
def test_preclose_shrink_threshold_is_strict(
        fakes, ledger_file, tracker_size, szi, expected_events, expected_calls):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084,
                     "total_sz": abs(float(szi)), "order_id": "boundary"}
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=tracker_size,
             leverage=5)
    fakes.states.append(_pos_state(coin="UNI", szi=szi, entry_px="6.9493"))

    res = executor.close_position_market("UNI", "max_loss")

    assert res["ok"] is True
    assert fakes.fills_calls == expected_calls
    assert [r["event"] for r in _rows(ledger_file)] == expected_events


def test_preclose_missing_fills_uses_close_path_mid_estimate(
        fakes, ledger_file):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True, "avg_px": 7.3084, "total_sz": 5.6,
                     "order_id": "mid-estimate"}
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=11.2,
             leverage=5)
    fakes.states.append(_pos_state(coin="UNI", szi="-5.6", entry_px="6.9493"))
    fakes.fills = []

    res = executor.close_position_market("UNI", "max_loss")

    assert res["ok"] is True
    rows = _rows(ledger_file)
    assert [r["event"] for r in rows] == ["SCALE_OUT", "CLOSE"]
    assert rows[0]["source"] == "tp_scale_out_est"
    assert rows[0]["exit_px"] == pytest.approx(7.30)


@pytest.mark.parametrize("mode", ["raise", "empty"])
def test_preclose_settlement_failure_is_nonfatal_and_preserves_size_for_retry(
        fakes, ledger_file, monkeypatch, mode):
    global _ORDER_RESULT
    _ORDER_RESULT = {"ok": True}  # no fill evidence: position remains open
    _tracker(coin="UNI", side="short", entry_px=6.9493, size=11.2,
             leverage=5)
    state = _pos_state(coin="UNI", szi="-5.6", entry_px="6.9493")
    fakes.states.extend([state, state])

    def fake_settle(*args, **kwargs):
        if mode == "raise":
            raise RuntimeError("settlement failed")
        return []

    monkeypatch.setattr(stale_close_settle, "settle_scale_outs", fake_settle)
    res = executor.close_position_market("UNI", "max_loss")

    # An unresolved pre-close slice blocks the remainder order.  The tracker
    # remains the retry evidence; no fill attribution or booking is allowed.
    assert res["ok"] is False
    assert res["error"] == "scale_out_settlement_failed"
    tracker = dsl_exit._active_positions["UNI_short"]
    assert tracker.size == pytest.approx(11.2)
    assert fakes.orders == []
    assert not ledger_file.exists() or _rows(ledger_file) == []


@pytest.mark.parametrize("bad_szi", [float("inf"), float("-inf"), float("nan"), 0.0,
                                    True, "1e-4000", " -5.6", "\t-5.6", "5.6 "])
def test_preclose_rejects_invalid_exchange_size(clean_state, monkeypatch, bad_szi):
    tracker = _tracker(coin="UNI", side="short", entry_px=6.9493, size=11.2,
                       leverage=5)
    calls = []

    def fake_settle(*args, **kwargs):
        calls.append(args)
        return []

    monkeypatch.setattr(stale_close_settle, "settle_scale_outs", fake_settle)
    result = executor._settle_preclose_scale_out(
        "UNI", "short", bad_szi, tracker, 7.3, "0xUSER"
    )

    # Exact zero is valid flat/no-shrink evidence (the full caller handles it
    # before this helper).  Malformed nonzero values are unresolved and must
    # not be confused with [] permission to send the remainder order.
    assert result == ([] if bad_szi == 0.0 else None)
    assert calls == []
    assert tracker.size == pytest.approx(11.2)


def test_close_malformed_account_rows_preserve_tracker(fakes, ledger_file):
    _tracker()
    fakes.states.append({"asset_positions": [None]})
    res = executor.close_position_market("UNI", "max_loss")
    assert res["ok"] is False and res["error"] == "account_state_failed"
    assert "UNI_short" in dsl_exit._active_positions
    assert fakes.orders == []
    assert not ledger_file.exists() or _rows(ledger_file) == []


def test_close_boolean_exchange_size_is_not_flat_evidence(fakes, ledger_file):
    _tracker()
    fakes.states.append(_pos_state(szi=True))
    res = executor.close_position_market("UNI", "max_loss")
    # The producer rejects the malformed row before the executor's numeric
    # parser; either way this is a failed account read, never flat evidence.
    assert res["ok"] is False and res["error"] == "account_state_failed"
    assert "UNI_short" in dsl_exit._active_positions
    assert fakes.orders == []
    assert not ledger_file.exists() or _rows(ledger_file) == []


def test_flat_read_with_boolean_tracker_size_keeps_tracker(fakes, ledger_file):
    tracker = _tracker()
    tracker.size = True
    fakes.states.append(_flat_state())
    fakes.fills.append(_close_fill())
    res = executor.close_position_market("UNI", "max_loss")
    assert res["noop"] == "already_flat_settle_pending"
    assert dsl_exit._active_positions["UNI_short"] is tracker
    assert fakes.orders == []
    assert not ledger_file.exists() or _rows(ledger_file) == []


def test_failed_scale_out_append_restores_size_and_retries(
        fakes, ledger_file, monkeypatch):
    tracker = _tracker(coin="UNI", side="short", entry_px=6.9493, size=11.2,
                       leverage=5)
    state = _pos_state(coin="UNI", szi="-5.6", entry_px="6.9493")
    monkeypatch.setattr(dsl_exit, "_loaded_from_disk", True)
    recs = dsl_exit.rehydrate_from_exchange(state["asset_positions"])
    assert len(recs) == 1
    real_append = ledger._append_event
    failed = [True]

    def fail_first_append(*args, **kwargs):
        if failed[0]:
            failed[0] = False
            return False
        return real_append(*args, **kwargs)

    monkeypatch.setattr(ledger, "_append_event", fail_first_append)
    fills = [_close_fill(sz="5.6")]
    first = stale_close_settle.settle_scale_outs(
        recs, fetch_fills=lambda: fills, mids={"UNI": 7.3})
    assert first == []
    assert tracker.size == pytest.approx(11.2)
    assert not ledger_file.exists() or _rows(ledger_file) == []

    # The next reconciliation sees the old size again and can book the same
    # shrink evidence instead of permanently losing it.
    retry_recs = dsl_exit.rehydrate_from_exchange(state["asset_positions"])
    assert len(retry_recs) == 1
    second = stale_close_settle.settle_scale_outs(
        retry_recs, fetch_fills=lambda: fills, mids={"UNI": 7.3})
    assert len(second) == 1
    assert len(_rows(ledger_file)) == 1
    assert tracker.size == pytest.approx(5.6)


@pytest.mark.parametrize("response", [
    None,
    [],
    {"ok": "yes", "avg_px": 7.3084, "total_sz": 5.6},
    {"ok": True, "avg_px": True, "total_sz": 5.6},
    {"ok": True, "avg_px": 7.3084, "total_sz": True},
    {"ok": True, "avg_px": 7.3084, "total_sz": 0},
    {"ok": True, "avg_px": 7.3084, "total_sz": 6.0},
])
def test_close_rejects_malformed_order_or_fill_response(
        fakes, ledger_file, monkeypatch, response):
    tracker = _tracker()
    fakes.states.append(_pos_state())

    def bad_order(**kwargs):
        fakes.orders.append(kwargs)
        return response

    monkeypatch.setattr(executor, "place_hl_order", bad_order)
    res = executor.close_position_market("UNI", "max_loss")
    assert res["ok"] is False
    assert dsl_exit._active_positions["UNI_short"] is tracker
    assert fakes.memory.closes == []
    assert not ledger_file.exists() or _rows(ledger_file) == []


def test_close_no_fill_with_malformed_post_read_keeps_tracker(
        fakes, ledger_file, monkeypatch):
    tracker = _tracker()
    fakes.states.append(_pos_state())
    fakes.states.append({"asset_positions": [None], "equity": "150"})

    def no_fill_order(**kwargs):
        fakes.orders.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr(executor, "place_hl_order", no_fill_order)
    res = executor.close_position_market("UNI", "max_loss")
    assert res["noop"] == "no_fill_postread_failed"
    assert dsl_exit._active_positions["UNI_short"] is tracker
    assert not ledger_file.exists() or _rows(ledger_file) == []


def test_close_missing_asset_positions_is_not_flat_evidence(fakes, ledger_file):
    tracker = _tracker()
    fakes.states.append({"equity": "150.0"})
    res = executor.close_position_market("UNI", "max_loss")
    assert res["ok"] is False and res["error"] == "account_state_failed"
    assert dsl_exit._active_positions["UNI_short"] is tracker
    assert fakes.orders == []
    assert fakes.memory.closes == []
    assert not ledger_file.exists() or _rows(ledger_file) == []


@pytest.mark.parametrize("flag", ["aggregate_invalid", "fetch_failed", "main_fetch_failed"])
def test_close_nullable_account_flag_rejects_read(fakes, ledger_file, flag):
    tracker = _tracker(size=11.2)
    state = _pos_state(coin="UNI", szi="-5.6", entry_px="6.9493")
    state[flag] = None
    fakes.states.append(state)
    res = executor.close_position_market("UNI", "max_loss")
    assert res["ok"] is False and res["error"] == "account_state_failed"
    assert dsl_exit._active_positions["UNI_short"] is tracker
    assert fakes.orders == []
    assert fakes.memory.closes == []
    assert not ledger_file.exists() or _rows(ledger_file) == []


def test_close_whitespace_exchange_size_is_not_flat_evidence(fakes, ledger_file):
    tracker = _tracker(size=11.2)
    fakes.states.append(_pos_state(coin="UNI", szi=" -5.6", entry_px=" 6.9493"))
    res = executor.close_position_market("UNI", "max_loss")
    assert res["ok"] is False and res["error"] == "account_state_failed"
    assert dsl_exit._active_positions["UNI_short"] is tracker
    assert fakes.orders == []
    assert fakes.memory.closes == []
    assert not ledger_file.exists() or _rows(ledger_file) == []


def test_flat_read_with_whitespace_fill_price_preserves_tracker(fakes, ledger_file):
    tracker = _tracker()
    fakes.states.append(_flat_state())
    fakes.fills.append(_close_fill(px=" 7.3084"))
    res = executor.close_position_market("UNI", "max_loss")
    assert dsl_exit._active_positions["UNI_short"] is tracker
    assert fakes.orders == []
    assert fakes.memory.closes == []
    assert fakes.memory.cooldowns == {}
    assert not ledger_file.exists() or _rows(ledger_file) == []


@pytest.mark.parametrize("failed_dexes", [True, [1]])
def test_close_malformed_failed_dexes_rejects_read(fakes, ledger_file, failed_dexes):
    tracker = _tracker(size=11.2)
    state = _pos_state(coin="UNI", szi="-5.6", entry_px="6.9493")
    state["failed_dexes"] = failed_dexes
    fakes.states.append(state)
    res = executor.close_position_market("UNI", "max_loss")
    assert res["ok"] is False and res["error"] == "account_state_failed"
    assert dsl_exit._active_positions["UNI_short"] is tracker
    assert fakes.orders == []
    assert fakes.memory.closes == []
    assert fakes.memory.cooldowns == {}
    assert not ledger_file.exists() or _rows(ledger_file) == []
