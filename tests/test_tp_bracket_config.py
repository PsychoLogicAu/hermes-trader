"""TP scale-out distance is CONFIG-DRIVEN (`tp_atr_mult`), not a hard constant.

Why (board t_c7f30f96, measured 2026-12-08 on live's own cohort): the entry bracket
banks `tp_scale_fraction` (0.5) of every position server-side at
`entry ± TP_ATR_MULT × ATR(4h,14)` with the multiplier hardcoded at 1.0
(executor.py:94). One ATR(4h) at entry is a median **2.94%** spot move, so the
bracket fires inside the first minutes of essentially EVERY winner — it removed 45%
of the no-floor arm's Dec headline (+365.6 → +199.5) and turned a trend-ride-style
loosening from +$45.7 into **−$22** over two months. Every cell of the measured grid
was monotone in the distance, but the knob did not exist: `sl_atr_mult` is config,
`TP_ATR_MULT` was not.

These pins hold the two properties that matter for a live-safe merge:
  1. ABSENT config key ⇒ byte-identical old behaviour (1.0× ATR, same log, same
     ledger snapshot value) — live is unchanged until a config commit says otherwise;
  2. PRESENT key ⇒ the price actually SENT TO THE EXCHANGE moves, the log states the
     effective multiplier, and the OPEN-row snapshot records it (the snapshot already
     carried a `tp_atr_mult` field; it must stop lying by echoing the constant).
Malformed / non-positive values fall back to the default with a warning — a 0 or
negative multiplier would rest a TP at or through the entry price (instant fill).

Pins drive `maybe_execute` itself (the `_exec_baseline` harness from
tests/test_cleanup.py), because a helper-level pin cannot see call-site wiring —
the lesson recorded from the disarm-counterfactual and backup-SL audits.
"""
import logging

import pytest

from test_cleanup import _analysis, _exec_baseline  # repo convention (6 suites)


@pytest.fixture(autouse=True)
def _offline_regime_divergence(monkeypatch):
    """Keep these bracket pins offline; divergence is display-only annotation."""
    monkeypatch.setattr(
        "hermes_trader.agents.market_regime.regime_divergence", lambda coin: {})


def _with_tp_recorder(monkeypatch, executor, captured):
    """Replace the mocked trigger-order placer with one that records every level."""
    def _trig(is_buy, size, px, kind, coin=None):
        captured.setdefault("triggers", []).append(
            {"kind": kind, "px": float(px), "size": float(size), "is_buy": bool(is_buy)})
        return {"ok": True, "resting": True, "order_id": f"TRIG-{kind}"}
    monkeypatch.setattr(executor, "place_hl_trigger_order", _trig)


def _open(monkeypatch, cfg_overrides=None, side="long", coin="BTC"):
    ex, captured, cfg = _exec_baseline(monkeypatch, cfg_overrides)
    _with_tp_recorder(monkeypatch, ex, captured)
    res = ex.maybe_execute(_analysis(side=side, verdict=side.upper(), coin=coin))
    assert res.get("executed") is True, res
    tps = [t for t in captured.get("triggers", []) if t["kind"] == "tp"]
    assert len(tps) == 1, captured.get("triggers")
    return ex, captured, cfg, tps[0]


@pytest.mark.parametrize("tp_res", [
    {"ok": True},
    {"ok": True, "resting": True, "order_id": "BAD-TP", "error": "invalid_fill"},
    {"ok": True, "status": "error", "resting": True, "order_id": "BAD-TP"},
    {"ok": True, "response": {"error": "bad"},
     "resting": True, "order_id": "BAD-TP"},
    {"ok": True, "order_id": "BAD-TP", "avg_px": 100, "total_sz": 999},
    None,
    "bad",
])
def test_tp_scaleout_requires_confirmed_trigger(monkeypatch, tp_res):
    ex, _, _ = _exec_baseline(monkeypatch)
    monkeypatch.setattr(ex, "get_coin_index", lambda coin: ("BTC", 2, None))
    snapshots = []
    monkeypatch.setattr(ex, "record_open",
                        lambda **kw: snapshots.append(kw["config_snapshot"]))

    def _trig(is_buy, size, px, kind, coin=None):
        if kind == "tp":
            return tp_res
        return {"ok": True, "resting": True, "order_id": "SL"}

    monkeypatch.setattr(ex, "place_hl_trigger_order", _trig)
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert snapshots and snapshots[0].get("tp_placed") is False


@pytest.mark.parametrize("outcome", ["resting", "fill"])
def test_tp_scaleout_accepts_confirmed_outcome(monkeypatch, outcome):
    ex, _, _ = _exec_baseline(monkeypatch)
    monkeypatch.setattr(ex, "get_coin_index", lambda coin: ("BTC", 2, None))
    snapshots = []
    monkeypatch.setattr(ex, "record_open",
                        lambda **kw: snapshots.append(kw["config_snapshot"]))

    def _trig(is_buy, size, px, kind, coin=None):
        if kind == "tp":
            if outcome == "resting":
                return {"ok": True, "resting": True, "order_id": "GOOD-TP"}
            return {"ok": True, "order_id": "GOOD-TP",
                    "avg_px": px, "total_sz": size}
        return {"ok": True, "resting": True, "order_id": "SL"}

    monkeypatch.setattr(ex, "place_hl_trigger_order", _trig)
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert snapshots and snapshots[0].get("tp_placed") is True


def test_tp_scaleout_accepts_rounded_fill(monkeypatch):
    ex, captured, _ = _exec_baseline(monkeypatch, {"tp_scale_fraction": 0.25})
    monkeypatch.setattr(ex, "get_coin_index", lambda coin: ("BTC", 3, None))
    monkeypatch.setattr(ex, "entry_size_for_notional",
                        lambda coin, notional, px: 1.234)

    def _place(is_buy, size, mid, coin):
        captured["size"] = size
        return {"ok": True, "order_id": "ENTRY",
                "avg_px": mid, "total_sz": size}

    monkeypatch.setattr(ex, "place_hl_order", _place)
    tp_sizes = []

    def _trig(is_buy, size, px, kind, coin=None):
        if kind == "tp":
            sent = float(f"{size:.3f}")
            tp_sizes.append((size, sent))
            return {"ok": True, "order_id": "TP",
                    "avg_px": px, "total_sz": sent}
        return {"ok": True, "resting": True, "order_id": "SL"}

    monkeypatch.setattr(ex, "place_hl_trigger_order", _trig)
    snapshots = []
    monkeypatch.setattr(ex, "record_open",
                        lambda **kw: snapshots.append(kw["config_snapshot"]))
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert snapshots and snapshots[0].get("tp_placed") is True
    assert tp_sizes and tp_sizes[0][0] == pytest.approx(0.3085)
    assert tp_sizes[0][1] == pytest.approx(0.308)


# ── 1. absent key = byte-identical old behaviour ─────────────────────────────

def test_absent_key_keeps_1x_atr_bracket(monkeypatch):
    """`get_hl_atr` is mocked to 2.0 on a $100 entry: 1.0×ATR ⇒ TP trigger at 102.0."""
    _, _, cfg, tp = _open(monkeypatch)
    assert "tp_atr_mult" not in cfg
    assert tp["px"] == pytest.approx(102.0)


def test_absent_key_keeps_half_size_banked(monkeypatch):
    _, captured, _, tp = _open(monkeypatch)
    assert tp["size"] == pytest.approx(captured["size"] * 0.5)


def test_short_side_bracket_sits_below_entry(monkeypatch):
    _, _, _, tp = _open(monkeypatch, side="short")
    assert tp["is_buy"] is False
    assert tp["px"] == pytest.approx(98.0)


# ── 2. present key drives the price that reaches the exchange ────────────────

def test_config_mult_widens_long_trigger(monkeypatch):
    _, _, _, tp = _open(monkeypatch, {"tp_atr_mult": 2.0})
    assert tp["px"] == pytest.approx(104.0)


def test_config_mult_widens_short_trigger(monkeypatch):
    _, _, _, tp = _open(monkeypatch, {"tp_atr_mult": 3.0}, side="short")
    assert tp["px"] == pytest.approx(94.0)


def test_fraction_and_mult_are_independent_knobs(monkeypatch):
    """tp_scale_fraction stays honoured at the new distance (both knobs, one path)."""
    _, captured, _, tp = _open(monkeypatch, {"tp_atr_mult": 2.0,
                                             "tp_scale_fraction": 0.25})
    assert tp["px"] == pytest.approx(104.0)
    assert tp["size"] == pytest.approx(captured["size"] * 0.25)


def test_fraction_zero_still_disables_the_bracket(monkeypatch):
    """The documented off-switch must survive the refactor."""
    ex, captured, cfg = _exec_baseline(monkeypatch, {"tp_scale_fraction": 0.0,
                                                     "tp_atr_mult": 2.0})
    _with_tp_recorder(monkeypatch, ex, captured)
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert [t for t in captured["triggers"] if t["kind"] == "tp"] == []


# ── 3. the OPEN-row snapshot records the EFFECTIVE multiplier ────────────────

def test_ledger_snapshot_records_effective_mult(monkeypatch):
    """The OPEN row already carries a `tp_atr_mult` field — it must stop echoing the
    constant and record the multiplier that actually priced the resting trigger."""
    snaps = []

    def _spy(**kw):
        snaps.append(dict(kw.get("config_snapshot") or {}))

    monkeypatch.setattr("hermes_trader.agents.executor.record_open", _spy)
    _open(monkeypatch, {"tp_atr_mult": 2.5})
    assert snaps, "no OPEN row was written"
    assert snaps[0]["tp_atr_mult"] == pytest.approx(2.5), snaps[0]


def test_ledger_snapshot_default_is_1x(monkeypatch):
    snaps = []
    monkeypatch.setattr("hermes_trader.agents.executor.record_open",
                        lambda **kw: snaps.append(dict(kw.get("config_snapshot") or {})))
    _open(monkeypatch)
    assert snaps[0]["tp_atr_mult"] == pytest.approx(1.0), snaps[0]


# ── 4. malformed values fail safe to the default ────────────────────────────

@pytest.mark.parametrize("bad", [0, -1.0, "wide", None, float("nan")])
def test_malformed_mult_falls_back_to_default(monkeypatch, caplog, bad):
    caplog.set_level(logging.WARNING)
    _, _, _, tp = _open(monkeypatch, {"tp_atr_mult": bad})
    assert tp["px"] == pytest.approx(102.0), f"{bad!r} must not move the bracket"


# ── 5. the raise family that ORPHANS a live position (audit deleg_0f8031a2) ──
# JSON accepts an arbitrary-precision integer literal, and float(10**400) raises
# OverflowError — not TypeError/ValueError. Before the fix the resolver sat AFTER
# place_hl_order (:2499) and BEFORE record_open/bracket placement, so one such value
# produced a measured orphan: `order placed: True, opens: 0, triggers: []` — a live
# position with no ledger row and no stop. These pins hold the class, not just the key.

@pytest.mark.parametrize("bad", [10 ** 400, 10 ** 18])
def test_huge_literal_still_fails_safe(monkeypatch, caplog, bad):
    """OverflowError and an absurd-but-finite value must both land on the default."""
    caplog.set_level(logging.WARNING)
    _, captured, _, tp = _open(monkeypatch, {"tp_atr_mult": bad})
    assert captured.get("coin"), captured
    assert tp["px"] == pytest.approx(102.0), f"{bad!r} must not move the bracket"
    assert any("tp_atr_mult" in r.message for r in caplog.records), caplog.text


def test_huge_literal_does_not_strand_the_entry(monkeypatch, caplog):
    """The dangerous shape is 'order spent, nothing recorded'. Entry must complete
    with ledger row + brackets at the DEFAULT distance."""
    caplog.set_level(logging.WARNING)
    snaps = []
    monkeypatch.setattr("hermes_trader.agents.executor.record_open",
                        lambda **kw: snaps.append(dict(kw.get("config_snapshot") or {})))
    _, captured, _, tp = _open(monkeypatch, {"tp_atr_mult": 10 ** 400})
    assert captured.get("coin"), "entry order was never placed"
    assert snaps and snaps[0]["tp_atr_mult"] == pytest.approx(1.0), snaps
    kinds = {t["kind"] for t in captured.get("triggers", [])}
    assert "tp" in kinds, captured.get("triggers")


def test_ceiling_binds_at_the_bound_and_above_fails_safe(monkeypatch, caplog):
    """10x ATR(4h) is the sanity ceiling: measured arms topped at 3.0x, and without a
    ceiling a 1e18 typo binds silently and deletes the protective level."""
    caplog.set_level(logging.WARNING)
    _, _, _, tp = _open(monkeypatch, {"tp_atr_mult": 10.0})
    assert tp["px"] == pytest.approx(120.0), tp          # atr mocked to 2.0
    _, _, _, tp2 = _open(monkeypatch, {"tp_atr_mult": 10.5})
    assert tp2["px"] == pytest.approx(102.0), tp2
    assert any("tp_atr_mult" in r.message for r in caplog.records), caplog.text


def test_sl_sibling_knob_shares_the_guard_and_never_raises(monkeypatch, caplog):
    """`sl_atr_mult` had the SAME flaw at base — and worse, it was re-read at four
    sites, one of them inside the `try:` wrapping `record_open`. One resolver now feeds
    the liq clamp, the sizing, the snapshot, the backup SL and the ledger row: an
    overflow literal degrades to 1.5 + WARNING and the OPEN row still exists."""
    caplog.set_level(logging.WARNING)
    snaps = []
    monkeypatch.setattr("hermes_trader.agents.executor.record_open",
                        lambda **kw: snaps.append(dict(kw.get("config_snapshot") or {})))
    ex, captured, cfg, tp = _open(monkeypatch, {"sl_atr_mult": 10 ** 400})
    assert captured.get("coin"), captured
    assert ex._sl_atr_mult(cfg) == pytest.approx(1.5)
    assert snaps, "the OPEN row was skipped — the orphan shape the audit measured"
    assert snaps[0]["sl_atr_mult"] == pytest.approx(1.5), snaps[0]
    assert any("sl_atr_mult" in r.message for r in caplog.records), caplog.text


def test_snapshot_and_placement_agree_on_the_sl_width(monkeypatch):
    """Drift pin: with a VALID configured width, the multiplier the OPEN row records and
    the multiplier the backup SL is priced from must be the same resolved value (the
    four independent reads at base could disagree)."""
    snaps = []
    monkeypatch.setattr("hermes_trader.agents.executor.record_open",
                        lambda **kw: snaps.append(dict(kw.get("config_snapshot") or {})))
    seen = {}
    ex, captured, cfg = _exec_baseline(monkeypatch, {"sl_atr_mult": 2.5})
    _with_tp_recorder(monkeypatch, ex, captured)

    def _stop(**kw):
        seen["sl_atr_mult"] = kw.get("sl_atr_mult")
        return {"ok": True, "sl_px": 95.0, "sl_pct": 5.0, "sl_basis": "atr"}

    monkeypatch.setattr(ex, "place_backup_stop", _stop)
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert seen.get("sl_atr_mult") == pytest.approx(2.5), seen
    assert snaps and snaps[0]["sl_atr_mult"] == pytest.approx(2.5), snaps[0]


@pytest.mark.parametrize("fill", [
    {"avg_px": 100.0},
    {"avg_px": 100.0, "total_sz": 0.0},
    {"avg_px": 0.0, "total_sz": 1.0},
    {},
])
def test_incomplete_entry_fill_is_reconciled(monkeypatch, fill):
    ex, _, _ = _exec_baseline(monkeypatch)
    monkeypatch.setattr(
        ex, "place_hl_order", lambda *a, **k: {"ok": True, **fill})
    flatten_calls = []
    monkeypatch.setattr(
        ex, "flatten_exchange_position",
        lambda coin: flatten_calls.append(coin) or {"ok": True})
    rows = []
    monkeypatch.setattr(ex, "record_open", lambda **kw: rows.append(kw))
    res = ex.maybe_execute(_analysis())
    assert res["executed"] is False
    assert flatten_calls == ["BTC"]
    assert rows == []
    assert "flatten ok=True" in res["reason"]


@pytest.mark.parametrize("bad_atr", [None, "bad"])
def test_nonnumeric_atr_refuses_before_order(monkeypatch, bad_atr):
    ex, captured, _ = _exec_baseline(monkeypatch)
    monkeypatch.setattr(ex, "get_hl_atr", lambda *a, **k: bad_atr)
    orders = []
    monkeypatch.setattr(
        ex, "place_hl_order",
        lambda *a, **k: orders.append(a) or {"ok": True, "avg_px": 100, "total_sz": 1})
    res = ex.maybe_execute(_analysis())
    assert res["executed"] is False
    assert "no_atr_no_stop" in res["reason"]
    assert orders == []


def test_numeric_string_atr_is_coerced(monkeypatch):
    ex, _, _ = _exec_baseline(monkeypatch)
    monkeypatch.setattr(ex, "get_hl_atr", lambda *a, **k: "2")
    res = ex.maybe_execute(_analysis())
    assert res["executed"] is True, res


def test_bracket_knobs_resolve_before_the_entry_is_spent(monkeypatch):
    """Instrument the real pre-spend assignments; a resolver moved after the
    entry order must make this pin fail rather than being called inside the mock."""
    ex, captured, cfg = _exec_baseline(
        monkeypatch, {"tp_atr_mult": 2.0, "sl_atr_mult": 2.5})
    calls = []
    seen = {}
    original_sl = ex._sl_atr_mult
    original_tp = ex._tp_atr_mult

    def resolve_sl(config):
        calls.append("sl_resolve")
        seen["sl"] = original_sl(config)
        return seen["sl"]

    def resolve_tp(config):
        calls.append("tp_resolve")
        seen["tp"] = original_tp(config)
        return seen["tp"]

    monkeypatch.setattr(ex, "_sl_atr_mult", resolve_sl)
    monkeypatch.setattr(ex, "_tp_atr_mult", resolve_tp)

    def _place(is_buy, size, mid, coin):
        calls.append("entry_order")
        captured["is_buy"] = is_buy
        captured["size"] = size
        captured["coin"] = coin
        return {"ok": True, "order_id": "OID1", "avg_px": mid, "total_sz": size}

    monkeypatch.setattr(ex, "place_hl_order", _place)
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert seen == {"tp": 2.0, "sl": 2.5}, seen
    assert calls.index("sl_resolve") < calls.index("entry_order")
    assert calls.index("tp_resolve") < calls.index("entry_order")


def test_log_states_the_effective_mult(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    _open(monkeypatch, {"tp_atr_mult": 2.0})
    lines = [r.message for r in caplog.records if "TP scale-out" in r.message]
    assert lines and "2.0x ATR" in lines[0], lines


def test_tiny_positive_atr_mult_fails_closed_before_entry(monkeypatch):
    ex, captured, _ = _exec_baseline(
        monkeypatch, {"sl_atr_mult": 1e-20, "tp_atr_mult": 1e-20})
    leverage_calls = []
    monkeypatch.setattr(
        ex, "set_leverage", lambda coin, leverage: leverage_calls.append((coin, leverage)))
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is False, res
    assert "invalid_bracket_geometry" in res.get("reason", ""), res
    assert captured == {}
    assert leverage_calls == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
def test_nonfinite_atr_fails_closed_before_entry(monkeypatch, bad):
    ex, captured, _ = _exec_baseline(monkeypatch)
    monkeypatch.setattr(ex, "get_hl_atr", lambda *a, **k: bad)
    leverage_calls = []
    monkeypatch.setattr(
        ex, "set_leverage", lambda coin, leverage: leverage_calls.append((coin, leverage)))
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is False, res
    assert "no_atr_no_stop" in res.get("reason", ""), res
    assert captured == {}
    assert leverage_calls == []


@pytest.mark.parametrize("bad_avg", [float("nan"), float("inf"), 10 ** 400, "bad"])
def test_malformed_fill_flattens_without_open_row(monkeypatch, bad_avg):
    ex, captured, _ = _exec_baseline(monkeypatch)
    monkeypatch.setattr(ex, "cancel_open_orders_for_coin", lambda coin: None)

    def _place(is_buy, size, mid, coin):
        captured["coin"] = coin
        return {"ok": True, "avg_px": bad_avg, "total_sz": size}

    monkeypatch.setattr(ex, "place_hl_order", _place)
    snaps = []
    monkeypatch.setattr(ex, "record_open", lambda **kw: snaps.append(kw))
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is False, res
    assert "invalid_fill" in res.get("reason", ""), res
    assert res.get("flatten", {}).get("ok") is True, res
    assert snaps == []
    assert captured.get("coin") == "BTC"


@pytest.mark.parametrize("bad", [
    True, None, "bad", float("nan"), float("inf"), float("-inf"),
    -0.1, 1.1, 10 ** 400,
])
def test_invalid_tp_scale_fraction_fails_before_entry(monkeypatch, bad):
    ex, captured, _ = _exec_baseline(monkeypatch, {"tp_scale_fraction": bad})
    leverage_calls = []
    monkeypatch.setattr(
        ex, "set_leverage", lambda coin, leverage: leverage_calls.append((coin, leverage)))
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is False, res
    assert "invalid_tp_scale_fraction" in res.get("reason", ""), res
    assert captured == {}
    assert leverage_calls == []


def test_snapshot_records_actual_tp_placement(monkeypatch):
    snaps = []
    monkeypatch.setattr(
        "hermes_trader.agents.executor.record_open",
        lambda **kw: snaps.append(dict(kw.get("config_snapshot") or {})),
    )
    ex, captured, _ = _exec_baseline(
        monkeypatch, {"tp_atr_mult": 2.0, "tp_scale_fraction": 0.25})
    _with_tp_recorder(monkeypatch, ex, captured)
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert snaps and snaps[0]["tp_placed"] is True, snaps
    assert snaps[0]["tp_scale_fraction"] == pytest.approx(0.25), snaps


def test_snapshot_records_disabled_tp(monkeypatch):
    snaps = []
    monkeypatch.setattr(
        "hermes_trader.agents.executor.record_open",
        lambda **kw: snaps.append(dict(kw.get("config_snapshot") or {})),
    )
    ex, captured, _ = _exec_baseline(monkeypatch, {"tp_scale_fraction": 0.0})
    _with_tp_recorder(monkeypatch, ex, captured)
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert snaps and snaps[0]["tp_placed"] is False, snaps
    assert snaps[0]["tp_scale_fraction"] == 0.0, snaps
    assert [t for t in captured.get("triggers", []) if t["kind"] == "tp"] == []


@pytest.mark.parametrize("fill_size", [5.0, 20.0, True, -5.0, float("nan")])
def test_entry_fill_size_mismatch_flattens_without_brackets(monkeypatch, fill_size):
    ex, captured, _ = _exec_baseline(monkeypatch)
    triggers = []

    def mismatched_fill(is_buy, size, mid, coin):
        captured["size"] = size
        return {"ok": True, "avg_px": mid, "total_sz": fill_size}

    monkeypatch.setattr(ex, "place_hl_order", mismatched_fill)
    monkeypatch.setattr(
        ex, "place_hl_trigger_order",
        lambda *a, **k: triggers.append((a, k)) or {"ok": True, "resting": True, "order_id": "TRIG"})
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is False, res
    assert triggers == []


def test_post_fill_tp_geometry_marks_snapshot_not_placed(monkeypatch):
    snaps = []
    monkeypatch.setattr(
        "hermes_trader.agents.executor.record_open",
        lambda **kw: snaps.append(dict(kw.get("config_snapshot") or {})),
    )
    ex, captured, _ = _exec_baseline(
        monkeypatch, {"backup_sl_basis": "dsl", "tp_atr_mult": 1e-10})
    _with_tp_recorder(monkeypatch, ex, captured)

    def _place(is_buy, size, mid, coin):
        captured["coin"] = coin
        return {"ok": True, "avg_px": 1e12, "total_sz": size}

    monkeypatch.setattr(ex, "place_hl_order", _place)
    monkeypatch.setattr(ex, "place_backup_stop", lambda **kw: {
        "ok": True, "sl_px": 95.0, "sl_pct": 5.0, "sl_basis": "dsl",
    })
    res = ex.maybe_execute(_analysis())
    assert res.get("executed") is True, res
    assert [t for t in captured.get("triggers", []) if t["kind"] == "tp"] == []
    assert snaps and snaps[0]["tp_placed"] is False, snaps
