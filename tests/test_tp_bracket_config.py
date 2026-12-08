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


def _with_tp_recorder(monkeypatch, executor, captured):
    """Replace the mocked trigger-order placer with one that records every level."""
    def _trig(is_buy, size, px, kind, coin=None):
        captured.setdefault("triggers", []).append(
            {"kind": kind, "px": float(px), "size": float(size), "is_buy": bool(is_buy)})
        return {"ok": True, "order_id": f"TRIG-{kind}"}
    monkeypatch.setattr(executor, "place_hl_trigger_order", _trig)


def _open(monkeypatch, cfg_overrides=None, side="long", coin="BTC"):
    ex, captured, cfg = _exec_baseline(monkeypatch, cfg_overrides)
    _with_tp_recorder(monkeypatch, ex, captured)
    res = ex.maybe_execute(_analysis(side=side, verdict=side.upper(), coin=coin))
    assert res.get("executed") is True, res
    tps = [t for t in captured.get("triggers", []) if t["kind"] == "tp"]
    assert len(tps) == 1, captured.get("triggers")
    return ex, captured, cfg, tps[0]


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


def test_log_states_the_effective_mult(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    _open(monkeypatch, {"tp_atr_mult": 2.0})
    lines = [r.message for r in caplog.records if "TP scale-out" in r.message]
    assert lines and "2.0x ATR" in lines[0], lines
