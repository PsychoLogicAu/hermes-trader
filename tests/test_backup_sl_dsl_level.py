"""Pins for board t_fd8e13ed (CA-12) and t_a2fe0a02 (CA-02).

CA-12 — the ONLY exchange-side stop (the "backup SL" trigger the executor rests
at entry) must be priced from the same maths the DSL tracker uses for its own
Phase-1 stop: one level, two enforcement layers. Measured on our own ledger
(trader-logs/trades.jsonl, 2026-11-01..12-01, 221 closes, net -$51.49): 21 of 22
`exchange_close` fills fired INSIDE the configured 5% DSL stop (spot
-3.59%..-4.71%) for -$59.92 — the 1.5x-4h-ATR bracket (~2.4% median) stopped out
trades the DSL would have let ride — while 8 of 10 `max_loss` closes OVERSHOT
-5.1% (worst -5.7035%) because between the 15s polls nothing server-side held the
DSL level. Every test below fails if either side of that equality drifts.

CA-02 — if the trigger cannot be placed after one retry, the entry is FLATTENED
(fail closed) rather than booked with DSL-loop-only protection.
"""

from __future__ import annotations

import time

from hermes_trader.agents import executor as ex
from hermes_trader.agents.dsl_exit import (
    DSLTracker,
    ExitPolicy,
    effective_max_loss_from_config,
    effective_max_loss_spot_pct,
)


def _policy(**kw) -> ExitPolicy:
    """Live-shaped policy: dsl_exit.max_loss_pct 5.0 / max_loss_roe_pct 30.0,
    atr_stop OFF (the deployed posture)."""
    base = dict(max_loss_pct=5.0, max_loss_roe_pct=30.0, protect_pct=1.0,
                retrace_threshold=0.25, hard_timeout_minutes=99999.0)
    base.update(kw)
    return ExitPolicy(**base)


def _stop_pct(tracker: DSLTracker, entry: float = 100.0) -> float:
    """Realized stop width by probing check() with falling marks (same probe as
    tests/test_atr_stop.py — the ground truth is when the tracker FIRES, not what
    the fields say)."""
    for bps in range(1, 1200):  # 0.01% .. 12% below entry
        px = entry * (1 - bps / 10000)
        v = tracker.check(px)
        if v.exit:
            assert "max_loss" in v.reason
            return bps / 100
    raise AssertionError("no stop fired within 12%")


class _FakeTrigger:
    """Stand-in for client.exchange.place_hl_trigger_order — records every call."""

    def __init__(self, ok: bool = True, fail_first: int = 0):
        self.calls: list = []
        self._ok = ok
        self._fail_first = fail_first

    def __call__(self, is_buy, size, px, kind, coin):
        self.calls.append({"is_buy": is_buy, "size": size, "px": px,
                           "kind": kind, "coin": coin})
        if self._fail_first > 0:
            self._fail_first -= 1
            return {"ok": False, "error": "transient 429"}
        return {"ok": self._ok, "order_id": "oid-1" if self._ok else None,
                "error": None if self._ok else "rejected"}


class _FakeClose:
    def __init__(self, ok: bool = True):
        self.calls: list = []
        self._ok = ok

    def __call__(self, coin, exit_reason=""):
        self.calls.append({"coin": coin, "exit_reason": exit_reason})
        return {"ok": self._ok, "error": None if self._ok else "flatten rejected"}


def _place(monkeypatch, *, coin="TEST", is_buy=True, size=1.0, entry=100.0,
           atr=2.0, mult=1.5, policy=None, leverage=3, entry_atr_pct=2.0,
           basis: object = "dsl_stop", trigger_ok=True, fail_first=0, close_ok=True):
    """Call place_backup_stop with the exchange/flatten edges faked out."""
    trig = _FakeTrigger(ok=trigger_ok, fail_first=fail_first)
    close = _FakeClose(ok=close_ok)
    cancels: list = []
    monkeypatch.setattr(ex, "place_hl_trigger_order", trig)
    monkeypatch.setattr(ex, "cancel_open_orders_for_coin",
                        lambda c: cancels.append(c))
    monkeypatch.setattr(ex.time, "sleep", lambda s: None)  # no 2s test waits
    out = ex.place_backup_stop(
        coin=coin, is_buy=is_buy, size_in_coin=size, entry_px=entry, atr=atr,
        sl_atr_mult=mult, policy=policy or _policy(), leverage=leverage,
        entry_atr_pct=entry_atr_pct, basis=basis,  # type: ignore[arg-type]  # knob-robustness cases pass non-str values
        close_fn=close)
    return out, trig, close, cancels


# --------------------------------------------------------------------------
# CA-12: the helper MUST equal the level the DSL tracker actually fires at.
# --------------------------------------------------------------------------

def test_helper_equals_tracker_firing_level_across_shapes():
    cases = [
        (3, 1.6, {}),                                   # spot cap 5% binds
        (6, 2.5, {}),                                   # spot cap still binds
        (10, 2.0, {}),                                  # ROE cap 30/10 = 3% binds
        (3, 3.0, dict(atr_stop_enabled=True, atr_stop_mult=1.5,
                      atr_stop_floor_pct=1.0, atr_stop_ceiling_pct=4.0)),  # 4.5% -> ceil 4%
        (5, 0.4, dict(atr_stop_enabled=True, atr_stop_mult=1.5)),          # 0.6% -> floor 1%
        (10, 2.0, dict(atr_stop_enabled=True, atr_stop_mult=1.5,
                       max_loss_roe_pct=18.0)),                             # 3% ATR vs 1.8% ROE
    ]
    for i, (lev, atr_pct, kw) in enumerate(cases):
        pol = _policy(**kw)
        tracker = DSLTracker(f"P{i}", "long", 100.0, time.time(), pol,
                             leverage=lev, entry_atr_pct=atr_pct)
        want = effective_max_loss_spot_pct(pol, lev, atr_pct)
        got = _stop_pct(tracker)
        assert abs(got - want) < 0.06, (lev, atr_pct, kw, want, got)


def test_config_mirror_matches_policy_mirror():
    """effective_max_loss_from_config (pre-sizing path, no ExitPolicy yet) must
    read the same keys _policy_from_config / the executor's policy build read."""
    cfg = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0,
           "atr_stop": {"enabled": True, "atr_mult": 1.5,
                        "floor_pct": 1.0, "ceiling_pct": 4.0}}
    pol = ExitPolicy(max_loss_pct=5.0, max_loss_roe_pct=30.0,
                     atr_stop_enabled=True, atr_stop_mult=1.5,
                     atr_stop_floor_pct=1.0, atr_stop_ceiling_pct=4.0)
    for lev, atr_pct in [(1, 1.0), (3, 1.0), (3, 3.0), (6, 10.0), (10, 2.0)]:
        assert abs(effective_max_loss_from_config(cfg, lev, atr_pct)
                   - effective_max_loss_spot_pct(pol, lev, atr_pct)) < 1e-9, (lev, atr_pct)


def test_config_mirror_defaults_when_block_missing():
    """A missing dsl_exit block falls back to the ExitPolicy class defaults, the
    same as the policy build — never to zero (a zero stop = no protection)."""
    want = min(float(ExitPolicy.max_loss_pct),
               float(ExitPolicy.max_loss_roe_pct) / 5.0)
    assert abs(effective_max_loss_from_config({}, 5, 0.0) - want) < 1e-9
    assert effective_max_loss_from_config(None, 5, 0.0) > 0


# --------------------------------------------------------------------------
# CA-12: placement level.
# --------------------------------------------------------------------------

def test_long_stop_at_dsl_level_not_atr(monkeypatch):
    # 5% spot at 3x (ROE cap 10% not binding) — NOT the 3% (1.5x ATR=2) bracket.
    out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=2.0, leverage=3)
    assert out["ok"] is True
    assert trig.calls[0]["px"] == 95.0
    assert trig.calls[0]["kind"] == "sl"
    assert abs(out["sl_pct"] - 5.0) < 1e-9
    assert out["sl_basis"] == "dsl_stop"


def test_short_stop_at_dsl_level(monkeypatch):
    out, trig, _, _ = _place(monkeypatch, is_buy=False, entry=100.0, atr=2.0, leverage=3)
    assert trig.calls[0]["px"] == 105.0
    assert abs(out["sl_pct"] - 5.0) < 1e-9


def test_roe_cap_binds_at_high_leverage(monkeypatch):
    # 30% ROE at 10x = 3% spot, tighter than the 5% spot cap.
    out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=2.0, leverage=10)
    assert trig.calls[0]["px"] == 97.0
    assert abs(out["sl_pct"] - 3.0) < 1e-9


def test_atr_stop_enabled_follows_dsl_clamp(monkeypatch):
    pol = _policy(atr_stop_enabled=True, atr_stop_mult=1.5,
                  atr_stop_floor_pct=1.0, atr_stop_ceiling_pct=4.0)
    out, trig, _, _ = _place(monkeypatch, entry=100.0, policy=pol,
                             leverage=3, entry_atr_pct=10.0, atr=10.0)
    # 1.5 x 10% = 15% -> ceiling 4% (the ATR spike cannot widen past it).
    assert trig.calls[0]["px"] == 96.0
    assert abs(out["sl_pct"] - 4.0) < 1e-9


def test_missing_atr_still_places_a_stop(monkeypatch):
    """The audit hole: the old placement was gated on atr > 0, so a candle-history
    gap left a fresh position with NO server-side stop. The DSL level is ATR-free."""
    out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=0.0, entry_atr_pct=0.0)
    assert out["ok"] is True
    assert trig.calls[0]["px"] == 95.0
    assert out["sl_basis"] == "dsl_stop"


def test_atr_basis_rollback_restores_legacy_bracket(monkeypatch):
    """backup_sl_basis="atr" is the hot-config rollback lever — it must reproduce
    the old price exactly (1.5 x ATR), no image rollback needed."""
    out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=2.0, mult=1.5,
                             leverage=3, basis="atr")
    assert trig.calls[0]["px"] == 97.0
    assert out["sl_basis"] == "atr"
    assert abs(out["sl_pct"] - 3.0) < 1e-9


def test_basis_knob_is_case_and_whitespace_tolerant(monkeypatch):
    """The rollback lever is read under pressure: "ATR", "atr", "ATR " all mean the
    legacy bracket; "dsl_stop"/"DSL"/padded variants mean the new default."""
    for good_atr in ("atr", "ATR", "ATR ", " Atr"):
        out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=2.0, leverage=3,
                                 basis=good_atr)
        assert trig.calls[0]["px"] == 97.0, good_atr
        assert out["sl_basis"] == "atr", good_atr
    for good_dsl in ("dsl_stop", "DSL_STOP", " dsl_stop "):
        out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=2.0, leverage=3,
                                 basis=good_dsl)
        assert trig.calls[0]["px"] == 95.0, good_dsl


def test_malformed_basis_keeps_new_default(monkeypatch):
    """A typo'd/missing knob must never arm the legacy bracket by accident (the knob
    fail-open lesson, t_34a98182)."""
    for bad in ("", None, "ATRx", "dsl", "ATR-1.5", "tp", 0):
        out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=2.0, leverage=3,
                                 basis=bad)
        assert trig.calls[0]["px"] == 95.0, bad
        assert out["sl_basis"] == "dsl_stop", bad


def test_atr_fallback_only_when_dsl_level_unusable(monkeypatch):
    """max_loss_pct 0 = DSL loop has no floor; then (and only then) the ATR price
    is used, and the row says so."""
    out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=2.0, mult=1.5,
                             policy=_policy(max_loss_pct=0.0, max_loss_roe_pct=0.0))
    assert trig.calls[0]["px"] == 97.0
    assert out["sl_basis"] == "atr_fallback"


def test_no_level_at_all_places_nothing_and_flags(monkeypatch):
    """No ATR and no DSL floor: refuse to rest anything, flag sl_missing, and do
    NOT flatten here (nothing was placed; the caller decides)."""
    out, trig, close, _ = _place(monkeypatch, atr=0.0, entry_atr_pct=0.0,
                                 policy=_policy(max_loss_pct=0.0, max_loss_roe_pct=0.0))
    assert out["ok"] is False
    assert out["error"] == "no_stop_level"
    assert out["sl_missing"] is True
    assert trig.calls == [] and close.calls == []


# --------------------------------------------------------------------------
# CA-02: fail CLOSED on double placement failure.
# --------------------------------------------------------------------------

def test_fail_closed_flattens_after_retry(monkeypatch):
    out, trig, close, cancels = _place(monkeypatch, trigger_ok=False)
    assert len(trig.calls) == 2, "exactly one retry, then fail closed"
    assert out["ok"] is False and out["sl_missing"] is True
    assert out["auto_closed"] is True
    assert len(close.calls) == 1
    assert close.calls[0]["coin"] == "TEST"
    assert close.calls[0]["exit_reason"] == "backup_sl_unplaced_fail_closed"
    assert cancels == ["TEST"], "no stranded triggers behind a failed entry"


def test_fail_closed_retries_the_flatten_once(monkeypatch):
    out, trig, close, _ = _place(monkeypatch, trigger_ok=False, close_ok=False)
    assert len(trig.calls) == 2 and len(close.calls) == 2
    assert out["ok"] is False and out["auto_closed"] is False
    assert out["sl_missing"] is True  # worst case stays visible to the caller


def test_first_try_success_skips_retry_and_flatten(monkeypatch):
    out, trig, close, cancels = _place(monkeypatch, fail_first=0)
    assert len(trig.calls) == 1 and close.calls == [] and cancels == []
    assert out["ok"] is True and out["sl_missing"] is False


def test_transient_failure_recovers_on_retry(monkeypatch):
    """Observed trigger failures are transient 429s — the retry still has to work."""
    out, trig, close, _ = _place(monkeypatch, fail_first=1)
    assert len(trig.calls) == 2 and close.calls == []
    assert out["ok"] is True and out["sl_missing"] is False


# --------------------------------------------------------------------------
# Ledger snapshot: new fields only when set (existing rows byte-identical).
# --------------------------------------------------------------------------

def test_snapshot_new_fields_only_when_set(monkeypatch):
    monkeypatch.setattr(ex, "read_agent_config",
                        lambda: {"cooldown_min": 60, "loss_cooldown_min": 120})
    plain = ex.build_open_config_snapshot("trend", "dsl", 1.5, 1.0)
    assert set(plain) == {"regime", "exit_policy_label", "sl_atr_mult",
                          "tp_atr_mult", "cooldown_min", "loss_cooldown_min"}
    tagged = ex.build_open_config_snapshot("trend", "dsl", 1.5, 1.0,
                                           sl_basis="dsl_stop", sl_stop_pct=5.0035)
    assert tagged["sl_basis"] == "dsl_stop"
    assert tagged["sl_stop_pct"] == 5.0035
    # sl_stop_pct=0.0 is a REAL value (no floor) and must still be written.
    zero = ex.build_open_config_snapshot("trend", "dsl", 1.5, 1.0,
                                         sl_basis="atr", sl_stop_pct=0.0)
    assert zero["sl_stop_pct"] == 0.0 and zero["sl_basis"] == "atr"
