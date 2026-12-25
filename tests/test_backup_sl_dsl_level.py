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
        return {"ok": self._ok, "resting": self._ok,
                "order_id": "oid-1" if self._ok else None,
                "error": None if self._ok else "rejected"}


class _FakeClose:
    def __init__(self, ok: bool = True, noop: str | None = None):
        self.calls: list = []
        self._ok = ok
        self._noop = noop

    def __call__(self, coin, exit_reason=""):
        self.calls.append({"coin": coin, "exit_reason": exit_reason})
        out = {"ok": self._ok, "error": None if self._ok else "flatten rejected"}
        if self._noop:
            out["noop"] = self._noop
        return out


def _place(monkeypatch, *, coin="TEST", is_buy=True, size=1.0, entry=100.0,
           atr=2.0, mult=1.5, policy=None, leverage=3, entry_atr_pct=2.0,
           basis: object = "dsl_stop", trigger_ok=True, fail_first=0, close_ok=True,
           close_noop=None):
    """Call place_backup_stop with the exchange/flatten edges faked out."""
    trig = _FakeTrigger(ok=trigger_ok, fail_first=fail_first)
    close = _FakeClose(ok=close_ok, noop=close_noop)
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


def test_no_level_at_all_also_fails_closed(monkeypatch):
    """Review F1 (independent audit, 2026-12-01): with no ATR AND no usable DSL
    floor there is no level to rest — the caller used to log and go on BOOKING the
    entry (executed True, no exchange stop, and a DSL floor that is itself broken).
    That is the exact state CA-02 exists to forbid, so this branch flattens too."""
    out, trig, close, cancels = _place(monkeypatch, atr=0.0, entry_atr_pct=0.0,
                                       policy=_policy(max_loss_pct=0.0, max_loss_roe_pct=0.0))
    assert out["ok"] is False
    assert out["error"] == "no_stop_level"
    assert trig.calls == []                 # never send a garbage trigger price
    assert out["sl_missing"] is True
    assert len(close.calls) == 1            # fail CLOSED like a placement failure
    assert close.calls[0]["exit_reason"] == "backup_sl_unplaced_fail_closed"
    assert out["auto_closed"] is True and cancels == ["TEST"]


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


# --------------------------------------------------------------------------
# Review round 1 (independent audit deleg_fcd078ec, 2026-12-01).
# F2 = flatten confirmation over-claimed; F3 = snapshot could describe a level
# that was never rested; F5 = liquidation bound derived at the pre-cap leverage;
# m5/m6/m7 = mutations that left the shipped pins GREEN (wiring unpinned).
# These pins were written BEFORE the fix and ran RED (board t_a2fe0a02 /
# t_fd8e13ed comments carry the red evidence).
# --------------------------------------------------------------------------

def test_flatten_noop_still_open_is_not_reported_cleared(monkeypatch):
    """F2: close_position_market returns ok:True + noop
    'no_fill_position_still_open' when the reduce-only close matched nothing and the
    position is STILL OPEN (executor ~4839). ok alone is not proof of a cleared book."""
    out, trig, close, _ = _place(monkeypatch, trigger_ok=False,
                                 close_noop="no_fill_position_still_open")
    assert len(trig.calls) == 2 and len(close.calls) == 1
    assert out["auto_closed"] is False, "must not claim a flatten that never happened"
    assert out["position_still_open"] is True
    assert out["sl_missing"] is True


def test_flatten_partial_or_unknown_noop_is_not_reported_cleared(monkeypatch):
    for noop in ("partial_fill_position_still_open", "fill_size_unconfirmed"):
        out, _, _, cancels = _place(monkeypatch, trigger_ok=False, close_noop=noop)
        assert out["auto_closed"] is False, noop
        assert out["position_still_open"] is True, noop
        assert cancels == [], noop


def test_flatten_already_flat_noop_counts_as_cleared(monkeypatch):
    """The OTHER noop family means the book is flat (already_flat / zero_szi /
    duplicate_close_recent) — nothing left to protect, so the caller may skip DSL
    registration without pretending a close it did not perform."""
    for noop in ("already_flat", "already_flat_settle_pending", "zero_szi",
                 "no_fill_position_already_flat", "duplicate_close_recent"):
        out, _, _, _ = _place(monkeypatch, trigger_ok=False, close_noop=noop)
        assert out["auto_closed"] is True, noop
        assert out["position_still_open"] is False, noop


def test_close_failure_leaves_position_open_flag(monkeypatch):
    out, _, close, _ = _place(monkeypatch, trigger_ok=False, close_ok=False)
    assert len(close.calls) == 2
    assert out["auto_closed"] is False and out["position_still_open"] is True


def test_planned_pct_is_the_pct_actually_resteds(monkeypatch):
    """F3/m7: the OPEN snapshot's sl_basis/sl_stop_pct must equal what the placement
    rests. Before the fix, basis 'atr' put the DSL pct (5.0) in the row while the
    trigger went out at 1.5 x ATR (3.0) labelled 'atr'."""
    pol = _policy()
    for cfg_over, mult, lev, atr_pct in [
        ({}, 1.5, 3, 2.0),                       # dsl_stop: min(5, 10) = 5.0
        ({"backup_sl_basis": "atr"}, 1.5, 3, 2.0),   # legacy: 1.5 x 2.0% = 3.0
        ({"backup_sl_basis": "ATRx"}, 1.5, 6, 4.0),  # malformed -> dsl_stop 5.0
        ({"backup_sl_basis": "ATR"}, 2.0, 10, 3.0),  # legacy at ROE-bound lev: 6.0
    ]:
        cfg = {"dsl_exit": {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0}}
        cfg.update(cfg_over)
        basis_used, planned = ex.backup_sl_planned_pct(cfg, pol, lev, atr_pct, 100.0, mult)
        out, trig, _, _ = _place(monkeypatch, entry=100.0, atr=atr_pct, mult=mult,
                                 policy=pol, leverage=lev, entry_atr_pct=atr_pct,
                                 basis=cfg.get("backup_sl_basis", "dsl_stop"))
        assert abs(out["sl_pct"] - planned) < 1e-9, (cfg_over, planned, out["sl_pct"])
        assert out["sl_basis"] == basis_used, (cfg_over, basis_used, out["sl_basis"])


def test_liq_bound_covers_the_dsl_stop_when_atr_is_tighter():
    """m6: dropping the max() silently loosens the pre-sizing liquidation bound for
    the ~43% of entries whose ATR bracket was TIGHTER than the DSL stop — the level
    actually rested would then sit outside the guaranteed liq distance."""
    cfg = {"dsl_exit": {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0}}
    assert abs(ex.backup_sl_liq_bound(cfg, 5, 0.024, 1.6) - 0.05) < 1e-9
    assert abs(ex.backup_sl_liq_bound(cfg, 10, 0.024, 2.0) - 0.03) < 1e-9  # ROE 30/10
    legacy = dict(cfg, backup_sl_basis="atr")
    assert abs(ex.backup_sl_liq_bound(legacy, 5, 0.024, 1.6) - 0.024) < 1e-9  # legacy exact


def test_liq_bound_recomputed_at_the_capped_leverage():
    """F5: the ROE term of the stop WIDENS as leverage is capped DOWN, so the bound
    must be re-derived at the CAPPED leverage (fixed point), not only at the
    requested one. maxLev 11 / roe 50 / lev 11 -> cap 9 with a 5.0% stop, not a
    4.55% guarantee."""
    cfg = {"dsl_exit": {"max_loss_pct": 5.0, "max_loss_roe_pct": 50.0}}
    lev, bound = ex._liq_bound_leverage(cfg, 11, 0.024, 1.6, 11, 0.85)
    assert lev == 9 and abs(bound - 0.05) < 1e-9, (lev, bound)
    live = {"dsl_exit": {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0}}
    assert ex._liq_bound_leverage(live, 5, 0.024, 1.6, 20, 0.85) == (5, 0.05)


# ── WIRING pins: the maybe_execute call site, not just the helper ─────────
# m5 survivor: restoring `atr > 0` at the call site left every helper pin green.
from test_cleanup import _analysis, _exec_baseline  # repo convention (5 suites do this)


def _call_site(monkeypatch, *, cfg_over=None, atr_value=2.0, trigger_ok=True,
               close_res=None):
    """Drive maybe_execute through to the placement site with the exchange faked."""
    ex_mod, captured, cfg = _exec_baseline(monkeypatch, cfg_over)
    monkeypatch.setattr(ex_mod, "get_hl_atr", lambda *a, **k: atr_value)
    trig = []

    def _trig(is_buy, size, px, kind, coin):
        trig.append({"px": px, "kind": kind})
        return {"ok": trigger_ok, "resting": trigger_ok,
                "order_id": "oid-1" if trigger_ok else None,
                "error": None if trigger_ok else "rejected"}
    monkeypatch.setattr(ex_mod, "place_hl_trigger_order", _trig)

    registered = []
    monkeypatch.setattr(ex_mod, "register_position",
                        lambda coin, side, px, **k: registered.append(coin))
    closes = []

    def _close(coin, exit_reason=""):
        closes.append({"coin": coin, "exit_reason": exit_reason})
        return dict(close_res if close_res is not None else {"ok": True})
    monkeypatch.setattr(ex_mod, "close_position_market", _close)
    monkeypatch.setattr(ex_mod, "cancel_open_orders_for_coin", lambda c: 0)
    monkeypatch.setattr(ex_mod.time, "sleep", lambda s: None)
    return ex_mod, captured, trig, registered, closes


def _dsl_cfg(**over):
    dsl = {"max_loss_pct": 5.0, "max_loss_roe_pct": 30.0, "protect_pct": 1.0,
           "retrace_threshold": 0.25, "hard_timeout_minutes": 180.0}
    dsl.update(over)
    return {"dsl_exit": dsl}


def test_call_site_refuses_the_entry_when_there_is_no_atr(monkeypatch):
    """The upstream ATR refusal (executor ~2248 `no_atr_no_stop`) is what actually
    protects the candle-history case — it returns BEFORE the entry order, so nothing
    needs flattening. Pinned because the CA-12 wording ('placement no longer needs an
    ATR') is about the LEVEL, not about this gate: an ATR-less entry never happens."""
    ex_mod, captured, trig, registered, closes = _call_site(
        monkeypatch, cfg_over=_dsl_cfg(), atr_value=0.0)
    res = ex_mod.maybe_execute(_analysis())
    assert res["executed"] is False and "no_atr_no_stop" in res["reason"]
    assert trig == [], "no order was placed, so no stop/TP may be sent"
    assert closes == [], "and nothing may be flattened"
    assert registered == []


def test_call_site_rests_the_dsl_level_not_the_atr_level(monkeypatch):
    """C9 where it actually bites: with an ATR present, the trigger must sit at the
    DSL effective stop (lev 10, roe 30 -> 3.0% = 97.0), NOT the legacy 1.5 x ATR
    (atr 4.0 -> 94.0). A restored ATR-derived placement would be a silent 3% leak."""
    ex_mod, captured, trig, registered, closes = _call_site(
        monkeypatch, cfg_over=_dsl_cfg(), atr_value=4.0)
    res = ex_mod.maybe_execute(_analysis())
    assert res["executed"] is True
    sl = [t for t in trig if t["kind"] == "sl"]
    assert len(sl) == 1, trig
    assert abs(sl[0]["px"] - 97.0) < 1e-9, sl
    assert res["sl_basis"] == "dsl_stop" and abs(res["sl_stop_pct"] - 3.0) < 1e-9
    assert res["sl_missing"] is False and closes == [] and registered == ["BTC"]
    assert res["position_still_open"] is False and res["auto_closed"] is False


def test_call_site_keeps_dsl_when_flatten_did_not_clear(monkeypatch, caplog):
    """F2 at the call site: an unconfirmed flatten must NOT early-return (which
    skipped TP *and* DSL registration and told the operator 'position flattened')."""
    ex_mod, captured, trig, registered, closes = _call_site(
        monkeypatch, cfg_over=_dsl_cfg(), trigger_ok=False,
        close_res={"ok": True, "noop": "no_fill_position_still_open"})
    with caplog.at_level("CRITICAL"):
        res = ex_mod.maybe_execute(_analysis())
    assert res["auto_closed"] is False and res["sl_missing"] is True
    assert res["position_still_open"] is True, "the flatten did not clear the book"
    assert res["executed"] is True, "the position is live; the result must say so"
    assert registered == ["BTC"], "DSL loop is the only remaining protection — arm it"
    assert closes and closes[0]["exit_reason"] == "backup_sl_unplaced_fail_closed"
    # Alert baselining (C10): exactly ONE CRITICAL per event — the helper logs it, the
    # call site must not log a second one for the same entry.
    _crit = [r.getMessage() for r in caplog.records if r.levelname == "CRITICAL"]
    assert len(_crit) == 1, _crit
    assert "POSITION HAS NO SERVER-SIDE STOP" in _crit[0]


def test_call_site_returns_not_executed_when_flatten_confirmed(monkeypatch, caplog):
    ex_mod, captured, trig, registered, closes = _call_site(
        monkeypatch, cfg_over=_dsl_cfg(), trigger_ok=False,
        close_res={"ok": True, "fill_px": 99.0})
    with caplog.at_level("CRITICAL"):
        res = ex_mod.maybe_execute(_analysis())
    assert res["executed"] is False
    assert "auto_closed_no_server_stop" in res["reason"]
    assert res["auto_closed"] is True and res["sl_missing"] is True
    assert res["position_still_open"] is False
    assert registered == [], "nothing to track: the book is flat"
    assert [t for t in trig if t["kind"] == "tp"] == [], "no TP behind a closed book"
    _crit = [r.getMessage() for r in caplog.records if r.levelname == "CRITICAL"]
    assert len(_crit) == 1, _crit
    assert "entry FLATTENED because no server-side stop could be placed" in _crit[0]


def test_call_site_snapshot_matches_the_rested_trigger(monkeypatch):
    """F3 at the call site: the OPEN row's stop fields must describe the trigger that
    actually went out — including under the 'atr' rollback knob."""
    for basis, want_px, want_pct in ((None, 97.0, 3.0), ("atr", 94.0, 6.0)):
        cfg_over = _dsl_cfg()
        if basis:
            cfg_over["backup_sl_basis"] = basis
        ex_mod, captured, trig, registered, closes = _call_site(
            monkeypatch, cfg_over=cfg_over, atr_value=4.0)
        rows = []
        monkeypatch.setattr(ex_mod, "record_open", lambda **kw: rows.append(kw))
        res = ex_mod.maybe_execute(_analysis())
        sl = [t for t in trig if t["kind"] == "sl"]
        assert sl and abs(sl[0]["px"] - want_px) < 1e-9, (basis, sl)
        assert rows, "no OPEN row captured"
        snap = rows[0]["config_snapshot"]
        assert snap["sl_basis"] == res["sl_basis"], (basis, snap, res)
        assert abs(snap["sl_stop_pct"] - res["sl_stop_pct"]) < 1e-9, (basis, snap)
        assert abs(snap["sl_stop_pct"] - want_pct) < 1e-9, (basis, snap["sl_stop_pct"])


def test_unconfirmed_backup_sl_skips_tp_and_keeps_false_snapshot(monkeypatch):
    ex_mod, _, _ = _exec_baseline(monkeypatch)
    monkeypatch.setattr(ex_mod, "get_hl_atr", lambda *a, **k: 2.0)
    triggers = []

    def _trig(is_buy, size, px, kind, coin):
        triggers.append(kind)
        return {"ok": kind != "sl", "resting": kind != "sl",
                "order_id": f"TRIG-{kind}" if kind != "sl" else None,
                "error": "rejected" if kind == "sl" else None}

    monkeypatch.setattr(ex_mod, "place_hl_trigger_order", _trig)
    monkeypatch.setattr(
        ex_mod, "close_position_market",
        lambda coin, exit_reason="": {"ok": True, "noop": "no_fill_position_still_open"})
    registered = []
    monkeypatch.setattr(
        ex_mod, "register_position", lambda coin, side, px, **k: registered.append(coin))
    rows = []
    monkeypatch.setattr(ex_mod, "record_open", lambda **kw: rows.append(kw))
    cancels = []
    monkeypatch.setattr(ex_mod, "cancel_open_orders_for_coin", lambda c: cancels.append(c))
    res = ex_mod.maybe_execute(_analysis())
    assert res["executed"] is True, res
    assert triggers == ["sl", "sl"], triggers
    assert rows and rows[0]["config_snapshot"]["tp_placed"] is False
    assert registered == ["BTC"]
    assert cancels == []


def test_tracker_uses_shared_helper_for_string_roe_cap():
    """Review deleg_7b772f90 (I1): DSLTracker.check used to compute
    min(spot_cap, pol.max_loss_roe_pct / lev) locally, so a numeric-string ROE
    cap raised TypeError (str / int) even though sizing and the backup
    placement — which coerce with float() — succeeded. The tracker now calls
    effective_max_loss_spot_pct: one formula, one coercion, one level."""
    pol = _policy(max_loss_roe_pct="30.0")
    tracker = DSLTracker("STR_ROE", "long", 100.0, time.time(), pol,
                         leverage=5, entry_atr_pct=0.0)
    want = effective_max_loss_spot_pct(pol, 5, 0.0)   # min(5.0, 30/5) = 5.0
    assert want == 5.0
    # Ground truth is when check() FIRES (same probe as the other pins).
    assert abs(_stop_pct(tracker) - want) < 1e-9


def test_invalid_fill_price_noop_is_not_auto_closed(monkeypatch):
    out, _, _, cancels = _place(
        monkeypatch, trigger_ok=False, close_noop="invalid_fill_price")
    assert out["position_still_open"] is True
    assert out["auto_closed"] is False
    assert cancels == []


def test_backup_stop_rejects_unconfirmed_ok_and_accepts_confirmed_flat(monkeypatch):
    trigger_calls = []
    cancels = []

    def unconfirmed(*args):
        trigger_calls.append(args)
        return {"ok": True, "resting": True, "order_id": "7",
                "error": "invalid_fill"}

    monkeypatch.setattr(ex, "place_hl_trigger_order", unconfirmed)
    monkeypatch.setattr(ex.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(ex, "cancel_open_orders_for_coin", lambda coin: cancels.append(coin))
    out = ex.place_backup_stop(
        coin="BTC", is_buy=False, size_in_coin=1.0, entry_px=100.0,
        atr=2.0, sl_atr_mult=1.5, policy=_policy(), leverage=3,
        entry_atr_pct=2.0,
        close_fn=lambda coin, exit_reason="": {"ok": True, "noop": "confirmed_flat"},
    )
    assert len(trigger_calls) == 2
    assert out["sl_missing"] is True
    assert out["flatten_attempted"] is True
    assert out["auto_closed"] is True
    assert out["position_still_open"] is False
    assert out["error"] == "invalid_fill"
    assert cancels == ["BTC"]


def test_backup_stop_handles_non_dict_trigger_results(monkeypatch):
    for result, expected_error in ((None, "trigger_failed"), ("bad", "bad")):
        close_calls = []
        monkeypatch.setattr(ex, "place_hl_trigger_order", lambda *args: result)
        monkeypatch.setattr(ex.time, "sleep", lambda _seconds: None)
        monkeypatch.setattr(ex, "cancel_open_orders_for_coin", lambda coin: None)
        out = ex.place_backup_stop(
            coin="BTC", is_buy=False, size_in_coin=1.0, entry_px=100.0,
            atr=2.0, sl_atr_mult=1.5, policy=_policy(), leverage=3,
            entry_atr_pct=2.0,
            close_fn=lambda coin, exit_reason="": close_calls.append(coin) or {
                "ok": True, "noop": "confirmed_flat"},
        )
        assert out["sl_missing"] is True
        assert out["flatten_attempted"] is True
        assert out["auto_closed"] is True
        assert out["error"] == expected_error
        assert close_calls == ["BTC"]
