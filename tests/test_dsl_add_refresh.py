"""P0 bug (ALPHA-QUEUE, found 2026-07-13, fixed 2026-07-17; port of upstream
f94156259ec5): DSL tracker entry_px went stale on position ADDS.

Evidence (SKHY, manual short + add): fills avg entry 158.73, close 158.90 =
-0.1% spot realized. The tracker kept the FIRST fill entry (159.83), read
+0.64% spot / +6.44% ROE, showed a green win, and ran its profit floor off
the wrong basis. Symmetric risk: an add above tracked entry delays the stop
beyond intended. Fix: rehydrate_from_exchange tracks last-seen size and, on
any material size increase (>0.5%), refreshes entry_px to the exchange's
average and clamps peak_px to the new basis.
"""

from __future__ import annotations

import json
import time
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from hermes_trader.agents import dsl_exit
from hermes_trader.agents.dsl_exit import DSLTracker, ExitPolicy


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    """Point the DSL state file at a temp path; clean registry per test."""
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl_state.json"))
    with dsl_exit._registry_lock:
        dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = False
    yield
    with dsl_exit._registry_lock:
        dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = False


def _pos(coin, szi, entry, lev=5):
    return {"position": {"coin": coin, "szi": str(szi), "entryPx": str(entry),
                         "leverage": {"value": lev}}}


def _track(coin, side, entry, size, peak=None, lev=5):
    t = DSLTracker(coin, side, entry, time.time(), ExitPolicy(), leverage=lev)
    t.size = size
    if peak is not None:
        t.peak_px = peak
    with dsl_exit._registry_lock:
        dsl_exit._active_positions[f"{coin}_{side}"] = t
    return t


def test_skhy_replay_short_add_refreshes_entry_basis():
    # SKHY 2026-07-13 replay: short first fill @159.83; a manual add moved
    # the true average to 158.73. Old code kept 159.83 and read a +0.64%
    # phantom spot profit at the 158.90 close; the truth was -0.1%.
    t = _track("xyz:SKHY", "short", 159.83, 100.0)
    dsl_exit.rehydrate_from_exchange([_pos("xyz:SKHY", -200, 158.73)])
    assert t.entry_px == 158.73 and t.size == 200.0
    assert t.peak_px == 158.73          # short peak clamped to the new basis
    assert t._unrealized_pct(158.90) < 0   # the phantom win is gone


def test_long_add_above_entry_keeps_true_peak():
    t = _track("BTC", "long", 100.0, 10.0, peak=105.0)
    dsl_exit.rehydrate_from_exchange([_pos("BTC", 20, 102.0)])
    assert t.entry_px == 102.0 and t.size == 20.0
    assert t.peak_px == 105.0           # real price extreme survives


def test_long_add_with_peak_below_new_entry_clamps_peak():
    t = _track("ETH", "long", 100.0, 10.0, peak=100.5)
    dsl_exit.rehydrate_from_exchange([_pos("ETH", 20, 103.0)])
    assert t.peak_px == 103.0           # never a negative profit range


def test_short_add_with_peak_above_new_entry_clamps_peak():
    # Short mirror of the long clamp: an add whose average sits ABOVE the
    # tracked (lowest) peak must clamp the peak down to the new basis.
    t = _track("ETH", "short", 100.0, 10.0, peak=99.5)
    dsl_exit.rehydrate_from_exchange([_pos("ETH", -20, 97.0)])
    assert t.entry_px == 97.0 and t.size == 20.0
    assert t.peak_px == 97.0            # never a negative profit range


def test_partial_close_updates_size_not_entry():
    t = _track("SOL", "long", 50.0, 10.0, peak=60.0)
    dsl_exit.rehydrate_from_exchange([_pos("SOL", 5, 50.0)])
    assert t.size == 5.0 and t.entry_px == 50.0 and t.peak_px == 60.0


def test_rehydrate_shrink_with_entry_drift_books_scale_out():
    t = _track("UNI", "short", 6.9493, 11.2, lev=5)
    records = dsl_exit.rehydrate_from_exchange(
        [_pos("UNI", -5.6, 10.0, lev=3)])
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "scale_out"
    assert record["old_size"] == 11.2 and record["new_size"] == 5.6
    assert record["size_delta"] == 5.6
    assert record["entry_px"] == 10.0 and record["leverage"] == 3
    assert t.entry_px == 10.0 and t.size == 5.6 and t.leverage == 3


@pytest.mark.parametrize("old_size,new_size,expected", [
    (1.0, 0.995, False),
    (1.0, 0.994, True),
    (0.003, 0.002985, False),
    (0.006, 0.00597, False),
    (0.003, 0.002984, True),
])
def test_position_shrink_boundary_is_decimal_exact(old_size, new_size, expected):
    assert dsl_exit.is_position_shrink(old_size, new_size) is expected


@pytest.mark.parametrize("old_text,boundary_text", [
    ("1.0000000000000000000000000001",
     "0.9950000000000000000000000000995"),
    ("0.123456789012345678901234567890123456789",
     "0.122839505067283950506728395050672839505055"),
    ("999999999999999999999999999.9999999999999999999999999999",
     "994999999999999999999999999.9999999999999999999999999999005"),
])
def test_position_shrink_ignores_decimal_context_precision(old_text, boundary_text):
    old = Decimal(old_text)
    boundary = Decimal(boundary_text)
    with localcontext() as ctx:
        ctx.prec = 200
        below = boundary - Decimal("1e-100")
    assert dsl_exit.is_position_shrink(old, boundary) is False
    assert dsl_exit.is_position_shrink(old, below) is True


@pytest.mark.parametrize("old_size,new_size,expected", [
    (Fraction(1, 1), Fraction(199, 200), False),
    (Fraction(1, 1), Fraction(
        994999999999999999999999999999,
        1000000000000000000000000000000), True),
    (Fraction(1, 1), Fraction(
        995000000000000000000000000001,
        1000000000000000000000000000000), False),
])
def test_position_shrink_fraction_boundary_is_exact(old_size, new_size, expected):
    with localcontext() as ctx:
        ctx.prec = 2
        assert dsl_exit.is_position_shrink(old_size, new_size) is expected


def test_position_shrink_large_fraction_below_boundary_is_exact():
    old = Fraction(10**5000, 3)
    boundary = old * Fraction(199, 200)
    below = boundary - Fraction(1, 10**5100)
    with localcontext() as ctx:
        ctx.prec = 2
        assert dsl_exit.is_position_shrink(old, boundary) is False
        assert dsl_exit.is_position_shrink(old, below) is True


@pytest.mark.parametrize("old_text,new_text", [
    ("1E+999999", "9.95E+999998"),
    ("1E+1000000", "9.95E+999999"),
])
def test_position_shrink_extreme_exponents_stay_exact(old_text, new_text):
    assert dsl_exit.is_position_shrink(Decimal(old_text), Decimal(new_text)) is False


def test_legacy_unknown_size_adopted_without_entry_refresh():
    t = _track("DOGE", "long", 0.1, 0.0)   # size 0 = pre-fix state file
    dsl_exit.rehydrate_from_exchange([_pos("DOGE", 1000, 0.099)])
    assert t.size == 1000.0
    assert t.entry_px == 0.1               # no add proven — basis untouched


def test_unchanged_size_is_a_noop():
    t = _track("XRP", "short", 2.0, 100.0, peak=1.9)
    dsl_exit.rehydrate_from_exchange([_pos("XRP", -100, 2.0)])
    assert t.entry_px == 2.0 and t.peak_px == 1.9 and t.size == 100.0


def test_synthesized_tracker_knows_its_size():
    dsl_exit.rehydrate_from_exchange([_pos("NEW", 33, 1.5)])
    t = dsl_exit._active_positions["NEW_long"]
    assert t.size == 33.0 and t.entry_px == 1.5


def test_size_survives_state_roundtrip():
    t = DSLTracker("BTC", "long", 100.0, 123.0, ExitPolicy(), leverage=3)
    t.size = 42.5
    assert dsl_exit._tracker_from_dict(dsl_exit._tracker_to_dict(t)).size == 42.5


def test_legacy_state_dict_defaults_size_zero():
    d = dsl_exit._tracker_to_dict(DSLTracker("ETH", "short", 10.0, 1.0, ExitPolicy()))
    d.pop("size")
    assert dsl_exit._tracker_from_dict(d).size == 0.0


def test_legacy_state_file_loads_and_adopts_live_size(tmp_path):
    # Full legacy path: a state file written before the size field existed
    # must load as size 0, then the first rehydrate adopts the live size
    # silently (no entry-basis refresh, no error). The autouse fixture points
    # DSL_STATE_FILE at tmp_path, so just write the legacy payload there.
    legacy = dsl_exit._tracker_to_dict(
        DSLTracker("SOL", "long", 50.0, time.time(), ExitPolicy(), leverage=3))
    legacy.pop("size")
    import json
    (tmp_path / "dsl_state.json").write_text(json.dumps(
        {"version": 1, "saved_at": int(time.time() * 1000),
         "positions": [legacy]}))
    dsl_exit.load_state()
    t = dsl_exit._active_positions.get("SOL_long")
    assert t is not None and t.size == 0.0
    dsl_exit.rehydrate_from_exchange([_pos("SOL", 10, 50.0)])
    assert t.size == 10.0                   # adopted
    assert t.entry_px == 50.0               # basis untouched (no add proven)


# --- Port of upstream c2335d11d64a (manual re-open reconciliation) ---------
#
# Operator closed xyz:BE and reopened it at 3x by hand. The tracker kept
# saying leverage 1 and entry 268.15 while the live position was 3x at
# 267.87. The tracker's leverage is the divisor for every ROE-based stop,
# so max_loss_roe_pct 15 held against a stale 1x fires at a 15% PRICE move
# — 45% of margin on a position actually running 3x. The exit was three
# times looser than the policy said, on a live position, silently.


def test_reopen_adopted_live_leverage():
    # Tracker born at 1x; operator re-opened the same position at 3x by
    # hand. The rehydrate must adopt the live leverage — every ROE stop
    # divides by it.
    t = _track("xyz:BE", "short", 268.15, 40.0, peak=268.15, lev=1)
    dsl_exit.rehydrate_from_exchange([_pos("xyz:BE", -40, 268.15, lev=3)])
    assert t.leverage == 3, "stale leverage — every ROE stop is off by 3x"


def test_reopen_same_size_entry_drift_refreshes_basis():
    # Close-and-reopen at the SAME size: size reconciliation sees no change,
    # but the entry basis moved (268.15 -> 267.87, 0.104% > the 0.1%
    # tolerance). refresh_entry_basis must refresh it, clamping the peak
    # side-correctly — for a short the peak clamps DOWN to the new basis.
    t = _track("xyz:BE", "short", 268.15, 40.0, peak=268.15, lev=5)
    dsl_exit.rehydrate_from_exchange([_pos("xyz:BE", -40, 267.87, lev=5)])
    assert t.entry_px == 267.87, "stale entry basis — floors are wrong"
    assert t.size == 40.0
    assert t.peak_px == 267.87              # short peak clamped to new basis


def test_unchanged_reopen_keeps_peak():
    # A position that did NOT change must not be disturbed: refreshing the
    # basis every tick would reset peak tracking and never let a trail arm.
    # Same lev, same size, entry within the 0.1% tolerance.
    t = _track("xyz:BE", "short", 268.15, 40.0, peak=250.0, lev=5)
    dsl_exit.rehydrate_from_exchange([_pos("xyz:BE", -40, 268.15, lev=5)])
    assert t.entry_px == 268.15 and t.size == 40.0
    assert t.peak_px == 250.0, "peak tracking must survive an unchanged tick"


def test_legacy_size_zero_reopen_does_not_refresh_basis():
    # The guard upstream's first version broke: a state file written before
    # size tracking carries size 0, so a basis difference there cannot be
    # told apart from a legacy record that never stored one — refreshing on
    # that guess would move a live stop on no evidence. Legacy adopts the
    # size silently and leaves the basis alone.
    t = _track("DOGE", "long", 0.1, 0.0, peak=0.1, lev=5)   # size 0 = legacy
    dsl_exit.rehydrate_from_exchange([_pos("DOGE", 1000, 0.099, lev=5)])
    assert t.size == 1000.0               # adopted silently
    assert t.entry_px == 0.1              # basis untouched (no size evidence)
    assert t.peak_px == 0.1


def test_entry_wobble_within_tolerance_is_noop():
    # 0.05% is float/rounding noise, not a re-entry: within the 0.1%
    # tolerance nothing may move.
    t = _track("ETH", "long", 100.0, 10.0, peak=101.5, lev=5)
    dsl_exit.rehydrate_from_exchange([_pos("ETH", 10, 100.05, lev=5)])
    assert t.entry_px == 100.0 and t.size == 10.0
    assert t.peak_px == 101.5


@pytest.mark.parametrize("field,value", [
    ("szi", "nan"), ("szi", "inf"), ("szi", "junk"),
    ("szi", "1e-9999"),
    ("entryPx", "nan"), ("entryPx", "inf"), ("entryPx", "0"),
    ("entryPx", "1e-9999"),
    ("entryPx", "junk"),
    ("leverage", {"value": "inf"}), ("leverage", {"value": "0"}),
    ("leverage", {"value": "junk"}), ("leverage", {"value": "2.5"}),
])
def test_rehydrate_invalid_exchange_numbers_preserve_tracker(
        monkeypatch, tmp_path, field, value):
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl.json"))
    dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = True
    tracker = _track("TAO", "long", 278.35, 0.12, lev=5)
    position = _pos("TAO", 0.06, 278.35, lev=5)
    position["position"][field] = value

    records = dsl_exit.rehydrate_from_exchange([position], default_leverage=5)

    assert records == []
    assert tracker.size == 0.12
    assert tracker.entry_px == 278.35
    assert tracker.leverage == 5
    assert dsl_exit._active_positions["TAO_long"] is tracker


def test_rehydrate_zero_size_row_is_valid_flat_evidence(
        monkeypatch, tmp_path):
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl.json"))
    dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = True
    tracker = _track("TAO", "long", 278.35, 0.12, lev=5)
    position = _pos("TAO", 0, 0)
    position["position"].pop("leverage")

    records = dsl_exit.rehydrate_from_exchange([position], default_leverage=5)

    assert len(records) == 1
    assert records[0]["kind"] == "stale_close"
    assert records[0]["coin"] == "TAO"
    assert "TAO_long" not in dsl_exit._active_positions


@pytest.mark.parametrize("rows", [
    [None],
    ["not-a-row"],
    [{"position": "not-a-dict"}],
    [{"position": {}}],
    [{"position": {"coin": "TAO"}}],
    [{"position": {"coin": "TAO", "szi": None, "entryPx": "1"}}],
    [{"position": {"coin": "TAO", "szi": "0", "entryPx": None}}],
])
def test_rehydrate_malformed_position_containers_preserve_tracker(
        monkeypatch, tmp_path, rows):
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl.json"))
    dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = True
    tracker = _track("TAO", "long", 278.35, 0.12, lev=5)

    records = dsl_exit.rehydrate_from_exchange(rows, default_leverage=5)

    assert records == []
    assert dsl_exit._active_positions["TAO_long"] is tracker
    assert tracker.size == 0.12


@pytest.mark.parametrize("positions", [None, {}, "", set()])
def test_rehydrate_malformed_outer_response_preserves_tracker(
        monkeypatch, tmp_path, positions):
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl.json"))
    dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = True
    tracker = _track("TAO", "long", 278.35, 0.12, lev=5)

    records = dsl_exit.rehydrate_from_exchange(positions, default_leverage=5)

    assert records == []
    assert dsl_exit._active_positions["TAO_long"] is tracker


def test_rehydrate_malformed_flat_leverage_preserves_tracker(
        monkeypatch, tmp_path):
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl.json"))
    dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = True
    tracker = _track("TAO", "long", 278.35, 0.12, lev=5)
    position = _pos("TAO", 0, 0)
    position["position"]["leverage"] = {"value": True}

    records = dsl_exit.rehydrate_from_exchange([position], default_leverage=5)

    assert records == []
    assert dsl_exit._active_positions["TAO_long"] is tracker


@pytest.mark.parametrize("field,value", [
    ("size", True), ("entry_px", True), ("leverage", True),
    ("entry_time", True), ("size", "nan"), ("entry_px", "inf"),
])
def test_rehydrate_invalid_tracker_numbers_preserve_tracker(
        monkeypatch, tmp_path, field, value):
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl.json"))
    dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = True
    tracker = _track("TAO", "long", 278.35, 0.12, lev=5)
    setattr(tracker, field, value)

    records = dsl_exit.rehydrate_from_exchange(
        [_pos("TAO", 0.06, 278.35, lev=5)], default_leverage=5)

    assert records == []
    assert dsl_exit._active_positions["TAO_long"] is tracker


def test_rehydrate_missing_leverage_uses_default_for_shrink(
        monkeypatch, tmp_path):
    monkeypatch.setattr(dsl_exit, "DSL_STATE_FILE", str(tmp_path / "dsl.json"))
    dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = True
    tracker = _track("TAO", "long", 278.35, 0.12, lev=5)
    position = _pos("TAO", 0.06, 278.35)
    position["position"].pop("leverage")

    records = dsl_exit.rehydrate_from_exchange([position], default_leverage=5)

    assert len(records) == 1
    assert records[0]["kind"] == "scale_out"
    assert records[0]["leverage"] == 5
    assert tracker.size == 0.06


@pytest.mark.parametrize("bad_szi", [True, "1e-4000"])
def test_rehydrate_rejects_boolean_and_underflow_size(bad_szi):
    tracker = _track("BTC", "long", 100.0, 10.0)
    records = dsl_exit.rehydrate_from_exchange([{
        "position": {"coin": "BTC", "szi": bad_szi, "entryPx": "100"}
    }])
    assert records == []
    assert dsl_exit._active_positions["BTC_long"] is tracker
    assert tracker.size == 10.0


def test_rehydrate_malformed_row_preserves_whole_registry():
    tracker = _track("BTC", "long", 100.0, 10.0)
    records = dsl_exit.rehydrate_from_exchange([
        _pos("BTC", 5, 100.0), None,
    ])
    assert records == []
    assert dsl_exit._active_positions["BTC_long"] is tracker
    assert tracker.size == 10.0


def test_state_loader_skips_boolean_size(tmp_path):
    tracker = _track("BTC", "long", 100.0, 10.0)
    row = dsl_exit._tracker_to_dict(tracker)
    row["size"] = True
    with open(dsl_exit.DSL_STATE_FILE, "w") as handle:
        json.dump({"positions": [row]}, handle)
    dsl_exit._active_positions.clear()
    dsl_exit._loaded_from_disk = False
    dsl_exit.load_state(force=True)
    assert dsl_exit._active_positions == {}
