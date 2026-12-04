"""Pin the Telegram trade renderer (host-side watcher, outside this repo).

`~/.hermes/scripts/trade_notify_watcher.py` is the only thing that renders
OPENED / CLOSED / PARTIAL CLOSE messages, and it has no versioned coverage
otherwise. Board t_6ebe591f added the seat-confidence token, so pin its four
shapes (seat, override, mechanical lane, legacy row) plus the malformed-row
hardening: one bad append-only ledger row must degrade to conf=?, never raise
and kill the watcher. Skips when the host script is absent (CI / another box).
"""

from __future__ import annotations

import importlib.util
import os

import pytest

WATCHER = os.path.expanduser("~/.hermes/scripts/trade_notify_watcher.py")


def _load():
    spec = importlib.util.spec_from_file_location(
        "trade_notify_watcher", WATCHER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # import-time side effects live in main()
    return mod


@pytest.fixture(scope="module")
def fmt():
    if not os.path.exists(WATCHER):
        pytest.skip(f"host-side notifier not present at {WATCHER}")
    return _load().fmt


def _open(**snap):
    return {"event": "OPEN", "coin": "LIT", "side": "short",
            "notional_usd": 93.376, "entry_px": 2.3344, "leverage": 5,
            "ts_iso": "2026-12-04T11:00:00Z", "config_snapshot": snap}


def test_open_seat_confidence(fmt):
    r = _open(path={"model": "bison-1"}, llm_confidence=0.3036)
    assert fmt(r) == ("OPENED LIT short $93.376 @ 2.3344 x5 via=bison-1 "
                      "conf=0.30 (2026-12-04T11:00:00Z)")


def test_open_override_shows_gate_and_raw_seat(fmt):
    r = _open(path={"model": "bison-1"}, llm_confidence=0.30,
              seat_confidence=0.05)
    assert fmt(r) == ("OPENED LIT short $93.376 @ 2.3344 x5 via=bison-1 "
                      "conf=0.30 (seat 0.05 override) "
                      "(2026-12-04T11:00:00Z)")


def test_open_mechanical_lane_never_conf_zero(fmt):
    r = _open(path={"model": "mechanical", "cohort": "aligned_short_live"},
              lane="aligned_short_live", llm_confidence=0.0)
    assert fmt(r) == ("OPENED LIT short $93.376 @ 2.3344 x5 via=mechanical "
                      "cohort=aligned_short_live lane=aligned_short_live "
                      "conf=none (2026-12-04T11:00:00Z)")


def test_open_legacy_row_conf_unknown(fmt):
    assert fmt(_open()) == ("OPENED LIT short $93.376 @ 2.3344 x5 via=seat "
                            "conf=? (2026-12-04T11:00:00Z)")


def test_open_malformed_confidence_never_raises(fmt):
    # A bad append-only row must degrade to conf=?, never kill the watcher.
    for bad in ("oops", {"x": 0.3}, float("nan"), float("inf")):
        assert fmt(_open(path={"model": "bison-1"}, llm_confidence=bad)) == (
            "OPENED LIT short $93.376 @ 2.3344 x5 via=bison-1 conf=? "
            "(2026-12-04T11:00:00Z)")
    r = _open(path={"model": "bison-1"}, llm_confidence=0.30,
              seat_confidence="oops")
    assert fmt(r) == ("OPENED LIT short $93.376 @ 2.3344 x5 via=bison-1 "
                      "conf=0.30 (2026-12-04T11:00:00Z)")


def test_open_numeric_string_still_renders(fmt):
    r = _open(path={"model": "bison-1"}, llm_confidence="0.42")
    assert fmt(r).endswith("conf=0.42 (2026-12-04T11:00:00Z)")


def test_close_and_scale_out_unchanged(fmt):
    close = {"event": "CLOSE", "coin": "LIT", "side": "short",
             "realized_pnl_usd": 1.2, "realized_pnl_pct": 6.41,
             "spot_pct": 1.33, "hold_minutes": 28.0, "entry_px": 2.3344,
             "exit_px": 2.3033,
             "exit_reason": "floor_breach (2x consec, floor=2.30)"}
    assert fmt(close) == ("CLOSED GREEN LIT short P&L $+1.20 (+6.41%) "
                          "| spot +1.33% | 2.3344 -> 2.3033 | 28min "
                          "| floor_breach (2x consec, floor=2.30)")
    scale = {"event": "SCALE_OUT", "coin": "ETH", "side": "long",
             "realized_pnl_usd": 0.62, "exit_reason": "tp1"}
    assert fmt(scale) == "PARTIAL CLOSE ETH long pnl=$0.62 (tp1)"


def test_ignore_unknown_event(fmt):
    assert fmt({"event": "SHADOW"}) is None
