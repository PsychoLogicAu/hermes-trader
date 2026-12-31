"""hermes_trader.ledger — append-only trade ledger.

The only ledger-specific concern this suite guards: the duel join key.
OPEN and CLOSE rows must carry `perception_id` so the ledger can be mapped
directly to duel-logs/hermes-trader-duel.jsonl without the capped,
ephemeral analyses[] bridge in .agent-memory.json (see the 2026-08-25
join-mapping finding: 200-analysis cap made old rows permanently
unjoinable).

Test isolation: tests/conftest.py forces HERMES_LEDGER_FILE to a temp path
BEFORE ledger.py is imported (LEDGER_FILE is read at import time), so these
writes never touch the live /app/log/trades.jsonl.
"""

import json
import os
from typing import Any

import pytest

from hermes_trader import ledger


@pytest.fixture
def ledger_file(tmp_path):
    """Point LEDGER_FILE at a per-test temp file (module-level, import-time)."""
    path = tmp_path / "trades.jsonl"
    old = ledger.LEDGER_FILE
    ledger.LEDGER_FILE = str(path)
    yield path
    ledger.LEDGER_FILE = old


def _read(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def test_open_row_carries_perception_id(ledger_file):
    ledger.record_open(
        coin="SOL", side="long", entry_px=101.6, notional_usd=1000.0,
        order_id="ORD1", leverage=3, analysis_id="aid-1",
        perception_id="SOL-1787618890403-159cfd",
        config_snapshot={"regime": "uptrend"},
    )
    (row,) = _read(ledger_file)
    assert row["event"] == "OPEN"
    assert row["perception_id"] == "SOL-1787618890403-159cfd"
    assert row["analysis_id"] == "aid-1"
    # ts/epoch-ms shape unchanged
    assert isinstance(row["ts"], int) and row["ts"] > 10**12


def test_open_row_snapshot_carries_cooldown_windows(ledger_file):
    # Post-2026-08-25 cooldown incident: the OPEN row's config_snapshot must
    # record the effective cooldown windows so a future incident can be
    # reconstructed without guessing what was in force at entry time.
    ledger.record_open(
        coin="SOL", side="long", entry_px=101.6, notional_usd=1000.0,
        order_id="ORD1", leverage=3,
        config_snapshot={
            "regime": "up", "exit_policy_label": "scalp",
            "sl_atr_mult": 1.5, "tp_atr_mult": 1.0,
            "cooldown_min": 30, "loss_cooldown_min": 180,
        },
    )
    (row,) = _read(ledger_file)
    snap = row["config_snapshot"]
    assert snap["cooldown_min"] == 30
    assert snap["loss_cooldown_min"] == 180
    # pre-existing keys unchanged
    assert snap["sl_atr_mult"] == 1.5 and snap["tp_atr_mult"] == 1.0


def test_build_open_config_snapshot_reads_live_config(ledger_file, monkeypatch):
    # The snapshot must reflect the LIVE .agent-config.json at entry time
    # (hot-reloaded every cycle) — not a stale module-level copy.
    #
    # We monkeypatch executor.read_agent_config rather than writing the shared
    # session config file: several full-suite tests write that one temp file
    # concurrently, and a real read raced another test's write (a hybrid
    # cooldown_min/loss_cooldown_min read-back). A patched reader is fully
    # hermetic and still proves the helper reads fresh each call.
    from hermes_trader.agents import executor as ex

    _calls = {"n": 0}

    def _fake_read():
        _calls["n"] += 1
        # values change per call: proves the helper re-reads (no caching)
        if _calls["n"] == 1:
            return {"cooldown_min": 45, "loss_cooldown_min": 90}
        if _calls["n"] == 2:
            return {"cooldown_min": 60, "loss_cooldown_min": 120}
        return {}  # keys absent -> None

    monkeypatch.setattr(ex, "read_agent_config", _fake_read)

    snap = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0)
    assert snap == {"regime": "up", "exit_policy_label": "scalp",
                    "sl_atr_mult": 1.5, "tp_atr_mult": 1.0,
                    "cooldown_min": 45, "loss_cooldown_min": 90}
    # hot-reload: a config change after the first read must be visible next time
    snap2 = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0)
    assert snap2["cooldown_min"] == 60 and snap2["loss_cooldown_min"] == 120
    # keys absent from config -> None (never KeyError, never a fake default)
    snap3 = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0)
    assert snap3["cooldown_min"] is None and snap3["loss_cooldown_min"] is None


def test_open_config_snapshot_path_markers(ledger_file, monkeypatch):
    # Entry-PATH markers (t_42e148eb follow-on, 2026-11-23): which machinery
    # opened a trade, verifiable from the ledger instead of log archaeology.
    # Additive-only contract: no markers -> helper None -> key ABSENT ->
    # snapshot byte-identical (the exact-equality test above pins that shape).
    from hermes_trader.agents import executor as ex
    monkeypatch.setattr(ex, "read_agent_config", lambda: {})

    assert ex.open_path_markers({"coin": "X"}) is None

    an = {"primary_model": "mechanical",
          "cohort_tag": "mechanical/aligned_short_live",
          "_entry_class": "momentum"}
    markers = ex.open_path_markers(an)
    assert markers == {"model": "mechanical",
                       "cohort": "mechanical/aligned_short_live",
                       "entry_class": "momentum"}
    snap = ex.build_open_config_snapshot("down", "scalp", 1.5, 1.0,
                                         lane="aligned_short_live",
                                         path=markers)
    assert snap["lane"] == "aligned_short_live" and snap["path"] == markers

    # Seat entry: model only, no cohort -> partial dict, never empty strings
    assert ex.open_path_markers({"primary_model": "mammoth-1"}) == \
        {"model": "mammoth-1"}


def test_open_config_snapshot_seat_confidence(ledger_file, monkeypatch):
    # OPEN-row seat confidence (board t_6ebe591f): the Telegram OPENED line
    # renders the ledger row only, so the primary seat's decision confidence
    # must live in the snapshot. Only-when-set contract, same as lane/path:
    # an entry with no confidence keeps the snapshot byte-identical (pinned by
    # the exact-equality test above), and the raw seat value is written only
    # when the structural PASS->LONG override raised the gate value (a floor
    # is not the seat's opinion).
    from hermes_trader.agents import executor as ex
    monkeypatch.setattr(ex, "read_agent_config", lambda: {})

    plain = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0)
    assert "llm_confidence" not in plain
    assert "seat_confidence" not in plain

    snap = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0,
                                         llm_confidence=0.3036)
    assert snap["llm_confidence"] == 0.3036
    assert "seat_confidence" not in snap          # identical -> not re-written

    # Structural override: gate floor 0.30, seat said PASS conf 0.05.
    over = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0,
                                         llm_confidence=0.30,
                                         seat_confidence=0.05)
    assert over["llm_confidence"] == 0.30
    assert over["seat_confidence"] == 0.05

    same = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0,
                                         llm_confidence=0.30,
                                         seat_confidence=0.30)
    assert "seat_confidence" not in same

    # 4dp, matching the prompt-log parsed-confidence precision.
    round4 = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0,
                                           llm_confidence=0.123456)
    assert round4["llm_confidence"] == 0.1235


def test_open_config_snapshot_seat_confidence_malformed_never_raises(ledger_file,
                                                                   monkeypatch):
    # t_6ebe591f review round: non-finite values (inf/-inf) used to be written
    # as the non-standard JSON literals Infinity/-Infinity, and a non-castable
    # value raised inside the record_open try, silently losing the WHOLE OPEN
    # row while the trade is already on the book. Both now degrade to an absent
    # confidence key and the snapshot stays byte-identical.
    from hermes_trader.agents import executor as ex
    monkeypatch.setattr(ex, "read_agent_config", lambda: {})

    base = ex.build_open_config_snapshot("up", "scalp", 1.5, 1.0)
    bad_finite: tuple[Any, ...] = (float("nan"), float("inf"), float("-inf"))
    for bad in bad_finite:
        assert ex.build_open_config_snapshot(
            "up", "scalp", 1.5, 1.0, llm_confidence=bad) == base
        seat_bad = ex.build_open_config_snapshot(
            "up", "scalp", 1.5, 1.0, llm_confidence=0.30,
            seat_confidence=bad)
        assert seat_bad == {**base, "llm_confidence": 0.30}

    bad_malformed: tuple[Any, ...] = ("oops", {}, [0.3], object())
    for bad in bad_malformed:
        assert ex.build_open_config_snapshot(
            "up", "scalp", 1.5, 1.0, llm_confidence=bad) == base
        assert ex.build_open_config_snapshot(
            "up", "scalp", 1.5, 1.0, llm_confidence=0.30,
            seat_confidence=bad) == {**base, "llm_confidence": 0.30}

    # Castable inputs keep working (numeric strings; bool is a float subclass).
    numeric: Any = "0.5"
    assert ex.build_open_config_snapshot(
        "up", "scalp", 1.5, 1.0, llm_confidence=numeric
    )["llm_confidence"] == 0.5
    assert ex.build_open_config_snapshot(
        "up", "scalp", 1.5, 1.0, llm_confidence=True
    )["llm_confidence"] == 1.0


def test_close_row_carries_perception_id(ledger_file):
    ledger.record_close(
        coin="SOL", side="long", entry_px=101.6, exit_px=103.1,
        notional_usd=1000.0, realized_pnl_pct=4.4, realized_pnl_usd=14.0,
        spot_pct=1.48, hold_minutes=90.0, leverage=3,
        fee_usd=0.15, funding_cost_usd=0.0,
        exit_reason="take_profit", exit_type="tp",
        perception_id="SOL-1787618890403-159cfd",
    )
    (row,) = _read(ledger_file)
    assert row["event"] == "CLOSE"
    assert row["perception_id"] == "SOL-1787618890403-159cfd"


def test_perception_id_defaults_none_when_undocumented(ledger_file):
    # Pre-duelist call sites (or the duelist disabled) omit the key entirely:
    # the row must still write, with perception_id: null — never KeyError.
    ledger.record_open(
        coin="BTC", side="short", entry_px=65000.0, notional_usd=500.0,
        order_id="ORD2", leverage=1,
    )
    ledger.record_close(
        coin="BTC", side="short", entry_px=65000.0, exit_px=64800.0,
        notional_usd=500.0, realized_pnl_pct=0.6, realized_pnl_usd=3.0,
        spot_pct=0.31, hold_minutes=10.0, leverage=1,
    )
    rows = _read(ledger_file)
    assert [r["event"] for r in rows] == ["OPEN", "CLOSE"]
    assert all(r["perception_id"] is None for r in rows)


def test_join_demonstrable_end_to_end(ledger_file):
    """The point of the change: OPEN row -> duel log, no memory bridge."""
    ledger.record_open(
        coin="INJ", side="long", entry_px=0.31, notional_usd=800.0,
        order_id="ORD3", leverage=5, analysis_id="aid-3",
        perception_id="INJ-1787621234567-abc123",
    )
    # Simulated duel-log row (same shape as duel_store.record_duel writes)
    duel_row = {"coin": "INJ", "perception_id": "INJ-1787621234567-abc123",
                "primary_verdict": "LONG", "duelist_verdict": "SHORT"}
    (open_row,) = _read(ledger_file)
    assert open_row["perception_id"] == duel_row["perception_id"]


def _retry_close_args():
    return {
        "coin": "RETRY", "side": "long", "entry_px": 100.0,
        "exit_px": 101.0, "notional_usd": 500.0,
        "realized_pnl_pct": 1.0, "realized_pnl_usd": 5.0,
        "spot_pct": 1.0, "hold_minutes": 10.0, "leverage": 2,
        "size_coin": 5.0, "fill_ts_ms": 1700000000000,
        "exit_ts_ms": 1700000000001,
    }


def test_close_retry_with_same_fill_identity_dedupes(ledger_file):
    args = _retry_close_args()
    assert ledger.record_close(**args) is True
    assert ledger.record_close(**args) is True
    rows = _read(ledger_file)
    assert len(rows) == 1
    assert rows[0]["size_coin"] == 5.0
    assert rows[0]["fill_ts_ms"] == 1700000000000


def test_conflicting_close_identity_is_not_a_successful_retry(ledger_file):
    args = _retry_close_args()
    assert ledger.record_close(**args) is True
    conflicting = dict(args, realized_pnl_usd=999.0)
    assert ledger.record_close(**conflicting) is False
    assert len(_read(ledger_file)) == 1


@pytest.mark.parametrize("field,value", [
    ("size_coin", True), ("size_coin", -1),
    ("fill_ts_ms", 1.5), ("exit_ts_ms", "junk"),
    ("size_coin", "5.6"), ("fill_ts_ms", "1700000000000"),
    ("exit_ts_ms", "1700000000001"),
])
def test_close_rejects_malformed_retry_identity_fields(ledger_file, field, value):
    args = _retry_close_args()
    args[field] = value
    assert ledger.record_close(**args) is False
    assert not ledger_file.exists() or _read(ledger_file) == []


def _scale_out_args(fill_ts_ms=None):
    args = {
        "coin": "SCALE", "side": "short", "entry_px": 6.9493,
        "exit_px": 7.3084, "size_coin": 5.6, "notional_usd": 38.916,
        "realized_pnl_pct": -2.44, "realized_pnl_usd": -2.011,
        "spot_pct": -5.18, "leverage": 5, "fee_usd": 0.05,
        "hold_minutes": 1.0, "source": "tp_scale_out",
    }
    if fill_ts_ms is not None or "fill_ts_ms" in args:
        args["fill_ts_ms"] = fill_ts_ms
    return args


@pytest.mark.parametrize("fill_ts_ms", [None, 0, "1700000000000", True])
def test_actual_scale_out_requires_typed_fill_timestamp(ledger_file, fill_ts_ms):
    args = _scale_out_args(fill_ts_ms)
    assert ledger.record_scale_out(**args) is False
    assert not ledger_file.exists() or _read(ledger_file) == []


def test_estimate_scale_out_may_omit_fill_timestamp(ledger_file):
    args = _scale_out_args()
    args.pop("source")
    args["source"] = "tp_scale_out_est"
    assert ledger.record_scale_out(**args) is True
    assert len(_read(ledger_file)) == 1


def test_numeric_string_ledger_identity_is_rejected_on_read():
    row = _retry_close_args()
    row["size_coin"] = "5.6"
    with pytest.raises(ValueError):
        ledger._validate_ledger_record(row)


def test_scale_out_huge_timestamp_fails_without_row(ledger_file):
    args = _scale_out_args(10**400)
    assert ledger.record_scale_out(**args) is False
    assert not ledger_file.exists() or _read(ledger_file) == []


def test_close_huge_fill_timestamp_fails_without_row(ledger_file):
    args = _retry_close_args()
    args["fill_ts_ms"] = 10**400
    assert ledger.record_close(**args) is False
    assert not ledger_file.exists() or _read(ledger_file) == []