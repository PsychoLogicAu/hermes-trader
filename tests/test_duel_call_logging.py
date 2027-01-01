"""Every duelist CALL leaves a duel-log record — answered OR failed (t_ea2c5fea).

The card: "make every duelist call observable for later analysis" with the
required fields model / verdict / confidence / side / BRACKET / latency / scan
identifier / success-or-failure, on both the normal and the error path.

The answered path already carried all of them. What was missing was the ERROR
path: `call_duelist_with_fallback` swallows every fault and returns empty text,
and `_duelist_verdict` then wrote NOTHING. Measured 2026-11-07 on the live log
(/app/duel-logs/hermes-trader-duel.jsonl, 126,331 rows): the last row was
2026-11-06T19:04Z and the named seat had been ConnectError since — ~18 h of
scans, zero rows. In that corpus "the voice was asked and could not answer" is
literally indistinguishable from "no call happened", so the per-seat ceiling
fitted on the accrued rows has an invisible denominator.

These tests pin the two halves of the fix:
  * a failed call writes a compact row with the attribution + reason, and still
    returns None so NO decision surface ever sees it as an observation
    (duelist_at_entry, the session-log duel event, the B.10 close accrual,
    duel_store.resolve, the veto gate — all unchanged);
  * the report reads answered rows and failed rows as different populations.
No network: every LLM touch point is monkeypatched, as in test_duel_store.py.
"""

import json
import time

import pytest

from hermes_trader.agents import duel_store as ds
from hermes_trader.agents import research
from hermes_trader.models.types import Candle


# ── helpers (mirroring tests/test_duel_store.py's fixtures) ────────────────

def _candles(n: int = 40) -> list:
    base = 100.0
    return [
        Candle(t=1_700_000_000_000 + i * 3_600_000, o=base, h=base + 1,
               l=base - 1, c=base + (i % 5) * 0.2, v=1000)
        for i in range(n)
    ]


@pytest.fixture(autouse=True)
def _isolated_duel_file(tmp_path, monkeypatch):
    p = tmp_path / "duel.jsonl"
    monkeypatch.setenv("HERMES_DUEL_FILE", str(p))
    yield p


@pytest.fixture
def _duelist_on(monkeypatch):
    """Named seat on a fake endpoint, no seat-backup configured."""
    monkeypatch.setenv("LLM_DUEL_MODEL", "duel-model")
    monkeypatch.setenv("LLM_DUEL_BASE_URL", "http://duel.test/v1")
    monkeypatch.setenv("LLM_DUEL_API_KEY", "dk")
    monkeypatch.delenv("LLM_DUEL_FALLBACK_MODEL", raising=False)


@pytest.fixture
def _session_log(tmp_path, monkeypatch):
    import hermes_trader.session_log as sl
    p = tmp_path / "session.jsonl"
    monkeypatch.setattr(sl, "SESSION_LOG_FILE", str(p))
    return p


def _read_events(p):
    if not p.exists():
        return []
    return [json.loads(ln) for ln in open(p).read().splitlines() if ln.strip()]


def _fail_meta(**over):
    """seat_meta as call_duelist_with_fallback returns it when NOTHING answered."""
    meta = {"seat": None, "answered_by": None, "primary_model": "duel-model",
            "fallback_model": None, "primary_fail": "exception:ConnectError",
            "fallback_fail": None, "breaker_open": False}
    meta.update(over)
    return meta


def _patch_primary(monkeypatch, primary_text: str = 'PASS\n{"verdict":"PASS","confidence":0.9}'):
    """Everything research() touches except the duelist leg."""
    monkeypatch.setattr(research, "fetch_hl_candles", lambda coin, tf, n: _candles())
    monkeypatch.setattr(research, "resolve_user_address", lambda: None)
    monkeypatch.setattr(research, "_fetch_funding_rate", lambda coin: "N/A")
    monkeypatch.setattr(research, "_fetch_news", lambda coin: "no news")
    monkeypatch.setattr(research, "_build_user_message", lambda *a, **k: "USER-PROMPT")
    monkeypatch.setattr(research, "build_system_prompt", lambda *a, **k: "SYS")
    monkeypatch.setattr(research, "_call_ai", lambda sp, um, **kw: (primary_text, None))


def _perception(pid: str = "pid-fail", coin: str = "SOL") -> dict:
    return {"id": pid, "coin": coin, "type": "perp", "mid": 200.0,
            "composite_score": 35.0, "triggers": []}


# ── the answered path: every required field on one row ─────────────────────





# ── the error path: the row the corpus was missing ─────────────────────────











# ── the corpus readers must not confuse the two populations ────────────────

def test_resolve_ignores_failed_rows_but_not_legacy_ones(_isolated_duel_file):
    """`resolve` promises "the duelist row for a perception", i.e. its verdict.
    A failed-call row is not one, so entry-context/backfill callers keep the
    exact semantics they had before failure rows existed. Rows written before
    this change carry no `duelist_ok` key and still resolve."""
    ds.record_duel({"coin": "BTC", "perception_id": "pid-a", "duelist_model": "m",
                    "duelist_verdict": "SHORT", "duelist_confidence": 0.6})
    ds.record_duel({"coin": "BTC", "perception_id": "pid-a", "duelist_ok": False,
                    "duelist_fail": "timeout", "duelist_verdict": None})
    found = ds.resolve("BTC", "pid-a")
    assert found is not None and found["duelist_verdict"] == "SHORT"

    ds.record_duel({"coin": "ETH", "perception_id": "pid-b", "duelist_ok": False,
                    "duelist_fail": "timeout", "duelist_verdict": None})
    assert ds.resolve("ETH", "pid-b") is None
    assert ds.answered({"coin": "BTC"}) is True   # legacy default = answered
    assert ds.answered({"duelist_ok": False}) is False


def test_aggregate_scores_answers_and_counts_failures_separately(monkeypatch,
                                                                 _isolated_duel_file):
    """The A/B report's agreement rate, P&L join and latency stats are about
    ANSWERED calls. A failed row must not: (a) backfill a close's verdict,
    (b) count as a split, or (c) drag the latency table with a 120 s timeout.
    It does show up as a counted failure with its reason."""
    monkeypatch.setenv("LLM_DUEL_MODEL", "duel-model")
    ds.record_duel({"coin": "BTC", "perception_id": "pid-1", "mode": "LIVE",
                    "primary_model": "A", "duelist_model": "B",
                    "primary_verdict": "LONG", "primary_confidence": 0.8,
                    "duelist_verdict": "LONG", "duelist_confidence": 0.6,
                    "duelist_side": "long", "primary_ms": 100, "duelist_ms": 200})
    ds.record_duel({"coin": "ETH", "perception_id": "pid-2", "mode": "LIVE",
                    "primary_model": "A", "duelist_model": "B",
                    "primary_verdict": "LONG", "primary_confidence": 0.8,
                    "duelist_verdict": "SHORT", "duelist_confidence": 0.6,
                    "duelist_side": "short", "primary_ms": 200, "duelist_ms": 300})
    ds.record_duel({"coin": "SOL", "perception_id": "pid-3", "mode": "LIVE",
                    "primary_model": "A", "duelist_model": None,
                    "duelist_ok": False, "duelist_fail": "timeout",
                    "duelist_verdict": None, "duelist_confidence": None,
                    "duelist_side": None, "primary_ms": 150, "duelist_ms": 120_000})

    # a close whose perception matches ONLY the failed row: the backfill must
    # find nothing, so the close stays "no duelist verdict" instead of being
    # scored on a call that never answered. The outcome store is STUBBED rather
    # than written to — the conftest state dir is process-wide, so a
    # record_close() here would leak into the next module's aggregate test.
    from hermes_trader.agents.memory import memory
    monkeypatch.setattr(memory, "load", lambda *a, **k: None)
    monkeypatch.setattr(memory, "get_closes", lambda *a, **k: [{
        "coin": "SOL", "side": "long", "notional_usd": 100.0,
        "realized_pnl_pct": -3.0, "realized_pnl_usd": -3.0,
        "duelist_at_entry": None, "perception_id": "pid-3"}])

    r = ds.aggregate()
    assert r["duel_calls"] == 2 and r["answered_calls"] == 2
    assert r["failed_calls"] == 1
    assert r["call_success_rate"] == round(2 / 3, 3)
    assert r["duel_failure_mix"] == {"timeout": 1}
    assert r["agreement"] == {"agree": 1, "split": 1, "rate": 0.5}
    assert r["duelist_verdicts"] == {"LONG": 1, "SHORT": 1}
    # the 120 s timeout is NOT in the latency stats (n=2, max 300)
    assert r["latency"]["duelist"]["n"] == 2
    assert r["latency"]["duelist"]["max_ms"] == 300.0
    assert r["closes_with_duelist"] == 0
