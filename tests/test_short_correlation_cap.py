"""t_145c382f (CA-18): the majors correlation cap was LONGS-ONLY.

`correlation_cap` used to open with `if ctx.trade_side != "long": return
{"pass": True}`, so the "majors are one macro trade" cap never bound shorts.
The book repeatedly held 7-10 major-coin SHORTS at once — one leveraged
position that gets squeezed together (2026-11-29 13:09 nine shorts -30.34;
2026-11-25 17:23 seven shorts -28.41; 2026-11-21 06:48 four shorts -14.12).
Offline counterfactual over the 631 replayable trades: a cap of 3 concurrent
major shorts would have blocked 26 trades that lost $20.54; a cap of 2, 43
trades that lost $22.94.

SHIPPED POSTURE = SHADOW (house doctrine): `max_crypto_short_correlated` armed
with `max_crypto_short_correlated_shadow` absent/true logs a would-block cohort
(`[gate][SHORT-CORRELATION][SHADOW]`) before anything binds; only an explicit
`false` blocks. Key ABSENT = inert (the code deploy is a byte-identical no-op).

Pins: the 2026-09-04 scoping carry (a NON-MAJOR short candidate is never
capped by a full majors book — the bug that cost hours of trend entry), side
isolation (longs never count toward the short cap and vice versa), absent-key
byte-identity, shadow vs live arms, cap<=0 fail-CLOSED before any other arm,
malformed knob polarity per posture, bool refusal, the long side's
parse-safety (malformed value no longer raises out of `eval_all_gates`),
`eval_all_gates` registration, the executor accrual line driven end-to-end
through `maybe_execute`, and the shipped config posture.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402

from hermes_trader.agents.risk_gates import (  # noqa: E402
    GateContext,
    correlation_cap,
    eval_all_gates,
)

REPO = Path(__file__).resolve().parent.parent

_THREE_MAJOR_SHORTS = [
    {"coin": "ETH", "side": "short"},
    {"coin": "SOL", "side": "short"},
    {"coin": "ADA", "side": "short"},
]
_TWO_MAJOR_LONGS = [
    {"coin": "UNI", "side": "long"},
    {"coin": "ADA", "side": "long"},
]

# Everything else neutralised, same shape as the other gate suites.
_BASE_CFG: Dict[str, Any] = {
    "min_ai_confidence": 0.5, "max_concurrent": 5,
    "max_trade_notional_usd": 300, "min_market_volume_usd": 1_000_000,
    "coin_allowlist": [], "coin_blocklist": [], "cooldown_min": 0,
    "max_crypto_long_correlated": 2, "max_total_notional_pct": 1.0,
    "counter_regime_min_conf": 0.0, "block_counter_trend_bypass": False,
}


def _ctx(coin: str = "BTC", trade_side: str = "short",
         current_positions=None, confidence: float = 0.75,
         composite: float = 40.0) -> GateContext:
    return GateContext(
        confidence=confidence,
        current_positions=list(current_positions or []),
        trade_notional_usd=50.0,
        daily_pnl=0.0,
        market_volume_24h_usd=1_000_000_000.0,
        coin=coin,
        trade_side=trade_side,
        has_binary_news_risk=False,
        equity=1000.0,
        total_open_notional=0.0,
        composite_score=composite,
    )


# ── (a) absent key = inert, byte-identical to the longs-only posture ─────────
def test_absent_short_key_is_inert_and_byte_identical():
    res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2)
    assert res == {"pass": True}, res  # no marker, no reason, nothing to grep


# ── (a2) HELPER-DEFAULT half of the absent arm (audit round-2 P3): the pins
#        above assert `== {"pass": True}`, which is why mutating the SIGNATURE
#        default `max_crypto_short_correlated=_CFG_ABSENT` → `None` survived all
#        47 pins: under the shadow posture "absent" reading as "malformed" is
#        still structurally inert, only the WARNING gives it away — and with
#        the sibling `shadow` false that same mutation arms fail-CLOSED cap 0. ─
def test_helper_default_absent_cap_warns_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2)
    assert res == {"pass": True}
    bad = [r.getMessage() for r in caplog.records
           if "max_crypto_short_correlated" in r.getMessage()]
    assert not bad, bad  # absent must be silent, not the malformed arm's warning


def test_helper_default_absent_cap_stays_inert_even_when_shadow_off():
    res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2,
                          short_shadow=False)
    assert res == {"pass": True}, res


# ── (b) the 2026-09-04 scoping carry: only MAJOR candidates are capped ───────
def test_non_major_short_candidate_never_capped():
    for coin in ("ZEC", "LIT", "CASHCAT", "AZTEC", "ENA", "WLD"):
        res = correlation_cap(_ctx(coin=coin, current_positions=list(_THREE_MAJOR_SHORTS)),
                              2, max_crypto_short_correlated=3)
        assert res == {"pass": True}, f"{coin} must not be capped by the majors book: {res}"


def test_major_short_below_cap_is_clean():
    res = correlation_cap(_ctx(current_positions=_THREE_MAJOR_SHORTS[:2]), 2,
                          max_crypto_short_correlated=3)
    assert res == {"pass": True}, res


# ── (c) SHADOW arm (the shipped posture): marker, never a block ──────────────
def test_major_short_shadow_trips_at_cap():
    res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2,
                          max_crypto_short_correlated=3)
    assert res["pass"] is True, res
    assert res["shadow_would_block"] is True
    assert res["reason"] == "crypto short correlation cap reached (3/3)"
    # join vars: the accrual query must not have to re-run the gate
    assert res["cap"] == 3 and res["held"] == 3


def test_shadow_default_is_on_when_sibling_key_omitted():
    # `short_shadow` defaults True, and `eval_all_gates` passes it from
    # `_as_shadow(...)`, which treats an absent sibling as shadow.
    res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2,
                          max_crypto_short_correlated=3, short_shadow=True)
    assert res.get("shadow_would_block") is True and res["pass"] is True


# ── (d) LIVE arm: the only posture that blocks ───────────────────────────────
def test_live_posture_blocks_the_major_short():
    res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2,
                          max_crypto_short_correlated=3, short_shadow=False)
    assert res["pass"] is False
    assert res["reason"] == "crypto short correlation cap reached (3/3)"
    assert "shadow_would_block" not in res


def test_cap_zero_fails_closed_in_both_postures():
    # A cap is a restrictive knob: 0 can never read as "unlimited", and the
    # fail-closed arm must be reached before any other branch (t_38fa6d3a LE2).
    shadow = correlation_cap(_ctx(), 2, max_crypto_short_correlated=0)
    assert shadow["pass"] is True and shadow["shadow_would_block"] is True
    assert shadow["reason"] == "crypto short correlation cap reached (0/0)"
    live = correlation_cap(_ctx(), 2, max_crypto_short_correlated=0, short_shadow=False)
    assert live["pass"] is False


# ── (e) malformed knob: INERT in shadow, FAIL CLOSED in live ─────────────────
@pytest.mark.parametrize("bad", ["three", None, "NaN", "Infinity", "1e999", {}, []])
def test_malformed_cap_is_inert_in_shadow_with_warning(bad, caplog):
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2,
                              max_crypto_short_correlated=bad)
    assert res == {"pass": True}, res  # never fire an accrual off a garbage read
    assert "max_crypto_short_correlated" in caplog.text


@pytest.mark.parametrize("bad", ["three", None, "NaN", "Infinity", True, False])
def test_malformed_cap_fails_closed_when_live(bad, caplog):
    # Armed-and-live + unusable value must never LOOSEN: refuse the majors.
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2,
                              max_crypto_short_correlated=bad, short_shadow=False)
    assert res["pass"] is False, res
    assert res["reason"] == "crypto short correlation cap reached (3/0)"


def test_bool_cap_is_refused_not_coerced(caplog):
    # `false` reads "off" to a human and `0.0` to float(); a 0 cap is
    # fail-closed, so coercion would block every major short.
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        res = correlation_cap(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), 2,
                              max_crypto_short_correlated=False)
    assert res == {"pass": True}
    assert "max_crypto_short_correlated" in caplog.text


# ── (f) side isolation ───────────────────────────────────────────────────────
def test_longs_do_not_count_toward_the_short_cap():
    res = correlation_cap(_ctx(trade_side="short", current_positions=_TWO_MAJOR_LONGS * 3),
                          2, max_crypto_short_correlated=3)
    assert res == {"pass": True}, res


def test_shorts_do_not_count_toward_the_long_cap():
    res = correlation_cap(_ctx(trade_side="long", coin="DOGE",
                               current_positions=list(_THREE_MAJOR_SHORTS)),
                          2, max_crypto_short_correlated=3)
    assert res == {"pass": True}, res


# ── (g) long side stays byte-identical (shape + string) ──────────────────────
def test_long_side_shape_and_reason_unchanged():
    res = correlation_cap(_ctx(trade_side="long", coin="DOGE",
                               current_positions=list(_TWO_MAJOR_LONGS)), 2)
    assert res == {"pass": False,
                   "reason": "crypto long correlation cap reached (2/2)"}, res


@pytest.mark.parametrize("bad", ["Infinity", "NaN", "1e999", "two", None, False, True])
def test_malformed_long_cap_uses_the_documented_default_and_never_raises(bad, caplog):
    # The old call site did `int(_cfg(...))`, which RAISED past eval_all_gates
    # (no per-gate try there) — ValueError for quoted forms, OverflowError for
    # the JSON-number/float form. Measured landing (audit F2): the lane path's
    # per-spec try drops that ONE candidate and the HTTP path 500s; it does not
    # stall the whole scan cycle.
    # Deliberate arm choice (audit F3): a malformed long value falls back to the
    # DOCUMENTED default 2 rather than failing closed. That LOOSENS against the
    # old coercion of `true`->1 / `false`->0 at an unreachable malformed state,
    # in exchange for never raising and never silently zeroing the long book.
    cfg = dict(_BASE_CFG, max_crypto_long_correlated=bad)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        out = eval_all_gates(_ctx(trade_side="long", coin="DOGE",
                                  current_positions=list(_TWO_MAJOR_LONGS)), cfg)
    res = out["results"]["correlation"]
    assert res["pass"] is False and res["reason"] == "crypto long correlation cap reached (2/2)"
    assert "max_crypto_long_correlated" in caplog.text


# ── (h) registered in the classic pipeline, inert without the key ────────────
def test_eval_all_gates_short_marker_and_no_block():
    cfg = dict(_BASE_CFG, max_crypto_short_correlated=3)
    out = eval_all_gates(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), cfg)
    res = out["results"]["correlation"]
    assert res["pass"] is True and res["shadow_would_block"] is True
    assert not any("correlation cap" in r for r in out["block_reasons"]), out["block_reasons"]


def test_eval_all_gates_live_short_blocks():
    cfg = dict(_BASE_CFG, max_crypto_short_correlated=3,
               max_crypto_short_correlated_shadow=False)
    out = eval_all_gates(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), cfg)
    assert out["results"]["correlation"]["pass"] is False
    assert "crypto short correlation cap reached (3/3)" in out["block_reasons"]
    assert out["blocked"] is True


def test_eval_all_gates_without_the_key_is_clean():
    out = eval_all_gates(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), _BASE_CFG)
    assert out["results"]["correlation"] == {"pass": True}
    assert not any("correlation cap" in r for r in out["block_reasons"])


# ── (h2) CALL-SITE sentinel pins (audit F1). The absent-key arm is otherwise
#        pinned only at the helper, so swapping the call site's `_CFG_ABSENT`
#        default for `None` — i.e. letting "absent" read as "present but
#        malformed" — leaves every helper pin GREEN while changing behaviour:
#        a WARNING per short decision, and with the shadow sibling false a
#        fail-CLOSED cap 0 that blocks EVERY major short with no cap ever
#        configured. These two pins are what make that mutation red. ──────────
def test_eval_all_gates_absent_cap_warns_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.risk_gates"):
        out = eval_all_gates(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)),
                             dict(_BASE_CFG))  # no short key at all
    assert out["results"]["correlation"] == {"pass": True}
    bad = [r.getMessage() for r in caplog.records
           if "max_crypto_short_correlated" in r.getMessage()]
    assert not bad, bad


def test_eval_all_gates_sibling_false_without_cap_stays_inert():
    # The dangerous half of F1: shadow:false and NO cap must NOT arm cap 0.
    cfg = dict(_BASE_CFG, max_crypto_short_correlated_shadow=False)
    out = eval_all_gates(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), cfg)
    assert out["results"]["correlation"] == {"pass": True}, out["results"]["correlation"]
    assert out["blocked"] is False
    assert not any("correlation cap" in r for r in out["block_reasons"]), out["block_reasons"]


def test_eval_all_gates_string_false_sibling_arms_live():
    # Hot-edited configs carry both shapes; `_as_shadow` accepts "false".
    cfg = dict(_BASE_CFG, max_crypto_short_correlated=3,
               max_crypto_short_correlated_shadow="false")
    out = eval_all_gates(_ctx(current_positions=list(_THREE_MAJOR_SHORTS)), cfg)
    assert out["results"]["correlation"]["pass"] is False


# ── (i) wiring pins by AST/source (a helper-only suite survives a dropped
#        call site, which is exactly how this card's symptom was born) ────────
def test_correlation_cap_registered_in_eval_all_gates_once():
    import ast
    src = (REPO / "hermes_trader" / "agents" / "risk_gates.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "eval_all_gates")
    call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "correlation_cap")
    kw = {k.arg for k in call.keywords}
    assert {"max_crypto_short_correlated", "short_shadow"} <= kw, kw
    # def + exactly ONE call site — a second surface would double-accrue.
    assert src.count("correlation_cap(") == 2


def test_executor_accrual_line_wired():
    src = (REPO / "hermes_trader" / "agents" / "executor.py").read_text()
    assert 'gate_output["results"].get("correlation")' in src
    assert "[gate][SHORT-CORRELATION][SHADOW] WOULD HAVE BLOCKED" in src
    assert src.count("[gate][SHORT-CORRELATION][SHADOW] WOULD HAVE BLOCKED") == 1


# ── (j) end-to-end through maybe_execute: the accrual line the offline
#        counterfactual greps, and the fact that shadow must NOT trade-block ──
def _hl_short(coin: str) -> Dict[str, Any]:
    return {"position": {"coin": coin, "szi": "-1.0"}}


def test_maybe_execute_accrues_the_short_correlation_line(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    ex, _captured, _ = _exec_baseline(
        monkeypatch,
        cfg_overrides={"max_crypto_short_correlated": 3},
        state_overrides={"asset_positions": [_hl_short(c) for c in ("ETH", "SOL", "ADA")]},
    )
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda c: 5e7)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        res = ex.maybe_execute(_analysis(coin="BTC", verdict="SHORT", side="short"))
    assert res["executed"] is True, res  # shadow: accrues, never blocks
    msgs = [r.getMessage() for r in caplog.records]
    accruals = [m for m in msgs if "[gate][SHORT-CORRELATION][SHADOW]" in m]
    # Exactly ONE accrual line per decision (audit F5): a second surface — the
    # capital_rotation retry re-enters maybe_execute — would double-count the
    # cohort and price the promotion decision wrong.
    assert len(accruals) == 1, accruals
    assert "WOULD HAVE BLOCKED BTC SHORT" in accruals[0], accruals
    assert "crypto short correlation cap reached (3/3)" in accruals[0], accruals


def test_maybe_execute_is_silent_below_the_short_cap(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    ex, _captured, _ = _exec_baseline(
        monkeypatch,
        cfg_overrides={"max_crypto_short_correlated": 3},
        state_overrides={"asset_positions": [_hl_short(c) for c in ("ETH", "SOL")]},
    )
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda c: 5e7)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        res = ex.maybe_execute(_analysis(coin="BTC", verdict="SHORT", side="short"))
    assert res["executed"] is True, res
    assert not any("SHORT-CORRELATION" in r.getMessage() for r in caplog.records), caplog.text


def test_maybe_execute_live_posture_blocks_the_short(monkeypatch, caplog):
    from test_cleanup import _analysis, _exec_baseline

    ex, captured, _ = _exec_baseline(
        monkeypatch,
        cfg_overrides={"max_crypto_short_correlated": 3,
                       "max_crypto_short_correlated_shadow": False},
        state_overrides={"asset_positions": [_hl_short(c) for c in ("ETH", "SOL", "ADA")]},
    )
    monkeypatch.setattr(ex, "_get_market_volume_24h", lambda c: 5e7)
    with caplog.at_level(logging.WARNING, logger="hermes_trader.agents.executor"):
        res = ex.maybe_execute(_analysis(coin="BTC", verdict="SHORT", side="short"))
    assert res["executed"] is False, res
    assert "crypto short correlation cap reached (3/3)" in (res.get("blocked_by") or []), res
    assert not captured, captured
    # Live blocks carry the reason in the block list, never the shadow line.
    assert not any("SHORT-CORRELATION" in r.getMessage() for r in caplog.records)


# ── (k) shipped config posture: accrual, not blocking ────────────────────────
def test_live_config_ships_the_short_cap_in_shadow_mode():
    # The live repo-root config is deploy-only (gitignored), so an absent file
    # (a bare CI checkout) skips; when the key IS deployed its posture must be
    # shadow — an unreviewed flip to live goes red here.
    p = REPO / ".agent-config.json"
    if not p.exists():
        pytest.skip("live .agent-config.json not deployed in this checkout")
    cfg = json.loads(p.read_text())
    if cfg.get("max_crypto_short_correlated") is None:
        pytest.skip("key not deployed yet (code deploy is inert without it)")
    assert cfg.get("max_crypto_short_correlated_shadow", True) is not False, cfg
