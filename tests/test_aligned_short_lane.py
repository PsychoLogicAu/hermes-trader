"""Tests for the lane shadow accrual (board t_2e23804b + SPEC ADDENDUM).

Two halves:
  1. perception._aligned_short_probe — the per-scan candidate probe, BOTH
     sides of the lane family:
       aligned_short: dn-momentum net (6h close-to-close <= -mom_pct,
         momentum-shadow semantics — NOT the Theil-Sen fired flag),
         composite >= comp_bar, ema8(4h) < ema21(4h) alignment.
       early_long (tag variant, gated by early_long_enabled, code default
         OFF): up arm evaluated + net >= +mom_pct + comp bar; promising
         cells TAGGED in variant (momhi_1dF / struct_1dT / aligned), rows
         matching none accrue as other_upfired — tagged, NOT filtered.
     Candidates ride a thread-safe side channel
     (take_aligned_short_lane_candidates drains it), never the
     surfacing/research path.
  2. risk_gates.aligned_short_lane_emit — the WOULD ADMIT line: live-state
     mirror (slots incl. this-cycle admits, no open position, per-coin
     re-entry cooldown), fields coin/ts/mid/comp/mom6h_net/ema4h/btc_tape/
     conf-if-asked + addendum fields lane/variant/ema4h_dist(+bucket)/
     ema1d/struct_flags/btc_tape_drift/anti/lane_priority(mode#rank).
     lane_priority orders the cycle walk (short_first default | long_first
     | composite) — tested explicitly, incl. the slot-contention case.
     Shadow-only: the function logs, it cannot admit.
  3. risk_gates.aligned_short_lane_live_admit + build_aligned_short_lane_analysis
     — the LIVE promotion experiment (owner call 2026-10-30, 5 lane slots):
     the named cell only, dedicated lane slots ON TOP of the shared pool,
     fail-closed on tape gap / unreadable occupancy, and the
     runner_entry_gate.cohort_admissions key that is the kill switch for the
     conf-0.0 mechanical entry at BOTH conf floors. Plus the ledger side:
     config_snapshot.lane on the OPEN row and count_open_with_lane().

All candle fetches and the BTC tape read are monkeypatched — no network.
"""
from __future__ import annotations

import json
import math
import sys
import time
from typing import Optional
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402

from hermes_trader.agents import perception, risk_gates  # noqa: E402
from hermes_trader.models.types import Candle  # noqa: E402

LINE_RE = (
    r"^\[aligned-short-lane\]\[SHADOW\] WOULD ADMIT (\S+) (SHORT|LONG) "
    r"ts=(\d+) mid=(\S+) comp=(\S+) mom6h_net=([+-]\d+\.\d)% "
    r"ema4h=(\d+/\d+) (\S+)([<>])(\S+) btc_tape=(\S+) "
    r"conf=(\S+) slots=(\d+)/(\d+) "
    r"lane=(\S+) variant=(\S+) ema4h_dist=([+-]\d+\.\d+)% "
    r"ema4h_dist_bucket=(deep|nearx) ema1d=(\S+) struct_flags=(\S+) "
    r"btc_tape_drift=(\S+) anti=(\S+) lane_priority=(\S+) "
)


def _closes_candles(closes, t0=0, step=300_000):
    return [Candle(t=t0 + i * step, o=c, h=c, l=c, c=c, v=1.0)
            for i, c in enumerate(closes)]


def _dn_hit(move=-5.0, reason=None):
    fired = move <= -3.0
    r = reason or (f"{move:.1f}% over 72 bars (downtrend)" if fired else "flat")
    return {"name": "downtrendMomentum", "score": 5.0 if fired else 0,
            "reason": r, "fired": fired}


def _up_hit(move=5.0, reason=None):
    fired = move >= 3.0
    r = reason or (f"{move:.1f}% over 72 bars (uptrend)" if fired else "flat")
    return {"name": "uptrendMomentum", "score": 5.0 if fired else 0,
            "reason": r, "fired": fired}


def _struct_hit(name, fired=True):
    return {"name": name, "score": 1.0 if fired else 0,
            "reason": "structure", "fired": fired}


def _scan_config(**over):
    cfg = {
        "scan": {"candleInterval": "5m", "candleCount": 100, "cacheTtlMs": 0,
                 "cacheTtlMs1h": 0},
        "thresholds": {"trendMomentumLookback": 72, "trendMomentumPct": 3.0,
                       "sigmaThreshold": 3.0, "breakoutLookback": 48,
                       "bbLength": 20, "bbStdDev": 2.0, "adxPeriod": 14,
                       "momentumLookback": 6, "momentumPct": 3.0},
        "runner_entry_gate": {"min_composite": 30.0},
        "weights": {},
    }
    cfg.update(over)
    return cfg


# ── probe: entry-candidate conditions (aligned_short side) ──────────────────

class TestProbe:
    LANE = {"enabled": True}

    def _c5(self, net_pct=-5.0, n=100):
        # flat 100s, last close moved by net_pct vs close 72 bars back
        closes = [100.0] * n
        closes[-1] = 100.0 * (1 + net_pct / 100)
        return _closes_candles(closes)

    def _patch4h(self, monkeypatch, closes4h):
        monkeypatch.setattr(
            perception, "_fetch_candles_sync",
            lambda coin, interval, count, ttl: _closes_candles(closes4h, step=14_400_000))

    def test_happy_path_fields(self, monkeypatch):
        self._patch4h(monkeypatch, [200.0 - i for i in range(40)])  # falling -> ema8<ema21
        probe = perception._aligned_short_probe(
            "TESTC", self._c5(-5.0), 97.5, 35.0, [_dn_hit(-5.0)], self.LANE, _scan_config())
        assert probe is not None
        assert probe["coin"] == "TESTC"
        assert probe["lane"] == "aligned_short"
        assert probe["side"] == "short"
        assert probe["variant"] == ["aligned_dn4h"]
        assert probe["ema4h_bucket"] == "deep"
        assert probe["ema4h_dist_pct"] < -0.7
        assert probe["mom6h_net"] == pytest.approx(-5.0, abs=0.01)
        assert probe["comp"] == 35.0
        assert probe["ema4h_pair"] == "8/21"
        assert probe["ema4h_fast"] < probe["ema4h_slow"]
        assert probe["ts"] > 0

    def test_net_too_shallow_rejected(self, monkeypatch):
        self._patch4h(monkeypatch, [200.0 - i for i in range(40)])
        assert perception._aligned_short_probe(
            "TESTC", self._c5(-2.0), 98.0, 35.0, [_dn_hit(-2.0)],
            self.LANE, _scan_config()) is None

    def test_composite_below_bar_rejected(self, monkeypatch):
        self._patch4h(monkeypatch, [200.0 - i for i in range(40)])
        assert perception._aligned_short_probe(
            "TESTC", self._c5(-5.0), 97.5, 29.9, [_dn_hit(-5.0)],
            self.LANE, _scan_config()) is None
        # lane comp_bar override accepts it
        p = perception._aligned_short_probe(
            "TESTC", self._c5(-5.0), 97.5, 29.9, [_dn_hit(-5.0)],
            {**self.LANE, "comp_bar": 20.0}, _scan_config())
        assert p is not None

    def test_ema_misalignment_rejected(self, monkeypatch):
        self._patch4h(monkeypatch, [100.0 + i for i in range(40)])  # rising -> ema8>ema21
        assert perception._aligned_short_probe(
            "TESTC", self._c5(-5.0), 97.5, 35.0, [_dn_hit(-5.0)],
            self.LANE, _scan_config()) is None

    def test_4h_data_gap_no_opinion(self, monkeypatch):
        monkeypatch.setattr(perception, "_fetch_candles_sync",
                            lambda *a, **k: None)
        assert perception._aligned_short_probe(
            "TESTC", self._c5(-5.0), 97.5, 35.0, [_dn_hit(-5.0)],
            self.LANE, _scan_config()) is None

    def test_dn_arm_insufficient_history_rejected(self, monkeypatch):
        self._patch4h(monkeypatch, [200.0 - i for i in range(40)])
        assert perception._aligned_short_probe(
            "TESTC", self._c5(-5.0), 97.5, 35.0,
            [_dn_hit(-5.0, reason="insufficient_history")],
            self.LANE, _scan_config()) is None

    def test_5m_history_too_short_rejected(self, monkeypatch):
        self._patch4h(monkeypatch, [200.0 - i for i in range(40)])
        assert perception._aligned_short_probe(
            "TESTC", self._c5(-5.0, n=40), 97.5, 35.0, [_dn_hit(-5.0)],
            self.LANE, _scan_config()) is None

    def test_nearx_bucket_is_attribute_not_block(self, monkeypatch):
        # nearx_band widened -> a still-aligned short lands in the nearx
        # bucket but is NOT rejected (anti-rule recorded, never blocks v1)
        self._patch4h(monkeypatch, [200.0 - i for i in range(40)])
        p = perception._aligned_short_probe(
            "TESTC", self._c5(-5.0), 97.5, 35.0, [_dn_hit(-5.0)],
            {**self.LANE, "nearx_band_pct": 50.0}, _scan_config())
        assert p is not None and p["ema4h_bucket"] == "nearx"


# ── probe: EARLY-LONG tag variant (SPEC ADDENDUM 2026-10-22) ───────────────

class TestEarlyLongProbe:
    LANE = {"enabled": True, "early_long_enabled": True}

    def _c5(self, net_pct=5.0, n=100):
        closes = [100.0] * n
        closes[-1] = 100.0 * (1 + net_pct / 100)
        return _closes_candles(closes)

    def _patch_tf(self, monkeypatch, closes4h, closes1d):
        def fake(coin, interval, count, ttl):
            if interval == "4h":
                return _closes_candles(closes4h, step=14_400_000)
            if interval == "1d":
                return _closes_candles(closes1d, step=86_400_000)
            return None
        monkeypatch.setattr(perception, "_fetch_candles_sync", fake)

    def test_momhi_1dF_tagged(self, monkeypatch):
        self._patch_tf(monkeypatch,
                       [100.0 - i for i in range(40)],   # 4h falling
                       [200.0 - i for i in range(40)])   # 1d falling (1dF)
        p = perception._aligned_short_probe(
            "TESTC", self._c5(+7.0), 107.0, 35.0, [_up_hit(7.0)],
            self.LANE, _scan_config())
        assert p is not None
        assert p["lane"] == "early_long" and p["side"] == "long"
        assert "momhi_1dF" in p["variant"]
        assert p["ema1d_fast"] < p["ema1d_slow"]
        assert p["ema4h_bucket"] == "deep"
        assert p["struct_flags"] == []

    def test_mom_lo_not_tagged_as_momhi(self, monkeypatch):
        # net +4% (< mom_hi 6) on 1dF: not the momhi cell — accrues tagged
        # other_upfired, still logged (tagged not filtered).
        self._patch_tf(monkeypatch,
                       [100.0 - i for i in range(40)],
                       [200.0 - i for i in range(40)])
        p = perception._aligned_short_probe(
            "TESTC", self._c5(+4.0), 104.0, 35.0, [_up_hit(4.0)],
            self.LANE, _scan_config())
        assert p is not None and p["variant"] == ["other_upfired"]

    def test_struct_1dT_tagged(self, monkeypatch):
        self._patch_tf(monkeypatch,
                       [100.0 - i for i in range(40)],   # 4h falling
                       [100.0 + i for i in range(40)])   # 1d rising (1dT)
        p = perception._aligned_short_probe(
            "TESTC", self._c5(+4.0), 104.0, 35.0,
            [_up_hit(4.0), _struct_hit("trendFlip1h"),
             _struct_hit("higherLows1h", fired=False)],
            self.LANE, _scan_config())
        assert p is not None and "struct_1dT" in p["variant"]
        assert p["struct_flags"] == ["trendFlip1h"]

    def test_aligned_tag_recorded_not_filtered(self, monkeypatch):
        # fully aligned long (4hT+1dT), NO struct: variant=[aligned]; the
        # tapeup_only anti-check happens at EMIT time — probe still logs it.
        self._patch_tf(monkeypatch,
                       [100.0 + i for i in range(40)],
                       [100.0 + i for i in range(40)])
        p = perception._aligned_short_probe(
            "TESTC", self._c5(+4.0), 104.0, 35.0, [_up_hit(4.0)],
            self.LANE, _scan_config())
        assert p is not None and p["variant"] == ["aligned"]
        assert p["struct_flags"] == []

    def test_struct_and_not_aligned_4h_tags_struct_only(self, monkeypatch):
        self._patch_tf(monkeypatch,
                       [100.0 - i for i in range(40)],
                       [100.0 + i for i in range(40)])
        p = perception._aligned_short_probe(
            "TESTC", self._c5(+7.0), 107.0, 35.0,
            [_up_hit(7.0), _struct_hit("volumeBuildup1h")],
            self.LANE, _scan_config())
        assert p is not None
        assert p["variant"] == ["struct_1dT"]  # 4h not aligned up -> no aligned tag

    def test_disabled_by_default_byte_identical(self, monkeypatch):
        # config without early_long_enabled: early-long shapes return None —
        # the code deploy lands byte-identical until the config flip.
        self._patch_tf(monkeypatch,
                       [200.0 - i for i in range(40)],
                       [200.0 - i for i in range(40)])
        assert perception._aligned_short_probe(
            "TESTC", self._c5(+7.0), 107.0, 35.0, [_up_hit(7.0)],
            {"enabled": True}, _scan_config()) is None

    def test_up_arm_insufficient_history_rejected(self, monkeypatch):
        self._patch_tf(monkeypatch,
                       [200.0 - i for i in range(40)],
                       [200.0 - i for i in range(40)])
        assert perception._aligned_short_probe(
            "TESTC", self._c5(+7.0), 107.0, 35.0,
            [_up_hit(7.0, reason="insufficient_history")],
            self.LANE, _scan_config()) is None

    def test_1d_data_gap_no_opinion(self, monkeypatch):
        monkeypatch.setattr(
            perception, "_fetch_candles_sync",
            lambda coin, interval, count, ttl:
            _closes_candles([100.0 + i for i in range(40)], step=14_400_000)
            if interval == "4h" else None)
        assert perception._aligned_short_probe(
            "TESTC", self._c5(+7.0), 107.0, 35.0, [_up_hit(7.0)],
            self.LANE, _scan_config()) is None

    def test_mom_hi_configurable(self, monkeypatch):
        self._patch_tf(monkeypatch,
                       [100.0 - i for i in range(40)],
                       [200.0 - i for i in range(40)])
        p = perception._aligned_short_probe(
            "TESTC", self._c5(+4.0), 104.0, 35.0, [_up_hit(4.0)],
            {**self.LANE, "mom_hi_pct": 3.5}, _scan_config())
        assert p is not None and "momhi_1dF" in p["variant"]

    def test_short_side_wins_when_net_negative(self, monkeypatch):
        # a dn candidate never takes the early_long path even when enabled
        self._patch_tf(monkeypatch,
                       [200.0 - i for i in range(40)],
                       [200.0 - i for i in range(40)])
        p = perception._aligned_short_probe(
            "TESTC", self._c5(-5.0), 97.5, 35.0, [_dn_hit(-5.0)],
            self.LANE, _scan_config())
        assert p is not None and p["lane"] == "aligned_short"


# ── side channel: scan records, loop drains ─────────────────────────────────

class TestSideChannel:
    def setup_method(self):
        perception._lane_candidates.clear()

    def test_take_drains(self):
        perception._note_lane_candidate({"coin": "A"})
        perception._note_lane_candidate({"coin": "B"})
        assert [c["coin"] for c in perception.take_aligned_short_lane_candidates()] == ["A", "B"]
        assert perception.take_aligned_short_lane_candidates() == []

    def test_scan_records_candidate_even_when_coin_dropped(self, monkeypatch):
        """A coin the composite gate drops must still accrue (the lane
        cohort is defined by the probe, not by surfacing)."""
        perception._lane_candidates.clear()
        # grind down -5% over the last 72 bars (no single-bar spike, so no
        # burst bypass; composite lands ~50 -> dropped by min_score 90)
        closes = [100.0] * 28 + [100.0 - 5.0 * (i + 1) / 72 for i in range(72)]

        def fake_fetch(coin, interval, count, ttl):
            if interval == "5m" or interval == "1h":
                return _closes_candles(closes,
                                       step=300_000 if interval == "5m" else 3_600_000)
            return _closes_candles([200.0 - i for i in range(40)], step=14_400_000)
        monkeypatch.setattr(perception, "_fetch_candles_sync", fake_fetch)

        market = {"coin": "TESTC", "type": "perp"}
        cfg = _scan_config(weights={"trendStrength": 1.0, "volumeSpike": 1.0,
                                    "downtrendMomentum": 0.0},
                           aligned_short_lane={"enabled": True})
        ok, result = perception._scan_single_market(
            market, 95.0, cfg, 90.0, None, False, False)  # trend bypass OFF -> dropped
        assert ok and result is None  # live path untouched: coin not surfaced
        cands = perception.take_aligned_short_lane_candidates()
        assert [c["coin"] for c in cands] == ["TESTC"]
        assert cands[0]["comp"] >= 30.0
        assert cands[0]["mom6h_net"] == pytest.approx(-5.0, abs=0.01)
        assert cands[0]["lane"] == "aligned_short"

    def test_lane_disabled_records_nothing(self, monkeypatch):
        perception._lane_candidates.clear()
        closes = [100.0] * 100
        closes[-1] = 95.0
        monkeypatch.setattr(perception, "_fetch_candles_sync",
                            lambda coin, interval, count, ttl: _closes_candles(closes))
        market = {"coin": "TESTC", "type": "perp"}
        ok, _ = perception._scan_single_market(market, 95.0, _scan_config(), 90.0)
        assert ok
        assert perception.take_aligned_short_lane_candidates() == []

    def test_single_call_site(self):
        src = Path(perception.__file__).read_text()
        assert src.count("_note_lane_candidate(") == 2  # def + one call site


# ── emitter: WOULD ADMIT line + live-state mirror ───────────────────────────

CAND = [{"coin": "APT", "ts": 1792600000000, "mid": 8.12, "comp": 34.0,
         "side": "SHORT", "lane": "aligned_short", "variant": ["aligned_dn4h"],
         "mom6h_net": -6.3, "ema4h_fast": 8.02, "ema4h_slow": 8.44,
         "ema4h_pair": "8/21", "ema4h_dist_pct": -4.976,
         "ema4h_bucket": "deep"}]

CAND_L = [{"coin": "LONGC", "ts": 1792600000001, "mid": 9.0, "comp": 60.0,
           "side": "LONG", "lane": "early_long", "variant": ["momhi_1dF"],
           "mom6h_net": 7.1, "ema4h_fast": 9.3, "ema4h_slow": 9.0,
           "ema4h_pair": "8/21", "ema4h_dist_pct": 3.333,
           "ema4h_bucket": "deep", "ema1d_fast": 7.8, "ema1d_slow": 8.2,
           "ema1d_pair": "8/21", "struct_flags": []}]


def _emit_lane(monkeypatch, caplog, cands=None, cfg=None,
               open_coins=frozenset(), slots_used=2, max_slots=8, conf=None,
               tape_drift=-4.2, tape_vol=3.1, tape_extra=None):
    from hermes_trader.agents import market_regime
    _t = {"vol": tape_vol, "drift": tape_drift}
    _t.update(tape_extra or {})
    monkeypatch.setattr(market_regime, "btc_tape_activity",
                        lambda force=False: _t)
    caplog.set_level("WARNING", logger="hermes_trader.agents.risk_gates")
    return risk_gates.aligned_short_lane_emit(
        cands if cands is not None else list(CAND),
        cfg if cfg is not None else {"enabled": True},
        open_coins=set(open_coins), slots_used=slots_used,
        max_slots=max_slots, conf_by_coin=conf or {})


class TestEmit:
    def setup_method(self):
        risk_gates._as_lane_last_emit.clear()

    def _emit(self, monkeypatch, caplog, **kw):
        return _emit_lane(monkeypatch, caplog, **kw)

    def test_line_format_all_fields(self, monkeypatch, caplog):
        n = self._emit(monkeypatch, caplog, conf={"APT": 0.72})
        assert n == 1
        line = next(r.message for r in caplog.records
                    if "aligned-short-lane" in r.getMessage())
        m = re_match(line)
        assert m, line
        assert m.group(1) == "APT"
        assert m.group(2) == "SHORT"
        assert m.group(3) == "1792600000000"
        assert m.group(6) == "-6.3"
        assert m.group(8) == "8.02" and m.group(9) == "<" and m.group(10) == "8.44"
        assert m.group(11) == "vol+3.10%/drift-4.20%"
        assert m.group(12) == "0.72"
        assert m.group(15) == "aligned_short"
        assert m.group(16) == "aligned_dn4h"
        assert m.group(18) == "deep"
        assert m.group(19) == "n/a"
        assert m.group(20) == "-"
        assert m.group(22) == "-"
        assert m.group(23) == "short_first#1"
        assert "NOT admitting (shadow v1" in line

    def test_long_line_fields(self, monkeypatch, caplog):
        n = self._emit(monkeypatch, caplog, cands=list(CAND_L), conf={})
        assert n == 1
        line = next(r.message for r in caplog.records
                    if "aligned-short-lane" in r.getMessage())
        m = re_match(line)
        assert m, line
        assert m.group(1) == "LONGC" and m.group(2) == "LONG"
        assert m.group(9) == ">"          # 4h fast ABOVE slow (4hT long)
        assert m.group(15) == "early_long"
        assert m.group(16) == "momhi_1dF"
        assert m.group(19) == "8/21:7.8<8.2"  # 1d fast BELOW slow (1dF)
        assert m.group(20) == "-"
        assert m.group(21) == "-4.20%"
        assert "conf=n/a(not-asked)" in line

    def test_conf_if_asked_variants(self, monkeypatch, caplog):
        self._emit(monkeypatch, caplog, conf={})
        lines = [r.getMessage() for r in caplog.records if "WOULD ADMIT" in r.getMessage()]
        assert len(lines) == 1 and "conf=n/a(not-asked)" in lines[0]
        caplog.clear()
        risk_gates._as_lane_last_emit.clear()
        self._emit(monkeypatch, caplog, conf={"APT": None})
        lines = [r.getMessage() for r in caplog.records if "WOULD ADMIT" in r.getMessage()]
        assert "conf=n/a" in lines[0] and "not-asked" not in lines[0]

    def test_disabled_config_emits_nothing(self, monkeypatch, caplog):
        assert self._emit(monkeypatch, caplog, cfg={}) == 0
        assert not [r for r in caplog.records if "WOULD ADMIT" in r.getMessage()]

    def test_open_position_skipped(self, monkeypatch, caplog):
        assert self._emit(monkeypatch, caplog, open_coins={"APT"}) == 0

    def test_full_slots_skipped(self, monkeypatch, caplog):
        assert self._emit(monkeypatch, caplog, slots_used=8, max_slots=8) == 0

    def test_reentry_cooldown_dedups(self, monkeypatch, caplog):
        assert self._emit(monkeypatch, caplog) == 1
        caplog.clear()
        assert self._emit(monkeypatch, caplog) == 0  # same coin, inside cooldown
        # shorter cooldown configured -> re-emits
        caplog.clear()
        assert self._emit(monkeypatch, caplog,
                          cfg={"enabled": True, "reentry_cooldown_min": 0}) == 1

    def test_tape_data_gap_still_emits(self, monkeypatch, caplog):
        from hermes_trader.agents import market_regime
        monkeypatch.setattr(market_regime, "btc_tape_activity",
                            lambda force=False: None)
        caplog.set_level("WARNING", logger="hermes_trader.agents.risk_gates")
        n = risk_gates.aligned_short_lane_emit(
            list(CAND), {"enabled": True}, open_coins=set(), slots_used=1,
            max_slots=8, conf_by_coin={})
        assert n == 1
        line = [r.getMessage() for r in caplog.records
                if "WOULD ADMIT" in r.getMessage()][0]
        assert "btc_tape=n/a" in line and "btc_tape_drift=n/a" in line

    def test_btc_tape_never_blocks_shadow_v1(self, monkeypatch, caplog):
        # quiet tape (the old quiet-tape gate would veto): field logged, not a block
        assert self._emit(monkeypatch, caplog, tape_vol=0.2, tape_drift=0.1) == 1

    def test_anti_nearx_recorded_not_blocking(self, monkeypatch, caplog):
        c = dict(CAND[0], ema4h_bucket="nearx", ema4h_dist_pct=-0.31)
        assert self._emit(monkeypatch, caplog, cands=[c]) == 1
        line = [r.getMessage() for r in caplog.records
                if "WOULD ADMIT" in r.getMessage()][0]
        assert "ema4h_dist_bucket=nearx" in line and "anti=nearx" in line

    def test_anti_tapeup_only_recorded_not_blocking(self, monkeypatch, caplog):
        c = dict(CAND_L[0], variant=["aligned"])
        assert self._emit(monkeypatch, caplog, cands=[c], tape_drift=0.5) == 1
        line = [r.getMessage() for r in caplog.records
                if "WOULD ADMIT" in r.getMessage()][0]
        assert "anti=tapeup_only" in line
        caplog.clear()
        risk_gates._as_lane_last_emit.clear()
        c2 = dict(c, struct_flags=["trendFlip1h"])  # struct support -> not tapeup-only
        assert self._emit(monkeypatch, caplog, cands=[c2], tape_drift=0.5) == 1
        line = [r.getMessage() for r in caplog.records
                if "WOULD ADMIT" in r.getMessage()][0]
        assert "anti=-" in line and "struct_flags=trendFlip1h" in line

    # --- whip_* tags (t_59ab9009): recorded, never blocking ---------------
    def _whip_line(self, caplog):
        return [r.getMessage() for r in caplog.records
                if "WOULD ADMIT" in r.getMessage()][0]

    def test_anti_whip_extreme_tagged(self, monkeypatch, caplog):
        # drift -4.2 within 0.10pp of its 12h min (-4.15): crash in progress
        assert self._emit(monkeypatch, caplog,
                          tape_extra={"drift_min12": -4.15}) == 1
        assert "whip_extreme" in self._whip_line(caplog)

    def test_no_whip_extreme_when_drop_is_a_day_old(self, monkeypatch, caplog):
        # min -6.5 was 12h ago; current -4.2 sits above -> grind, no tag
        assert self._emit(monkeypatch, caplog,
                          tape_extra={"drift_min12": -6.5}) == 1
        assert "anti=-" in self._whip_line(caplog)

    def test_anti_whip_bounce_tagged(self, monkeypatch, caplog):
        assert self._emit(monkeypatch, caplog,
                          tape_extra={"drift_min12": -6.5, "btc1h": 0.6}) == 1
        assert "whip_bounce" in self._whip_line(caplog)

    def test_whip_keys_absent_is_inert(self, monkeypatch, caplog):
        # Old tape fixture shape (no new keys): line stays byte-identical
        # to pre-guard output — None is no-opinion, never a signal.
        assert self._emit(monkeypatch, caplog) == 1
        assert "anti=-" in self._whip_line(caplog)

    def test_whip_tags_never_reach_early_long(self, monkeypatch, caplog):
        # guard is scoped to the aligned_short cell; even an extreme tape
        # must not whip-tag the early_long lane
        assert self._emit(monkeypatch, caplog, cands=[dict(CAND_L[0])],
                          tape_extra={"drift_min12": -4.15, "btc1h": 0.9}) == 1
        assert "anti=-" in self._whip_line(caplog)


# ── emitter: LANE PRIORITY (slot order across the two lanes) ───────────────

class TestLanePriority:
    def setup_method(self):
        risk_gates._as_lane_last_emit.clear()

    def _both(self):
        return [dict(CAND[0]), dict(CAND_L[0])]  # LONGC has comp 60 > APT 34

    def _lines(self, caplog):
        return [r.getMessage() for r in caplog.records
                if "WOULD ADMIT" in r.getMessage()]

    def test_short_first_books_short_before_long_despite_comp(self, monkeypatch, caplog):
        n = _emit_lane(monkeypatch, caplog, cands=self._both(),
                       cfg={"enabled": True, "lane_priority": "short_first"})
        assert n == 2
        lines = self._lines(caplog)
        assert "APT SHORT" in lines[0]
        assert "lane_priority=short_first#1" in lines[0]
        assert "LONGC LONG" in lines[1] and "lane_priority=short_first#2" in lines[1]

    def test_long_first_reverses_order(self, monkeypatch, caplog):
        n = _emit_lane(monkeypatch, caplog, cands=self._both(),
                       cfg={"enabled": True, "lane_priority": "long_first"})
        assert n == 2
        lines = self._lines(caplog)
        assert "LONGC LONG" in lines[0] and "lane_priority=long_first#1" in lines[0]
        assert "APT SHORT" in lines[1] and "lane_priority=long_first#2" in lines[1]

    def test_composite_mode_orders_by_comp_across_lanes(self, monkeypatch, caplog):
        n = _emit_lane(monkeypatch, caplog, cands=self._both(),
                       cfg={"enabled": True, "lane_priority": "composite"})
        assert n == 2
        lines = self._lines(caplog)
        assert "LONGC LONG" in lines[0] and "lane_priority=composite#1" in lines[0]
        assert "APT SHORT" in lines[1]

    def test_slot_contention_slot_goes_to_top_rank_short(self, monkeypatch, caplog):
        # one free slot, both lanes candidate: short_first books the short
        n = _emit_lane(monkeypatch, caplog, cands=self._both(),
                       slots_used=7, max_slots=8)
        assert n == 1
        lines = self._lines(caplog)
        assert "APT SHORT" in lines[0] and "LONGC" not in lines[0]

    def test_slot_contention_long_first_books_long(self, monkeypatch, caplog):
        n = _emit_lane(monkeypatch, caplog, cands=self._both(),
                       cfg={"enabled": True, "lane_priority": "long_first"},
                       slots_used=7, max_slots=8)
        assert n == 1
        lines = self._lines(caplog)
        assert "LONGC LONG" in lines[0] and "APT" not in lines[0]

    def test_malformed_mode_falls_back_short_first(self, monkeypatch, caplog):
        n = _emit_lane(monkeypatch, caplog, cands=self._both(),
                       cfg={"enabled": True, "lane_priority": "sideways"})
        assert n == 2
        assert "lane_priority=short_first#1" in self._lines(caplog)[0]


def re_match(line):
    import re
    return re.match(LINE_RE, line)


# ── integration: RAW probe record -> emit line ──────────────────────────────
# In production the emitter's input is exactly what the probe returns
# (lowercase side, no ema1d fields on shorts). The fixture classes above
# hand-build records, so they cannot catch a producer/consumer shape drift
# (a lowercase side reaching the line would break the review script's
# (SHORT|LONG) parse and the ema1d n/a guard). Feed the REAL probe output
# through the REAL emitter and assert the accrued line parses.

class TestProbeToEmitIntegration:
    def setup_method(self):
        risk_gates._as_lane_last_emit.clear()

    def _lines(self, caplog):
        return [r.getMessage() for r in caplog.records
                if "WOULD ADMIT" in r.getMessage()]

    def test_probe_short_record_emits_parseable_line(self, monkeypatch, caplog):
        monkeypatch.setattr(
            perception, "_fetch_candles_sync",
            lambda coin, interval, count, ttl: _closes_candles(
                [200.0 - i for i in range(40)], step=14_400_000))
        closes = [100.0] * 100
        closes[-1] = 95.0
        rec = perception._aligned_short_probe(
            "TESTC", _closes_candles(closes), 97.5, 35.0, [_dn_hit(-5.0)],
            {"enabled": True}, _scan_config())
        assert rec is not None and rec["side"] == "short"  # lowercase producer
        assert "ema1d_pair" not in rec
        assert _emit_lane(monkeypatch, caplog, cands=[rec],
                          conf={"TESTC": 0.66}) == 1
        line = self._lines(caplog)[0]
        m = re_match(line)
        assert m, line
        assert m.group(2) == "SHORT"           # normalized on the line
        assert m.group(15) == "aligned_short"
        assert m.group(19) == "n/a"            # short: no 1d fetch, honest n/a

    def test_probe_long_record_emits_parseable_line(self, monkeypatch, caplog):
        def fake(coin, interval, count, ttl):
            if interval == "4h":
                return _closes_candles([100.0 - i for i in range(40)],
                                       step=14_400_000)
            if interval == "1d":
                return _closes_candles([200.0 - i for i in range(40)],
                                       step=86_400_000)
            return None
        monkeypatch.setattr(perception, "_fetch_candles_sync", fake)
        closes = [100.0] * 100
        closes[-1] = 107.0
        rec = perception._aligned_short_probe(
            "TESTC", _closes_candles(closes), 107.0, 35.0, [_up_hit(7.0)],
            {"enabled": True, "early_long_enabled": True}, _scan_config())
        assert rec is not None and rec["side"] == "long"
        assert _emit_lane(monkeypatch, caplog, cands=[rec], conf={}) == 1
        line = self._lines(caplog)[0]
        m = re_match(line)
        assert m, line
        assert m.group(2) == "LONG"
        assert m.group(15) == "early_long" and m.group(16) == "momhi_1dF"
        assert "<" in m.group(19)              # 1dF: fast below slow
        assert "btc_tape_drift=" in line and "lane_priority=short_first#1" in line


# ---------------------------------------------------------------------------
# LIVE admission (owner call 2026-10-30, board t_2e23804b follow-on):
# aligned_short_lane_live_admit + build_aligned_short_lane_analysis + the
# cohort_admissions conf-floor weld + the ledger occupancy read + the lane
# tag on the OPEN snapshot. This is the code that books real money, so the
# filters, both slot caps, every fail-closed path and the kill-switch key are
# pinned here.
# ---------------------------------------------------------------------------

LIVE_CFG = {
    "enabled": True,
    "reentry_cooldown_min": 180,
    "live": {"enabled": True, "max_lane_slots": 5, "mom_max_pct": -6.0,
             "require_bucket": "deep", "btc24_max_pct": -2.0,
             "vol_min_pct": 2.0, "net6h_max_pct": -2.0,
             "cohort_tag": "aligned_short_live"},
}

COHORT_KEY = "mechanical/aligned_short_live"


def _live_cfg(**over):
    cfg = {"enabled": True, "reentry_cooldown_min": 180,
           "live": dict(LIVE_CFG["live"])}
    cfg["live"].update(over.pop("live", {}))
    cfg.update(over)
    return cfg


def _live_admit(monkeypatch, caplog, cands=None, cfg=None, open_coins=frozenset(),
                slots_used=0, max_slots=10, lane_open=0, last_ts=None,
                tape_drift: float = -4.2, tape_vol: Optional[float] = 3.1,
                tape_net6h: Optional[float] = None,
                tape_gap=False, tape_missing=False, tape_extra=None):
    from hermes_trader.agents import market_regime

    def _tape(force=False):
        if tape_gap:
            raise RuntimeError("tape feed down")
        if tape_missing:
            return {"vol": tape_vol, "drift": None}
        out = {"vol": tape_vol, "drift": tape_drift}
        if tape_net6h is not None:
            out["net6h"] = tape_net6h   # absent = the fast clause cannot fire
        out.update(tape_extra or {})
        return out

    monkeypatch.setattr(market_regime, "btc_tape_activity", _tape)
    caplog.set_level("INFO", logger="hermes_trader.agents.risk_gates")
    return risk_gates.aligned_short_lane_live_admit(
        cands if cands is not None else list(CAND),
        cfg if cfg is not None else _live_cfg(),
        open_coins=set(open_coins), slots_used=slots_used, max_slots=max_slots,
        lane_open=lane_open, last_entry_ts_by_coin=last_ts or {})


def _msgs(caplog, needle="aligned-short-lane"):
    return [r.getMessage() for r in caplog.records if needle in r.getMessage()]


def _cand(coin, comp=34.0, mom=-8.0, bucket="deep", lane="aligned_short",
          variant=("aligned_dn4h",), side="short"):
    return {"coin": coin, "ts": 1792600000000, "mid": 1.0, "comp": comp,
            "side": side, "lane": lane, "variant": list(variant),
            "mom6h_net": mom, "ema4h_fast": 0.9, "ema4h_slow": 1.0,
            "ema4h_pair": "8/21", "ema4h_dist_pct": -5.0,
            "ema4h_bucket": bucket}


class TestLiveAdmit:
    def test_inert_without_live_block(self, monkeypatch, caplog):
        assert _live_admit(monkeypatch, caplog, cfg={"enabled": True}) == []
        assert _msgs(caplog) == []          # absent key = zero work, zero noise

    def test_inert_when_live_disabled(self, monkeypatch, caplog):
        cfg = _live_cfg()
        cfg["live"]["enabled"] = False
        assert _live_admit(monkeypatch, caplog, cfg=cfg) == []
        assert _msgs(caplog) == []

    def test_admits_the_cell(self, monkeypatch, caplog):
        specs = _live_admit(monkeypatch, caplog)   # CAND: deep, -6.3%, dn4h
        assert len(specs) == 1
        s = specs[0]
        assert s["coin"] == "APT" and s["side"] == "short"
        assert s["cohort_tag"] == "aligned_short_live"
        assert s["lane"] == "aligned_short" and s["mom6h_net"] == -6.3
        line = _msgs(caplog)[0]
        assert "[aligned-short-lane][LIVE] ADMIT APT SHORT" in line
        assert "lane_slots=1/5" in line and "cohort=mechanical/aligned_short_live" in line
        assert "arm=confirmed" in line and "btc_tape_vol=+3.10%" in line

    def test_only_the_named_cell(self, monkeypatch, caplog):
        for bad in (_cand("A", lane="early_long"),
                    _cand("B", variant=("momhi_1dF",)),
                    _cand("C", side="long"),
                    _cand("D", bucket="nearx")):
            assert _live_admit(monkeypatch, caplog, cands=[bad]) == [], bad

    def test_momentum_depth_is_the_gate(self, monkeypatch, caplog):
        assert _live_admit(monkeypatch, caplog, cands=[_cand("A", mom=-4.0)]) == []
        assert len(_live_admit(monkeypatch, caplog, cands=[_cand("A", mom=-4.0)],
                               cfg=_live_cfg(live={"mom_max_pct": -3.0}))) == 1

    def test_idle_unless_the_tape_is_dumping(self, monkeypatch, caplog):
        assert _live_admit(monkeypatch, caplog, tape_drift=+0.5) == []
        assert _live_admit(monkeypatch, caplog, tape_drift=0.0) == []  # >= cap
        assert "idle" in _msgs(caplog)[0]

    def test_tape_gap_fails_closed(self, monkeypatch, caplog):
        assert _live_admit(monkeypatch, caplog, tape_gap=True) == []
        assert _live_admit(monkeypatch, caplog, tape_missing=True) == []
        assert any("fail closed" in m for m in _msgs(caplog))

    def test_unprovable_occupancy_fails_closed(self, monkeypatch, caplog):
        assert _live_admit(monkeypatch, caplog, lane_open=-1) == []
        assert any("fail closed" in m for m in _msgs(caplog))

    def test_lane_slot_cap_binds_first(self, monkeypatch, caplog):
        cands = [_cand(c, comp=float(i)) for i, c in enumerate("ABCDEF")]
        got = _live_admit(monkeypatch, caplog, cands=cands, lane_open=4)
        assert [s["coin"] for s in got] == ["F"]          # comp-desc (F=5.0)
        assert _live_admit(monkeypatch, caplog, cands=cands, lane_open=5) == []

    def test_shared_pool_cap_also_binds(self, monkeypatch, caplog):
        cands = [_cand(c, comp=float(i)) for i, c in enumerate("ABC")]
        got = _live_admit(monkeypatch, caplog, cands=cands,
                          slots_used=9, max_slots=10, lane_open=0)
        assert [s["coin"] for s in got] == ["C"]

    def test_open_position_and_cooldown_skip(self, monkeypatch, caplog):
        assert _live_admit(monkeypatch, caplog, open_coins=frozenset({"APT"})) == []
        now = int(time.time() * 1000)
        assert _live_admit(monkeypatch, caplog, last_ts={"APT": now - 60_000}) == []
        # Outside the 180min lane cooldown -> admitted again.
        assert len(_live_admit(monkeypatch, caplog,
                               last_ts={"APT": now - 200 * 60_000})) == 1

    def test_missing_moment_field_skips(self, monkeypatch, caplog):
        c = _cand("A")
        c.pop("mom6h_net")
        assert _live_admit(monkeypatch, caplog, cands=[c]) == []

    def test_require_bucket_any_is_wildcard_t42e148eb(self, monkeypatch,
                                                      caplog):
        # The exact production shape (dcf1f37, 11-13: require_bucket="any").
        # Both probe buckets must admit. Pre-fix this returned []: the cell
        # compared "any" with == against the candidate bucket, so EVERY band
        # candidate died on a DEBUG-level bucket skip — the LIVE lane
        # admitted nothing for nine days (11-13..11-22) while the shadow
        # book priced +$48.85/22 fills in the same window. Repro proving the
        # era-blindness: scratch/_lane_live_admit_replay.py on the real
        # 2026-11-20 12:16 cycle (USELESS deep, mom -8.3, tape -3.72/vol3.46).
        cfg = _live_cfg(live={"require_bucket": "any"})
        got = _live_admit(monkeypatch, caplog,
                          cands=[_cand("A", bucket="deep"),
                                 _cand("B", bucket="nearx")], cfg=cfg)
        assert [s["coin"] for s in got] == ["A", "B"]
        assert not any("skip: bucket" in m for m in _msgs(caplog))

    def test_require_bucket_literal_still_exact(self, monkeypatch, caplog):
        # The wildcard ADDS "any"; it does not weaken the literal cell
        # (era-1 semantics, 377b9ff: deep-only admitted XPL 11-04).
        got = _live_admit(monkeypatch, caplog,
                          cands=[_cand("A", bucket="deep"),
                                 _cand("B", bucket="nearx")])  # deep cfg
        assert [s["coin"] for s in got] == ["A"]

    def test_require_bucket_typo_is_loud_not_silent(self, monkeypatch, caplog):
        # A typo'd literal is the same silent-zero shape as the root cause.
        # Still admits nothing (fail closed) but the WARNING makes the book
        # blindness visible at the only place it can be seen.
        cfg = _live_cfg(live={"require_bucket": "deeep"})
        assert _live_admit(monkeypatch, caplog, cfg=cfg) == []
        assert any("neither 'any' nor a probe bucket" in m
                   for m in _msgs(caplog))


class TestLiveWhipTags:
    """Whip tags are ANNOTATION-ONLY on live admission (t_9b3276ab rescope
    then bounce-skip retire 2026-11-22, t_24cd25fd-B).

    Why retired: under the -4.5 depth ceiling the cohort the bounce guard
    protected (deep+bounce -$64.00) is unreachable — the ceiling gates it.
    In-band the skip measured pure cost in two consecutive dump windows
    (-$15.19 then -$23.17; removes 3 fills worth +$23.16, ZERO onset-arm
    rows; live book +$124.77/29 skip-ON vs +$147.94/32 skip-OFF,
    scratch/_bounce_scope_probe_20261122.py). whip_extreme was already
    annotate-only: it is TRUE for 100% of armed entries (tape-gate
    artifact), so blocking it empties the book — n=0/22d
    (scratch/_lane_bucket_guard_20261113.py). The shadow anti= tags keep
    recording both (TestEmit); both sides read the _WHIP_*_PP constants
    through risk_gates.whip_guard_tags().
    """

    def test_whip_extreme_admits_and_annotates(self, monkeypatch, caplog):
        # drift -4.2 within 0.10pp of its own 12h min: crash in progress —
        # every armed entry looks like this; it ADMITS, with the tag on
        # the spec and the ADMIT line, and never skips.
        got = _live_admit(monkeypatch, caplog,
                          tape_extra={"drift_min12": -4.15})
        assert len(got) == 1 and got[0]["whip_tags"] == "whip_extreme"
        assert not any("skip: whip" in m for m in _msgs(caplog))
        assert any("whip_tags=whip_extreme" in m for m in _msgs(caplog))

    def test_whip_bounce_admits_and_annotates(self, monkeypatch, caplog):
        got = _live_admit(monkeypatch, caplog,
                          tape_extra={"drift_min12": -6.5,
                                      "btc1h": 0.6})
        assert len(got) == 1 and got[0]["whip_tags"] == "whip_bounce"
        assert not any("skip: whip" in m for m in _msgs(caplog))
        assert any("whip_tags=whip_bounce" in m for m in _msgs(caplog))

    def test_both_tags_admit_annotated(self, monkeypatch, caplog):
        got = _live_admit(monkeypatch, caplog,
                          tape_extra={"drift_min12": -4.15,
                                      "btc1h": 0.6})
        assert len(got) == 1
        assert got[0]["whip_tags"] == "whip_extreme,whip_bounce"
        assert not any("skip: whip" in m for m in _msgs(caplog))

    def test_stale_drop_is_not_a_whip(self, monkeypatch, caplog):
        # min -6.5 sits 12h below drift -4.2: a grind, admits untagged
        got = _live_admit(monkeypatch, caplog,
                          tape_extra={"drift_min12": -6.5})
        assert len(got) == 1 and got[0]["whip_tags"] == "-"

    def test_missing_whip_keys_inert(self, monkeypatch, caplog):
        # tape shape without drift_min12/btc1h = no-opinion, admits
        assert len(_live_admit(monkeypatch, caplog)) == 1
        assert not any("skip: whip" in m for m in _msgs(caplog))

    def test_none_whip_values_inert(self, monkeypatch, caplog):
        # insufficient-history tape: keys present but None -> admits
        assert len(_live_admit(monkeypatch, caplog, tape_extra={
            "drift_min12": None, "btc1h": None})) == 1

    def test_tags_fire_at_helper_boundaries(self, monkeypatch, caplog):
        # Drift-proof pin: live annotation is exactly the shadow tag
        # sweep at the module constants; NOTHING skips since the bounce
        # skip retire (2026-11-22) — every case admits, tagged or clean.
        rg = risk_gates
        d = -4.2
        cases = [
            # extreme: drift <= min + STEP (boundary inclusive = tagged)
            ({"drift_min12": d - rg._WHIP_EXTREME_PP}, "whip_extreme"),
            ({"drift_min12": d - rg._WHIP_EXTREME_PP - 0.01}, "-"),
            # bounce: btc1h >= B1H (boundary inclusive = tagged)
            ({"btc1h": rg._WHIP_BOUNCE_PP}, "whip_bounce"),
            ({"btc1h": rg._WHIP_BOUNCE_PP - 0.01}, "-"),
            ({}, "-"),
        ]
        for extra, expect in cases:
            tags = rg.whip_guard_tags("aligned_short", dict(drift=d, **extra))
            assert (",".join(tags) or "-") == expect, extra
            got = _live_admit(monkeypatch, caplog, tape_drift=d,
                              tape_extra=extra)
            assert len(got) == 1 and got[0]["whip_tags"] == expect, extra

    def test_helper_scope_and_degradation(self):
        rg = risk_gates
        tape = {"drift": -4.2, "drift_min12": -4.15, "btc1h": 0.9}
        assert rg.whip_guard_tags("aligned_short", tape) == \
            ["whip_extreme", "whip_bounce"]
        assert rg.whip_guard_tags("early_long", tape) == []
        assert rg.whip_guard_tags(None, tape) == []
        assert rg.whip_guard_tags("aligned_short", None) == []
        assert rg.whip_guard_tags("aligned_short", {}) == []


class TestLaneArmClauses:
    """The tape gate that replaced 'operator notices the dump' (owner call
    2026-10-30). Confirmed clause = drift<=-2 AND vol>=2; fast clause =
    BTC 6h net <= -2. Measured: armed 7% of hours, +$134 at 5 slots, and the
    book it filters out is a net LOSER (-$23)."""

    def test_confirmed_clause_needs_vol_expansion(self, monkeypatch, caplog):
        assert _live_admit(monkeypatch, caplog, tape_drift=-4.2,
                           tape_vol=1.0) == []          # deep drift, flat vol
        assert "tape is not a dump" in _msgs(caplog)[0]

    def test_fast_arms_on_the_6h_onset_alone(self, monkeypatch, caplog):
        # The 10-22 shape: 24h drift still shallow, the dump just started.
        got = _live_admit(monkeypatch, caplog, tape_drift=-0.5, tape_vol=0.5,
                          tape_net6h=-2.5)
        assert len(got) == 1 and got[0]["arm"] == "fast"
        assert "arm=fast" in _msgs(caplog)[0]

    def test_both_clauses_labelled(self, monkeypatch, caplog):
        got = _live_admit(monkeypatch, caplog, tape_drift=-4.2, tape_vol=3.1,
                          tape_net6h=-6.0)
        assert got[0]["arm"] == "confirmed+fast"
        assert "arm=confirmed+fast" in _msgs(caplog)[0]

    def test_missing_scalar_disables_only_its_own_clause(self, monkeypatch, caplog):
        # vol n/a -> confirmed cannot fire, fast still can.
        assert len(_live_admit(monkeypatch, caplog, tape_vol=None,
                               tape_net6h=-3.0)) == 1
        # net6h n/a -> fast cannot fire; confirmed still can.
        assert len(_live_admit(monkeypatch, caplog, tape_drift=-4.2,
                               tape_vol=3.1)) == 1
        # both n/a -> nothing arms.
        assert _live_admit(monkeypatch, caplog, tape_vol=None) == []

    def test_arm_thresholds_are_config_knobs(self, monkeypatch, caplog):
        assert _live_admit(monkeypatch, caplog, tape_drift=-4.2, tape_vol=3.1,
                           cfg=_live_cfg(live={"vol_min_pct": 5.0})) == []
        # fast arm switched off -> the 6h onset alone no longer admits
        assert _live_admit(monkeypatch, caplog, tape_drift=-0.5, tape_vol=0.5,
                           tape_net6h=-2.5,
                           cfg=_live_cfg(live={"net6h_max_pct": -99.0})) == []
        # drift cap tightened -> deep-but-shallow-vol tape stays idle
        assert _live_admit(monkeypatch, caplog, tape_drift=-1.5, tape_vol=9.0) == []


class TestLaneDepthCeiling:
    """`live.btc24_min_pct` = the whole-ARM depth ceiling (t_2e23804b,
    2026-10-30). Measured on the 9-day accrual (arm on, floor off, 5 lane
    slots, `scratch/_lane_24h_sweep.py`): no ceiling 20 fills +$29.08 with
    ex-3-best −$16.31 and 3 squeeze stops; ceiling −4.0 -> 18 fills +$74.00,
    ex-3-best +$28.61, 1 stop. The two removed stops sat at drift −4.78.
    Unset = byte-identical to pre-ceiling behaviour."""

    CEIL = {"btc24_min_pct": -4.0}

    def test_deep_tape_idles_the_arm_that_otherwise_fires(self, monkeypatch, caplog):
        # The 10-30 00:56 shape: drift -4.78 (deep), net6h -4.46 -> BOTH
        # clauses fire, so without the ceiling the lane admits.
        assert len(_live_admit(monkeypatch, caplog, tape_drift=-4.78,
                               tape_vol=2.85, tape_net6h=-4.46)) == 1
        got = _live_admit(monkeypatch, caplog, tape_drift=-4.78, tape_vol=2.85,
                          tape_net6h=-4.46, cfg=_live_cfg(live=dict(self.CEIL)))
        assert got == []
        # caplog still holds the un-ceiled call's ADMIT line, so search, don't
        # index — the ceiling line is the LAST one, not the first.
        assert any("deeper than btc24_min_pct" in m for m in _msgs(caplog))

    def test_band_bound_alone_was_the_no_op_this_fixes(self, monkeypatch, caplog):
        # Pre-fix, btc24_min_pct narrowed only the CONFIRMED clause, so the
        # fast clause kept the same trade: this is the regression the fix
        # exists for — the key must reach the whole arm, not one clause.
        got = _live_admit(monkeypatch, caplog, tape_drift=-4.78, tape_vol=1.0,
                          tape_net6h=-4.46, cfg=_live_cfg(live=dict(self.CEIL)))
        assert got == []      # fast-only arming is now ceiling-limited too

    def test_boundary_and_shallower_tape_still_admit(self, monkeypatch, caplog):
        # INCLUSIVE: drift == the bound is not "exceeded".
        assert len(_live_admit(monkeypatch, caplog, tape_drift=-4.0,
                               tape_vol=3.1, cfg=_live_cfg(live=dict(self.CEIL)))) == 1
        assert len(_live_admit(monkeypatch, caplog, tape_drift=-3.55,
                               tape_vol=2.87, tape_net6h=-4.07,
                               cfg=_live_cfg(live=dict(self.CEIL)))) == 1

    def test_ceiling_does_not_blind_the_lane_to_a_fresh_onset(self, monkeypatch, caplog):
        # The money the ceiling must NOT cost: the 10-22 fills were armed by
        # the 6h clause alone at drift ~0 (+$2.53 / +$4.26 / +$5.50). A 24h
        # depth ceiling is a statement about an OLD dump, so it must leave
        # the onset case alone.
        got = _live_admit(monkeypatch, caplog, tape_drift=-0.5, tape_vol=1.89,
                          tape_net6h=-2.15, cfg=_live_cfg(live=dict(self.CEIL)))
        assert len(got) == 1 and got[0]["arm"] == "fast"

    def test_unset_is_inert(self, monkeypatch, caplog):
        # Default config (LIVE_CFG has no btc24_min_pct): the deepest tape
        # still arms, exactly as shipped.
        assert len(_live_admit(monkeypatch, caplog, tape_drift=-9.0,
                               tape_vol=9.0, tape_net6h=-9.0)) == 1

    def test_legs_tag_never_reopens_live(self, monkeypatch, caplog):
        # t_6cea2cf8: the SHADOW tag may allow(stale/fresh@-8) on this tape,
        # but the LIVE path stays byte-identical — depth_exceeded still idles.
        _cfg = _live_cfg(live={"btc24_min_pct": -4.5})
        tape = {"drift": -9.0, "vol": 3.1, "net6h": -4.0,
                "low4h_age_min": 70, "drift_min12": -8.6}
        assert risk_gates._ceiling_legs_tag(
            tape, "aligned_short", "SHORT", _cfg) == \
            "ceiling_legs=allow(stale)"
        got = _live_admit(monkeypatch, caplog, tape_drift=-9.0, tape_vol=3.1,
                          tape_net6h=-4.0, cfg=_cfg,
                          tape_extra={"low4h_age_min": 70,
                                      "drift_min12": -8.6})
        assert got == []
        assert any("deeper than btc24_min_pct" in m for m in _msgs(caplog))


class TestTapeNet6h:
    """`btc_tape_activity` must carry net6h — the lane's fast arm reads it,
    and it has to come from the SAME 290-bar window (no second price call) and
    describe ONLY the last 72 bars, or the fast arm is just the drift gate
    wearing a different hat."""

    def _tape(self, monkeypatch, closes):
        from hermes_trader.agents import market_regime as mr
        candles = [Candle(t=i * 300_000, o=c, h=c, l=c, c=c, v=1.0)
                   for i, c in enumerate(closes)]
        monkeypatch.setattr(mr, "fetch_hl_candles",
                            lambda coin, interval="5m", count=290: candles)
        monkeypatch.setattr(mr, "_tape_cache", (None, 0.0))
        res = mr.btc_tape_activity(force=True)
        assert res is not None
        return res

    def test_net6h_measures_the_last_72_bars_only(self, monkeypatch):
        closes = [100.0] * 290
        for i in range(290 - 72, 290):     # -3% step inside the 6h window
            closes[i] = 97.0
        tape = self._tape(monkeypatch, closes)
        # reference bar = closes[-73] (72 steps back = exactly 6h) is pre-step
        assert tape["net6h"] == pytest.approx(-3.0)
        assert tape["drift"] == pytest.approx(-3.0)

    def test_old_move_moves_drift_not_net6h(self, monkeypatch):
        closes = [100.0] * 290
        for i in range(100, 290):          # -5% step ~16h back, flat since
            closes[i] = 95.0
        tape = self._tape(monkeypatch, closes)
        assert tape["drift"] == pytest.approx(-5.0)
        assert tape["net6h"] == pytest.approx(0.0)

    def test_vol_and_drift_keys_unchanged(self, monkeypatch):
        tape = self._tape(monkeypatch, [100.0 + (i % 3) for i in range(290)])
        assert set(tape) == {"vol", "drift", "net6h", "btc1h", "drift_min12",
                             "low4h_age_min"}
        # first close 100.0, last (i=289, 289%3==1) 101.0 -> +1.0% over 24h
        assert tape["vol"] > 0 and tape["drift"] == pytest.approx(1.0)
        assert tape["net6h"] == pytest.approx(0.0)   # 72 bars = 24 cycles, net 0
        assert tape["btc1h"] == pytest.approx(0.0)   # 12 bars = 4 cycles, net 0
        # 290 bars < 434 needed to trail the 12h min: degrade to None, not a signal
        assert tape["drift_min12"] is None


class TestTapeWhipFeatures:
    """btc1h + drift_min12 (t_59ab9009 whipsaw guard inputs) come from the
    SAME fetch (434 bars = 24h window + 12h trail): drift_min12 is the
    trailing-12h minimum of the same 24h-drift reading. Fresh crash:
    drift == drift_min12 (at the extreme). V already rebound: drift sits
    above it."""

    def _tape(self, monkeypatch, closes):
        from hermes_trader.agents import market_regime as mr
        candles = [Candle(t=i * 300_000, o=c, h=c, l=c, c=c, v=1.0)
                   for i, c in enumerate(closes)]
        monkeypatch.setattr(mr, "fetch_hl_candles",
                            lambda coin, interval="5m", count=290: candles)
        monkeypatch.setattr(mr, "_tape_cache", (None, 0.0))
        res = mr.btc_tape_activity(force=True)
        assert res is not None
        return res

    def test_fresh_crash_is_at_the_extreme(self, monkeypatch):
        closes = [100.0] * 434
        for i in range(434 - 289, 434):     # -4% dump completing right now
            closes[i] = 96.0
        tape = self._tape(monkeypatch, closes)
        assert tape["drift"] == pytest.approx(-4.0)
        assert tape["drift_min12"] == pytest.approx(-4.0)   # min == current
        assert tape["btc1h"] == pytest.approx(0.0)

    def test_old_v_keeps_drift_above_the_min(self, monkeypatch):
        closes = [100.0] * 434
        for i in range(145, 362):           # -5% crash ~24h ago...
            closes[i] = 95.0
        for i in range(362, 434):           # ...rebounded 6h+ ago
            closes[i] = 100.0
        tape = self._tape(monkeypatch, closes)
        assert tape["drift"] == pytest.approx(0.0)
        assert tape["drift_min12"] == pytest.approx(-5.0)   # grind, not extreme

    def test_btc1h_measures_the_last_12_bars_only(self, monkeypatch):
        closes = [100.0] * 434
        for i in range(434 - 12, 434):      # +1% bounce inside the last hour
            closes[i] = 101.0
        tape = self._tape(monkeypatch, closes)
        assert tape["btc1h"] == pytest.approx(1.0)
        # the bounce is inside the 24h window too: drift sits above the
        # 12h-trail min only at the newest eval points — sanity, not a signal
        assert tape["drift_min12"] is not None and tape["drift_min12"] <= tape["drift"]


class TestLaneCohortWeld:
    """The kill switch: without the cohort_admissions key, a conf-0.0 lane
    entry blocks at BOTH conf floors; with it, it passes the floors and only
    the other gates stand between it and the market."""

    def _spec(self):
        return {"coin": "APT", "side": "short", "mid": 8.12, "comp": 34.0,
                "mom6h_net": -8.0, "ema4h_bucket": "deep", "ema4h_dist_pct": -5.0,
                "lane": "aligned_short", "variant": ["aligned_dn4h"],
                "btc_tape_drift": -4.2, "cohort_tag": "aligned_short_live",
                "ts": 1792600000000}

    def test_analysis_is_honest_about_having_no_seat(self):
        a = risk_gates.build_aligned_short_lane_analysis(self._spec())
        assert a["confidence"] == 0.0
        assert a["verdict"] == "SHORT" and a["side"] == "short"
        assert a["primary_model"] == "mechanical"
        assert a["cohort_tag"] == a["_lane_tag"] == "aligned_short_live"
        assert a["id"] and a["perception_id"] and a["created_at"]
        assert "NO seat call" in a["reasoning"]

    def test_runner_gate_admits_only_with_the_key(self):
        from hermes_trader.agents.executor import _runner_entry_block_reason
        a = risk_gates.build_aligned_short_lane_analysis(self._spec())
        cfg = {"runner_entry_gate": {"enabled": True, "allow_shorts": True,
                                     "cohort_admissions": {COHORT_KEY: 0.0}}}
        assert _runner_entry_block_reason(a, cfg) == ""
        cfg2 = {"runner_entry_gate": {"enabled": True, "allow_shorts": True,
                                      "cohort_admissions": {}}}
        assert "conf" in _runner_entry_block_reason(a, cfg2)

    def test_runner_gate_respects_the_shorts_kill_switch(self):
        from hermes_trader.agents.executor import _runner_entry_block_reason
        a = risk_gates.build_aligned_short_lane_analysis(self._spec())
        cfg = {"runner_entry_gate": {"enabled": True, "allow_shorts": False,
                                     "cohort_admissions": {COHORT_KEY: 0.0}}}
        assert _runner_entry_block_reason(a, cfg) != ""

    def test_classic_conf_gate_admits_only_with_the_key(self):
        ctx = risk_gates.GateContext(
            confidence=0.0, current_positions=[], trade_notional_usd=300.0,
            daily_pnl=0.0, market_volume_24h_usd=50_000_000.0, coin="APT",
            trade_side="short", has_binary_news_risk=False, equity=38000.0,
            total_open_notional=0.0, cohort_tag="aligned_short_live",
            primary_model="mechanical")
        blocked = {"pass": False, "reason": "confidence 0.00 < 0.65"}
        cfg = {"runner_entry_gate": {"cohort_admissions": {COHORT_KEY: 0.0}}}
        assert risk_gates._cohort_conf_admission(ctx, cfg, blocked, 0.65)["pass"]
        out = risk_gates._cohort_conf_admission(
            ctx, {"runner_entry_gate": {"cohort_admissions": {}}}, blocked, 0.65)
        assert out == blocked


class TestLedgerLaneTag:
    def _rows(self, tmp_path, monkeypatch):
        from hermes_trader import ledger
        path = tmp_path / "trades.jsonl"
        rows = [
            {"event": "OPEN", "coin": "APT", "side": "short", "entry_px": 8.12,
             "config_snapshot": {"lane": "aligned_short_live"}},
            {"event": "OPEN", "coin": "BTC", "side": "short", "entry_px": 100.0,
             "config_snapshot": {"regime": "down"}},
            {"event": "OPEN", "coin": "SOL", "side": "short", "entry_px": 99.0,
             "config_snapshot": {"lane": "aligned_short_live"}},
            "not json at all",
            {"event": "OPEN", "coin": None, "side": "short", "entry_px": 1.0},
            {"event": "CLOSE", "coin": "SOL", "side": "short", "entry_px": 99.0},
        ]
        path.write_text("\n".join(
            r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n",
            encoding="utf-8")
        monkeypatch.setattr(ledger, "LEDGER_FILE", str(path))
        return ledger

    def test_counts_only_tagged_unclosed(self, tmp_path, monkeypatch):
        ledger = self._rows(tmp_path, monkeypatch)
        assert ledger.count_open_with_lane("aligned_short_live") == 1
        assert ledger.count_open_with_lane("other_lane") == 0
        assert ledger.count_open_with_lane("") == 0

    def test_missing_ledger_is_zero_not_crash(self, tmp_path, monkeypatch):
        from hermes_trader import ledger
        monkeypatch.setattr(ledger, "LEDGER_FILE", str(tmp_path / "nope.jsonl"))
        assert ledger.count_open_with_lane("aligned_short_live") == 0

    def _write(self, tmp_path, monkeypatch, rows):
        from hermes_trader import ledger
        path = tmp_path / "trades.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                        encoding="utf-8")
        monkeypatch.setattr(ledger, "LEDGER_FILE", str(path))
        return ledger

    def test_same_price_reentry_is_visible(self, tmp_path, monkeypatch):
        # Go-live review 2026-10-31 regression: the old SET-based pairing let
        # one historical CLOSE poison every later OPEN at an identical
        # (coin, side, entry_px) — a same-price re-entry read 0 occupancy and
        # the lane could exceed max_lane_slots (over-admit direction).
        ledger = self._write(tmp_path, monkeypatch, [
            {"event": "OPEN", "coin": "BTC", "side": "short", "entry_px": 100.0,
             "config_snapshot": {"lane": "aligned_short_live"}},
            {"event": "CLOSE", "coin": "BTC", "side": "short", "entry_px": 100.0},
            {"event": "OPEN", "coin": "BTC", "side": "short", "entry_px": 100.0,
             "config_snapshot": {"lane": "aligned_short_live"}},
        ])
        assert ledger.count_open_with_lane("aligned_short_live") == 1

    def test_multiset_pairing_two_opens_one_close(self, tmp_path, monkeypatch):
        ledger = self._write(tmp_path, monkeypatch, [
            {"event": "OPEN", "coin": "BTC", "side": "short", "entry_px": 100.0,
             "config_snapshot": {"lane": "aligned_short_live"}},
            {"event": "OPEN", "coin": "BTC", "side": "short", "entry_px": 100.0,
             "config_snapshot": {"lane": "aligned_short_live"}},
            {"event": "CLOSE", "coin": "BTC", "side": "short", "entry_px": 100.0},
        ])
        assert ledger.count_open_with_lane("aligned_short_live") == 1
        # and the full cycle nets to zero, never negative
        with open(ledger.LEDGER_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(
                {"event": "CLOSE", "coin": "BTC", "side": "short",
                 "entry_px": 100.0}) + "\n")
        assert ledger.count_open_with_lane("aligned_short_live") == 0

    def test_open_snapshot_unchanged_without_lane(self, monkeypatch):
        from hermes_trader.agents.executor import build_open_config_snapshot
        base = build_open_config_snapshot("down", "dsl", 1.5, 2.0)
        assert "lane" not in base
        tagged = build_open_config_snapshot("down", "dsl", 1.5, 2.0,
                                            lane="aligned_short_live")
        assert tagged["lane"] == "aligned_short_live"
        assert {k: v for k, v in tagged.items() if k != "lane"} == base


class TestTapeEval:
    """The SHARED tape evaluator (refactor 2026-10-30, owner idea tying the
    lane arm to state_admission's short band, t_860f95f8). ONE boundary
    convention for every tape-armed consumer: drift band
    [btc24_min_pct, btc24_max_pct) — lower INCLUSIVE, upper EXCLUSIVE, the
    shape state_admission already used — vol_min_pct inclusive, net6h_max_pct
    inclusive. Missing data only ever REMOVES: a clause can never arm on a
    gap, and an UNSET key means the clause is OFF, not unbounded."""

    CFG = {"btc24_max_pct": -2.0, "vol_min_pct": 2.0, "net6h_max_pct": -2.0}

    def _ev(self, sc, cfg=None):
        from hermes_trader.agents.market_regime import tape_eval
        return tape_eval(sc, self.CFG if cfg is None else cfg)

    def test_band_is_half_open(self):
        assert self._ev({"drift": -2.0})["band_hit"] is False    # max EXCLUSIVE
        assert self._ev({"drift": -2.01})["band_hit"] is True
        cfg = dict(self.CFG, btc24_min_pct=-3.0)
        assert self._ev({"drift": -3.0}, cfg)["band_hit"] is True   # min INCLUSIVE
        assert self._ev({"drift": -3.01}, cfg)["band_hit"] is False

    def test_unset_band_is_off_not_unbounded(self):
        got = self._ev({"drift": -40.0, "vol": 9.0}, {"vol_min_pct": 2.0})
        assert got["band_hit"] is False and got["confirmed_dump"] is False

    def test_missing_scalar_never_arms(self):
        assert self._ev({"drift": None, "vol": 9.0})["confirmed_dump"] is False
        assert self._ev({"drift": -4.0, "vol": None})["confirmed_dump"] is False
        assert self._ev({"drift": -4.0})["fast_arm"] is False
        assert sorted(self._ev({"drift": -4.0})["missing"]) == ["net6h", "vol"]

    def test_clauses_are_independent(self):
        # deep drift + flat vol -> confirmed off, but the 6h onset still arms
        got = self._ev({"drift": -4.0, "vol": 1.0, "net6h": -2.0})
        assert got["confirmed_dump"] is False and got["fast_arm"] is True
        # net6h_max_pct unset -> the fast clause is not configured at all
        assert self._ev({"drift": -4.0, "net6h": -40.0},
                        {"btc24_max_pct": -2.0,
                         "vol_min_pct": 2.0})["fast_arm"] is False

    def test_malformed_bound_disables_its_own_clause(self):
        # garbage reads as "not configured": cannot arm, cannot crash — the
        # fail direction that only ever REMOVES entries
        got = self._ev({"drift": -4.0, "vol": 3.0, "net6h": -9.0},
                       {"btc24_max_pct": "nonsense", "vol_min_pct": 2.0,
                        "net6h_max_pct": None})
        assert got["band_hit"] is False and got["confirmed_dump"] is False
        assert got["fast_arm"] is False

    def test_same_scalars_opposite_readings(self):
        # THE reason the thresholds stay per-consumer: the lane wants the deep
        # dump, the state_admission short band wants MILD drift and refuses
        # exactly this tape.
        sc = {"drift": -4.2, "vol": 3.1}
        assert self._ev(sc)["band_hit"] is True
        assert self._ev(sc, {"btc24_min_pct": -2.0,
                             "btc24_max_pct": 0.0})["band_hit"] is False

    def test_depth_ceiling_is_a_second_reading_of_the_same_key(self):
        # band membership and "too deep to trade at all" are DIFFERENT
        # questions about btc24_min_pct, answered in one place (t_2e23804b).
        cfg = dict(self.CFG, btc24_min_pct=-4.0)
        assert self._ev({"drift": -4.78}, cfg)["depth_exceeded"] is True
        assert self._ev({"drift": -4.0}, cfg)["depth_exceeded"] is False  # inclusive
        assert self._ev({"drift": -2.5}, cfg)["depth_exceeded"] is False
        # the flag is inert unless the key is configured...
        assert self._ev({"drift": -40.0})["depth_exceeded"] is False
        # ...and a tape the band REJECTS for being too deep is not the same as
        # the ceiling: band_hit False, depth_exceeded True, both from one key.
        got = self._ev({"drift": -4.78, "vol": 3.1}, cfg)
        assert got["band_hit"] is False and got["depth_exceeded"] is True

    def test_ceiling_never_trips_on_a_missing_scalar(self):
        # a bound with no drift cannot call the tape deep (fail-open in the
        # direction of the arm; the lane itself fails closed on missing drift)
        assert self._ev({"drift": None, "vol": 3.0},
                        dict(self.CFG, btc24_min_pct=-4.0))["depth_exceeded"] is False


class TestLaneTapeStateStamp:
    """`live.tape_state` opts the lane into the t_860f95f8 phase label so lane
    and clause lines cross-read. LOG-ONLY (a candle gap never changes a
    verdict) and OFF by default (no candle read when the block is unset — the
    clause's own cost rule)."""

    def _hist(self):
        base = 1_700_000_000_000
        closes = ([100.0] * 30 + [97.0, 95.0, 92.0, 90.0, 88.0]
                  + [89.0, 92.0, 95.0, 97.0, 99.0] * 3)
        return [(base + i * 3_600_000, c) for i, c in enumerate(closes)]

    def test_off_by_default_costs_no_candle_read(self, monkeypatch, caplog):
        from hermes_trader.agents import market_regime

        def _boom(count=216, force=False):
            raise AssertionError("history fetched with tape_state unset")

        monkeypatch.setattr(market_regime, "btc_tape_history", _boom)
        got = _live_admit(monkeypatch, caplog, tape_drift=-4.2, tape_vol=3.1)
        assert len(got) == 1 and "tape_state" not in got[0]
        assert "tape_state=" not in _msgs(caplog)[0]

    def test_stamp_renders_on_spec_and_admit_line(self, monkeypatch, caplog):
        from hermes_trader.agents import market_regime
        monkeypatch.setattr(market_regime, "btc_tape_history",
                            lambda count=216, force=False: self._hist())
        got = _live_admit(monkeypatch, caplog, tape_drift=-4.2, tape_vol=3.1,
                          cfg=_live_cfg(live={"tape_state": {}}))
        stamp = got[0]["tape_state"]
        assert stamp.startswith("deep=") and "shallow=" in stamp
        assert stamp not in ("no-history", "malformed-history")
        assert f"tape_state={stamp}" in _msgs(caplog)[0]
        reason = risk_gates.build_aligned_short_lane_analysis(got[0])["reasoning"]
        assert f"tape_state={stamp}" in reason

    def test_history_gap_labels_and_still_admits(self, monkeypatch, caplog):
        from hermes_trader.agents import market_regime

        def _down(count=216, force=False):
            raise RuntimeError("candle feed down")

        monkeypatch.setattr(market_regime, "btc_tape_history", _down)
        got = _live_admit(monkeypatch, caplog, tape_drift=-4.2, tape_vol=3.1,
                          cfg=_live_cfg(live={"tape_state": {}}))
        assert len(got) == 1 and got[0]["tape_state"] == "no-history"


# ── ONSET arm (live.onset_arm) — t_d8b728bb follow-through / t_6fb2c227 ─────
# Native-tag full read 2026-11-18 (scratch/_whipsaw_live_key_read_20261118.py):
# entries taken while a DN breadth thrust was firing won 3W/3 +$20.74 with
# med MFE6 -7.16% (vs -3.31% without) — but ONLY as a shallow-side arm. As a
# depth-ceiling override the same cohort is 7W/12 net -$45.14 (the 11-14
# 23:37 burst=51 cluster = 4x -$15.86 squeeze stops). These pins encode that
# design: key default OFF = byte-identical; ceiling + bounce guard + own-flip
# freshness all still gate it; tracker failure never arms.


class TestLiveAdmitOnsetArm:
    def _tracker(self, monkeypatch, burst=12, flip_s=300.0,
                 flip_missing=False, boom=False):
        from hermes_trader.agents import perception as _p

        def _bc(window_s=1800.0, now=None):
            if boom:
                raise RuntimeError("tracker down")
            return burst

        def _fa(coin, now=None):
            return None if flip_missing else flip_s

        monkeypatch.setattr(_p, "dn_burst_count", _bc)
        monkeypatch.setattr(_p, "dn_flip_age_s", _fa)

    def test_key_absent_idle_line_byte_identical(self, monkeypatch, caplog):
        # Band unarmed (drift +0.5), key OFF: the idle line is the old text,
        # no onset suffix, and the tracker is never consulted.
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5)
        assert got == []
        m = _msgs(caplog)[0]
        assert "tape is not a dump" in m and "onset" not in m

    def test_onset_arms_outside_the_band(self, monkeypatch, caplog):
        self._tracker(monkeypatch, burst=12, flip_s=300.0)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          cfg=_live_cfg(live={"onset_arm": True}))
        assert len(got) == 1
        s = got[0]
        assert s["arm"] == "onset" and s["onset_burstcnt"] == 12
        assert s["onset_flip_age_m"] == 5.0
        assert any("arm=onset onset_burstcnt=12 onset_flip_age_m=5" in m
                   for m in _msgs(caplog))

    def test_burst_below_min_stays_idle(self, monkeypatch, caplog):
        self._tracker(monkeypatch, burst=3, flip_s=60.0)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          cfg=_live_cfg(live={"onset_arm": True}))
        assert got == []
        assert "onset arm: burstcnt=3" in _msgs(caplog)[0]

    def test_stale_own_flip_skips_candidate(self, monkeypatch, caplog):
        self._tracker(monkeypatch, burst=12, flip_s=90 * 60)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          cfg=_live_cfg(live={"onset_arm": True}))
        assert got == []
        assert any("onset arm" in m and "flip_age_m <= 60" in m
                   for m in _msgs(caplog))

    def test_untracked_coin_fails_closed(self, monkeypatch, caplog):
        self._tracker(monkeypatch, burst=12, flip_missing=True)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          cfg=_live_cfg(live={"onset_arm": True}))
        assert got == []
        assert any("untracked" in m for m in _msgs(caplog))

    def test_tracker_down_fails_closed(self, monkeypatch, caplog):
        self._tracker(monkeypatch, boom=True)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          cfg=_live_cfg(live={"onset_arm": True}))
        assert got == []
        assert "onset arm: burstcnt=-" in _msgs(caplog)[0]

    def test_depth_ceiling_gates_onset_too(self, monkeypatch, caplog):
        # The -$45.14 deep-onset cohort: burst fires but the tape sits UNDER
        # the ceiling -> the ceiling idle wins, onset is never consulted.
        self._tracker(monkeypatch, burst=51, flip_s=12 * 60)
        got = _live_admit(monkeypatch, caplog, tape_drift=-5.0,
                          cfg=_live_cfg(live={"onset_arm": True,
                                              "btc24_min_pct": -4.5}))
        assert got == []
        msg = _msgs(caplog)[0]
        assert "tape deeper than btc24_min_pct" in msg
        # t_bd66da2e wording fix: the idle line now names the MEASURED
        # reason (fresh-front squeeze stops + day-old grind), not the
        # false "dump is already old" story.
        assert "fresh-front" in msg and "day-old grind" in msg
        assert "dump is already old" not in msg

    def test_bounce_tag_annotates_on_onset(self, monkeypatch, caplog):
        # bounce tag never blocks (skip retired 2026-11-22) — an onset
        # entry during a 1h bounce ADMITS with the tag on the audit line.
        self._tracker(monkeypatch, burst=12, flip_s=60.0)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          tape_extra={"btc1h": +0.8, "drift_min12": -3.0},
                          cfg=_live_cfg(live={"onset_arm": True}))
        assert len(got) == 1 and "whip_bounce" in got[0]["whip_tags"]
        assert any("whip_tags=whip_bounce" in m for m in _msgs(caplog))

    def test_band_armed_path_untouched_by_key(self, monkeypatch, caplog):
        # Confirmed dump arms the band: arm label and spec fields identical
        # to key-off behaviour even while a thrust fires.
        self._tracker(monkeypatch, burst=12, flip_s=60.0)
        got = _live_admit(monkeypatch, caplog, tape_drift=-4.2,
                          cfg=_live_cfg(live={"onset_arm": True}))
        assert len(got) == 1
        assert got[0]["arm"] == "confirmed"
        assert "onset_burstcnt" not in got[0]

    def test_custom_thresholds_honoured(self, monkeypatch, caplog):
        self._tracker(monkeypatch, burst=4, flip_s=90 * 60)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          cfg=_live_cfg(live={"onset_arm": True,
                                              "onset_burst_min": 3,
                                              "onset_flip_max_min": 120}))
        assert len(got) == 1 and got[0]["arm"] == "onset"

    # ── Reviewer-pass pins (independent review 2026-11-18, sa-0-03300c76):
    # the probe-verified behaviours its coverage audit named as unpinned. ──

    def test_nan_flip_max_fails_closed_to_default(self, monkeypatch, caplog):
        # `age > NaN` is always False — unguarded this bypasses the freshness
        # gate and a 90-min stale flip ADMITS (reviewer probe). Must not.
        self._tracker(monkeypatch, burst=12, flip_s=90 * 60)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          cfg=_live_cfg(live={"onset_arm": True,
                                              "onset_flip_max_min": float("nan")}))
        assert got == []

    def test_garbage_burst_min_fails_closed(self, monkeypatch, caplog):
        for bad in ("abc", {}, None, float("nan")):
            self._tracker(monkeypatch, burst=12, flip_s=60.0)
            got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                              cfg=_live_cfg(live={"onset_arm": True,
                                                  "onset_burst_min": bad}))
            assert got == [], bad

    def test_flip_fn_raises_per_candidate_fails_closed(self, monkeypatch, caplog):
        self._tracker(monkeypatch, burst=12)
        from hermes_trader.agents import perception as _p

        def _boom(coin, now=None):
            raise RuntimeError("tracker rot")
        monkeypatch.setattr(_p, "dn_flip_age_s", _boom)
        got = _live_admit(monkeypatch, caplog, tape_drift=+0.5,
                          cfg=_live_cfg(live={"onset_arm": True}))
        assert got == []

    def test_band_gates_all_apply_on_onset_path(self, monkeypatch, caplog):
        # Onset arms the TAPE; it exempts nothing per candidate.
        self._tracker(monkeypatch, burst=12, flip_s=60.0)
        cfg = _live_cfg(live={"onset_arm": True})
        assert _live_admit(monkeypatch, caplog, tape_drift=+0.5, cfg=cfg,
                           cands=[_cand("A", bucket="nearx")]) == []
        assert _live_admit(monkeypatch, caplog, tape_drift=+0.5, cfg=cfg,
                           cands=[_cand("A", mom=-4.0)]) == []
        assert _live_admit(monkeypatch, caplog, tape_drift=+0.5, cfg=cfg,
                           open_coins=frozenset({"APT"})) == []
        now = int(time.time() * 1000)
        assert _live_admit(monkeypatch, caplog, tape_drift=+0.5, cfg=cfg,
                           last_ts={"APT": now - 60_000}) == []
        # ...while the identical setup with nothing in the way admits.
        assert len(_live_admit(monkeypatch, caplog, tape_drift=+0.5, cfg=cfg)) == 1


class TestSolidarityShadowLane:
    """Shorter-timeline solidarity shadow lane (board CEILING-SOLIDARITY
    t_6c8beaa5): a LABEL on the [aligned-short-lane][SHADOW] WOULD ADMIT line,
    never an admission input. Rule (measured on the lane accrual; dump-window
    cell +2.75%/trade vs baseline on the earlier record):
      BTC 1h <= -0.4 AND coin 1h <= min(BTC 1h, -0.5) AND low4h_age <= 15m
      AND coin BELOW its 15m VWAP (dist < 0, the no-bounce arm).
    allow -> 'shadow_lane=solidarity_short solidarity=allow(...)', miss ->
    'solidarity=deny(...)', any missing read -> 'solidarity=n/a'.
    """

    ATTRS = {"coin1h_net_pct": -1.42, "low4h_age_min": 0.0,
             "vwap15_dist_pct": -1.84}

    def setup_method(self):
        # The per-coin emit guard dedupes within a cycle; clear it per test so
        # APT's earlier emission does not mask the arm under test.
        risk_gates._as_lane_last_emit.clear()

    def _cand(self, **kw):
        c = dict(CAND[0])
        c.update(self.ATTRS)
        c.update(kw)
        return [c]

    def _patch_tf(self, monkeypatch, c4h=None, c1d=None):
        def fake(coin, interval, count, ttl):
            if interval == "4h":
                return _closes_candles(c4h or [200.0 - i for i in range(40)],
                                       step=14_400_000)
            if interval == "1d":
                return _closes_candles(c1d or [100.0 + i for i in range(40)],
                                       step=86_400_000)
            return None
        monkeypatch.setattr(perception, "_fetch_candles_sync", fake)

    # ── probe half: the SHORTER-TIMELINE inputs ride SHORT records only ──
    def test_probe_records_short_horizon_attrs(self, monkeypatch):
        self._patch_tf(monkeypatch)
        # 99 flat bars then the knife: 1h -5%, new 4h low (front 0) and the
        # close BELOW the 15m mean (the V-bounce has not reclaimed it).
        p = perception._aligned_short_probe(
            "TESTC", _closes_candles([100.0] * 99 + [95.0]), 95.0, 35.0,
            [_dn_hit(-5.0)], {"enabled": True}, _scan_config())
        assert p is not None
        assert p["coin1h_net_pct"] == pytest.approx(-5.0, abs=0.01)
        assert p["low4h_age_min"] == 0.0
        assert p["vwap15_dist_pct"] == pytest.approx(-3.39, abs=0.05)

    def test_early_long_record_has_no_solidarity_keys(self, monkeypatch):
        # The attrs are SHORT-only: the early-long accrual stays byte-identical
        # (same reason the 1d branch never pays the 5m read twice).
        self._patch_tf(monkeypatch)
        p = perception._aligned_short_probe(
            "TESTC", _closes_candles([100.0] * 99 + [107.0]), 107.0, 35.0,
            [_up_hit(7.0)], {"enabled": True, "early_long_enabled": True},
            _scan_config())
        assert p is not None and p["lane"] == "early_long"
        assert not any(k in p for k in ("coin1h_net_pct", "low4h_age_min",
                                        "vwap15_dist_pct"))

    def test_attrs_degrade_to_none_never_raise(self):
        # A zero-volume / unreadable slice is a no-opinion, not a crash.
        out = perception._solidarity_short_attrs(
            [Candle(t=0, o=1.0, h=1.0, l=1.0, c=1.0, v=0.0)])
        assert out["coin1h_net_pct"] is None
        assert out["low4h_age_min"] is None
        assert out["vwap15_dist_pct"] is None

        class _Bad:
            c, h, l, v = "x", None, None, None
        out2 = perception._solidarity_short_attrs([_Bad()] * 60)
        assert out2["coin1h_net_pct"] is None
        assert out2["vwap15_dist_pct"] is None

    def test_non_finite_candle_columns_degrade_to_none(self):
        # Reviewer F2: bare float() lets inf/nan ride the probe record; the
        # producer must filter them (the tag's finite parse then masks n/a).
        base = [Candle(t=i * 300_000, o=100.0, h=100.0, l=100.0, c=100.0,
                       v=1.0) for i in range(72)]
        inf_last = list(base[:-1]) + [Candle(
            t=71 * 300_000, o=100.0, h=100.0, l=100.0, c=float("inf"), v=1.0)]
        out = perception._solidarity_short_attrs(inf_last)
        assert out["coin1h_net_pct"] is None      # last close inf -> no read
        assert out["vwap15_dist_pct"] is None     # 15m mean poisoned by inf
        nan_vwap = list(base[:-1]) + [Candle(
            t=71 * 300_000, o=100.0, h=float("nan"), l=100.0, c=99.0, v=1.0)]
        out2 = perception._solidarity_short_attrs(nan_vwap)
        assert out2["vwap15_dist_pct"] is None

    # ── emitter half: the label ──
    def test_allow_tags_the_shadow_lane_cell(self, monkeypatch, caplog):
        assert _emit_lane(monkeypatch, caplog, cands=self._cand(),
                          tape_extra={"btc1h": -0.52}) == 1
        line = _msgs(caplog)[0]
        assert "shadow_lane=solidarity_short" in line
        assert ("solidarity=allow(btc1h:-0.52,coin1h:-1.42,"
                "front:0,vwap:-1.84)") in line
        assert line.index("shadow_lane=solidarity_short") < line.index(
            "— NOT admitting")

    def test_inclusive_boundaries_still_allow(self, monkeypatch, caplog):
        # BTC 1h == -0.4, coin 1h == min(BTC, -0.5) == -0.5, front == 15m:
        # all three at their inclusive edges; VWAP strictly below 0.
        c = self._cand(coin1h_net_pct=-0.50, low4h_age_min=15.0,
                       vwap15_dist_pct=-0.01)
        assert _emit_lane(monkeypatch, caplog, cands=c,
                          tape_extra={"btc1h": -0.40}) == 1
        assert "shadow_lane=solidarity_short" in _msgs(caplog)[0]

    @pytest.mark.parametrize("attrs,btc1h", [
        # BTC leg not deep enough (the lane's 24h band would be the only read)
        ({"coin1h_net_pct": -1.42, "low4h_age_min": 0.0,
          "vwap15_dist_pct": -1.84}, -0.35),
        # coin is NOT falling at least as hard as BTC (no solidarity)
        ({"coin1h_net_pct": -0.30, "low4h_age_min": 0.0,
          "vwap15_dist_pct": -1.84}, -0.52),
        # stale front: low4h_age > 15m — what is left is the rebound
        ({"coin1h_net_pct": -1.42, "low4h_age_min": 120.0,
          "vwap15_dist_pct": -1.84}, -0.52),
        # bounce already reclaimed the 15m mean
        ({"coin1h_net_pct": -1.42, "low4h_age_min": 0.0,
          "vwap15_dist_pct": 0.40}, -0.52),
        # strict below-VWAP: exactly the mean is the bounce, not the knife
        ({"coin1h_net_pct": -1.42, "low4h_age_min": 0.0,
          "vwap15_dist_pct": 0.0}, -0.52),
    ])
    def test_deny_arms(self, monkeypatch, caplog, attrs, btc1h):
        c = self._cand(**attrs)
        assert _emit_lane(monkeypatch, caplog, cands=c,
                          tape_extra={"btc1h": btc1h}) == 1
        line = _msgs(caplog)[0]
        assert "solidarity=deny(" in line
        assert "shadow_lane=solidarity_short" not in line
        assert line.index("solidarity=deny(") < line.index("— NOT admitting")

    def test_absent_attrs_are_byte_clean(self, monkeypatch, caplog):
        # Records that never carry the shorter-timeline reads (pre-deploy lane
        # rows, synthetic fixtures) stay byte-clean: no tag at all, so the
        # breadth/front tag-off pins keep their exact line layout.
        assert _emit_lane(monkeypatch, caplog, cands=list(CAND),
                          tape_extra={"btc1h": -0.52}) == 1
        assert "solidarity=" not in _msgs(caplog)[0]

    def test_unreadable_attrs_are_na_not_allow(self, monkeypatch, caplog):
        # A PRESENT-but-unreadable read is a no-opinion and says so: n/a.
        c = self._cand(coin1h_net_pct=None, low4h_age_min=None,
                       vwap15_dist_pct=None)
        assert _emit_lane(monkeypatch, caplog, cands=c,
                          tape_extra={"btc1h": -0.52}) == 1
        assert "solidarity=n/a" in _msgs(caplog)[0]

    def test_malformed_reads_are_na_never_raise(self, monkeypatch, caplog):
        c = self._cand(coin1h_net_pct="x")
        assert _emit_lane(monkeypatch, caplog, cands=c,
                          tape_extra={"btc1h": -0.52}) == 1
        assert "solidarity=n/a" in _msgs(caplog)[0]

    def test_tape_infinity_is_na(self, monkeypatch, caplog):
        assert _emit_lane(monkeypatch, caplog, cands=self._cand(),
                          tape_extra={"btc1h": "-Infinity"}) == 1
        assert "solidarity=n/a" in _msgs(caplog)[0]
        # Same malformed tape must not crash the OTHER tape tags either: the
        # whip guard degrades to untagged (no-opinion), never a TypeError.
        assert risk_gates.whip_guard_tags(
            "aligned_short",
            {"drift": "-Infinity", "drift_min12": "x", "btc1h": "-Infinity"}) == []
        assert "whip_bounce" in risk_gates.whip_guard_tags(
            "aligned_short", {"drift": 0.0, "btc1h": 0.8})

    @pytest.mark.parametrize("off", [False, "false", "FALSE"])
    def test_rollback_key_drops_tag_byte_clean(self, monkeypatch, caplog, off):
        cfg = {"enabled": True, "solidarity_tag": off}
        assert _emit_lane(monkeypatch, caplog, cands=self._cand(), cfg=cfg,
                          tape_extra={"btc1h": -0.52}) == 1
        line = _msgs(caplog)[0]
        assert "solidarity=" not in line
        assert "shadow_lane=solidarity_short" not in line

    def test_side_guard_alone_rejects_long_short_lane(self):
        # M6 survivor: CAND_L exercises the LANE gate (early_long), not the
        # SIDE gate. Pin the side check directly with lane=aligned_short +
        # side=LONG so deleting it turns this RED.
        assert risk_gates._solidarity_tag(
            dict(self.ATTRS), {"btc1h": -0.52}, {},
            "aligned_short", "LONG") == ""

    def test_long_side_never_tagged(self, monkeypatch, caplog):
        c = dict(CAND_L[0])
        c.update({"coin1h_net_pct": -1.42, "low4h_age_min": 0.0,
                  "vwap15_dist_pct": -1.84})
        assert _emit_lane(monkeypatch, caplog, cands=[c],
                          tape_extra={"btc1h": -0.52}) == 1
        assert "solidarity=" not in _msgs(caplog)[0]

    def test_label_never_reaches_live_admission(self, monkeypatch, caplog):
        # The live lane on the same tape still idles on the depth ceiling:
        # the shorter-timeline label is accrual-only by design.
        cfg = _live_cfg(live={"btc24_min_pct": -4.5})
        got = _live_admit(monkeypatch, caplog, cands=self._cand(),
                          cfg=cfg, tape_drift=-9.0, tape_net6h=-4.0,
                          tape_extra={"btc1h": -0.52, "low4h_age_min": 0,
                                      "drift_min12": -8.6})
        assert got == []
        assert any("deeper than btc24_min_pct" in m for m in _msgs(caplog))
