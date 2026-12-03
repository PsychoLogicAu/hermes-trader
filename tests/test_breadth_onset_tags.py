"""Breadth-onset shadow tags (burstcnt / flip_age_m / retrace_pp) — t_d8b728bb.

Record-only attributes on the aligned-short-lane WOULD ADMIT line so the
NEXT dump's shadow book prices the breadth-onset variant natively
(offline sample was n=9, med MFE12 -3.59% vs lane ~-1.5: suggestion-grade,
accrual is the validator). These tests pin the EMIT side: default-on tags,
hot-rollback knob (aligned_short_lane.breadth_tags=false -> byte-clean
pre-tag line), degradation to '-' on missing input, and the perception
flip-tracker transition semantics. Nothing here can affect firing.
"""
import time

from hermes_trader.agents import perception, risk_gates
from hermes_trader.models.types import TriggerHit


def _hit(name: str, fired: bool) -> TriggerHit:
    return {"name": name, "score": 0.5, "reason": "test", "fired": fired}

CAND = [{"coin": "APT", "ts": 1792600000000, "mid": 8.12, "comp": 34.0,
         "side": "SHORT", "lane": "aligned_short", "variant": ["aligned_dn4h"],
         "mom6h_net": -6.3, "ema4h_fast": 8.02, "ema4h_slow": 8.44,
         "ema4h_pair": "8/21", "ema4h_dist_pct": -4.976,
         "ema4h_bucket": "deep"}]


def _emit(monkeypatch, caplog, tape_extra=None, lane_cfg=None, pre=None,
          cands=None):
    from hermes_trader.agents import market_regime
    _t = {"vol": 3.1, "drift": -4.2}
    _t.update(tape_extra or {})
    monkeypatch.setattr(market_regime, "btc_tape_activity",
                        lambda force=False: _t)
    caplog.set_level("WARNING", logger="hermes_trader.agents.risk_gates")
    risk_gates._as_lane_last_emit.clear()
    perception._dn_arm_prev.clear()
    perception._dn_flip_at.clear()
    perception._dn_flip_events.clear()
    if pre:
        pre()
    n = risk_gates.aligned_short_lane_emit(
        list(CAND if cands is None else cands),
        lane_cfg if lane_cfg is not None else {"enabled": True},
        open_coins=set(), slots_used=2, max_slots=8,
        conf_by_coin={"APT": 0.72})
    line = next(r.message for r in caplog.records
                if "aligned-short-lane" in r.getMessage())
    return n, line


class TestEmitTags:
    def test_defaults_degrade_to_dash(self, monkeypatch, caplog):
        n, line = _emit(monkeypatch, caplog)
        assert n == 1
        assert "burstcnt=0 flip_age_m=- retrace_pp=-" in line
        # front-clock stamp (t_bd66da2e): missing low4h_age_min -> dash/n/a
        assert "front_age_m=- front=n/a" in line

    def test_retrace_from_tape(self, monkeypatch, caplog):
        _n, line = _emit(monkeypatch, caplog,
                         tape_extra={"drift_min12": -4.35})
        assert "retrace_pp=+0.15" in line and "anti=-" in line

    def test_front_age_label_fresh_mid_stale(self, monkeypatch, caplog):
        for age, lab in ((0, "fresh"), (15, "fresh"), (16, "mid"),
                         (60, "mid"), (61, "stale"), (95, "stale")):
            caplog.clear()
            _n, line = _emit(monkeypatch, caplog,
                             tape_extra={"low4h_age_min": age})
            assert f"front_age_m={age} front={lab}" in line

    def test_front_age_long_lines_untouched(self, monkeypatch, caplog):
        # The stamp is scoped to aligned_short SHORT — the early_long door's
        # line must stay byte-identical.
        long_cand = dict(CAND[0], coin="LNG", side="LONG",
                         lane="early_long", mom6h_net=2.1)
        _n, line = _emit(monkeypatch, caplog, tape_extra={"low4h_age_min": 5},
                         cands=[long_cand])
        assert "front_age_m" not in line and "front=" not in line


    def test_burst_and_age_rendered(self, monkeypatch, caplog):
        def pre():
            now = time.time()
            perception.note_dn_arm_flips(
                [_hit("downtrendMomentum", True)], "APT", now=now)
            perception.note_dn_arm_flips(
                [_hit("downtrendMomentum", True)], "BTC",
                now=now + 5)
        _n, line = _emit(monkeypatch, caplog,
                         tape_extra={"drift_min12": -4.5}, pre=pre)
        assert "burstcnt=2 flip_age_m=0" in line

    def test_knob_off_is_byte_clean(self, monkeypatch, caplog):
        _n, line = _emit(monkeypatch, caplog, tape_extra={"drift_min12": -4.15},
                         lane_cfg={"enabled": True, "breadth_tags": False})
        assert "burstcnt" not in line and "retrace_pp" not in line
        assert "lane_priority=short_first#1 — NOT admitting" in line


class TestCeilingLegsTag:
    """Ceiling-legs re-open tag (t_6cea2cf8): record-only label on the
    SHADOW WOULD ADMIT line, scoped to deep tape, aligned_short SHORT. The
    measured rule: stale front (age>=60) OR fresh (age<=15) with drift<=-8
    AND net6h<=-2. Never a live gate; shallow tape stays byte-identical."""

    cfg = {"enabled": True, "live": {"btc24_min_pct": -4.5}}

    def _line(self, monkeypatch, caplog, tape_extra, lane_cfg=None, cands=None):
        _n, line = _emit(monkeypatch, caplog, tape_extra=tape_extra,
                         lane_cfg=lane_cfg if lane_cfg is not None else self.cfg,
                         cands=cands)
        return line

    def test_stale_front_allows_at_any_6h_depth(self, monkeypatch, caplog):
        # stale arm needs no net6h condition (the rule is stale OR fresh-legs):
        # pin a POSITIVE net6h too — the 12-03 tape hit drift -9.27/n6 +0.23.
        for n6, lab in ((-4.0, "allow(stale)"), (None, "allow(stale)"),
                        (3.0, "allow(stale)"), (0.0, "allow(stale)")):
            caplog.clear()
            extra = {"drift": -9.0, "low4h_age_min": 70}
            if n6 is not None:
                extra["net6h"] = n6
            line = self._line(monkeypatch, caplog, extra)
            assert f"ceiling_legs={lab}" in line, line
        caplog.clear()
        line = self._line(monkeypatch, caplog,
                          {"drift": -9.0, "low4h_age_min": 60})
        assert "ceiling_legs=allow(stale)" in line   # boundary inclusive

    def test_fresh_legs_allow_only_deep_dump(self, monkeypatch, caplog):
        for drift, n6, age, expect in (
                (-8.0, -2.0, 0, "allow(fresh@-8)"),      # all boundaries in
                (-8.0, -2.0, 15, "allow(fresh@-8)"),
                (-7.99, -2.0, 10, "deny"),                # shallower than legs
                (-9.0, -1.99, 10, "deny"),                # 6h has flattened
                (-9.0, -3.0, 16, "deny"),                 # mid front, not fresh
                (-9.0, -3.0, 30, "deny"),):
            caplog.clear()
            line = self._line(monkeypatch, caplog,
                              {"drift": drift, "net6h": n6,
                               "low4h_age_min": age})
            assert f"ceiling_legs={expect}" in line, (drift, n6, age, line)

    def test_missing_age_degrades_to_deny(self, monkeypatch, caplog):
        caplog.clear()
        line = self._line(monkeypatch, caplog, {"drift": -9.0, "net6h": -3.0})
        assert "ceiling_legs=deny" in line

    def test_shallow_tape_stays_byte_identical(self, monkeypatch, caplog):
        caplog.clear()
        line = self._line(monkeypatch, caplog,
                          {"drift": -4.0, "low4h_age_min": 70, "net6h": -3.0})
        assert "ceiling_legs" not in line

    def test_drift_at_ceiling_is_out_of_scope(self, monkeypatch, caplog):
        # 'deeper than btc24_min_pct' is strict: drift == ceiling is shallow.
        caplog.clear()
        line = self._line(monkeypatch, caplog,
                          {"drift": -4.5, "low4h_age_min": 70, "net6h": -3.0})
        assert "ceiling_legs" not in line

    def test_non_dict_tape_is_inert(self):
        # Docstring contract: malformed tape degrades to no tag, never raises.
        assert risk_gates._ceiling_legs_tag(
            "not-a-dict", "aligned_short", "SHORT", self.cfg) == ""  # type: ignore[arg-type]
        assert risk_gates._ceiling_legs_tag(
            ["x"], "aligned_short", "SHORT", self.cfg) == ""  # type: ignore[arg-type]

    def test_absent_or_malformed_ceiling_stays_byte_identical(self, monkeypatch, caplog):
        for cfg in ({"enabled": True},
                    {"enabled": True, "live": {"btc24_min_pct": "n/a"}}):
            caplog.clear()
            line = self._line(monkeypatch, caplog,
                              {"drift": -9.0, "low4h_age_min": 70},
                              lane_cfg=cfg)
            assert "ceiling_legs" not in line

    def test_knob_off_is_byte_clean(self, monkeypatch, caplog):
        # Hot rollback shapes: JSON false, numeric 0, string 'false'/'FALSE'.
        for off in (False, 0, "false", "FALSE"):
            cfg = dict(self.cfg, ceiling_legs_tag=off)
            caplog.clear()
            line = self._line(monkeypatch, caplog,
                              {"drift": -9.0, "low4h_age_min": 70},
                              lane_cfg=cfg)
            assert "ceiling_legs" not in line, (off, line)

    def test_long_lines_untouched(self, monkeypatch, caplog):
        long_cand = dict(CAND[0], coin="LNG", side="LONG", lane="early_long",
                         mom6h_net=2.1)
        caplog.clear()
        line = self._line(monkeypatch, caplog,
                          {"drift": -9.0, "low4h_age_min": 70},
                          cands=[long_cand])
        assert "ceiling_legs" not in line


class TestFlipTracker:
    def test_transition_semantics(self):
        perception._dn_arm_prev.clear()
        perception._dn_flip_at.clear()
        perception._dn_flip_events.clear()
        t0 = 1_800_000_000.0
        fired = [_hit("downtrendMomentum", True)]
        flat = [_hit("downtrendMomentum", False)]
        perception.note_dn_arm_flips(fired, "X", now=t0)
        perception.note_dn_arm_flips(fired, "X", now=t0 + 60)   # no double
        assert perception.dn_burst_count(3600.0, now=t0 + 60) == 1
        perception.note_dn_arm_flips(flat, "X", now=t0 + 120)
        perception.note_dn_arm_flips(fired, "X", now=t0 + 180)  # re-arm flips
        assert perception.dn_burst_count(3600.0, now=t0 + 180) == 2
        assert perception.dn_flip_age_s("X", now=t0 + 240) == 60.0
        assert perception.dn_flip_age_s("NOPE", now=t0 + 240) is None
        # window edge: both flips (t0, t0+180) are still INSIDE a 30-min
        # window at t0+240; they fall out only past t0+1800
        assert perception.dn_burst_count(1800.0, now=t0 + 240) == 2

    def test_other_arms_ignored(self):
        perception._dn_arm_prev.clear()
        perception._dn_flip_events.clear()
        perception.note_dn_arm_flips(
            [_hit("uptrendMomentum", True)], "Y", now=time.time())
        assert perception.dn_burst_count() == 0
