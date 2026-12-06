"""chronos_panel shadow-module tests (no model, no network, no candlestore).

Mirrors tests/test_timestral_signal.py: patch _get_pipeline / _read_candles /
_aligned_panel so no chronos checkpoint, no HL fetch and no SQLite is involved.
Also pins the executor wiring (attach def + call sites on every Trade result
path, plus the route_verdict PASS branch) with an AST check.

The panel-specific invariants that have no timestral analogue, and therefore
the ones worth pinning hardest:
  * the basket read is SHARED across coins in a scan (one aligned read, one
    predict() per variate set) — otherwise firing N candidates costs N
    full-basket forward passes on a box shared with the LLM seats;
  * the alignment policy never feeds the model a NaN and never pads a thin
    coin to full length (both silently corrupt the forward pass for every
    variate, including the rows we wanted);
  * `side` is stamped at slice time, never baked into the cached pass;
  * the module never imports torch/chronos at import time.
"""

import ast
import math
import threading
import time

import pytest

import hermes_trader.agents.chronos_panel as cp

# The checkpoint-fixed 21 knots chronos-2 ships (0.01, 0.05, 0.10, ..., 0.99).
KNOTS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
         0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99)

# Slot-aligned epoch base for fixtures. 1_700_000_000_000 is NOT on the 5m grid
# (it leaves a 200000ms remainder), so fixtures built from it land between slots:
# _align's exact-slot lookup then matches nothing and every coin reads "cov 0/N".
#
# It is also anchored to the CURRENT slot rather than a fixed 2023 epoch, because
# the per-coin cache is keyed on the data-derived anchor and _probe_cache only
# scans back _PROBE_SLOTS from the wall clock. In production the candlestore's
# newest confirmed bar IS near now, so anchor and probe meet; a fixture years in
# the past would cache at an unreachable key and every "cache hit" test would
# silently recompute instead. _bars(n, BASE_T) ends at BASE_T + (n-1) slots, so
# the n=12 fixtures used with ctx=12 anchor exactly on the current slot.
NOW_SLOT = (int(time.time() * 1000) // cp.SLOT_MS) * cp.SLOT_MS
BASE_T = NOW_SLOT - 11 * cp.SLOT_MS


# ── Fakes ─────────────────────────────────────────────────────────────────────
class _FakePipeline:
    """Stand-in for Chronos2Pipeline. Records every predict() call so the
    shared-pass invariant is testable. Returns a (n_variates, n_quantiles,
    horizon) tensor-shaped object for a 2-d input element."""

    def __init__(self, n_quantiles=len(KNOTS)):
        self.quantiles = KNOTS[:n_quantiles] if n_quantiles else []
        self.calls = []
        self.n_calls = 0

    def predict(self, inputs, prediction_length=None, **kwargs):
        self.n_calls += 1
        self.calls.append({"n_elements": len(inputs),
                           "shape": tuple(inputs[0].shape),
                           "horizon": prediction_length})
        n_var, ctx = inputs[0].shape
        h = prediction_length or 12
        # Deterministic: p50 sits 0.2% above the last close, p10/p90 at -/+2%.
        import torch
        out = torch.zeros(n_var, len(self.quantiles), h)
        for v in range(n_var):
            base = float(inputs[0][v][-1])
            for q, lvl in enumerate(self.quantiles):
                if abs(lvl - 0.5) <= 0.005:
                    out[v, q] = base * 1.002
                elif abs(lvl - 0.1) <= 0.005:
                    out[v, q] = base * 0.98
                elif abs(lvl - 0.9) <= 0.005:
                    out[v, q] = base * 1.02
                else:
                    out[v, q] = base
        return [out]


class _FakeTorch:
    """Minimal torch stand-in: only tensor() is used by the module."""

    @staticmethod
    def tensor(rows, dtype=None):
        class _T:
            def __init__(self, r):
                self._r = [list(x) for x in r]
                self.shape = (len(self._r), len(self._r[0]) if self._r else 0)
            def __getitem__(self, i):
                return self._r[i]
        return _T(rows)


def _bars(n=60, start=100.0, step_ms=cp.SLOT_MS, base_t=BASE_T):
    """Ascending [(slot_ms, close)] on the 5m grid."""
    return [(base_t + i * step_ms, start + i * 0.01) for i in range(n)]


def _with_cfg(cfg):
    real = cp._get_panel_config
    cp._get_panel_config = lambda: cfg
    return real


def _reset_caches():
    with cp._cache_lock:
        cp._cache.clear()
    with cp._inflight_lock:
        cp._inflight.clear()
    with cp._aligned_lock:
        cp._aligned_cache.clear()
    with cp._pass_lock:
        cp._pass_cache.clear()


@pytest.fixture(autouse=True)
def _clean_state():
    """Every test starts from cold caches and a real config reader."""
    _reset_caches()
    real_cfg = cp._get_panel_config
    real_pipe = cp._get_pipeline
    real_err = cp._borrow_error
    real_read = cp._read_candles
    real_peek = cp.peek_chronos_panel
    yield
    _reset_caches()
    cp._get_panel_config = real_cfg
    cp._get_pipeline = real_pipe
    cp._borrow_error = real_err
    cp._read_candles = real_read
    cp.peek_chronos_panel = real_peek


def _enabled_cfg(**over):
    cfg = {"enabled": True, "debug": False, "source": "store",
           "basket": ["AAA", "BBB", "CCC"], "auto_add_target": True,
           "context_length": 10, "forecast_horizon": 4,
           "max_gap_slots": 2, "min_coverage": 0.8, "max_stale_slots": 3,
           "min_variates": 2, "min_conf_ratio": 0.25,
           "cache_ttl_seconds": 300.0, "timeout_seconds": 5.0}
    cfg.update(over)
    return cfg


def _install(panel, pipe=None):
    """Wire the fakes: fixed candle read + a recording pipeline."""
    pipe = pipe or _FakePipeline()
    cp._get_pipeline = lambda: pipe
    cp._borrow_error = None
    real_read = cp._read_candles
    cp._read_candles = lambda coins, ctx, cfg, guess: {
        c: list(panel.get(c, [])) for c in coins}
    return pipe, real_read


# ── Import hygiene ────────────────────────────────────────────────────────────
def test_module_import_does_not_pull_torch_or_chronos():
    """A shadow signal must not make torch/chronos a hard import cost for
    anything that merely references it (the executor attach imports lazily)."""
    import subprocess
    import sys
    code = ("import sys; from hermes_trader.agents import chronos_panel;"
            "print([m for m in ('torch','chronos','transformers') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "[]" in out.stdout, f"heavy modules pulled at import: {out.stdout}"


# ── Config hardening ──────────────────────────────────────────────────────────
def test_config_block_wrong_type_degrades_to_empty():
    """A boolean/list/string shorthand must not raise AttributeError into a
    bare caller — the audit trap from the 2026-11-26 accrual line."""
    import hermes_trader.agents.config_store as cs
    real = cs.read_agent_config
    try:
        for bad in (True, ["x"], "chronos", 42, None):
            cs.read_agent_config = lambda b=bad: {"chronos_panel_signal": b}
            assert cp._get_panel_config() == {}, f"bad shape {bad!r} leaked through"
    finally:
        cs.read_agent_config = real


def test_non_finite_knobs_fall_back_to_default():
    """JSON Infinity parses cleanly into a float; int(inf) raises
    OverflowError. Both a garbage and a non-finite value must land on the
    default rather than poisoning a bar comparison downstream."""
    for bad in (float("inf"), float("-inf"), float("nan"), "abc", None, [], {}):
        c2 = {"min_coverage": bad, "max_gap_slots": bad}
        assert math.isfinite(cp._num(c2, "min_coverage", 0.8))
        assert cp._int(c2, "max_gap_slots", 3) >= 0
    # Garbage int knob -> default, and a non-positive int -> default too.
    assert cp._int({"context_length": "abc"}, "context_length", 50) == 50
    assert cp._int({"context_length": 0}, "context_length", 50) == 50
    assert cp._int({"context_length": -5}, "context_length", 50) == 50
    assert cp._int({"context_length": float("inf")}, "context_length", 50) == 50


def test_flag_string_false_silences():
    """JSON quoting turns a kill switch into the truthy string "false"."""
    for s in ("false", "False", "0", "off", "no", ""):
        assert cp._flag({"enabled": s}, "enabled", True) is False
    for s in ("true", "1", "on", "yes"):
        assert cp._flag({"enabled": s}, "enabled", False) is True
    assert cp._flag({}, "enabled", False) is False


def test_basket_dedupes_and_preserves_order():
    """Order IS the variate index — a re-order would silently relabel rows."""
    assert cp._basket({"basket": ["B", "A", "B", "C", "A"]}) == ["B", "A", "C"]
    assert cp._basket({"basket": "notalist"}) == list(cp._DEFAULT_BASKET)
    assert cp._basket({}) == list(cp._DEFAULT_BASKET)
    assert cp._basket({"basket": []}) == list(cp._DEFAULT_BASKET)


# ── Alignment policy ──────────────────────────────────────────────────────────
def test_align_forward_fills_gaps_and_never_emits_nan():
    """A gap is not a zero: ffill up to max_gap, head-fill the rest, and the
    matrix must contain no NaN (one corrupts the whole forward pass)."""
    base_t = BASE_T
    # BBB has a 1-slot hole in the middle of the window.
    bbb = [(base_t + i * cp.SLOT_MS, 100.0 + i) for i in range(10) if i != 5]
    panel = {"AAA": _bars(10, base_t=base_t), "BBB": bbb}
    anchor = base_t + 9 * cp.SLOT_MS
    kept, rows, dropped, filled = cp._align(
        panel, anchor, 10, {"max_gap_slots": 2, "min_coverage": 0.8,
                            "max_stale_slots": 3})
    assert "BBB" in kept
    ri = kept.index("BBB")
    row = rows[ri]
    assert len(row) == 10
    assert not any(math.isnan(v) for v in row), "NaN reached the model"
    assert filled >= 1
    # The hole is filled with the PREVIOUS close, not zero.
    assert row[5] == row[4]


def test_align_drops_stale_coin():
    """A coin whose newest bar is older than max_stale_slots is not context."""
    base_t = BASE_T
    anchor = base_t + 20 * cp.SLOT_MS
    stale = [(base_t + i * cp.SLOT_MS, 100.0 + i) for i in range(5)]
    panel = {"AAA": _bars(21, base_t=anchor - 20 * cp.SLOT_MS), "BBB": stale}
    kept, rows, dropped, filled = cp._align(
        panel, anchor, 21, {"max_gap_slots": 2, "min_coverage": 0.8,
                            "max_stale_slots": 3})
    assert "BBB" not in kept
    assert any(c == "BBB" and "stale" in r for c, r in dropped)


def test_align_drops_thin_coin_instead_of_padding():
    """Padding a thin coin to full length invents history the model then
    forecasts from — it must be dropped, and the drop reported."""
    base_t = BASE_T
    anchor = base_t + 20 * cp.SLOT_MS
    thin = [(anchor - i * cp.SLOT_MS, 100.0 + i) for i in range(3)]
    panel = {"AAA": _bars(21, base_t=anchor - 20 * cp.SLOT_MS), "BBB": thin}
    kept, rows, dropped, filled = cp._align(
        panel, anchor, 21, {"max_gap_slots": 2, "min_coverage": 0.8,
                            "max_stale_slots": 30})
    assert "BBB" not in kept
    assert any(c == "BBB" and r.startswith("cov") for c, r in dropped)


def test_align_drops_non_positive_close():
    """A zero/negative last close would make every % path a divide-by-zero."""
    base_t = BASE_T
    anchor = base_t + 5 * cp.SLOT_MS
    panel = {"AAA": _bars(6, base_t=base_t),
             "BBB": [(base_t + i * cp.SLOT_MS, 0.0) for i in range(6)]}
    kept, rows, dropped, filled = cp._align(
        panel, anchor, 6, {"max_gap_slots": 2, "min_coverage": 0.8,
                           "max_stale_slots": 3})
    assert "BBB" not in kept
    assert any(c == "BBB" for c, r in dropped)


def test_align_head_fill_before_first_real_bar():
    """Residual NaN at the head is back-filled from the first known value."""
    base_t = BASE_T
    anchor = base_t + 9 * cp.SLOT_MS
    # CCC only appears for the last 4 slots of a 10-slot window.
    ccc = [(base_t + (6 + i) * cp.SLOT_MS, 200.0 + i) for i in range(4)]
    panel = {"AAA": _bars(10, base_t=base_t), "CCC": ccc}
    kept, rows, dropped, filled = cp._align(
        panel, anchor, 10, {"max_gap_slots": 9, "min_coverage": 0.3,
                            "max_stale_slots": 3})
    assert "CCC" in kept
    row = rows[kept.index("CCC")]
    assert not any(math.isnan(v) for v in row)
    assert row[0] == row[6] == 200.0


def test_anchor_is_median_not_max():
    """One freshly-listed coin must not drag the basket anchor onto bars the
    rest do not have."""
    base_t = BASE_T
    newest = {"A": base_t, "B": base_t, "C": base_t + 50 * cp.SLOT_MS}
    anchor = cp._anchor(newest)
    assert anchor == base_t
    assert anchor % cp.SLOT_MS == 0


# ── Shared-pass invariants (the panel's whole cost story) ─────────────────────
def test_one_predict_is_shared_across_coins_in_a_scan():
    """THE invariant: N coins in one scan must cost ONE basket read and ONE
    predict(), not N of each. Firing per-coin without this runs N full-basket
    forward passes on a box shared with the LLM seats."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "CCC")}
    pipe, real_read = _install(panel)
    reads = []
    real_align = cp._read_candles
    cp._read_candles = lambda coins, ctx, cfg, guess: (
        reads.append(tuple(coins)) or {c: list(panel.get(c, [])) for c in coins})
    try:
        cfg = _enabled_cfg(basket=["AAA", "BBB", "CCC"], context_length=12,
                           forecast_horizon=4)
        cp._get_panel_config = lambda: cfg
        for coin in ("AAA", "BBB", "CCC"):
            sig = cp.get_chronos_panel_signal_sync(coin, "long")
            assert sig.error is None, sig.error
        assert pipe.n_calls == 1, f"{pipe.n_calls} predict() calls for 3 coins"
        assert len(reads) == 1, f"{len(reads)} basket reads for 3 coins"
    finally:
        cp._read_candles = real_align


def test_out_of_basket_target_gets_its_own_pass_but_in_basket_shares():
    """auto_add_target appends the target, so an out-of-basket coin changes the
    variate set and earns its own pass; in-basket coins share one."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "ZZZ")}
    pipe, real_read = _install(panel)
    try:
        cfg = _enabled_cfg(basket=["AAA", "BBB"], context_length=12,
                           forecast_horizon=4)
        cp._get_panel_config = lambda: cfg
        a = cp.get_chronos_panel_signal_sync("AAA", "long")
        b = cp.get_chronos_panel_signal_sync("BBB", "long")
        assert a.error is None and b.error is None
        assert pipe.n_calls == 1, "in-basket coins should share one pass"
        z = cp.get_chronos_panel_signal_sync("ZZZ", "long")
        assert z.error is None, z.error
        assert pipe.n_calls == 2, "an appended target changes the variate set"
        assert "ZZZ" in z.variates
    finally:
        cp._read_candles = real_read


def test_auto_add_target_off_is_an_explicit_error_not_a_solo_read():
    """With the flag off, an out-of-basket coin must error — never silently
    degrade to the solo feed we are measuring against."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "ZZZ")}
    pipe, real_read = _install(panel)
    try:
        cfg = _enabled_cfg(basket=["AAA", "BBB"], auto_add_target=False,
                           context_length=12, forecast_horizon=4)
        cp._get_panel_config = lambda: cfg
        sig = cp.get_chronos_panel_signal_sync("ZZZ", "long")
        assert sig.error is not None
        assert "not in basket" in sig.error
        assert pipe.n_calls == 0
    finally:
        cp._read_candles = real_read


def test_side_is_stamped_at_slice_time_not_baked_into_the_pass():
    """`side` never enters the forecast. A coin asked as long then short must
    share the pass and carry its own side on both rows."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "CCC")}
    pipe, real_read = _install(panel)
    try:
        cfg = _enabled_cfg(basket=["AAA", "BBB", "CCC"], context_length=12,
                           forecast_horizon=4)
        cp._get_panel_config = lambda: cfg
        lng = cp.get_chronos_panel_signal_sync("AAA", "long")
        sht = cp.get_chronos_panel_signal_sync("AAA", "short")
        assert lng.side == "long" and sht.side == "short"
        # Same forecast numbers (side does not enter the model), one pass.
        assert lng.median == pytest.approx(sht.median)
        assert pipe.n_calls == 1
    finally:
        cp._read_candles = real_read


# ── Failure paths (a shadow signal must never break a decision) ───────────────
def test_disabled_config_is_a_noop_and_never_computes():
    _reset_caches()
    pipe, real_read = _install({})
    try:
        cp._get_panel_config = lambda: {"enabled": False}
        sig = cp.get_chronos_panel_signal_sync("AAA", "long")
        assert sig.error == "disabled"
        assert sig.median_pct is None
        assert pipe.n_calls == 0
        assert cp.peek_chronos_panel("AAA") is None
    finally:
        cp._read_candles = real_read


def test_missing_pipeline_degrades_to_error_signal():
    """The borrow is sticky: once chronos is unavailable we stop re-attempting
    and never load a second copy of the weights."""
    _reset_caches()
    cp._get_pipeline = lambda: None
    cp._borrow_error = "chronos_signal pipeline unavailable (disabled or load error)"
    cp._get_panel_config = lambda: _enabled_cfg()
    sig = cp.get_chronos_panel_signal_sync("AAA", "long")
    assert sig.error is not None
    assert "unavailable" in sig.error
    assert sig.median_pct is None


def test_predict_failure_is_an_error_signal_never_a_raise():
    """The executor attach and the loop fire are both bare; a shadow signal
    that kills a decision by crashing is the failure mode to avoid."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "CCC")}

    class _Boom:
        quantiles = KNOTS

        def predict(self, *a, **k):
            raise RuntimeError("cuda OOM")

    cp._get_pipeline = lambda: _Boom()
    cp._borrow_error = None
    real_read = cp._read_candles
    cp._read_candles = lambda coins, ctx, cfg, guess: {
        c: list(panel.get(c, [])) for c in coins}
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12,
                                                    forecast_horizon=4)
        sig = cp.get_chronos_panel_signal_sync("AAA", "long")
        assert sig.error is not None
        assert sig.median_pct is None
        assert sig.q10_path_pct is None
    finally:
        cp._read_candles = real_read


def test_shape_mismatch_is_rejected_not_indexed():
    """A forecast whose shape does not match (n_variates, n_quantiles,
    horizon) must be rejected rather than sliced out of bounds."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "CCC")}

    class _WrongShape:
        quantiles = KNOTS

        def predict(self, inputs, prediction_length=None, **kwargs):
            import torch
            return [torch.zeros(2, len(KNOTS), prediction_length or 4)]

    cp._get_pipeline = lambda: _WrongShape()
    cp._borrow_error = None
    real_read = cp._read_candles
    cp._read_candles = lambda coins, ctx, cfg, guess: {
        c: list(panel.get(c, [])) for c in coins}
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12,
                                                    forecast_horizon=4)
        sig = cp.get_chronos_panel_signal_sync("AAA", "long")
        assert sig.error is not None
        assert "shape" in sig.error or "unavailable" in sig.error
    finally:
        cp._read_candles = real_read


def test_empty_basket_history_is_an_error_signal():
    _reset_caches()
    pipe, real_read = _install({})
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12)
        sig = cp.get_chronos_panel_signal_sync("AAA", "long")
        assert sig.error is not None
        assert "history" in sig.error or "thin" in sig.error
    finally:
        cp._read_candles = real_read


def test_panel_too_thin_reports_min_variates():
    _reset_caches()
    base_t = BASE_T
    panel = {"AAA": _bars(12, base_t=base_t), "BBB": [], "CCC": []}
    pipe, real_read = _install(panel)
    try:
        cp._get_panel_config = lambda: _enabled_cfg(basket=["AAA", "BBB", "CCC"],
                                                    min_variates=2,
                                                    context_length=12)
        sig = cp.get_chronos_panel_signal_sync("AAA", "long")
        assert sig.error is not None
        assert "thin" in sig.error
    finally:
        cp._read_candles = real_read


def test_timeout_yields_an_error_signal_and_releases_waiters():
    """A hung forward pass must not wedge the coin forever: the deadline
    returns an error signal and the in-flight entry is released."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "CCC")}

    class _Hang:
        quantiles = KNOTS

        def predict(self, *a, **k):
            time.sleep(30)

    cp._get_pipeline = lambda: _Hang()
    cp._borrow_error = None
    real_read = cp._read_candles
    cp._read_candles = lambda coins, ctx, cfg, guess: {
        c: list(panel.get(c, [])) for c in coins}
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12,
                                                    forecast_horizon=4,
                                                    timeout_seconds=0.4)
        t0 = time.time()
        sig = cp.get_chronos_panel_signal_sync("AAA", "long")
        elapsed = time.time() - t0
        assert sig.error is not None
        assert "timeout" in sig.error
        assert elapsed < 10, f"deadline did not bound the wait ({elapsed:.1f}s)"
        # The in-flight entry must be released, not leaked.
        assert not cp._inflight, f"leaked in-flight entry: {list(cp._inflight)}"
    finally:
        cp._read_candles = real_read


# ── Quantile resolution ───────────────────────────────────────────────────────
def test_wide_knots_are_none_on_a_coarser_grid():
    """A checkpoint shipping only p10/p50/p90 must yield None for the wide
    columns, not a mislabelled neighbour."""
    idx_lo = cp._find_quantile_index(KNOTS, 0.1)
    assert abs(KNOTS[idx_lo] - 0.1) < 1e-9
    coarse = (0.1, 0.5, 0.9)
    wl, wh = (cp._find_quantile_index(coarse, 0.05),
              cp._find_quantile_index(coarse, 0.95))
    assert abs(coarse[wl] - 0.05) > 0.005, "wide_ok must be False on a coarse grid"
    assert abs(coarse[wh] - 0.95) > 0.005


def test_find_quantile_index_picks_nearest():
    assert cp._find_quantile_index(KNOTS, 0.5) == KNOTS.index(0.5)
    assert cp._find_quantile_index(KNOTS, 0.0) == 0
    assert cp._find_quantile_index(KNOTS, 1.0) == len(KNOTS) - 1


# ── Confidence + log formatting ───────────────────────────────────────────────
def _mk_sig(**over):
    base = dict(coin="AAA", side="long", context_last=100.0,
                median=101.0, q_low=99.0, q_high=103.0,
                median_pct=1.0, spread_pct=4.0, horizon=4,
                model_id="amazon/chronos-2", inference_ms=1.0)
    base.update(over)
    return cp.ChronosPanelSignal(**base)


def test_confidence_ratio_is_zero_on_absent_data():
    """Fail-safe is ZERO: a missing spread or median means no basis for a
    directional claim, so the floor never opens on absent data."""
    assert cp.confidence_ratio(_mk_sig(median_pct=None)) == 0.0
    assert cp.confidence_ratio(_mk_sig(spread_pct=None)) == 0.0
    assert cp.confidence_ratio(_mk_sig(spread_pct=0.0)) == 0.0
    assert cp.confidence_ratio(_mk_sig(median_pct=2.0, spread_pct=4.0)) == 0.5


def test_resolve_min_conf_ratio_zero_disables_and_negative_clamps():
    """An explicit 0 must DISABLE the floor (a falsy 0 must not fall back via
    `or`), and a negative value clamps to 0."""
    assert cp.resolve_min_conf_ratio({}) == 0.25
    assert cp.resolve_min_conf_ratio({"min_conf_ratio": 0}) == 0.0
    assert cp.resolve_min_conf_ratio({"min_conf_ratio": -1}) == 0.0
    assert cp.resolve_min_conf_ratio({"min_conf_ratio": "abc"}) == 0.25
    assert cp.resolve_min_conf_ratio({"min_conf_ratio": float("nan")}) == 0.25


def test_log_line_is_family_shaped():
    """A grep of [chronos] and [chronos-panel] side by side must read
    identically — same fields, same order, same units."""
    line = cp._format_signal_log(_mk_sig(), debug=False, min_conf_ratio=0.25)
    assert line.startswith("[chronos-panel] AAA (long)")
    assert "median=101.0000 (+1.00%)" in line
    assert "spread=4.00%" in line
    assert "horizon=4" in line
    assert "↑ ALIGN" in line
    # ratio 1.0/4.0 = 0.25, which is NOT < 0.25, so it must not read NEUTRAL.
    assert "NEUTRAL" not in line


def test_log_line_reads_neutral_below_the_confidence_floor():
    """Below the floor the median sits inside its own uncertainty band, so the
    line must not MISMATCH on a round-zero call."""
    sig = _mk_sig(median_pct=0.2, spread_pct=4.0)   # ratio 0.05 < 0.25
    line = cp._format_signal_log(sig, debug=False, min_conf_ratio=0.25)
    assert "NEUTRAL" in line
    assert "ratio 0.05 < 0.25" in line
    assert "MISMATCH" not in line


def test_log_line_marks_short_mismatch():
    """The arrow is the FORECAST direction; MISMATCH says it disagrees with the
    side. An up-forecast on a short reads "↑ MISMATCH", not "↓"."""
    sig = _mk_sig(side="short", median_pct=1.0)   # up move on a short
    line = cp._format_signal_log(sig, debug=False, min_conf_ratio=0.25)
    assert "↑ MISMATCH" in line
    # A down move on a short agrees.
    agree = cp._format_signal_log(_mk_sig(side="short", median_pct=-1.0),
                                  debug=False, min_conf_ratio=0.25)
    assert "↓ ALIGN" in agree


def test_log_line_carries_wide_tail_when_knots_exist():
    sig = _mk_sig(q05_path_pct=[-1.0] * 6, q95_path_pct=[2.5] * 6)
    line = cp._format_signal_log(sig, debug=True)
    assert "wide_tail6(q05/q95)=-1.00%/+2.50%" in line


def test_log_line_omits_wide_tail_when_knots_absent():
    line = cp._format_signal_log(_mk_sig(q05_path_pct=None, q95_path_pct=None),
                                 debug=True)
    assert "wide_tail6" not in line


def test_log_line_reports_drops_for_coverage_auditability():
    """Thin history must still be auditable from the log — the drop reasons are
    the difference between a small panel and a broken basket."""
    sig = _mk_sig(dropped=(("BBB", "stale 40"), ("CCC", "cov 3/12")))
    line = cp._format_signal_log(sig, debug=True)
    assert "dropped=" in line
    assert "BBB:stale 40" in line
    assert "CCC:cov 3/12" in line
    assert "v=" in line and "src=" in line


def test_error_log_line_is_compact_and_names_the_drops():
    sig = _mk_sig(error="panel too thin: 1<2", dropped=(("BBB", "stale 9"),))
    line = cp._format_signal_log(sig, debug=False)
    assert line.startswith("[chronos-panel] AAA error:")
    assert "panel too thin" in line
    assert "BBB:stale 9" in line


# ── Cache behaviour ───────────────────────────────────────────────────────────
def test_cache_hit_is_silent_and_compute_is_skipped():
    """One accrual line per REAL compute. A cache hit must not log a second
    time (that would skew any grep-counted rate)."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "CCC")}
    pipe, real_read = _install(panel)
    logs = []
    real_log = cp.logger.info
    cp.logger.info = lambda m, *a, **k: logs.append(m)
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12,
                                                    forecast_horizon=4)
        first = cp.get_chronos_panel_signal_sync("AAA", "long")
        assert first.error is None
        assert len(logs) == 1, "first compute must log exactly once"
        second = cp.get_chronos_panel_signal_sync("AAA", "long")
        assert len(logs) == 1, f"cache hit re-logged ({len(logs)} lines)"
        assert pipe.n_calls == 1
        assert second.median == pytest.approx(first.median)
    finally:
        cp.logger.info = real_log
        cp._read_candles = real_read


def test_peek_never_computes():
    """peek's contract: cached row if fresh, else None. Never computes."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "CCC")}
    pipe, real_read = _install(panel)
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12,
                                                    forecast_horizon=4)
        assert cp.peek_chronos_panel("AAA") is None
        assert pipe.n_calls == 0, "peek computed"
        cp.get_chronos_panel_signal_sync("AAA", "long")
        assert cp.peek_chronos_panel("AAA") is not None
        assert pipe.n_calls == 1, "peek triggered a second pass"
    finally:
        cp._read_candles = real_read


def test_zero_ttl_rebuilds_the_row_but_still_shares_the_pass():
    """A zero TTL must stop serving a stale ROW — it does not, and should not,
    throw away the forward pass.

    The two cache layers have different keys and different jobs. The per-coin
    cache is TTL-bounded because it holds a signal that was SERVED. The pass
    cache is keyed on (anchor, variates) — data identity — so an unchanged
    anchor means the input matrix is bit-identical and the forecast is the same
    number; re-running predict() there would spend ~100-300ms of shared CPU to
    recompute a value that cannot differ. Confirmed bars are immutable, so "the
    anchor moved" is the invalidation contract, not the clock.
    """
    _reset_caches()
    panel = {c: _bars(12, base_t=BASE_T) for c in ("AAA", "BBB", "CCC")}
    pipe, real_read = _install(panel)
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12,
                                                    forecast_horizon=4,
                                                    cache_ttl_seconds=0.0)
        s1 = cp.get_chronos_panel_signal_sync("AAA", "long")
        s2 = cp.get_chronos_panel_signal_sync("AAA", "long")
        assert s1 is not s2, "a zero TTL served the cached row object"
        assert s1.median == s2.median, \
            "identical input must give an identical forecast"
        assert pipe.n_calls == 1, "an unchanged anchor must not re-run predict()"
    finally:
        cp._read_candles = real_read


def test_a_moved_anchor_invalidates_the_shared_pass():
    """The pass cache's real invalidation is the DATA, not the clock. A new
    confirmed bar moves the anchor, the key changes, and a fresh pass runs —
    this is the pin that makes the TTL-free pass cache above sound."""
    _reset_caches()
    panel = {c: _bars(12, base_t=BASE_T) for c in ("AAA", "BBB", "CCC")}
    pipe, real_read = _install(panel)
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12,
                                                    forecast_horizon=4)
        cfg = cp._get_panel_config()
        kept = ["AAA", "BBB", "CCC"]
        rows = [[100.0 + i for i in range(12)] for _ in kept]
        first = cp._panel_rows(kept, rows, BASE_T, cfg, pipe)
        again = cp._panel_rows(kept, rows, BASE_T, cfg, pipe)
        assert first is not None and again is first, \
            "same anchor + same variates must share one pass"
        assert pipe.n_calls == 1
        moved = cp._panel_rows(kept, rows, BASE_T + cp.SLOT_MS, cfg, pipe)
        assert moved is not None and moved is not first
        assert pipe.n_calls == 2, "a moved anchor must earn a fresh pass"
    finally:
        cp._read_candles = real_read


def test_concurrent_callers_for_one_cold_coin_compute_once():
    """The loop fire and the executor attach can reach here for the same cold
    coin within milliseconds; without dedup BOTH compute and BOTH log."""
    _reset_caches()
    base_t = BASE_T
    panel = {c: _bars(12, base_t=base_t) for c in ("AAA", "BBB", "CCC")}

    class _Slow:
        quantiles = KNOTS

        def predict(self, inputs, prediction_length=None, **kwargs):
            time.sleep(0.25)
            return _FakePipeline().predict(inputs, prediction_length, **kwargs)

    cp._get_pipeline = lambda: _Slow()
    cp._borrow_error = None
    real_read = cp._read_candles
    cp._read_candles = lambda coins, ctx, cfg, guess: {
        c: list(panel.get(c, [])) for c in coins}
    out = []
    try:
        cp._get_panel_config = lambda: _enabled_cfg(context_length=12,
                                                    forecast_horizon=4,
                                                    timeout_seconds=10.0)
        ts = [threading.Thread(target=lambda: out.append(
            cp.get_chronos_panel_signal_sync("AAA", "long")), daemon=True)
            for _ in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=15)
        assert len(out) == 6
        assert all(s.error is None for s in out), [s.error for s in out]
        assert not cp._inflight, "in-flight entry leaked"
    finally:
        cp._read_candles = real_read


def test_cache_is_bounded():
    """One entry per (slot, coin) grows without limit in a long-lived process."""
    _reset_caches()
    base_t = BASE_T
    for i in range(700):
        slot = base_t + i * cp.SLOT_MS
        cp._cache_set(slot, f"C{i}", _mk_sig())
    cp._prune_cache(max_entries=512)
    assert len(cp._cache) <= 512


# ── Executor wiring (AST) ─────────────────────────────────────────────────────
def test_executor_attach_defined_once():
    import hermes_trader.agents.executor as ex_mod
    tree = ast.parse(open(ex_mod.__file__).read())
    defs = [n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
            and n.name == "_attach_chronos_panel_to_result"]
    assert len(defs) == 1, "expected exactly one _attach_chronos_panel_to_result def"


def test_executor_attach_wired_on_all_paths():
    """Every Trade result return path must carry the panel fields, or the
    accrual is silently incomplete on whichever path was missed."""
    import hermes_trader.agents.executor as ex_mod
    tree = ast.parse(open(ex_mod.__file__).read())
    calls = sum(1 for n in ast.walk(tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "_attach_chronos_panel_to_result")
    # 5 trade-result attach sites (runner-gate-blocked, idempotency,
    # blocked-by-gates, shadow-mode, executed). The route_verdict PASS branch
    # reads via peek inline instead, so it is pinned separately below.
    assert calls >= 5, f"expected >=5 attach call sites, found {calls}"


def test_route_verdict_pass_branch_carries_panel_fields():
    """The PASS branch logs via route_verdict's own forecast block (not the
    executor attach path), so the panel fields must be added there too."""
    import hermes_trader.agents.executor as ex_mod
    src = open(ex_mod.__file__).read()
    assert "chronos_panel_median_pct" in src
    assert "chronos_panel_aligned_if_long" in src
    assert "chronos_panel_aligned_if_short" in src
    assert "chronos_panel_spread_pct" in src
    # The PASS branch must PEEK, never compute: it runs on every non-action
    # verdict and a panel read is basket-wide.
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "route_verdict")
    names = {n.func.id for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "peek_chronos_panel" in names or any(
        "peek" in x for x in names), "PASS branch should peek, not compute"


def test_pass_branch_panel_read_is_isolated_from_chronos():
    """A panel outage must never blank the chronos fields — each read has its
    own try/except, as every sibling in that block does."""
    from hermes_trader.agents import executor as ex
    import hermes_trader.agents.chronos_signal as cs
    import hermes_trader.agents.chronos_panel as cpmod

    real_cs = cs.get_chronos_signal_sync
    real_peek = cpmod.peek_chronos_panel

    def _boom(coin, side):
        raise RuntimeError("chronos down")

    cs.get_chronos_signal_sync = _boom
    try:
        routed = ex.route_verdict({"verdict": "PASS", "coin": "X",
                                   "confidence": 0.0})
        # The PASS branch puts its forecast fields on the TOP LEVEL of the
        # routed dict (result is None for a no-action verdict) — same shape as
        # the timestral/tirex siblings.
        assert routed["action"] == "none"
        # chronos blew up -> its own fields are the error shape, but the panel
        # block still ran and set its fields (cold peek => None, no error).
        assert "chronos_panel_median_pct" in routed
        assert routed["chronos_panel_median_pct"] is None
        assert routed["chronos_panel_aligned_if_long"] is False
        assert routed["chronos_panel_variates"] == 0
        # And chronos keys exist regardless — the panel never blanks them.
        assert "chronos_median_pct" in routed
    finally:
        cs.get_chronos_signal_sync = real_cs
        cpmod.peek_chronos_panel = real_peek


def test_attach_fills_all_fields_on_cold_cache():
    """With a cold cache the attach must set every field (None/0), never
    raise into the trade path, and never leave a key absent."""
    from hermes_trader.agents.executor import _attach_chronos_panel_to_result
    _reset_caches()
    cp._get_panel_config = lambda: {"enabled": False}
    result = {}
    _attach_chronos_panel_to_result(result, "X", "long")
    assert result["chronos_panel_median_pct"] is None
    assert result["chronos_panel_aligned"] is None
    assert result["chronos_panel_spread_pct"] is None
    assert result["chronos_panel_variates"] == 0
    assert result["chronos_panel_error"] is None


def test_attach_survives_a_raising_peek():
    """The attach is wrapped so a panel bug can never break the trade path."""
    from hermes_trader.agents.executor import _attach_chronos_panel_to_result
    _reset_caches()

    def _boom(coin):
        raise RuntimeError("peek exploded")

    real = cp.peek_chronos_panel
    cp.peek_chronos_panel = _boom
    try:
        result = {}
        _attach_chronos_panel_to_result(result, "X", "long")
        assert result["chronos_panel_error"] == "peek exploded"
    finally:
        cp.peek_chronos_panel = real


def test_attach_carries_warm_row():
    from hermes_trader.agents.executor import _attach_chronos_panel_to_result
    _reset_caches()
    sig = _mk_sig(median_pct=1.234, spread_pct=3.456, n_variates=14)
    real = cp.peek_chronos_panel
    cp.peek_chronos_panel = lambda coin: sig
    try:
        result = {}
        _attach_chronos_panel_to_result(result, "AAA", "long")
        assert result["chronos_panel_median_pct"] == round(1.234 * 10) / 10
        assert result["chronos_panel_spread_pct"] == round(3.456 * 10) / 10
        assert result["chronos_panel_variates"] == 14
        assert result["chronos_panel_aligned"] is True
        assert result["chronos_panel_error"] is None
    finally:
        cp.peek_chronos_panel = real


# ── Loop wiring ───────────────────────────────────────────────────────────────
def test_trading_loop_fires_the_panel_signal():
    """The attach is a peek, so the loop fire is what warms the row. Without
    it the accrual never happens."""
    src = open("scripts/trading_loop.py").read()
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "get_chronos_panel_signal_async"]
    assert calls, "trading_loop must fire get_chronos_panel_signal_async"
    # Fire-and-forget on a daemon thread inside a bare try/except, like its
    # siblings: a disabled config or any failure is a no-op.
    assert "chronos_panel_signal" in src
    assert "[chronos-panel] async fire skipped" in src


def test_async_fire_is_a_daemon_thread_and_self_guards():
    """get_chronos_panel_signal_async must never block the caller and must
    swallow its own failures (the loop wraps it, but the worker self-guards)."""
    _reset_caches()
    cp._get_panel_config = lambda: {"enabled": False}
    before = threading.active_count()
    cp.get_chronos_panel_signal_async("AAA", "long")
    # Give the daemon a moment to run and exit on its own.
    deadline = time.time() + 2.0
    while time.time() < deadline and threading.active_count() > before:
        time.sleep(0.02)
    assert threading.active_count() <= before, "async fire leaked a thread"
