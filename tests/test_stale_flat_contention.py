"""Contention gate for the stale-flat timeout (port of upstream 43fcd9581781,
LIT post-mortem): the timeout's only purpose is freeing capital for QUEUED
candidates, which exist when the book is full. Below `stale_flat_min_positions`
(default 3) active trackers a stale-flat-eligible position keeps its
protect/stop/hard-timeout exits and rides. 0 restores the old unconditional
behavior. Hermetic: in-memory trackers, `_active_positions` manipulated
directly, no network, no sleeps (elapsed is faked via entry_time).
"""

from __future__ import annotations

import time

import pytest

from hermes_trader.agents import dsl_exit as dx
from hermes_trader.agents.dsl_exit import DSLTracker, ExitPolicy


@pytest.fixture(autouse=True)
def _isolated_registry(tmp_path, monkeypatch):
    """Point the DSL state file at a temp path; empty registry per test."""
    monkeypatch.setattr(dx, "DSL_STATE_FILE", str(tmp_path / "dsl_state.json"))
    with dx._registry_lock:
        dx._active_positions.clear()
    dx._loaded_from_disk = False
    yield
    with dx._registry_lock:
        dx._active_positions.clear()
    dx._loaded_from_disk = False


def _stale_pol(min_positions: int = 3, **kw) -> ExitPolicy:
    """500min-old positions breach the 480min stale window; 10_000min hard
    timeout and 20% loss caps stay out of the way unless a test wants them."""
    base: dict = dict(max_loss_pct=20.0, max_loss_roe_pct=20.0, protect_pct=1.25,
                      retrace_threshold=0.3, hard_timeout_minutes=10_000.0,
                      stale_flat_timeout_minutes=480.0,
                      stale_flat_min_positions=min_positions)
    base.update(kw)
    return ExitPolicy(**base)


def _stale_tracker(coin: str, pol: ExitPolicy, minutes_ago: float = 500.0) -> DSLTracker:
    """A long that never peaked: entry == peak, mark just below protect."""
    return DSLTracker(coin, "long", 100.0, time.time() - minutes_ago * 60, pol,
                      leverage=1)


def _fill_book(n: int, pol: ExitPolicy) -> None:
    for i in range(n):
        c = f"BK{i}"
        dx._active_positions[f"{c}_long"] = _stale_tracker(c, pol)


def test_single_tracker_below_floor_rides():
    """1 active tracker < floor 3: the stale-flat branch is suppressed and the
    position rides (no exit)."""
    pol = _stale_pol()
    _fill_book(1, pol)
    v = dx._active_positions["BK0_long"].check(100.1)
    assert not v.exit, v.reason
    assert "stale_flat" not in (v.reason or "")


def test_contended_book_fires_stale_flat():
    """3 active trackers >= floor 3: the same eligible position exits via
    stale_flat_timeout."""
    pol = _stale_pol()
    _fill_book(3, pol)
    v = dx._active_positions["BK0_long"].check(100.1)
    assert v.exit and "stale_flat" in v.reason, v.reason


def test_min_positions_zero_restores_unconditional():
    """stale_flat_min_positions=0: fires even with a single tracker (old
    pre-gate behavior)."""
    pol = _stale_pol(min_positions=0)
    _fill_book(1, pol)
    v = dx._active_positions["BK0_long"].check(100.1)
    assert v.exit and "stale_flat" in v.reason, v.reason


def test_gate_suppresses_only_stale_flat_branch():
    """With a book below the floor, the other exits still fire: max_loss on a
    breach and hard_timeout on an over-ager."""
    # max_loss: 3% spot loss >= 2% cap, 1 tracker only.
    pol = _stale_pol(max_loss_pct=2.0)
    _fill_book(1, pol)
    v = dx._active_positions["BK0_long"].check(97.0)
    assert v.exit and "max_loss" in v.reason, v.reason
    # hard_timeout: elapsed 500min >= 300min cap, 1 tracker only.
    pol = _stale_pol(hard_timeout_minutes=300.0)
    _fill_book(1, pol)
    v = dx._active_positions["BK0_long"].check(100.1)
    assert v.exit and "hard_timeout" in v.reason, v.reason


def test_min_positions_survives_state_roundtrip():
    """_tracker_to_dict/_tracker_from_dict carry the new key; a legacy state
    record without it rehydrates to the default 3."""
    pol = _stale_pol(min_positions=5)
    t = _stale_tracker("RT", pol)
    t2 = dx._tracker_from_dict(dx._tracker_to_dict(t))
    assert t2.policy.stale_flat_min_positions == 5
    legacy = dx._tracker_to_dict(t)
    legacy["policy"].pop("stale_flat_min_positions")
    t3 = dx._tracker_from_dict(legacy)
    assert t3.policy.stale_flat_min_positions == 3


def test_policy_from_config_threads_min_positions(monkeypatch):
    """_policy_from_config reads the key out of the dsl_exit config block:
    explicit value, absent -> default 3, explicit 0 preserved."""
    import hermes_trader.agents.config_store as cs
    monkeypatch.setattr(cs, "read_agent_config",
                        lambda: {"dsl_exit": {"stale_flat_min_positions": 7}})
    assert dx._policy_from_config().stale_flat_min_positions == 7
    monkeypatch.setattr(cs, "read_agent_config", lambda: {"dsl_exit": {}})
    assert dx._policy_from_config().stale_flat_min_positions == 3
    monkeypatch.setattr(cs, "read_agent_config",
                        lambda: {"dsl_exit": {"stale_flat_min_positions": 0}})
    assert dx._policy_from_config().stale_flat_min_positions == 0


def test_entry_path_threads_min_positions(monkeypatch):
    """maybe_execute must pass stale_flat_min_positions from the dsl_exit config
    block into the ExitPolicy it registers — the entry path used to drop the key
    and silently register the dataclass default 3 even when the config pinned a
    different value. Drives the real call site (register_position recorder)."""
    from test_cleanup import _analysis, _exec_baseline

    base_dsl = {
        "max_loss_pct": 2.0, "max_loss_roe_pct": 30.0,
        "protect_pct": 0.5, "retrace_threshold": 0.3,
        "hard_timeout_minutes": 180.0,
    }

    def _run(dsl_extra):
        dsl = dict(base_dsl)
        dsl.update(dsl_extra)
        ex, _, _ = _exec_baseline(monkeypatch, {"dsl_exit": dsl})
        seen = {}

        def _rec(*a, **k):
            seen.update(k)

        monkeypatch.setattr(ex, "register_position", _rec)
        r = ex.maybe_execute(_analysis())
        assert r["executed"] is True, r
        assert seen.get("policy") is not None, "register_position not called"
        return seen["policy"]

    assert _run({"stale_flat_min_positions": 7}).stale_flat_min_positions == 7
    assert _run({}).stale_flat_min_positions == 3
    assert _run({"stale_flat_min_positions": 0}).stale_flat_min_positions == 0
    # Malformed / non-finite values fail open to the default instead of raising
    # after the order has been placed (canonical _policy_from_config fallback).
    for bad in ("banana", float("nan"), float("inf")):
        assert _run({"stale_flat_min_positions": bad}).stale_flat_min_positions == 3


def _exit_policy_offenders(source: str, path: str) -> list:
    """AST scan for ExitPolicy(...) constructions that do not name all 19
    fields. Live tracker-policy constructions must use keywords for every
    field; bare no-arg ExitPolicy() defaults are fine; positional args or **
    expansion are flagged because they cannot be verified statically. Direct
    import aliases (`from ... import ExitPolicy as EP`) are resolved so an
    alias cannot evade the scan. The one intended partial construction — the
    effective_max_loss_from_config liquidation-clamp maths helper — must use
    exactly its six intended kwargs. Dynamic construction (getattr/importlib)
    is outside static reach; the maybe_execute wiring test covers the real
    entry path."""
    import ast
    from dataclasses import fields

    all_fields = {f.name for f in fields(ExitPolicy)}
    helper_fields = {
        "max_loss_pct", "max_loss_roe_pct", "atr_stop_enabled", "atr_stop_mult",
        "atr_stop_floor_pct", "atr_stop_ceiling_pct",
    }
    tree = ast.parse(source)
    constructor_names = {"ExitPolicy"}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name == "ExitPolicy":
                    constructor_names.add(a.asname or a.name)
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_ctor = (
            (isinstance(func, ast.Name) and func.id in constructor_names)
            or (isinstance(func, ast.Attribute) and func.attr == "ExitPolicy")
        )
        if not is_ctor:
            continue
        if not node.args and not node.keywords:
            continue  # bare ExitPolicy() -> dataclass defaults
        kws = {k.arg for k in node.keywords if k.arg}
        has_star = any(k.arg is None for k in node.keywords)
        parent, enclosing = parents.get(node), None
        while parent is not None:
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
                enclosing = parent.name
                break
            parent = parents.get(parent)
        if not node.args and not has_star and kws == all_fields:
            continue
        if (enclosing == "effective_max_loss_from_config"
                and not node.args and not has_star and kws == helper_fields):
            continue
        offenders.append(
            f"{path}:{node.lineno} ({enclosing}) missing={sorted(all_fields - kws)}"
            + (" POSITIONAL/**" if node.args or has_star else ""))
    return offenders


def test_tracker_policy_constructions_name_every_field():
    """Live tracker-policy constructions in hermes_trader/ must name all 19
    ExitPolicy fields. Offline backtest/replay scripts under scripts/
    (band_snapback_backtest.py, phase3_replay.py) build their own partial
    policies and are intentionally out of scope: adding the missing fields
    would change backtest exit semantics (e.g. deep_release), a separate
    decision."""
    import pathlib

    root = pathlib.Path(dx.__file__).resolve().parent.parent  # hermes_trader/
    offenders = []
    for path in sorted(root.rglob("*.py")):
        offenders.extend(_exit_policy_offenders(path.read_text(), str(path)))
    assert not offenders, "\n".join(offenders)


def test_exit_policy_pin_catches_aliased_positional_and_star_constructions():
    """Regression pins for the scan itself: an import alias, positional args,
    or ** expansion must not evade it; a full 19-kwarg aliased call and a bare
    default construction must pass."""
    from dataclasses import fields

    all_fields = {f.name for f in fields(ExitPolicy)}
    partial = ", ".join(f"{n}=1" for n in sorted(all_fields - {"stale_flat_min_positions"}))
    full = ", ".join(f"{n}=1" for n in sorted(all_fields))
    imp = "from hermes_trader.agents.dsl_exit import ExitPolicy as EP\n"
    lit = _exit_policy_offenders(
        "from hermes_trader.agents.dsl_exit import ExitPolicy\n"
        f"p = ExitPolicy({partial})\n", "<synthetic>")
    assert lit and "stale_flat_min_positions" in lit[0]
    aliased = _exit_policy_offenders(imp + f"p = EP({partial})\n", "<synthetic>")
    assert aliased and "stale_flat_min_positions" in aliased[0]
    assert _exit_policy_offenders(imp + f"p = EP({full})\n", "<synthetic>") == []
    assert _exit_policy_offenders(
        "from hermes_trader.agents.dsl_exit import ExitPolicy\np = ExitPolicy(1, 2)\n",
        "<synthetic>")
    assert _exit_policy_offenders(
        "from hermes_trader.agents.dsl_exit import ExitPolicy\np = ExitPolicy(**cfg)\n",
        "<synthetic>")
    assert _exit_policy_offenders(
        "from hermes_trader.agents.dsl_exit import ExitPolicy\np = ExitPolicy()\n",
        "<synthetic>") == []


@pytest.mark.parametrize("raw_field,raw_value", [
    ("max_loss_pct", True), ("max_loss_pct", " 5.35"),
    ("stale_flat_min_positions", True), ("stale_flat_min_positions", 1.5),
    ("consecutive_breaches_required", True),
    ("consecutive_breaches_required", 1.5),
    ("floor_exit_grace_sec", True), ("floor_exit_grace_sec", False),
    ("atr_stop_enabled", 1), ("atr_stop_enabled", None),
    ("noise_band_enabled", 1),
    ("phase2_tiers", True), ("phase2_tiers", ["not-a-tier"]),
    ("stale_flat_deep_release", []),
    ("stale_flat_deep_release", True),
    ("stale_flat_deep_release", {"depth_pct": " 2"}),
    ("stale_flat_deep_release", {"enabled": True, "depth_pct": 2, "extra": 1}),
])
def test_raw_policy_values_are_validated_before_coercion(raw_field, raw_value):
    rec = {
        "coin": "UNI", "side": "long", "entry_time": 1000.0,
        "entry_px": 6.9493, "leverage": 1,
        "policy": {raw_field: raw_value},
    }
    try:
        tracker = dx._tracker_from_dict(rec)
    except ValueError:
        tracker = None
    assert tracker is None
