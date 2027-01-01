"""Fail-closed primary response attribution and direct executor guards."""

from hermes_trader.agents import executor


def _analysis(**over):
    value = {
        "id": "attribution-1", "coin": "BTC", "verdict": "LONG",
        "side": "long", "confidence": 0.7, "composite_score": 50,
        "slow_burn_count": 2, "ai_down": False,
    }
    value.update(over)
    return value


def _mismatch(**over):
    value = _analysis(
        primary_model=None,
        primary_model_configured="configured-seat",
        primary_response_model="other-seat",
        primary_attribution_verified=False,
    )
    value.update(over)
    return value


def _refusal(monkeypatch, analysis, config=None):
    monkeypatch.setattr(
        executor, "read_agent_config",
        lambda: config or {"mode": "LIVE", "override_requires_ai": False},
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("gate/order path reached despite attribution refusal")

    monkeypatch.setattr(executor, "eval_all_gates", forbidden)
    monkeypatch.setattr(executor, "place_hl_order", forbidden)
    return executor.maybe_execute(analysis)


def test_executor_refuses_confirmed_mismatch_before_gates(monkeypatch):
    result = _refusal(monkeypatch, _mismatch())
    assert result["executed"] is False
    assert result["reason"] == "primary_attribution_mismatch"


def test_executor_refuses_missing_identity(monkeypatch):
    analysis = _analysis(
        primary_model=None,
        primary_model_configured="configured-seat",
        primary_response_model=None,
        primary_attribution_verified=None,
    )
    result = _refusal(monkeypatch, analysis)
    assert result["executed"] is False
    assert result["reason"] == "primary_attribution_unverified"


def test_attribution_refusal_cannot_be_override_requires_ai_bypass(monkeypatch):
    analysis = _mismatch(
        verdict="PASS", side=None, composite_score=100,
        primary_attribution_verified=False,
    )
    result = _refusal(
        monkeypatch, analysis,
        {"mode": "LIVE", "override_requires_ai": False,
         "composite_force_execute": True, "force_execute_composite": 40},
    )
    assert result["executed"] is False
    assert result["reason"] == "primary_attribution_mismatch"


def test_attribution_policy_verified_legacy_and_failure_pass_controls():
    verified = _analysis(
        primary_model="configured-seat",
        primary_model_configured="configured-seat",
        primary_response_model="configured-seat",
        primary_attribution_verified=True,
    )
    assert executor._primary_attribution_error(verified) is None
    assert executor._primary_attribution_error(_analysis(primary_model="chat")) is None
    failure_pass = _analysis(
        verdict="PASS", side=None, ai_down=True,
        primary_model=None, primary_model_configured="configured-seat",
        primary_response_model=None, primary_attribution_verified=None,
    )
    assert executor._primary_attribution_error(failure_pass) is None
    explicit_failure = _analysis(
        primary_model=None, primary_model_configured="configured-seat",
        primary_response_model="configured-seat",
        primary_attribution_verified=False,
    )
    assert executor._primary_attribution_error(explicit_failure) == "primary_attribution_mismatch"


def test_verified_metadata_raw_whitespace_mismatch_is_refused(monkeypatch):
    analysis = _analysis(
        primary_model="configured-seat",
        primary_model_configured="configured-seat",
        primary_response_model=" configured-seat ",
        primary_attribution_verified=True,
    )
    assert executor._primary_attribution_error(analysis) == "primary_attribution_mismatch"
    assert executor._primary_attribution_verified(analysis) is False
    result = _refusal(monkeypatch, analysis)
    assert result["executed"] is False
    assert result["reason"] == "primary_attribution_mismatch"
    snapshot = executor._resolve_decision_snapshot(
        analysis, {"min_ai_confidence": 0.3},
    )
    assert snapshot["primary_model"] == ""
    assert snapshot["primary_profile"] == {}


def test_unverified_identity_does_not_fall_back_in_result_or_ledger_path():
    analysis = _mismatch(cohort_tag="seat-cohort")
    result = {}
    executor._attach_llm_context_to_result(result, analysis)
    assert result["llm_model"] is None
    markers = executor.open_path_markers(analysis)
    assert markers is None or "model" not in markers


def test_direct_snapshot_resolution_does_not_use_unverified_profile():
    snapshot = executor._resolve_decision_snapshot(
        _mismatch(), {"min_ai_confidence": 0.3},
    )
    assert snapshot["primary_model"] == ""
    assert snapshot["primary_profile"] == {}
    failure_pass = _analysis(
        verdict="PASS", side=None, ai_down=True,
        primary_model="configured-seat", primary_model_configured="configured-seat",
        primary_response_model=None, primary_attribution_verified=None,
    )
    failure_snapshot = executor._resolve_decision_snapshot(
        failure_pass, {"min_ai_confidence": 0.3},
    )
    assert failure_snapshot["primary_model"] == ""
    assert failure_snapshot["primary_profile"] == {}


def test_direct_close_route_refuses_unverified_identity_before_side_effects(monkeypatch):
    analysis = _mismatch(verdict="CLOSE", side=None, ai_down=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("unverified CLOSE reached a close/warmup path")

    monkeypatch.setattr(executor, "_deferred_route_warmup_required", forbidden)
    monkeypatch.setattr(executor, "_ai_close_slot_defer_check", forbidden)
    result = executor.route_verdict(analysis, close_fn=forbidden)
    assert result["action"] == "none"
    assert result["reason"] == "primary_attribution_mismatch"
    assert result["result"] is None


def test_direct_close_route_refuses_missing_identity_before_side_effects(monkeypatch):
    analysis = _analysis(
        verdict="CLOSE", side=None, ai_down=False,
        primary_model=None, primary_model_configured="configured-seat",
        primary_response_model=None, primary_attribution_verified=None,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("missing-identity CLOSE reached a close/warmup path")

    monkeypatch.setattr(executor, "_deferred_route_warmup_required", forbidden)
    monkeypatch.setattr(executor, "_ai_close_slot_defer_check", forbidden)
    result = executor.route_verdict(analysis, close_fn=forbidden)
    assert result["action"] == "none"
    assert result["reason"] == "primary_attribution_unverified"
    assert result["result"] is None


def test_metadata_bearing_failure_pass_blocks_override_opt_out(monkeypatch):
    from hermes_trader.agents import shadow_signals

    monkeypatch.setattr(shadow_signals, "enforce_signals", lambda *a, **k: None)
    analysis = _analysis(
        verdict="PASS", side=None, confidence=0.0, ai_down=True,
        primary_model="configured-seat",
        primary_model_configured="configured-seat",
        primary_response_model="configured-seat",
        primary_attribution_verified=True,
        composite_score=100, slow_burn_count=2,
    )
    result = _refusal(
        monkeypatch, analysis,
        {"mode": "LIVE", "override_requires_ai": False,
         "composite_force_execute": True, "force_execute_composite": 40},
    )
    assert result["executed"] is False
    assert result["reason"] == (
        "override_blocked_ai_down (research failed; PASS is an error, not a verdict)"
    )
