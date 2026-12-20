"""Guard: non-dict top-level agent config must fail mode-off, never raise."""


def test_non_dict_config_is_mode_off(monkeypatch):
    from hermes_trader.agents import executor

    monkeypatch.setattr(executor, "read_agent_config", lambda: [])
    r = executor.maybe_execute({"id": "probe"})
    assert r["executed"] is False
    assert r["mode"] == "OFF"
    assert r["reason"] == "mode_off"
