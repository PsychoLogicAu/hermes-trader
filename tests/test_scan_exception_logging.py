"""Regression coverage for scan exception logging (t_108dc8c6)."""

import logging
import traceback
from concurrent.futures import Future

import pytest

from hermes_trader.agents import perception


@pytest.mark.parametrize(
    ("exception", "expected_tail", "exception_type"),
    [
        (TimeoutError(), "TimeoutError:", TimeoutError),
        (RuntimeError("boom"), "RuntimeError: boom", RuntimeError),
    ],
    ids=["empty-timeout", "ordinary-message"],
)
def test_scan_exception_log_includes_class_message_and_traceback(
    monkeypatch, caplog, exception, expected_tail, exception_type
):
    universe = [
        {
            "coin": "TEST",
            "type": "perp",
            "dex": None,
            "dayNtlVlm": 1e9,
            "prevDayPx": 100.0,
            "midPx": 100.0,
        }
    ]
    monkeypatch.setenv("HERMES_MAX_MARKETS", "1")
    monkeypatch.setenv("HERMES_MAX_MARKETS_HIP3", "0")
    monkeypatch.setenv("HERMES_MAX_MARKETS_MOVERS", "0")
    monkeypatch.setenv("HERMES_UNIVERSE_SWEEP", "0")
    monkeypatch.setenv("HERMES_BATCH_SIZE", "1")
    monkeypatch.setenv("HERMES_BATCH_SLEEP", "0")
    monkeypatch.setattr(perception, "fetch_all_mids", lambda include_hip3=False: {"TEST": "100"})
    monkeypatch.setattr(perception, "get_universe", lambda include_hip3=False: universe)
    monkeypatch.setattr(
        "hermes_trader.agents.config_store.read_agent_config",
        lambda: {"enable_crypto": True, "enable_hip3": False},
    )
    monkeypatch.setattr(
        "hermes_trader.agents.oi_accrual.accrual_enabled", lambda cfg: False
    )
    monkeypatch.setattr(perception, "_get_data_gaps", lambda: 0)
    monkeypatch.setattr(perception, "_get_prefilter_drops", lambda: 0)

    class _FuturePool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, tb):
            return False

        def submit(self, fn, *args):
            future = Future()
            future.set_exception(exception)
            return future

    monkeypatch.setattr(perception, "ThreadPoolExecutor", _FuturePool)

    caplog.set_level(logging.INFO, logger=perception.logger.name)
    result = perception.scan_once(
        universe=universe,
        min_score=0,
        config={"scan": {}},
        parallel_workers=1,
    )

    assert result == []
    records = [
        record
        for record in caplog.records
        if record.name == perception.logger.name
        and "[scan] market scan #0 exception:" in record.getMessage()
    ]
    assert len(records) == 1
    record = records[0]
    message_tail = record.getMessage().split("exception:", 1)[1].strip()
    assert message_tail == expected_tail
    assert record.exc_info is not None
    assert record.exc_info[0] is exception_type
    formatted = "".join(traceback.format_exception(*record.exc_info))
    assert exception_type.__name__ in formatted
    if str(exception):
        assert str(exception) in formatted
    assert any(
        "(1 errors, 0 data-gaps)" in record.getMessage()
        for record in caplog.records
        if "[scan] scanned " in record.getMessage()
    )
