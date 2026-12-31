"""Test isolation: redirect agent state files to a throwaway temp dir BEFORE any
hermes module imports, so a test can never read or truncate the live
.agent-memory.json / .agent-config.json (a pytest run wiped live trading state
on 2026-06-15). This runs at conftest import — before test modules are collected,
hence before memory.py / config_store.py freeze their module-level paths.

2026-08-23: the ledger got the same treatment late. A pytest run in the
container (root-level test files, root conftest without this isolation) wrote
fixture OPEN/CLOSE rows — order_id OID1, ARB short @ 0.11684, +$11.5616 × 2 —
into the live /app/log/trades.jsonl (bind-mounted rw to trader-logs/),
poisoning the daily report's realized-PnL by ~$23. The tests mock the exchange
and the outcome store but NOT the ledger module, so every un-mocked
record_open/record_close hit the real file. HERMES_LEDGER_FILE is read at
ledger.py import time, so it must be set here, before collection.
"""

import os
import tempfile

import pytest

_tmp = tempfile.mkdtemp(prefix="hermes-test-state-")
# Force (not setdefault): even if the dev shell exports these, tests must use
# disposable paths.
os.environ["HERMES_AGENT_MEMORY_FILE"] = os.path.join(_tmp, ".agent-memory.json")
os.environ["HERMES_AGENT_CONFIG_FILE"] = os.path.join(_tmp, ".agent-config.json")
os.environ["HERMES_DSL_STATE_FILE"] = os.path.join(_tmp, ".dsl-state.json")
os.environ["HERMES_LEDGER_FILE"] = os.path.join(_tmp, "trades.jsonl")
# 2026-08-25: the model-duel store (A/B LLM evaluation) got the same treatment —
# HERMES_DUEL_FILE is read at duel_store.py import time, and research.py
# imports it, so an unset var would let a test that calls research() write
# paired-verdict rows into the live ~/.hermes-trader-duel.jsonl.
os.environ["HERMES_DUEL_FILE"] = os.path.join(_tmp, ".hermes-trader-duel.jsonl")
# 2026-10-07: the decision-voice observer (decision_voice.py, Clef-family
# /v1/systemone shadow accrual) gets the same treatment — HERMES_DV_FILE is
# read at import time and research() calls the hook, so an unset var would
# let a test write rows into the live ~/.hermes-trader-dv.jsonl.
os.environ["HERMES_DV_FILE"] = os.path.join(_tmp, ".hermes-trader-dv.jsonl")
# Log-only systemone challenger accrual is isolated the same way.
os.environ["HERMES_CHALLENGER_FILE"] = os.path.join(_tmp, ".hermes-trader-challenger.jsonl")
# 2026-11-15: the persistent candle store (candlestore.py, harvested by
# hl_client.fetch_hl_candles) — isolation by ABSENCE: the mount env unset
# guarantees no test can write into the live ./candlestore/ dir even if the
# dev shell exports it. Candlestore tests set their own tmp dir explicitly.
os.environ.pop("HERMES_CANDLESTORE_DIR", None)
# 2026-10-03: the prompt/response archive (prompt_log.py) gets the same
# treatment — HERMES_PROMPT_LOG_DIR is read per call (default /app/log/
# prompt-log, bind-mounted rw), so an unset var would let a test that calls
# research() write real prompt text into the live archive dir.
os.environ["HERMES_PROMPT_LOG_DIR"] = os.path.join(_tmp, "prompt-log")
# 2026-11-07: the OI accrual series (oi_accrual.py, kanban t_9f660914) gets the same
# treatment — HERMES_OI_SERIES_FILE is read per call and defaults to the bind-mounted
# /app/log/oi-series.jsonl, so an unset var would let a test append snapshots into the
# live accrual file the future positioning gauntlet will be scored on.
os.environ["HERMES_OI_SERIES_FILE"] = os.path.join(_tmp, "oi-series.jsonl")
# Force the duelist OFF regardless of the dev shell: with a duelist model
# exported, any test touching research() would fire a second (real) LLM call.
# DELETE (not empty-string) so a dev-shell export can't leak through — a test
# that wants the duelist enables it via monkeypatch.setenv.
os.environ.pop("LLM_DUEL_MODEL", None)
# 2026-10-07: same force-off for the decision-voice observer — with
# LLM_DV_BASE_URL exported in the dev shell, any test touching research()
# would fire a real /v1/systemone call.
os.environ.pop("LLM_DV_BASE_URL", None)
os.environ.pop("LLM_DV_API_KEY", None)
os.environ.pop("LLM_CHALLENGER_BASE_URL", None)
os.environ.pop("LLM_CHALLENGER_API_KEY", None)


@pytest.fixture(autouse=True)
def _reset_pending_reconciliation_journal():
    """Keep the durable reconciliation journal isolated between test cases."""
    from hermes_trader.agents import dsl_exit

    def reset():
        with dsl_exit._registry_lock:
            dsl_exit._pending_reconciliations.clear()
            dsl_exit._pending_state_invalid = False

    reset()
    yield
    reset()
