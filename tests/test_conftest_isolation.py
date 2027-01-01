"""Prove each conftest can bootstrap pytest without live LLM/state leakage."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]
LLM_KEYS = [
    "LLM_DV_BASE_URL", "LLM_DV_API_KEY", "LLM_DV_MODEL", "LLM_DV_FUTURE",
    "LLM_SYSTEMONE_BASE_URL", "LLM_SYSTEMONE_API_KEY",
    "LLM_DUEL_MODEL", "LLM_DUEL_BASE_URL", "LLM_DUEL_API_KEY",
    "LLM_CHALLENGER_BASE_URL", "LLM_CHALLENGER_API_KEY",
    "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL",
    "OPENROUTER_BASE_URL", "OPENROUTER_API_KEY", "OPENROUTER_MODEL",
]
TEMP_STATE_KEYS = [
    "HERMES_DV_FILE", "HERMES_PROMPT_LOG_DIR",
    "HERMES_DUEL_FILE", "HERMES_CHALLENGER_FILE", "HERMES_OI_SERIES_FILE",
]
REMOVED_STATE_KEYS = ["HERMES_CANDLESTORE_DIR"]
STATE_KEYS = TEMP_STATE_KEYS + REMOVED_STATE_KEYS


@pytest.mark.parametrize("conftest", ["conftest.py", "tests/conftest.py"])
def test_conftest_alone_isolates_state_and_llm_env(conftest):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    for key in LLM_KEYS:
        env[key] = "synthetic-live-value"
    for key in STATE_KEYS:
        env[key] = f"/live/{key}"
    code = """
import json, os, runpy, sys
runpy.run_path(sys.argv[1])
keys = json.loads(sys.argv[2])
print(json.dumps({key: os.environ.get(key) for key in keys}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(REPO / conftest), json.dumps(LLM_KEYS + STATE_KEYS)],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout.strip().splitlines()[-1])
    for key in LLM_KEYS + REMOVED_STATE_KEYS:
        assert values[key] is None, key
    for key in TEMP_STATE_KEYS:
        assert values[key] and "hermes-test-state-" in values[key], key


def test_root_conftest_cleans_values_loaded_from_env_file(tmp_path):
    """A .env.local value cannot reintroduce a live primary after cleanup."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "conftest.py").write_text((REPO / "conftest.py").read_text())
    (root / ".env.local").write_text(
        "LLM_BASE_URL=http://synthetic-primary\n"
        "LLM_API_KEY=synthetic-key\n"
        "OPENROUTER_MODEL=synthetic-model\n"
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    code = """
import json, os, runpy, sys
runpy.run_path(sys.argv[1])
keys = ["LLM_BASE_URL", "LLM_API_KEY", "OPENROUTER_MODEL"]
print(json.dumps({key: os.environ.get(key) for key in keys}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(root / "conftest.py")],
        cwd=root, env=env, capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout.strip().splitlines()[-1])
    assert values == {key: None for key in values}
