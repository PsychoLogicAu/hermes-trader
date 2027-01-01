"""Log-only secondary decision-model challenger for the systemone primary seat.

The challenger receives the EXACT state/questions rendered for the primary call.
It never rebuilds a prompt, never changes the primary verdict, and never enters
analysis, risk gates, executor routing, or ledger outcome snapshots.  A bounded
background dispatcher keeps a slow challenger off the execution path.

Durable accrual is a self-contained append-only JSONL row (HERMES_CHALLENGER_FILE)
containing the full request, both arms' raw answers/parsed verdicts, primary final
verdict, request hash, pair timestamps, and wall/server/queue timings.  Failed
calls are recorded as no-observation rows, never as fabricated PASS/AGREE rows.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import queue
import threading
import time
from typing import Any, Dict, Iterator, Optional

from hermes_trader.agents import decision_voice as systemone
from hermes_trader.agents import prompt_log
from hermes_trader.agents.config_store import (
    read_agent_config,
    read_model_profile,
    resolve_model_slot,
)

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 30.0
_MAX_TIMEOUT_S = 300.0
_DEFAULT_FILE = os.path.expanduser("~/.hermes-trader-challenger.jsonl")
_MAX_QUEUE = 256
_WORKERS = 4

_log_lock = threading.Lock()
_queue: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=_MAX_QUEUE)
_worker_lock = threading.Lock()
_workers_started = False
_warned: set[str] = set()


def challenger_file() -> str:
    """Current durable challenger JSONL path, read at call time for isolation."""
    return os.environ.get("HERMES_CHALLENGER_FILE", _DEFAULT_FILE)


def challenger_config() -> Optional[Dict[str, Any]]:
    """Resolve ``llm.challenger`` without inheriting primary gate settings.

    The profile supplies model/endpoint defaults; inline slot keys override the
    profile.  A profile base_url wins over the optional environment override,
    matching primary_engine_config.  API keys come only from the environment and
    are never copied into a record.
    """
    try:
        llm = read_agent_config().get("llm")
        raw_slot = llm.get("challenger") if isinstance(llm, dict) else None
        if not isinstance(raw_slot, dict):
            return None
        if str(raw_slot.get("enabled", True)).strip().lower() in ("false", "0", "off"):
            return None
        slot = resolve_model_slot(raw_slot)
        if not isinstance(slot, dict):
            return None
        model = str(slot.get("model") or "").strip()
        profile_url = ""
        if raw_slot.get("model_profile"):
            profile_url = str(
                read_model_profile(raw_slot["model_profile"]).get("base_url") or ""
            ).strip()
        base_url = profile_url or os.environ.get("LLM_CHALLENGER_BASE_URL", "").strip()
        if not base_url:
            base_url = str(slot.get("base_url") or "").strip()
        if not model or not base_url:
            logger.warning(
                "[challenger] llm.challenger is armed but model/base_url is missing; "
                "challenger remains dormant"
            )
            return None
        raw_timeout = slot.get("timeout_s", _DEFAULT_TIMEOUT_S)
        try:
            if isinstance(raw_timeout, bool):
                raise ValueError("boolean timeout")
            timeout_s = float(raw_timeout)
        except (TypeError, ValueError, OverflowError):
            timeout_s = _DEFAULT_TIMEOUT_S
        # httpx cannot use NaN/infinity as a request budget.  Invalid or
        # unreasonably large values fall back to the bounded default rather
        # than disabling the timeout or allowing an unbounded worker wait.
        if (
            not math.isfinite(timeout_s)
            or timeout_s <= 0
            or timeout_s > _MAX_TIMEOUT_S
        ):
            timeout_s = _DEFAULT_TIMEOUT_S
        return {
            "model": model,
            "base_url": base_url,
            "api_key": os.environ.get("LLM_CHALLENGER_API_KEY", ""),
            "timeout_s": timeout_s,
        }
    except Exception as exc:  # noqa: BLE001 — observation must never break research
        logger.warning(f"[challenger] config resolution failed; dormant: {exc!r}")
        return None


def _warn_once(key: str, message: str) -> None:
    with _log_lock:
        if key in _warned:
            return
        _warned.add(key)
    logger.warning(message)


def _append_row(row: Dict[str, Any]) -> None:
    """Best-effort durable append; analysis artifacts never raise into trading."""
    try:
        path = challenger_file()
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)
        line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
        with _log_lock:
            with open(path, "a") as handle:
                handle.write(line)
    except Exception as exc:  # noqa: BLE001
        _warn_once("append", f"[challenger] durable append failed: {exc!r}")


def iter_rows(path: Optional[str] = None) -> Iterator[Dict[str, Any]]:
    """Read valid JSONL rows for offline comparison/replay tooling."""
    try:
        with open(path or challenger_file()) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError:
        return


def _call_systemone(cfg: Dict[str, Any], state: Dict[str, Any],
                    questions: Dict[str, Any]):
    """Call the challenger and retain the server-reported model identity.

    The metadata dict is optional in the shared call API, so existing primary
    callers and test fakes keep their original three-value return contract.
    """
    metadata: Dict[str, Any] = {}
    answers, wall_ms, server_ms = systemone._call_systemone_with_metadata(
        cfg["base_url"], cfg["api_key"], cfg["model"], state, questions,
        timeout_s=cfg["timeout_s"], metadata=metadata,
    )
    return answers, wall_ms, server_ms, metadata.get("model")


def _make_task(*, coin: str, perception: Dict[str, Any],
               primary: Dict[str, Any], primary_archive: Dict[str, Any]
               ) -> Optional[Dict[str, Any]]:
    cfg = challenger_config()
    if cfg is None:
        return None
    # Freeze every mutable input at enqueue time.  In particular, do not read
    # the challenger profile's fade/gate/trap keys: the request is already the
    # primary's exact typed request.
    return {
        "coin": coin,
        "perception": copy.deepcopy(perception),
        "primary": copy.deepcopy(primary),
        "primary_archive": copy.deepcopy(primary_archive),
        "cfg": cfg,
        "enqueued_at": time.monotonic(),
    }


def _execute(task: Dict[str, Any]) -> Dict[str, Any]:
    started = time.monotonic()
    cfg = task["cfg"]
    primary = task["primary"]
    primary_archive = task["primary_archive"]
    perception = task["perception"]
    coin = task["coin"]
    state = primary["state"]
    questions = primary["questions"]
    request_json = primary["request_json"]

    answers = None
    wall_ms = 0
    server_ms = None
    response_model = None
    call_error = None
    try:
        result = _call_systemone(cfg, state, questions)
        if len(result) == 4:
            answers, wall_ms, server_ms, response_model = result
        else:
            # Keep old test fakes / alternate call wrappers compatible; the
            # production wrapper returns the server model as the fourth item.
            answers, wall_ms, server_ms = result
        if answers is None:
            call_error = "no_answers"
        elif response_model is not None and response_model != cfg["model"]:
            # Never turn a confirmed different server's answers into a challenger
            # observation.  Missing legacy-fake identity remains explicitly
            # unverified rather than being inferred from the configured slot.
            call_error = "attribution_mismatch"
    except Exception as exc:  # noqa: BLE001 — a challenger fault is no observation
        call_error = f"{type(exc).__name__}: {exc}"
        wall_ms = int((time.monotonic() - started) * 1000)

    parsed = None
    parse_error = None
    parse_ok = False
    if answers is not None and call_error is None:
        try:
            # Parse into a temporary so every failure leaves parsed=None;
            # invalid dicts and non-dict returns must not become observations.
            candidate = systemone.parse_typed_answers(
                answers, coin, perception, questions
            )
            if (
                not isinstance(candidate, dict)
                or candidate.get("verdict") not in {"LONG", "SHORT", "PASS", "CLOSE", "VETO"}
            ):
                raise ValueError("invalid parsed verdict")
            candidate.pop("_answers", None)
            parsed = candidate
            parse_ok = True
        except Exception as exc:  # noqa: BLE001
            parsed = None
            parse_ok = False
            parse_error = f"parse:{type(exc).__name__}: {exc}"
    observation_ok = call_error is None and parse_error is None and parse_ok and isinstance(parsed, dict)
    response_verified = (
        response_model == cfg["model"]
        if isinstance(response_model, str) and response_model.strip()
        else None
    )

    primary_raw = primary.get("raw_parsed") or {}
    primary_final = primary.get("parsed") or {}
    challenger_verdict = parsed.get("verdict") if observation_ok else None
    primary_verdict = primary_raw.get("verdict")
    row = {
        "schema_version": 1,
        "event": "systemone_challenger",
        "log_only": True,
        "ts": int(time.time() * 1000),
        "coin": coin,
        "perception_id": perception.get("id", "unknown"),
        "mode": primary_archive.get("mode"),
        "mid": perception.get("mid"),
        "composite_score": perception.get("composite_score"),
        "request_sha256": primary.get("request_sha256"),
        "request_json": request_json,
        # The durable row always carries the full request.  The prompt archive
        # may have clipped it, so preserve that distinction for replay tooling.
        "request_complete": True,
        "archive_request_complete": primary_archive.get("request_complete"),
        "archive_request_truncated": primary_archive.get("request_truncated"),
        "archive_response_complete": primary_archive.get("response_complete"),
        "archive_response_truncated": primary_archive.get("response_truncated"),
        "primary": {
            "model": primary.get("model"),
            "response_model": primary.get("response_model"),
            "attribution_verified": primary.get("attribution_verified"),
            "archive_ts": primary_archive.get("ts"),
            "answers": primary.get("answers"),
            "raw_parsed": primary_raw,
            "parsed": primary_final,
            "wall_ms": primary.get("wall_ms"),
            "server_ms": primary.get("server_ms"),
        },
        "challenger": {
            "model": cfg["model"],
            "response_model": response_model,
            "model_match": response_verified,
            "attribution_verified": response_verified,
            "ok": observation_ok,
            "error": call_error or parse_error,
            "answers": answers,
            "parsed": parsed if observation_ok else None,
            "wall_ms": int(wall_ms or 0),
            "server_ms": server_ms,
            "queue_wait_ms": max(0, int((started - task["enqueued_at"]) * 1000)),
        },
        "comparison": {
            "primary_raw_verdict": primary_verdict,
            "primary_final_verdict": primary_final.get("verdict"),
            "challenger_verdict": challenger_verdict,
            "challenger_attribution_verified": response_verified,
            "raw_verdict_agreement": (
                primary_verdict == challenger_verdict
                if observation_ok and primary_verdict is not None
                and challenger_verdict is not None
                else None
            ),
        },
    }
    _append_row(row)

    # The generic prompt archive is an additional replay-friendly copy, not the
    # sole durable record.  It is best-effort and never affects the primary.
    try:
        prompt_log.record_call({
            "ts": int(time.time() * 1000),
            "coin": coin,
            "role": "systemone_challenger",
            "model": cfg["model"],
            "perception_id": perception.get("id", "unknown"),
            "mode": primary_archive.get("mode"),
            "mid": perception.get("mid"),
            "composite_score": perception.get("composite_score"),
            "request_sha256": primary.get("request_sha256"),
            "primary_archive_ts": primary_archive.get("ts"),
            "request_complete": True,
            "archive_request_complete": primary_archive.get("request_complete"),
            "archive_request_truncated": primary_archive.get("request_truncated"),
            "archive_response_complete": primary_archive.get("response_complete"),
            "archive_response_truncated": primary_archive.get("response_truncated"),
            "response_model": response_model,
            "model_match": response_verified,
            "attribution_verified": response_verified,
            "prior_block_injected": False,
            "system_prompt": None,
            "user_message": request_json,
            "raw_response": json.dumps(answers) if answers is not None else "",
            "parsed": parsed if observation_ok else {},
            "wall_ms": int(wall_ms or 0),
            "server_ms": server_ms,
            "challenger_ok": observation_ok,
            "challenger_error": call_error or parse_error,
        })
    except Exception as exc:  # noqa: BLE001
        _warn_once("archive", f"[challenger] prompt archive failed: {exc!r}")

    if observation_ok:
        logger.info(
            f"[challenger] {coin}: primary {primary_verdict} vs "
            f"{response_model or 'unverified'} {challenger_verdict} "
            f"(conf {parsed.get('confidence')}, {wall_ms}ms"
            + (f", {server_ms}ms srv" if server_ms is not None else "")
            + f", attribution_verified={response_verified!r}) — "
            + f"{'AGREE' if primary_verdict == challenger_verdict else 'SPLIT'}; "
            "log-only"
        )
    else:
        logger.warning(
            f"[challenger] {coin}: response={response_model!r} "
            f"configured={cfg['model']!r} produced no parsed observation "
            f"({call_error or parse_error or 'unknown'}); primary unchanged"
        )
    return row


def _worker() -> None:
    while True:
        task = _queue.get()
        try:
            _execute(task)
        except Exception as exc:  # noqa: BLE001 — worker must survive bad records
            logger.warning(f"[challenger] worker failure: {exc!r}")
        finally:
            _queue.task_done()


def _ensure_workers() -> bool:
    """Start the bounded worker pool without leaking startup faults."""
    global _workers_started
    try:
        with _worker_lock:
            if _workers_started:
                return True
            for index in range(_WORKERS):
                threading.Thread(
                    target=_worker, name=f"systemone-challenger-{index}", daemon=True,
                ).start()
                # Once any worker is running, later dispatches use that bounded
                # pool instead of starting duplicate workers after a partial
                # startup failure.
                _workers_started = True
            return True
    except Exception as exc:  # noqa: BLE001 — observation must never break research
        try:
            logger.warning(f"[challenger] worker startup failed: {exc!r}")
        except Exception:
            pass
        return False


def dispatch(*, coin: str, perception: Dict[str, Any],
             primary: Dict[str, Any], primary_archive: Dict[str, Any]) -> bool:
    """Enqueue one paired call; false means dormant or dispatch failure.

    Task construction, worker startup, and queue insertion are all inside the
    fail-safe boundary so an observation fault cannot escape into research.
    """
    try:
        task = _make_task(
            coin=coin, perception=perception, primary=primary,
            primary_archive=primary_archive,
        )
        if task is None:
            return False
        if not _ensure_workers():
            return False
        _queue.put_nowait(task)
        return True
    except queue.Full:
        try:
            logger.warning(
                f"[challenger] {coin}: queue full ({_MAX_QUEUE}); call dropped, "
                "primary unchanged"
            )
        except Exception:
            pass
        return False
    except Exception as exc:  # noqa: BLE001
        try:
            logger.warning(f"[challenger] {coin}: dispatch failed: {exc!r}")
        except Exception:
            pass
        return False


def run_now(*, coin: str, perception: Dict[str, Any],
            primary: Dict[str, Any], primary_archive: Dict[str, Any]
            ) -> Optional[Dict[str, Any]]:
    """Synchronous entry point for offline tests/tools; production uses dispatch.

    Task construction and execution stay inside the fail-safe observation
    boundary: an observation fault must never escape into a research caller.
    """
    try:
        task = _make_task(
            coin=coin, perception=perception, primary=primary,
            primary_archive=primary_archive,
        )
        if task is None:
            return None
        return _execute(task)
    except Exception as exc:  # noqa: BLE001 — observation must never break caller
        try:
            logger.warning(
                f"[challenger] {coin}: synchronous observation failed: {exc!r}"
            )
        except Exception:
            pass
        return None


def drain(timeout_s: float = 10.0) -> bool:
    """Wait for queued work; primarily for tests and controlled offline drains."""
    deadline = time.monotonic() + timeout_s
    while True:
        with _queue.mutex:
            unfinished = _queue.unfinished_tasks
        if not unfinished:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
