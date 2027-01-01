"""Decision-voice observer — a different CLASS of LLM research call.

The primary and duelist are chat-completion models: they receive a ~4.2k-token
prose prompt and GENERATE a verdict as text, which `research.parse_verdict`
scrapes off the last line. That pipeline has a structural failure class the
duel/audit history keeps hitting: a model that emits prose without a final
JSON line is silently recorded as PASS conf 0.0 (masked verdicts), and
thinking models burn the whole token budget before any answer exists.

Decision models (Cloudflare Clef / Clef-Flash, Jev, Kev, Laya — llama.cpp
decision-model support merged 2026-10-03, PR ggml-org/llama.cpp#29831) invert
the contract: the request is a STATE (the situation, as text or JSON) plus a
SCHEMA of typed questions with a CLOSED list of allowed answers, and the
response is a probability for every allowed option of every question in ONE
forward pass. No generation, no parsing — the masked-verdict class cannot
occur by construction. Published median latency for clef-flash is ~39ms
(vs ~5s for the chat arms), so it rides the scan cycle for free.

This module is a SHADOW OBSERVER, exactly like the duelist: it answers the
same perception through the typed schema, records the verdict next to the
primary's (own JSONL + prompt_log role="decision_voice" + the analysis dict's
`decision_voice_at_entry` for the ledger join), and NEVER gates, NEVER
executes, and NEVER appears in any prompt. Accrual first; thresholds and the
promote/die decision are priced OFFLINE from the logged rows (house pattern —
see .hermes/WATCHLIST.md).

Endpoint note (verified 2026-10-07): llama.cpp serves this as
POST <root>/v1/systemone. lemonade-server's proxy does NOT forward that route
(its binary only routes /v1/chat/completions and friends), so the base URL
must point at a llama-server root directly (e.g. http://192.168.1.16:8080),
NOT at lemonade's :13305/api/v1. A server running clef serves ONLY the
systemone endpoint — text generation is unavailable on it.

Dormant by default: no endpoint/model named anywhere = zero extra calls,
zero rows, primary path byte-for-byte unchanged.

Config (agent config `llm.decision_voice`, hot read at call time — same
nested-slot pattern as primary/duelist):

    "llm": {
        "decision_voice": {
            "model": "clef-flash",          # required (else dormant)
            "max_state_chars": 12000,       # state JSON budget (optional)
            "timeout_s": 30.0               # per-call budget (optional)
        }
    }

Endpoint/key are env (like the other slots' endpoint vars, read at CALL
time): LLM_DV_BASE_URL (llama-server ROOT, e.g. http://192.168.1.16:8080),
LLM_DV_API_KEY (optional — bare llama-server needs no auth).

PRIMARY-ENGINE seat (2026-10-13): the SAME machinery can drive the entry
verdict INSTEAD of the chat LLM (research() branches on it — see
`primary_engine_config` below). Sibling block, deliberately separate from
the observer seat so the two can name different models/endpoints:

    "llm": {
        "primary_engine": {
            "engine": "llm",                # "llm" (default) | "systemone"
            "model": "",                    # required when systemone
            "base_url": "",                 # llama-server ROOT; env
                                            # LLM_SYSTEMONE_BASE_URL wins
            "timeout_s": 30.0,              # per-call budget (optional)
            "max_state_chars": 12000        # state JSON budget (optional)
        }
    }

Absent block / any fault / unknown engine = "llm" — the current chat path,
byte-for-byte. Env vars: LLM_SYSTEMONE_BASE_URL (overrides the config
base_url), LLM_SYSTEMONE_API_KEY (optional).

Persistence: append-only JSONL, path via HERMES_DV_FILE (the duel-store
pattern — an evaluation artifact, never truncated, corrupt line = one row).
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional

import httpx

from hermes_trader.agents import config_store
from hermes_trader.agents.config_store import read_agent_config, resolve_model_slot

logger = logging.getLogger(__name__)

_DV_URL_VARS = ("LLM_DV_BASE_URL",)
_DV_KEY_VARS = ("LLM_DV_API_KEY",)

_DV_FILE = os.environ.get(
    "HERMES_DV_FILE",
    os.path.expanduser("~/.hermes-trader-dv.jsonl"),
)

_log_lock = threading.Lock()

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_STATE_CHARS = 12000

# The question schema. Clef reads ALL questions of a request jointly in one
# prompt (server-decision.cpp: is_joint() == CLEF), so one call answers the
# whole verdict surface. Types follow the llama.cpp/TypeSafe contract:
#   choice -> criteria maps option id -> description (<=255 options)
#   score  -> criteria is an ORDERED list of 2..10 level descriptions
#   noul   -> probability the statement is true (optional true/false descs)
# The descriptions carry the doctrine the chat system prompt states in prose
# (trend-alignment king, active-rejection-vs-abstention,
# coin-specific news only) — the schema is where that policy now lives.
DIRECTION_QUESTION = {
    "type": "choice",
    "instructions": (
        "For this Hyperliquid perpetual setup right now: which side, if any, "
        "is the trade? Default to the direction of the 4h/1d trend. Never "
        "long when both 4h and 1d are bearish; never short when both are "
        "bullish. 'none' means no compelling setup either way (abstain)."
    ),
    "criteria": {
        "long": "Clean bullish 4h/1d EMA alignment, or whale-accumulation "
                "counter-trend flag; entry structure present.",
        "short": "Clean bearish 4h/1d EMA alignment; a 1h bounce in a "
                 "downtrend is a short, not a dip-buy.",
        "none": "No coherent multi-TF direction, or the setup is marginal.",
    },
}

CONVICTION_QUESTION = {
    "type": "score",
    "instructions": "How strong is this setup as a trade, overall?",
    "criteria": [
        "no edge at all — muddled or conflicting signals",
        "marginal — would cost money to take",
        "respectable — partial alignment, some structure",
        "strong — clean 4h/1d trend plus entry structure",
        "exceptional — trend + structure + catalyst/positioning all agree",
    ],
}

TRAP_QUESTION = {
    "type": "noul",
    "instructions": (
        "Is ENTERING this setup right now actively dangerous — a trap: late "
        "chase straight into reversion pressure, entry pinned against a wall, "
        "thin-stop chop, or structure/news risk that makes either side a "
        "loser's bet? (Not merely 'unexciting' — that is not a trap.)"
    ),
}

NEWS_NEG_QUESTION = {
    "type": "noul",
    "instructions": (
        "Does the recent news contain a confirmed adverse event SPECIFIC to "
        "this coin — its own hack/exploit, lawsuit/enforcement/delisting/halt "
        "naming it, or its own earnings miss? Generic market/macro headlines "
        "are NOT negative news for this coin."
    ),
}

CLOSE_QUESTION = {
    "type": "noul",
    "instructions": (
        "The account HOLDS a position in this coin. Has the structure flipped "
        "against the held position such that it should be closed now? (A "
        "position that is merely at a small loss with intact trend structure "
        "should keep running.) state.held_position carries entry_px, "
        "unrealized_pnl_usd and pnl_pct_vs_entry (signed for the side: "
        "negative = losing): weigh how deep the loss is against whether the "
        "structure can still recover it."
    ),
}


def dv_enabled() -> bool:
    """True when a decision-voice model AND endpoint are named. Hot read."""
    return _dv_config() is not None


def _dv_config() -> Optional[Dict[str, Any]]:
    """Resolve the decision-voice slot: config `llm.decision_voice.model` +
    env LLM_DV_BASE_URL. Returns None (fully dormant) when either is absent.
    Fail-open: any config fault degrades to dormant, never raises."""
    try:
        block = read_agent_config().get("llm")
        raw_slot = block.get("decision_voice") if isinstance(block, dict) else None
        slot = resolve_model_slot(raw_slot)
        if not isinstance(slot, dict):
            slot = {}
        if str(slot.get("enabled", True)).lower() in ("false", "0", "off"):
            return None
        model = str(slot.get("model") or "").strip()
        if not model:
            return None
        # base_url precedence mirrors primary_engine_config: PROFILE base_url
        # (a shadow seat names its own server — e.g. the d3-nano profile
        # pointing at nano-serve) > env vars > inline slot key.
        base_url = ""
        if isinstance(raw_slot, dict) and raw_slot.get("model_profile"):
            base_url = str(
                config_store.read_model_profile(raw_slot["model_profile"]).get("base_url") or ""
            ).strip()
        if not base_url:
            for n in _DV_URL_VARS:
                base_url = os.environ.get(n, "")
                if base_url:
                    break
        if not base_url:
            base_url = str(slot.get("base_url") or "").strip()
        if not base_url:
            return None
        api_key = ""
        for n in _DV_KEY_VARS:
            api_key = os.environ.get(n, "")
            if api_key:
                break
        return {
            "model": model,
            "base_url": base_url,
            "api_key": api_key,
            "max_state_chars": int(slot.get("max_state_chars") or DEFAULT_MAX_STATE_CHARS),
            "timeout_s": float(slot.get("timeout_s") or DEFAULT_TIMEOUT_S),
            "fade_fields": str(slot.get("fade_fields", True)).lower() not in ("false", "0", "off"),
            "composite_score": str(slot.get("composite_score", False)).lower() not in ("false", "0", "off"),
            "vwap_fields": str(slot.get("vwap_fields", False)).lower() not in ("false", "0", "off"),
            # t_a99fdac2 (B.44): side+magnitude breakout label in seat state
            # (breakoutUp:0.42% / breakoutDown:0.12%). Default off = today's
            # byte-identical state; profile opt-in, hot rollback.
            "breakout_side_label": str(slot.get("breakout_side_label", False)).lower() not in ("false", "0", "off"),
            # Observer conf calibration (mirrors primary_engine_config's key):
            # model-specific, lives in the OBSERVER's profile file; absent =
            # 1.0 = byte-identical dv_confidence.
            "conf_multiplier": float(slot.get("conf_multiplier") or 1.0),
        }
    except Exception:  # noqa: BLE001 — fail-open (see module docstring)
        return None


def dv_gate_block(name: str,
                  config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Historical decision-voice observer gate helper, retired from live
    routing and unwired by current research/executor/risk_gates. Resolve a
    model-scoped gate block for the old observer seat from the
    `llm.decision_voice` slot (profile = base, inline slot
    keys override), returning the named block — "trap_veto" / "close_veto"
    — as a dict; absent or malformed = {}. Owner call 2026-10-18: the
    gates' thresholds/modes travel with the model that produced the noul
    (its conf scale is what the bar was priced against);
    `decision_voice_gate.enabled` stays the master kill. Hot read, never
    raises."""
    try:
        block = (config if config is not None
                 else read_agent_config()).get("llm")
        raw_slot = block.get("decision_voice") if isinstance(block, dict) else None
        slot = resolve_model_slot(raw_slot)
        if not isinstance(slot, dict):
            return {}
        blk = slot.get(name)
        return blk if isinstance(blk, dict) else {}
    except Exception:  # noqa: BLE001 — fail-open (see module docstring)
        return {}


def dv_file() -> str:
    """Current decision-voice log path (read at call time so tests redirect)."""
    return os.environ.get("HERMES_DV_FILE", _DV_FILE)


# ── primary-engine seat (2026-10-13) ───────────────────────────────────────

_LLM_ENGINE = {"engine": "llm"}


def _parse_trap_veto_overrides(raw) -> Dict[str, float]:
    """Normalise the `trap_veto_overrides` config slot: {tag: bar}. Malformed
    entries are dropped (fail-open to the global bar), never raise."""
    out: Dict[str, float] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                out[str(k).strip().lower()] = float(v)
            except (TypeError, ValueError):
                continue
    return out


def _seat_trap_veto(slot: Dict[str, Any]) -> Dict[str, Any]:
    """Parse the nested seat knob `trap_veto: {mode, threshold, overrides}`
    into the internal cfg keys read by systemone_primary_verdict (the bar
    travels with the model profile — owner call 2026-10-18). mode: "live"
    = hard downgrade, "shadow" (default) = accrual only; threshold
    0/absent = OFF (byte-identical seat mapping). Malformed threshold ->
    OFF, malformed mode -> shadow, each logged LOUDLY (a broken knob must
    never silently veto). Per-cohort bar overrides (B.46 fade-short
    promote) ride inside as `overrides`: {cohort tag: bar}. A
    with-the-signal entry whose state carries a matching vwap_deviation
    field uses the cohort bar INSTEAD of the global one; absent key /
    malformed entries fail open to the global bar."""
    tvb = slot.get("trap_veto")
    tvb = tvb if isinstance(tvb, dict) else {}
    try:
        thr = float(tvb.get("threshold") or 0.0)
    except (TypeError, ValueError):
        logger.warning(
            f"[research] primary_engine trap_veto threshold "
            f"{tvb.get('threshold')!r} malformed — trap veto OFF for this "
            f"seat, NOT vetoing")
        return {"trap_veto_threshold": 0.0,
                "trap_veto_shadow_mode": True,
                "trap_veto_overrides": {}}
    mode = str(tvb.get("mode") or "shadow").strip().lower()
    if mode not in ("shadow", "live"):
        logger.warning(
            f"[research] primary_engine trap_veto mode {tvb.get('mode')!r} "
            f"(expected live|shadow) — fail-safe to shadow, NOT vetoing")
        mode = "shadow"
    return {"trap_veto_threshold": thr,
            "trap_veto_shadow_mode": mode != "live",
            "trap_veto_overrides": _parse_trap_veto_overrides(
                tvb.get("overrides"))}


def _trap_veto_cohort_tag(state: Any, verdict_side: Any) -> Optional[str]:
    """Cohort tag for trap-veto bar overrides (B.46 fade-short promote).

    Returns "vwap-<shape>-<side>" when the state carries a vwap_deviation
    field whose suggested_side MATCHES the entry side — an entry WITH the
    signal. Counter-signal entries (side mismatch) and non-vwap states get
    None = the global bar. Pure: no logging, no config read (decision-
    function purity rule)."""
    try:
        vw = state.get("vwap_deviation") if isinstance(state, dict) else None
        if not isinstance(vw, dict):
            return None
        side = str(vw.get("suggested_side") or "").strip().lower()
        if not side or side != str(verdict_side or "").strip().lower():
            return None
        shape = str(vw.get("shape") or "").strip().lower()
        if not shape:
            return None
        return f"vwap-{shape}-{side}"
    except Exception:  # noqa: BLE001 — tagging must never break the veto path
        return None

_SYSTEMONE_URL_VARS = ("LLM_SYSTEMONE_BASE_URL",)
_SYSTEMONE_KEY_VARS = ("LLM_SYSTEMONE_API_KEY",)


def primary_engine_config() -> Dict[str, Any]:
    """Resolve the PRIMARY verdict engine from config `llm.primary_engine`.

    {"engine": "llm"} (the default when the block is absent) = the chat
    path in research(), byte-for-byte today's behavior. {"engine":
    "systemone", ...} = the decision model answers the typed
    state+questions schema INSTEAD of the LLM generation call.

    Hot read at every research() call (no cache — same pattern as the
    other llm slots, so arming the seat is a same-inode config flip).
    Fail-open: any config fault, an unknown engine name, or a systemone
    engine missing model/base_url degrades to "llm" — the switch can
    never break the primary path. A missing model/endpoint while asking
    for systemone logs LOUDLY (an intended flip that silently no-ops is
    worse than a crash).
    """
    try:
        block = read_agent_config().get("llm")
        raw_slot = block.get("primary_engine") if isinstance(block, dict) else None
        slot = resolve_model_slot(raw_slot)
        if not isinstance(slot, dict):
            return dict(_LLM_ENGINE)
        engine = str(slot.get("engine") or "llm").strip().lower()
        if engine != "systemone":
            return dict(_LLM_ENGINE)
        model = str(slot.get("model") or "").strip()
        # base_url precedence: PROFILE base_url (per-model endpoint — the
        # env var names one fixed server, so it must never silently
        # re-point a profile at the wrong model) > env vars (ops override
        # for inline configs, existing contract) > inline slot key.
        profile_base_url = ""
        if isinstance(raw_slot, dict) and raw_slot.get("model_profile"):
            profile_base_url = str(
                config_store.read_model_profile(raw_slot["model_profile"]).get("base_url") or ""
            ).strip()
        base_url = profile_base_url
        if not base_url:
            for n in _SYSTEMONE_URL_VARS:
                base_url = os.environ.get(n, "")
                if base_url:
                    break
        if not base_url:
            base_url = str(slot.get("base_url") or "").strip()
        if not model or not base_url:
            logger.warning(
                "[research] primary_engine=systemone but model/base_url "
                "missing — staying on the LLM engine (flip is INERT)"
            )
            return dict(_LLM_ENGINE)
        api_key = ""
        for n in _SYSTEMONE_KEY_VARS:
            api_key = os.environ.get(n, "")
            if api_key:
                break
        return {
            "engine": "systemone",
            "model": model,
            "base_url": base_url,
            "api_key": api_key,
            "timeout_s": float(slot.get("timeout_s") or DEFAULT_TIMEOUT_S),
            "max_state_chars": int(slot.get("max_state_chars") or DEFAULT_MAX_STATE_CHARS),
            # Entry trap veto (owner call 2026-10-13, nano-tuned book;
            # nested `trap_veto: {mode, threshold, overrides}` block — see
            # _seat_trap_veto).
            **_seat_trap_veto(slot),
            # Fade-family state shape (B.44 gauntlet, MODEL-DEPENDENT):
            # true = side-aware fields, names stripped (nano-tuned, the
            # shipped default); false = names in, no fields (decision2 —
            # the fields price −46% there, see WATCHLIST B.44/B.45).
            "fade_fields": str(slot.get("fade_fields", True)).lower() not in ("false", "0", "off"),
            # composite_score in state: MODEL-DEPENDENT (B.45 re-run) —
            # harmful on nano, +12.04% on decision2 (scoreadd arm). Default
            # off (nano-tuned); decision2's profile turns it on.
            "composite_score": str(slot.get("composite_score", False)).lower() not in ("false", "0", "off"),
            # vwapDeviation numeric fields: keep-out was nano-tuned; the
            # verdict-side re-score reads mildly positive for decision2
            # (B.46 watch). Default off; profiles opt in per model.
            "vwap_fields": str(slot.get("vwap_fields", False)).lower() not in ("false", "0", "off"),
            # t_a99fdac2 (B.44): side+magnitude breakout label in seat state
            # (breakoutUp:0.42% / breakoutDown:0.12%). Default off = today's
            # byte-identical state; profile opt-in, hot rollback.
            "breakout_side_label": str(slot.get("breakout_side_label", False)).lower() not in ("false", "0", "off"),
            # t_1999904f (2026-10-17): crowdedMover label in seat state —
            # names the crowded dailyMover fact (>=bar 24h move AND >=$3M
            # vol) so the seat can weigh extension risk instead of reading
            # the mover as pure strength. Default off = byte-identical
            # state; profile opt-in, hot rollback (same pattern as above).
            "crowded_mover_label": str(slot.get("crowded_mover_label", False)).lower() not in ("false", "0", "off"),
            # [setup-shadow] setup-tag accrual (t_daf39dec): one log line per
            # seat scan when a battery-validated LONG setup class (S1/S3/S6/S7,
            # 2026-10-20 setup battery) fires on the live state. LOG-ONLY —
            # tags never enter the prompt, the seat stays byte-identical.
            # Default off; profile opt-in, hot rollback (same pattern as above).
            "setup_shadow": str(slot.get("setup_shadow", False)).lower() not in ("false", "0", "off"),
            # t_8577433e (2026-11-26): short_chase_risk label in seat state —
            # the extension-evidence gauntlet's C-label arm (BN2 +106pp both
            # halves; realized-book test +$12.69). ONE gated state key, rides
            # LAST; the archived blob keeps it, so control = --strip-ext.
            # Default off = byte-identical state; profile opt-in, hot rollback.
            # t_ce765165 (11-27): the directive sentence saturates trap_veto on
            # 100% of gate rows (live + faithful replica). Knob doubles as
            # variant selector: true=directive (rolled-back text, kept for
            # byte-compat of the priced arm), "facts"=facts-only under
            # short_chase_risk, "factsx"=facts-only under neutral key
            # price_extension (the key name itself is interpretation too).
            "ext_fields": _ext_knob(slot.get("ext_fields", False))[0],
            "ext_label_style": _ext_knob(slot.get("ext_fields", False))[1],
            # F3 momentum doctrine (t_757ed56a round-4 gauntlet, 2026-10-22):
            # qual-row-only direction clause + conviction band (arm fired +
            # 4h EMA >0.7% from cross + decisive 6h net). Default off =
            # questions + state byte-identical for every row. The ONLY
            # net-positive doctrine arm measured (+$9.27 book, ex-b3 $23.07
            # vs ctrl $13.8) and the only one with a perfect canary (0.000
            # drift / 0 flips on all unfired rows) — emission scope is the
            # whole safety story (F1/F2 churned 184 verdicts by emitting on
            # ALL fired rows). Profile opt-in per seat model, hot rollback
            # (same pattern as above).
            "momentum_doctrine": str(slot.get("momentum_doctrine", False)).lower() not in ("false", "0", "off"),
            # Recovery-leg guard (t_4a4ccea1 B): emission-gated recovery-leg
            # clause on the SHORT criterion, qualified rows only (4h EMA8
            # above EMA21 + 24h move >= +2%). Default OFF = questions
            # byte-identical on every row; hot per-seat rollback by
            # profile key, same pattern as momentum_doctrine.
            # STRICT allowlist (audit deleg_51876656): deliberately NOT the
            # momentum_doctrine `not in ("false","0","off")` shape — junk
            # values (None/""/0.0/[]/{}/"no") would ARM an emission knob.
            # Default OFF; arm only on true/1/on.
            "recovery_leg_guard": (slot.get("recovery_leg_guard") is True
                                   or str(slot.get("recovery_leg_guard", "")).strip().lower()
                                   in ("true", "1", "on")),
            # Seat conf calibration scalar (B.46 gauntlet, 2026-10-16): the
            # conviction scale is MODEL-DEPENDENT — on byte-identical seat
            # prompts d3-flash's conf median is 0.50 vs d2's 0.79 (31% vs
            # 84% pass 0.65). Lives in the SEAT's model profile file
            # (config-models/<name>.json), hot like every profile key.
            # Every consumer reads the ONE confidence scalar
            # (entry gate, short gate, mover bypass, sizing ladder, duelist
            # compare), so a compressed-scale seat must be rescaled HERE —
            # lowering any single bar would leave the others mis-calibrated
            # (owner call: "a scalar multiplier, not the gate"). 1.0/absent
            # = OFF, byte-identical seat mapping; raw conviction stays in
            # the archived answers + reasoning for offline pricing.
            "conf_multiplier": float(slot.get("conf_multiplier") or 1.0),
        }
    except Exception:  # noqa: BLE001 — fail-open: the LLM engine is the default
        return dict(_LLM_ENGINE)


def _metadata_supported(call, args, kwargs, metadata, seen=None) -> bool:
    """Inspect a callable, including forwarding wrappers, without invoking it.

    A plain ``**kwargs`` wrapper is not enough evidence: existing tests wrap
    old fakes whose own signatures reject ``metadata``.  Look through closure
    cells and ``__wrapped__`` first, then require an explicit metadata
    parameter on the underlying callable.  This avoids both an incompatible
    keyword and a retry that could duplicate a network request.
    """
    if seen is None:
        seen = set()
    if id(call) in seen:
        return False
    seen.add(id(call))
    try:
        # Bind the wrapper's OWN signature, not the __wrapped__ target signature.
        signature = inspect.signature(call, follow_wrapped=False)
    except (TypeError, ValueError):
        signature = None

    targets = []
    wrapped = getattr(call, "__wrapped__", None)
    if callable(wrapped) and wrapped is not call:
        targets.append(wrapped)
    closure = getattr(call, "__closure__", None)
    code = getattr(call, "__code__", None)
    if closure and code:
        for cell in closure:
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if callable(value) and value is not call:
                targets.append(value)
    if targets:
        # Every underlying callable must accept metadata, and the wrapper's own
        # signature must also bind the keyword so forwarding wrappers cannot
        # claim support while rejecting metadata at the call boundary.
        if not all(
            _metadata_supported(target, args, kwargs, metadata, seen.copy())
            for target in targets
        ):
            return False
        if signature is None:
            return False
        try:
            signature.bind(*args, **kwargs, metadata=metadata)
        except TypeError:
            return False
        return True
    if signature is None or "metadata" not in signature.parameters:
        return False
    try:
        signature.bind(*args, **kwargs, metadata=metadata)
    except TypeError:
        return False
    return True


def _call_systemone_with_metadata(
    base_url: str,
    api_key: str,
    model: str,
    state: Dict[str, Any],
    questions: Dict[str, Dict[str, Any]],
    timeout_s: float,
    metadata: Dict[str, Any],
) -> tuple:
    """Call the current ``call_systemone`` once, adapting old test fakes."""
    call = call_systemone
    args = (base_url, api_key, model, state, questions)
    kwargs: Dict[str, Any] = {"timeout_s": timeout_s}
    if _metadata_supported(call, args, kwargs, metadata):
        kwargs["metadata"] = metadata
    return call(*args, **kwargs)


def systemone_primary_verdict(
    coin: str,
    perception: Dict[str, Any],
    tf1h: Dict[str, Any],
    tf4h: Dict[str, Any],
    tf1d: Dict[str, Any],
    funding_raw: str,
    news: str,
    open_positions: List[Dict[str, Any]],
    win_rate: float,
    n_closes: int,
    cfg: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Run the decision model as the PRIMARY verdict engine for one research
    call (the seat the DV observer shadows). Reuses the exact observer
    machinery: build_state + build_questions + call_systemone +
    verdict_from_answers (whose output is parse_verdict-shaped, so every
    downstream gate/sizing/executor site is engine-agnostic).

    Returns {"parsed", "answers", "request_json", "wall_ms", "server_ms",
    "response_model", "attribution_verified"} on success, None on ANY call
    failure — the CALLER owns the fallback
    policy (owner call 2026-10-13: failure-PASS + ai_down, NO LLM
    fallback, so the 27B stays unloaded). NEVER raises: call_systemone
    already swallows every transport fault and returns (None, ms, None).
    """
    held = any(p.get("coin") == coin for p in (open_positions or []))
    state = build_state(
        coin, perception, tf1h, tf4h, tf1d, funding_raw, news,
        open_positions, win_rate, n_closes,
        max_state_chars=cfg["max_state_chars"],
        fade_shape="fields" if cfg.get("fade_fields", True) else "names",
        emit_composite_score=bool(cfg.get("composite_score", False)),
        vwap_fields=bool(cfg.get("vwap_fields", False)),
        breakout_side_label=bool(cfg.get("breakout_side_label", False)),
        crowded_mover_label=bool(cfg.get("crowded_mover_label", False)),
        setup_shadow=bool(cfg.get("setup_shadow", False)),
        ext_fields=bool(cfg.get("ext_fields", False)),
        ext_style=cfg.get("ext_label_style", "directive"),
    )
    # F3 momentum doctrine (t_757ed56a): emitted ONLY when the qual predicate
    # fires (arm fired + deep 4h EMA distance + decisive 6h net). Everything
    # off-knob stays byte-identical: doctrine=None is the pre-F3 schema and
    # no trend_context_6h key is added. The DV observer (below, ~1191) never
    # passes a doctrine — the shadow baseline keeps seeing today's doctrine.
    doctrine = momentum_doctrine_eval(perception, tf4h or {}) if cfg.get("momentum_doctrine") else None
    if doctrine:
        state["trend_context_6h"] = {
            "side": doctrine["side"],
            "mom6h_pct": doctrine["mom6h_pct"],
            "ema4h_to_cross_pct": doctrine["ema4h_to_cross_pct"],
        }
        logger.info(
            f"[mom-doctrine] {coin} qual={doctrine['side']} "
            f"mom6h={doctrine['mom6h_pct']:+.1f}% "
            f"ema4h_dist={doctrine['ema4h_to_cross_pct']:+.2f}% text=applied"
        )
    recovery_guard = (recovery_guard_eval(perception, tf4h or {})
                      if cfg.get("recovery_leg_guard") else False)
    if recovery_guard:
        logger.info(
            f"[rec-guard] {coin} 4h bullish "
            f"dm24h={float(perception.get('daily_move_pct') or 0):+.1f}% text=applied"
        )
    questions = build_questions(held, news_live=_news_live(news), doctrine=doctrine,
                                recovery_guard=recovery_guard)
    metadata: Dict[str, Any] = {}
    answers, wall_ms, server_ms = _call_systemone_with_metadata(
        cfg["base_url"], cfg["api_key"], cfg["model"], state, questions,
        timeout_s=cfg["timeout_s"], metadata=metadata,
    )
    if answers is None:
        return None
    response_model = metadata.get("model")
    attribution_verified = (
        response_model == cfg["model"]
        if isinstance(response_model, str) and response_model.strip()
        else None
    )
    try:
        raw_parsed = parse_typed_answers(answers, coin, perception, questions)
    except Exception as exc:  # noqa: BLE001 — malformed primary response is no observation
        logger.warning(f"[research] {coin}: invalid SystemOne primary response: {exc}")
        return None
    raw_parsed.pop("_answers", None)  # raw probs go to the archives, not analysis
    # Primary-only calibration and trap veto happen AFTER the raw comparison
    # snapshot.  The challenger must be compared with the model's actual typed
    # answer, not with a downstream gate-mutated verdict.
    parsed = dict(raw_parsed)

    # Conf calibration scalar (see primary_engine_config): unit rescale of
    # the ONE confidence scalar every downstream consumer reads (entry
    # gate, short gate, mover bypass, sizing ladder), applied before any
    # gate sees it. Clamp at 1.0; mult 1.0 = no-op, byte-identical. The
    # reasoning line keeps the RAW conv — offline pricing stays raw-scale.
    mult = float(cfg.get("conf_multiplier") or 1.0)
    if mult != 1.0 and parsed["confidence"]:
        parsed["confidence"] = round(min(1.0, parsed["confidence"] * mult), 4)

    # Entry trap veto (seat-level, config `llm.primary_engine.trap_veto_*`):
    # the nano-tuned optimum (trap<=.35 rung, +$53.48 vs +$38.35 at live
    # bars on the 15,792-state walk) — a LONG/SHORT the seat calls with a
    # trap noul ABOVE the threshold is downgraded to VETO, the executor's
    # categorical rejection (never upgraded by whale/composite/breakout
    # force paths). Entry-only: CLOSE/PASS/VETO untouched; threshold 0 =
    # off, byte-identical to the seat without the knob.
    thr = cfg.get("trap_veto_threshold") or 0.0
    # Cohort tag (B.46): a with-the-signal entry whose state carries a
    # matching vwap field. Attached to the verdict so the executor's runner
    # gate can apply the model+cohort admission (the cohort's entries live
    # under the general conf floor AND outside its shape requirements —
    # 0/34 reach conf 0.65, 1/60 pass structured_short). Model-scoping is
    # structural: only THIS seat (its own state + model identity) tags;
    # another model in the seat would emit its own identity or nothing.
    cohort_tag = _trap_veto_cohort_tag(state, parsed.get("side"))
    if cohort_tag and parsed["verdict"] in ("LONG", "SHORT"):
        parsed["cohort_tag"] = cohort_tag
    if thr > 0 and parsed["verdict"] in ("LONG", "SHORT"):
        trap_p = float((answers.get("trap") or {}).get("noul", 0.0))
        # Per-cohort bar override (B.46): with-the-signal entries whose
        # state carries a matching vwap field use the cohort bar; anything
        # else keeps the global bar (absent overrides = byte-identical).
        bar = thr
        tag = cohort_tag
        if tag and tag in (cfg.get("trap_veto_overrides") or {}):
            bar = cfg["trap_veto_overrides"][tag]
        # Annotate the line with the cohort tag ONLY when the override is
        # what set the bar — without an override the lines stay byte-
        # identical to the pre-B.46 format (watchlist greps depend on it).
        note = f"({tag}) " if bar != thr else ""
        if trap_p > bar:
            if cfg.get("trap_veto_shadow_mode", True):
                logger.warning(
                    f"[research] {coin}: primary trap {trap_p:.2f} > {bar:.2f} "
                    f"{note}"
                    f"— WOULD BE VETOED (shadow; entry proceeds)"
                )
            else:
                parsed["reasoning"] = (
                    (parsed.get("reasoning") or "")
                    + f" [trap_veto: trap {trap_p:.2f} > {bar:.2f}]"
                )
                parsed["verdict"], parsed["side"] = "VETO", None
                logger.warning(
                    f"[research] {coin}: primary trap {trap_p:.2f} > {bar:.2f} "
                    f"{note}"
                    f"— VETOED (entry blocked)"
                )
        elif bar > thr and trap_p > thr:
            # The cohort bar is the ONLY reason this entry proceeds — log it
            # so the promoted cohort stays grep-separable for the ledger join.
            # Regime annotation (B.46): the archive read is regime-SYMMETRIC
            # for fade-shorts (+1.59%/ep down vs +1.55%/ep up) but the window
            # never saw a sustained euphoric tape — tag every override-pass
            # so the live join can cut by regime and gate later WITH evidence
            # if a regime dependency appears. Fail-open: a regime-read fault
            # must never cost the entry or the line.
            try:
                from hermes_trader.agents import market_regime
                _reg = market_regime.detect_regime("BTC")
            except Exception:  # noqa: BLE001
                _reg = "unknown"
            logger.info(
                f"[research] {coin}: trap {trap_p:.2f} <= cohort bar {bar:.2f} "
                f"({tag}) — global bar {thr:.2f} overridden, entry proceeds "
                f"(regime={_reg})"
            )
    request_json = json.dumps({"state": state, "questions": questions})
    return {
        "model": cfg["model"],
        "response_model": response_model,
        "attribution_verified": attribution_verified,
        "parsed": parsed,
        "raw_parsed": raw_parsed,
        "answers": answers,
        "state": state,
        "questions": questions,
        "request_json": request_json,
        "request_sha256": hashlib.sha256(request_json.encode()).hexdigest(),
        "wall_ms": wall_ms,
        "server_ms": server_ms,
    }


def record_dv(entry: Dict[str, Any]) -> None:
    """Historical/unwired legacy decision-voice observer row recorder;
    best-effort and never an active routing path.  Append one row; an eval
    artifact must never interrupt trading (the duel-store pattern)."""
    row = {"ts": int(time.time() * 1000), **entry}
    try:
        with _log_lock:
            with open(dv_file(), "a") as f:
                f.write(json.dumps(row) + "\n")
    except Exception:  # noqa: BLE001
        pass


# ── state + schema builders ────────────────────────────────────────────────

def _setup_tag_line(
    coin: str,
    perception: Dict[str, Any],
    tf1h: Dict[str, Any],
    tf4h: Dict[str, Any],
    tf1d: Dict[str, Any],
) -> Optional[str]:
    """[setup-shadow] setup-tag accrual line (t_daf39dec).

    Tags are the ROBUST+ LONG setup classes from the 2026-10-20 setup battery
    (scratch/_setup_battery.py / .log: same sign >=4/5 regime windows where
    the bare trend-stack axis is regime-beta). Computed from live scan state
    ONLY and logged — tags NEVER enter the state dict/prompt (that would
    contaminate the counterfactual being accrued). Thresholds are the battery's
    own constants, deliberately hardcoded (flight recorder, not a knob):
      S1 fresh flip    1h ema8>ema21 AND 4h ema8<ema21 AND 3h tape > +1%
      S3 fresh move    1d ema8>ema21 AND 24h tape in [+2%, +8%]
      S6 sqz release   rangeCompression fired AND 3h tape > +0.5%
      S7 trend expand  1d ema8>ema21 AND adx14(1d) >= 25 AND 3h tape > 0
    Returns the line, or None when no tag fires (silent, like
    [momentum-shadow]). Join key: coin + log timestamp -> the scan's decision
    row + forward returns.
    """
    chg3 = perception.get("chg3_pct")
    d24 = perception.get("daily_move_pct")
    u1 = _bool_above((tf1h or {}).get("ema8"), (tf1h or {}).get("ema21"))
    u4 = _bool_above((tf4h or {}).get("ema8"), (tf4h or {}).get("ema21"))
    ud = _bool_above((tf1d or {}).get("ema8"), (tf1d or {}).get("ema21"))
    adxd = (tf1d or {}).get("adx14")
    fired = {t.get("name") for t in (perception.get("triggers") or [])
             if t.get("fired")}
    tags: List[str] = []
    if u1 and not u4 and isinstance(chg3, (int, float)) and chg3 > 1.0:
        tags.append("S1")
    if ud and isinstance(d24, (int, float)) and 2.0 <= d24 <= 8.0:
        tags.append("S3")
    if "rangeCompression" in fired and isinstance(chg3, (int, float)) and chg3 > 0.5:
        tags.append("S6")
    if (ud and isinstance(adxd, (int, float)) and adxd >= 25
            and isinstance(chg3, (int, float)) and chg3 > 0.0):
        tags.append("S7")
    if not tags:
        return None
    chg3_s = f"{chg3:+.2f}" if isinstance(chg3, (int, float)) else "na"
    d24_s = f"{d24:+.2f}" if isinstance(d24, (int, float)) else "na"
    adx_s = f"{adxd:.1f}" if isinstance(adxd, (int, float)) else "na"
    return (f"[setup-shadow] {coin} tags={','.join(tags)} "
            f"chg3={chg3_s} chg24={d24_s} adx1d={adx_s}")


# t_8577433e (2026-11-26): extension-evidence fields — the gauntlet's
# C-label arm (plan 2026-11-26_102317). Two distilled 1h-tape facts computed
# from CONFIRMED 1h bars only (a bar counts iff t + 1h <= call ts — the same
# no-lookahead rule the gauntlet priced under):
#   off_24h_low_pct = (mid - min low of last 24 confirmed 1h) / minLow * 100
#   ema_dist_pct    = (mid - EMA4(last 100 confirmed 1h closes)) / EMA4 * 100
# Verdict-side evidence (2,954-row three-arm replay on a replica seat):
# BN2 5%/6h bar-gated net +106pp, both halves positive (+54.7/+51.4); on the
# REALIZED last-week book, 25/63 entry calls vetoed: +$27.16 losers avoided
# vs $14.47 collateral -> net +$12.69. The unframed numeric arm (B) was
# REJECTED (raised off-target conf). Values ride the archived prompt-log
# blob, so a no-clause control prompt is rebuilt by stripping the ONE key:
# scripts/llm_ab_replay.py --strip-ext. Knob: profile ext_fields, default
# off = byte-identical state, hot rollback.
_EXT_ONE_H_MS = 3_600_000
_EXT_KNOB_WARNED = set()  # dedupe config-typo warnings (cfg rebuilt per hot-reload)


def _ext_knob(v: Any) -> tuple:
    """(on, style) for the ext_fields knob — WHITELIST parse, fail CLOSED
    toward off (independent review t_5bf8ed25, finding 1: the old
    'unknown-truthy -> directive' parse fail-OPENED toward the known-harmful
    directive sentence (t_ce765165 trap saturation); plausible hand-edits
    'factsx ', '', null, 'off ' all silently armed it).
    off: false/'false'/'0'/'off'/'none'/''  |  variants: 'facts'/'factsx'
    (case/space tolerant)  |  bare true/'true'/'1' -> directive (byte-compat
    of the already-priced arm + --strip-ext control)  |  anything else ->
    OFF + one loud warning per distinct value. Never silent directive."""
    s = str(v).strip().lower()
    if s in ("false", "0", "off", "none", ""):
        return False, "directive"
    if s in ("facts", "factsx"):
        return True, s
    if s in ("true", "1", "yes"):
        return True, "directive"
    if s not in _EXT_KNOB_WARNED:
        _EXT_KNOB_WARNED.add(s)
        logger.warning(
            f"[dv] ext_fields knob value {v!r:.100} not recognised — knob left "
            f"OFF (expected one of: false/true/facts/factsx)")
    return False, "directive"


def _ext_label(style: str, off: float, dist: float) -> tuple:
    """(key, value) for the gated ext label. LOCKSTEP with
    scratch/extf_fields.apply_ext_fields modes label/facts/factsx — if you
    change one, change the other, or live prompts stop matching the priced
    arms (ext-fields lockstep rule)."""
    side = "above" if dist > 0 else "below"
    facts = f"price {off:.1f}% above 24h low, {abs(dist):.1f}% {side} fast 1h EMA"
    if style == "facts":
        return "short_chase_risk", facts
    if style == "factsx":
        return "price_extension", facts
    return "short_chase_risk", facts + " — short is entering the bounce, not the flush"


def _ext_fields_from_rows(rows: List[Dict[str, Any]], ts_ms: int,
                          mid: float) -> Optional[tuple]:
    """(off_24h_low_pct, ema_dist_pct) from ascending 1h bar dicts, or None
    when depth/values are missing. Lockstep with the gauntlet's shared
    module (extf_fields.fields_at): same confirmed-bar cut, same 24-low /
    100-EMA(alpha 0.4) windows, same guards. If you change one, change the
    other or live prompts stop matching the priced arm."""
    import bisect
    try:
        ts_list = [r["t"] for r in rows]
        closes = [r.get("c") for r in rows]
        lows = [r.get("l") for r in rows]
        if not ts_list:
            return None
        i = bisect.bisect_right(ts_list, ts_ms)
        if i > 0 and ts_list[i - 1] + _EXT_ONE_H_MS > ts_ms:
            i -= 1
        if i < 30:
            return None
        win_lows = lows[max(0, i - 24):i]
        min_low_v = None
        for x in win_lows:
            if x is None:
                return None
            if min_low_v is None or x < min_low_v:
                min_low_v = x
        if min_low_v is None or min_low_v <= 0:
            return None
        min_low = float(min_low_v)
        off = (mid - min_low) / min_low * 100.0
        win = closes[max(0, i - 100):i]
        closes_f: List[float] = []
        for x in win:
            if x is None:
                return None
            closes_f.append(float(x))
        ema = closes_f[0]
        for x in closes_f[1:]:
            ema = ema + 0.4 * (x - ema)
        if ema <= 0:
            return None
        dist = (mid - ema) / ema * 100.0
        return max(0.0, off), dist
    except (KeyError, TypeError):
        return None


def _ext_position_fields(coin: str, mid: float,
                         now_ms: int) -> Optional[tuple]:
    """Series lookup wrapper — dv is best-effort: a store/marketd fault means
    'no field', never a broken scan or a faked value.

    Marketd-first when HERMES_MARKETD_READS is on (zero-weight candles_range);
    direct store read otherwise or on any marketd fault (fail-open in
    hl_client.fetch_confirmed_series). Needs >=30 confirmed 1h bars for the
    ext_fields windows (24-low + 100-EMA, alpha 0.4), hence count=160.
    """
    try:
        from hermes_trader.client import hl_client as _hl
        rows = _hl.fetch_confirmed_series(coin, "1h", 160)
    except Exception:  # noqa: BLE001
        return None
    return _ext_fields_from_rows(rows, now_ms, mid)


def build_state(
    coin: str,
    perception: Dict[str, Any],
    tf1h: Dict[str, Any],
    tf4h: Dict[str, Any],
    tf1d: Dict[str, Any],
    funding_raw: str,
    news: str,
    open_positions: List[Dict[str, Any]],
    win_rate: float,
    n_closes: int,
    max_state_chars: int = DEFAULT_MAX_STATE_CHARS,
    fade_shape: str = "fields",
    emit_composite_score: bool = False,
    vwap_fields: bool = False,
    breakout_side_label: bool = False,
    crowded_mover_label: bool = False,
    setup_shadow: bool = False,
    ext_fields: bool = False,
    ext_style: str = "directive",
) -> Dict[str, Any]:
    """The STATE: a compact structured snapshot of what the chat prompt says
    in prose. Deliberately lean (~1-2k tokens): the decision model's edge is
    reading facts and scoring them, not following a long instruction chain —
    the doctrine lives in the question descriptions instead.

    No lookahead, no prices beyond what the scan already had. Keys are stable
    so historical accrual rows stay comparable."""
    held = next(
        (p for p in (open_positions or []) if p.get("coin") == coin), None
    )
    # B.44 fade-family state fix 2026-10-14 (d3-nano gauntlet, 870 calls x 4
    # arms): the side-less names mfiExtreme/rsiDivergence in triggers_fired
    # act as danger-tokens for the decision model — trap-prob up, vetoes on
    # winners, zero directional value (strip-only arm: +40.5% priced). With
    # side-aware fields instead, alignment is 99% and the fields_nonames arm
    # nets +24.4% with a neutral trap delta. So: names out, fields in.
    triggers: List[str] = []
    fade_fields: Dict[str, Any] = {}

    def _label(t: Dict[str, Any]) -> str:
        # t_a99fdac2 (B.44 doctrine: names must carry side): render the
        # range-break as breakoutUp:0.42% / breakoutDown:0.12% instead of
        # the side-less "breakout" — the NXPC 2026-10-15 loss rode a 12bp
        # DOWNWARD scrape presented to the seat as a bullish-sounding name.
        # Render-site only: the internal trigger name, composite weights,
        # gate lookups and shadow logs keep using "breakout".
        if (breakout_side_label and t.get("name") == "breakout"
                and t.get("side") in ("up", "down")):
            pct = t.get("pct_break")
            pct_s = f":{pct:.2f}%" if isinstance(pct, (int, float)) else ""
            return f"breakout{'Up' if t['side'] == 'up' else 'Down'}{pct_s}"
        return t.get("name") or ""

    for t in (perception.get("triggers") or []):
        if not t.get("fired"):
            continue
        name = t.get("name")
        if fade_shape != "fields":
            # decision2 shape (B.44/B.45 re-run): names stay, no fields.
            triggers.append(_label(t))
            continue
        if name == "mfiExtreme":
            if t.get("side"):
                fade_fields["mfi_extreme"] = {
                    "signal": f"mfi_{t.get('kind')}",
                    "trade_side": t["side"],
                    "expected_move": "price_reverts_from_volume_exhaustion",
                    "mfi_value": t.get("mfi_value"),
                    "threshold": t.get("threshold"),
                }
            continue
        if name == "rsiDivergence":
            if t.get("side"):
                fade_fields["rsi_divergence"] = {
                    "signal": f"rsi_divergence_{t.get('flavour')}",
                    "trade_side": t["side"],
                    "expected_move": "momentum_reversal_from_divergence",
                    "price_extreme_pct": t.get("extreme_pct"),
                }
            continue
        triggers.append(_label(t))

    def _tf(d: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ema8": _round(d.get("ema8")),
            "ema21": _round(d.get("ema21")),
            "ema8_above_ema21": _bool_above(d.get("ema8"), d.get("ema21")),
            "rsi14": _round(d.get("rsi14")),
            "atr14": _round(d.get("atr14")),
            "adx14": _round(d.get("adx14")),
        }

    state: Dict[str, Any] = {
        "coin": coin,
        "mid": perception.get("mid"),
        "daily_move_pct": perception.get("daily_move_pct"),
        "funding_rate": funding_raw,
        "triggers_fired": triggers,
        "tf_1h": _tf(tf1h or {}),
        "tf_4h": _tf(tf4h or {}),
        "tf_1d": _tf(tf1d or {}),
    }
    # Crowded-mover label (t_1999904f, 2026-10-17): name the poison fact for
    # the seat. The conviction ladder rewards "trend + structure + catalyst
    # all agree" with no freshness concept, and the trigger name "dailyMover"
    # reads as strength — the seat sees ONLY positive tokens on a stretched
    # crowded mover and scores it top-rung (executed mover longs conf
    # 0.71-0.88, n=29, -$2.64, 4 max_loss; blocked mover class n=158,
    # -$2.08/trade). This emits the pre-computed crowdedness flag (>=bar 24h
    # move AND >=$3M vol — the same source the gates veto on) as a named
    # field so the model can weigh it instead of inferring "10% = late" from
    # a raw number. Emitted ONLY when true: the ~96% non-mover states stay
    # byte-identical, minimizing conf drift. Profile knob
    # `crowded_mover_label`, default off (breakout_side_label pattern).
    if crowded_mover_label and any(
            t.get("name") == "dailyMover" and t.get("fired")
            for t in (perception.get("triggers") or [])):
        state["crowdedMover"] = True
    # B.45 per-field gauntlet 2026-10-14: track_record is net-negative for
    # every seat model tested and no longer rides the state (add −11.96% on
    # nano, −2.75% on decision2 — a ~0.63 lifetime win rate reads as caution
    # and vetoed winners worth +12.21%). composite_score is MODEL-DEPENDENT:
    # harmful on nano (strip +1.67%, it suppressed vetoes) but HELPFUL on
    # decision2 (scoreadd arm +12.04%, 908 calls) — so it is a per-model
    # profile knob (emit_composite_score), default off. win_rate/n_closes
    # params kept for call-site stability; the chat seat still sees both in
    # prose.
    # B.45 2026-10-14: the news feed has NEVER fired since go-live (no
    # BRAVE_API_KEY — all 19,955 archived calls carry literal "no news"), so
    # news_recent was a constant token and news_negative was answered blind.
    # Owner call: drop the field + question while the feed is disabled; they
    # auto-return the moment real headlines flow.
    if _news_live(news):
        state["news_recent"] = news.strip()[:1500]
    if emit_composite_score and perception.get("composite_score") is not None:
        state["composite_score"] = _round(perception.get("composite_score"))
    # vwapDeviation numeric fields (B.46, d2-tuned): the gauntlet's vw-full
    # arm shape. The NAME already rides triggers_fired on the seat path
    # (the shadow filter is chat-prompt only); the numbers are the knob.
    # Verdict-side re-score: mildly POSITIVE for decision2 (+43pp on the
    # vwap cohort, thin) — profile-gated, logged so the live accrual can be
    # re-checked before it hardens.
    if vwap_fields:
        vw = next((t for t in (perception.get("triggers") or [])
                   if t.get("fired") and t.get("name") == "vwapDeviation"), None)
        if vw and vw.get("side"):
            state["vwap_deviation"] = {
                "shape": vw.get("shape"),
                "suggested_side": vw.get("side"),
                "z_sigma": vw.get("z"),
                "anchor_age_bars": vw.get("age"),
            }
            logger.info(
                f"[dv] vwap_deviation fields emitted: {state['vwap_deviation']} "
                f"(profile vwap_fields on — B.46 watch)"
            )
    whale = perception.get("whale_signal")
    if whale:
        state["whale_signal"] = whale if isinstance(whale, str) else str(whale)
    if held:
        hp: Dict[str, Any] = {
            "side": held.get("side"),
            "size_usd": _round(held.get("size_usd")),
        }
        # B.39 close-voice audit 2026-10-10: the close_now question was asked
        # blind to position depth (side+size only) — dv_close_now capped at
        # ~0.23 lifetime. Entry price + live PnL (abs + % vs entry, computed
        # against the scan's mid) ride the state so the decision model can
        # actually weigh "structure flipped" against how deep the bag is.
        entry = _round(held.get("entry_px"))
        if entry:
            hp["entry_px"] = entry
            mid = perception.get("mid")
            try:
                pnl = held.get("unrealized_pnl_usd")
                if pnl is not None:
                    hp["unrealized_pnl_usd"] = _round(pnl, 2)
                if mid:
                    raw = (mid - entry) / entry * 100
                    if held.get("side") == "short":
                        raw = -raw
                    hp["pnl_pct_vs_entry"] = _round(raw, 2)
            except (TypeError, ValueError):
                pass
        state["held_position"] = hp

    # Fade fields ride LAST (same position the gauntlet arms appended them).
    state.update(fade_fields)

    # Bound the state (encode_record's max_state_tokens analogue): if the
    # JSON is over budget, drop the news text first — it is the bulkiest and
    # the least structural part.
    try:
        if len(json.dumps(state)) > max_state_chars:
            if "news_recent" in state:
                state["news_recent"] = state["news_recent"][: max(0, max_state_chars // 4)]
    except (TypeError, ValueError):
        pass

    # [setup-shadow] accrual (t_daf39dec): emitted ONLY when the profile
    # knob setup_shadow is on — and it NEVER touches the state dict above.
    # Single emit owner is _setup_tag_line. Wire this knob on ONE call path
    # at a time (primary seat path only today) or lines duplicate per scan.
    if setup_shadow:
        _tag_line = _setup_tag_line(coin, perception, tf1h, tf4h, tf1d)
        if _tag_line:
            logger.info(_tag_line)

    # t_8577433e (2026-11-26): short_chase_risk rides LAST, after the trim —
    # the exact append position the priced gauntlet arm used on the archived
    # state, so on-knob live prompts match the arm and off-knob states stay
    # byte-identical.
    if ext_fields:
        _mid = perception.get("mid")
        try:
            _fv = (_ext_position_fields(coin, float(_mid), int(time.time() * 1000))
                   if _mid else None)
        except Exception:  # noqa: BLE001 — dv is best-effort, never break the scan
            _fv = None
        if _fv is not None:
            _off, _dist = _fv
            if _off >= 1.5 or _dist > 0:
                _key, _val = _ext_label(ext_style, _off, _dist)
                state[_key] = _val
                if ext_style == "directive":
                    logger.info(
                        f"[dv] short_chase_risk emitted: off={_off:.1f}% "
                        f"dist={_dist:+.1f}% (profile ext_fields on — t_8577433e live)"
                    )
                else:
                    logger.info(
                        f"[dv] {_key} emitted ({ext_style}): off={_off:.1f}% "
                        f"dist={_dist:+.1f}% (profile ext_fields — t_ce765165 variants)"
                    )
    return state


def _news_live(news: Any) -> bool:
    """True only when the feed actually produced headline text (B.45)."""
    return bool(news) and str(news).strip().lower() not in ("no news", "none")


# ---------------------------------------------------------------------------
# Momentum doctrine (F3 arm, t_757ed56a round-4 gauntlet 2026-10-22): a
# QUAL-conditional rewrite of the direction criteria for rows where the 6h
# momentum arm has fired decisively while the 4h EMA structure is still far
# (>0.7%) from its 8/21 cross — the population the EMA doctrine taught the
# seat to PASS (rescue class: ctrl converted 1/54 long-breakaways and 68/108
# established shorts, med conf 0.33-0.38, ~1 row/scan cleared 0.65). The
# gauntlet's arm taxonomy (all scored on t_757ed56a): emission scope is the
# whole safety story — F1/F2 emitted the clause on ALL fired rows and lost
# ground on churn (184 dirflips on fired-nonqual rows); F3 emitted on qual
# rows ONLY and was the only net-positive arm (+$9.27, ex-b3 $23.07 vs ctrl
# $13.8, canary perfect: 0.000 drift on all 1,328 unfired rows). The strings
# below are BYTE-IDENTICAL to the measured F3 arm's transforms (band text
# replaces "as trend authority" the same way), so the live patch IS the
# tested arm. Profile knob `momentum_doctrine`, default OFF = questions and
# state byte-identical to today for every row (hot, per-seat, rollback by
# profile like breakout_side_label).
MOM_DOCTRINE_DIST_MAX_PCT = -0.7   # ema8(4h) vs ema21(4h) distance, must be <=
MOM_DOCTRINE_MOM_LONG_PCT = 6.0    # up arm: live 6h net must be >=
MOM_DOCTRINE_MOM_SHORT_PCT = -5.0  # dn arm: live 6h net must be <=
_MOM_LONG_CRIT_OLD = "Clean bullish 4h/1d EMA alignment"
_MOM_LONG_CRIT_NEW = ("Clean bullish 4h/1d EMA alignment, or a fired uptrendMomentum "
                      "trigger (a fresh 6h trend momentum up) as trend authority")
_MOM_SHORT_CRIT_OLD = "Clean bearish 4h/1d EMA alignment"
_MOM_SHORT_CRIT_NEW = ("Clean bearish 4h/1d EMA alignment, or a fired downtrendMomentum "
                       "trigger (a fresh 6h trend momentum down) as trend authority")
_MOM_LONG_BAND = (" \u2014 this is a BREAKAWAY: the 6h momentum trigger fired decisively "
                  "while the 4h EMA8 is still far (>0.7%) from the EMA21 cross, i.e. "
                  "the move is far from confirmation rather than chasing it; if entry "
                  "structure is clean, conviction in the 0.66-0.78 band is warranted")
_MOM_SHORT_BAND = (" \u2014 this confirms an ESTABLISHED downtrend: the 6h momentum "
                   "trigger is firing down decisively while the 4h EMA8 sits far "
                   "(>0.7%) below the EMA21 cross; if entry structure is clean, "
                   "conviction in the 0.66-0.78 band is warranted")

# Recovery-leg guard (t_4a4ccea1 B): emission-gated clause appended to the
# SHORT direction criterion when the state is already in the RECOVERY
# quadrant. Why: the '1h bounce in a downtrend' doctrine + the lagging 1d
# EMA anchor made the seat SHORT the Dec-1 recovery cohort (AAVE 12-01
# 03:59: daily_move +5.0%, 4h EMA8 already ABOVE EMA21, the seat's own
# trap 0.67 / conviction 1.25 - fused conf 0.31 still cleared the 0.29
# seat bar). The standing guardrail 'never short when both 4h and 1d are
# bullish' structurally CANNOT fire there: a recovery is by definition
# 4h-bullish/1d-bearish (the 1d leg lags). Emission condition reads only
# state fields already present (no new state key - the key-name primer
# trap, t_ce765165). Profile knob `recovery_leg_guard`, default OFF =
# questions byte-identical for every row (hot per-seat rollback).
RG_DAILY_MIN_PCT = 2.0
_RG_SHORT_SUFFIX = (" \u2014 but only while the 4h is still bearish: when the 4h "
                    "EMA8 sits ABOVE its EMA21 and the coin is up >=2% over "
                    "24h, the downtrend is reversing into a recovery leg; "
                    "shorting a recovery is a chase unless the 1h EMA8 has "
                    "crossed back below its EMA21.")


def momentum_doctrine_eval(perception: Dict[str, Any],
                           tf4h: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Qual predicate for the F3 doctrine: arm FIRED + deep EMA distance +
    decisive live 6h net. Returns {side, mom6h_pct, ema4h_to_cross_pct} or
    None (= no doctrine emission this scan; questions stay byte-identical).
    The net is the momentum hit's `live_net_move` (the raw 6h close-to-close
    the [momentum-shadow] line prices), NOT the Theil-Sen score that decides
    `fired` — the gauntlet cohort is defined by the net rule, same as the
    aligned-short lane probe."""
    hits = {t.get("name"): t for t in (perception.get("triggers") or [])
            if isinstance(t, dict)}
    try:
        e8 = float(tf4h.get("ema8"))
        e21 = float(tf4h.get("ema21"))
    except (AttributeError, TypeError, ValueError):
        return None
    if not e8 or not e21:
        return None
    dist = (e8 / e21 - 1.0) * 100.0
    if dist > MOM_DOCTRINE_DIST_MAX_PCT:
        return None
    for name, side, ok_net in (("uptrendMomentum", "long", MOM_DOCTRINE_MOM_LONG_PCT),
                               ("downtrendMomentum", "short", MOM_DOCTRINE_MOM_SHORT_PCT)):
        h = hits.get(name) or {}
        if not h.get("fired"):
            continue
        net = h.get("live_net_move")
        if net is None:
            continue
        try:
            net = float(net)
        except (TypeError, ValueError):
            continue
        if (net >= ok_net) if side == "long" else (net <= ok_net):
            return {"side": side, "mom6h_pct": round(net, 1),
                    "ema4h_to_cross_pct": round(dist, 2)}
    return None


def recovery_guard_eval(perception: Dict[str, Any],
                        tf4h: Dict[str, Any]) -> bool:
    """Qual predicate for the recovery-leg guard: the 4h EMA8 ALREADY sits
    above EMA21 (the intraday trend leg has flipped bullish) while the 24h
    move is positive and material (>= RG_DAILY_MIN_PCT). That is the
    recovery quadrant: the 1d EMA anchor still reads bearish because it
    lags 12-24h, and the standing '1h bounce in a downtrend' doctrine then
    reads the recovery itself as the bounce. Malformed/absent fields ->
    False (no emission; questions byte-identical — the guard is protective
    text, never a fail-closed bar). Numeric predicate on ema8/ema21 via
    _bool_above: the tf4h dict here is the PRODUCER shape from
    research._compute_indicators, which carries NO ema8_above_ema21 flag
    (that flag exists only in rendered state; audit deleg_51876656).
    Non-finite daily_move_pct is a data gap -> inert, matching risk_gates
    doctrine."""
    try:
        if _bool_above(tf4h.get("ema8"), tf4h.get("ema21")) is not True:
            return False
        dm = perception.get("daily_move_pct")
        if dm is None:
            return False
        v = float(dm)
        return math.isfinite(v) and v >= RG_DAILY_MIN_PCT
    except (AttributeError, TypeError, ValueError):
        return False


def build_questions(held: bool, news_live: bool = False,
                    doctrine: Optional[Dict[str, Any]] = None,
                    recovery_guard: bool = False) -> Dict[str, Dict[str, Any]]:
    """The question schema for one research call. `close_now` is asked ONLY
    when the coin is held — a decision model can't misread a CLOSE for a
    coin it was never asked about, so the phantom-CLOSE class (2026-09-04
    xyz:HOOD) is structurally impossible here, not just guarded.
    `news_negative` is asked ONLY when the news feed is live (B.45) —
    verdict_from_answers treats its absence as news_risk=none.
    `doctrine` (F3 momentum doctrine, qualified row only) rewrites the ONE
    side's direction criterion (clause + conviction band); doctrine=None is
    byte-identical to the pre-F3 schema — the DV observer always passes
    None, so the shadow baseline never sees the edit.
    `recovery_guard` (t_4a4ccea1 B, qualified row only) appends the
    recovery-leg clause to the SHORT criterion — composed AFTER doctrine
    (synthetic composition pin only: momentum doctrine's short arm requires
    EMA8 >=0.7% BELOW EMA21, mutually exclusive with guard qual; a doctrine
    LONG + guard co-emission is the reachable combo), False is
    byte-identical (the DV observer never passes True; the guard exists
    only on the entry-primary path)."""
    direction = DIRECTION_QUESTION
    if doctrine and doctrine.get("side") in ("long", "short"):
        crit = dict(DIRECTION_QUESTION["criteria"])
        if doctrine["side"] == "long":
            crit["long"] = _MOM_LONG_CRIT_OLD in crit["long"] and \
                crit["long"].replace(_MOM_LONG_CRIT_OLD, _MOM_LONG_CRIT_NEW + _MOM_LONG_BAND) \
                or crit["long"]
        else:
            crit["short"] = _MOM_SHORT_CRIT_OLD in crit["short"] and \
                crit["short"].replace(_MOM_SHORT_CRIT_OLD, _MOM_SHORT_CRIT_NEW + _MOM_SHORT_BAND) \
                or crit["short"]
        direction = {**DIRECTION_QUESTION, "criteria": crit}
    if recovery_guard:
        crit = dict(direction["criteria"])
        crit["short"] = crit["short"].rstrip(".") + _RG_SHORT_SUFFIX
        direction = {**direction, "criteria": crit}
    q = {
        "direction": direction,
        "conviction": CONVICTION_QUESTION,
        "trap": TRAP_QUESTION,
    }
    if news_live:
        q["news_negative"] = NEWS_NEG_QUESTION
    if held:
        q["close_now"] = CLOSE_QUESTION
    return q


def _round(v: Any, nd: int = 6) -> Any:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return round(f, nd)


def _bool_above(a: Any, b: Any) -> Optional[bool]:
    try:
        return float(a) > float(b)
    except (TypeError, ValueError):
        return None


# ── the call ───────────────────────────────────────────────────────────────

def call_systemone(
    base_url: str,
    api_key: str,
    model: str,
    state: Dict[str, Any],
    questions: Dict[str, Dict[str, Any]],
    timeout_s: float = DEFAULT_TIMEOUT_S,
    metadata: Optional[Dict[str, Any]] = None,
) -> tuple:
    """POST <base>/v1/systemone. Returns (answers, wall_ms, server_ms) or
    (None, wall_ms, None) on ANY failure — NEVER raises (the primary's verdict
    is already in hand; this is an observer). server_ms comes from the
    response's timings block when the backend reports it.

    Response contract (llama.cpp server-decision / TypeSafe): {"model",
    "answers": {qid: {...}}, "usage": {input_tokens, output_tokens: 0}}.
    choice -> {choice, confidence, probabilities}; score -> {score,
    confidence, legend, probabilities}; noul -> {noul: P(true)}. When
    ``metadata`` is supplied it receives the response's ``model`` identity;
    the default return shape remains ``(answers, wall_ms, server_ms)``."""
    t0 = time.monotonic()
    try:
        loop = asyncio.new_event_loop()
        try:
            call_kwargs = {"metadata": metadata} if metadata is not None else {}
            answers, server_ms = loop.run_until_complete(
                _async_dv_call(
                    base_url, api_key, model, state, questions, timeout_s,
                    **call_kwargs,
                )
            )
        finally:
            loop.close()
        return answers, int((time.monotonic() - t0) * 1000), server_ms
    except Exception as e:  # noqa: BLE001
        kind = "TIMED OUT" if isinstance(e, httpx.TimeoutException) else f"failed ({type(e).__name__})"
        logger.warning(f"[dv] decision-voice call {kind} (non-fatal) — row not recorded")
        return None, int((time.monotonic() - t0) * 1000), None


async def _async_dv_call(
    base_url: str,
    api_key: str,
    model: str,
    state: Dict[str, Any],
    questions: Dict[str, Dict[str, Any]],
    timeout_s: float,
    metadata: Optional[Dict[str, Any]] = None,
) -> tuple:
    url = base_url.rstrip("/") + "/v1/systemone"
    body = {"model": model, "state": state, "questions": questions}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s)) as client:
        resp = await client.post(url, json=body, headers=headers)
        if not resp.is_success:
            logger.warning(
                f"[dv] systemone HTTP {resp.status_code}: {(resp.text or '')[:200]}"
            )
            return None, None
        data = resp.json()
        if metadata is not None:
            # The response model is authoritative attribution; do not infer it
            # from the configured slot when an endpoint has been swapped.
            metadata["model"] = data.get("model")
        answers = data.get("answers")
        if not isinstance(answers, dict) or not answers:
            logger.warning("[dv] systemone returned 200 but no answers object")
            return None, None
        server_ms = None
        timings = data.get("timings")
        if isinstance(timings, dict):
            try:
                server_ms = int(round(
                    float(timings.get("prompt_ms", 0)) + float(timings.get("predicted_ms", 0))
                ))
            except (TypeError, ValueError):
                server_ms = None
        return answers, server_ms


# ── answers -> verdict dict (parse_verdict-shaped) ─────────────────────────

def verdict_from_answers(
    answers: Dict[str, Any],
    coin: str,
    perception: Dict[str, Any],
) -> Dict[str, Any]:
    """Map the typed answers onto the SAME dict shape parse_verdict returns,
    so the accrual joins the existing duel/counterfactual scoring machinery.

    Rules (fixed, logged raw probabilities alongside so every threshold
    variant is priced offline — no tuning constants in the live path):
      - held + close_now true-prob > direction-margin rules -> CLOSE
      - direction long/short -> LONG/SHORT (side derived, like parse_verdict)
      - direction none + trap -> VETO (active rejection)
      - direction none, no trap -> PASS
      - confidence = conviction expected level / (levels-1), i.e. 0..1.
    entry/stop/tp are NOT produced by a decision model — entry_px = mid,
    stops stay 0 (the deterministic DSL owns the bracket anyway).
    """
    out = {
        "verdict": "PASS",
        "confidence": 0.0,
        "side": None,
        "entry_px": perception.get("mid", 0),
        "stop_px": 0.0,
        "tp_px": 0.0,
        "news_risk": "none",
        "reasoning": "",
        "ai_down": False,
        "close_guard_downgraded": False,
    }

    dir_a = answers.get("direction") or {}
    probs = dir_a.get("probabilities") or {}
    p_long = float(probs.get("long", 0.0))
    p_short = float(probs.get("short", 0.0))
    p_none = float(probs.get("none", 0.0))
    # "none" wins ties: an absent/empty probability map must degrade to
    # PASS, never to an accidental directional call.
    top = max(((p_long, "long"), (p_short, "short"), (p_none, "none")),
              key=lambda t: (t[0], t[1] == "none"))

    conv_a = answers.get("conviction") or {}
    levels = conv_a.get("probabilities") or {}
    n_levels = max(len(levels), 1)
    # expected level index / (n_levels-1) -> 0..1
    try:
        exp_level = sum(i * float(p) for i, p in enumerate(levels.values())) / max(
            sum(float(p) for p in levels.values()), 1e-9
        )
    except (TypeError, ValueError):
        exp_level = 0.0
    confidence = max(0.0, min(1.0, exp_level / (n_levels - 1))) if n_levels > 1 else 0.0

    trap_p = float((answers.get("trap") or {}).get("noul", 0.0))
    news_p = float((answers.get("news_negative") or {}).get("noul", 0.0))
    close_p = (answers.get("close_now") or {}).get("noul")

    if news_p >= 0.5:
        out["news_risk"] = "negative"

    # CLOSE only exists when the coin was held (the question is only asked
    # then) — the phantom-CLOSE class is impossible by construction.
    if close_p is not None and float(close_p) >= 0.5:
        out["verdict"] = "CLOSE"
    elif top[1] == "long":
        out["verdict"], out["side"] = "LONG", "long"
    elif top[1] == "short":
        out["verdict"], out["side"] = "SHORT", "short"
    elif trap_p >= 0.5:
        out["verdict"] = "VETO"
    else:
        out["verdict"] = "PASS"

    out["confidence"] = round(confidence, 4)
    out["reasoning"] = (
        f"dv: dir L{p_long:.2f}/S{p_short:.2f}/N{p_none:.2f} "
        f"conv{confidence:.2f} trap{trap_p:.2f} news{news_p:.2f}"
        + (f" close{float(close_p):.2f}" if close_p is not None else "")
    )
    # Raw answers ride along for offline threshold pricing (never in the
    # analysis dict — that stays lean; the DV JSONL keeps them).
    out["_answers"] = answers
    return out


def validate_typed_answers(answers: Any, questions: Optional[Dict[str, Any]] = None) -> None:
    """Validate the typed response envelope question-by-question before mapping.

    Each requested question must define a ``choice``/``score``/``noul`` shape.
    Non-empty choice probability maps must cover exactly the question's option
    criteria, non-empty score maps must cover exactly the ordered level range,
    and the answer's declared type, selected option/value, confidence, and score
    must have finite typed shapes.  The legacy mapper's complete empty direction
    probability map remains a PASS/0 abstention; legacy unrequested
    ``news_negative`` zero values remain neutral and cannot change ``news_risk``.
    Unrequested non-zero extras, contradictory choice fields, and malformed
    question objects fail closed.
    """
    if not isinstance(answers, dict) or not answers:
        raise ValueError("answers must be a non-empty object")

    question_map: Dict[str, Dict[str, Any]] = {}
    if questions is not None:
        if not isinstance(questions, dict) or not questions:
            raise ValueError("questions must be a non-empty object")
        question_map = questions
        for question_id, spec in question_map.items():
            if (
                not isinstance(spec, dict)
                or spec.get("type") not in {"choice", "score", "noul"}
            ):
                raise ValueError(f"question {question_id!r} must define a typed shape")
        for question_id in question_map:
            if question_id not in answers:
                raise ValueError(f"missing answer for question {question_id!r}")
        for question_id in answers:
            if question_id not in question_map:
                extra = answers[question_id]
                if question_id != "news_negative":
                    raise ValueError(f"answer {question_id!r} was not requested")
                if (
                    not isinstance(extra, dict)
                    or set(extra.keys()) - {"type", "noul"}
                    or "probabilities" in extra
                    or "noul" not in extra
                    or extra.get("type") not in (None, "noul")
                ):
                    raise ValueError(
                        "unrequested news_negative answer must be a legacy zero noul"
                    )
                if isinstance(extra["noul"], bool) or not isinstance(
                    extra["noul"], (int, float)
                ):
                    raise ValueError(
                        "unrequested news_negative answer must be the legacy zero"
                    )
                try:
                    extra_noul = float(extra["noul"])
                except OverflowError:
                    raise ValueError(
                        "unrequested news_negative answer must be the legacy zero"
                    )
                if not math.isfinite(extra_noul) or extra_noul != 0.0:
                    raise ValueError(
                        "unrequested news_negative answer must be the legacy zero"
                    )

    def number(value: Any, label: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be a number")
        try:
            as_float = float(value)
        except OverflowError:
            raise ValueError(f"{label} must be finite and in [0, 1]")
        if not math.isfinite(as_float) or not 0.0 <= as_float <= 1.0:
            raise ValueError(f"{label} must be finite and in [0, 1]")

    def typed_confidence(answer: Dict[str, Any], question_id: str) -> None:
        confidence = answer.get("confidence")
        if confidence is None:
            raise ValueError(f"answer {question_id!r} confidence is missing")
        number(confidence, f"answer {question_id!r} confidence")

    for question_id, answer in answers.items():
        if questions is not None and question_id not in question_map:
            if question_id == "news_negative":
                continue
            raise ValueError(f"answer {question_id!r} was not requested")
        if not isinstance(answer, dict):
            raise ValueError(f"answer {question_id!r} must be an object")

        if questions is None:
            if "probabilities" not in answer and "noul" not in answer:
                raise ValueError(f"answer {question_id!r} is incomplete")
            if "probabilities" in answer:
                probabilities = answer["probabilities"]
                if not isinstance(probabilities, dict):
                    raise ValueError(
                        f"answer {question_id!r} probabilities must be an object"
                    )
                for option, probability in probabilities.items():
                    number(probability, f"answer {question_id!r} probability {option!r}")
            if "noul" in answer:
                number(answer["noul"], f"answer {question_id!r} noul")
            continue

        spec = question_map[question_id]
        qtype = spec["type"]
        answer_type = answer.get("type")
        if answer_type is not None and answer_type != qtype:
            raise ValueError(
                f"answer {question_id!r} type {answer_type!r} does not match question type {qtype!r}"
            )

        if qtype == "choice":
            if set(answer.keys()) - {"type", "probabilities", "choice", "confidence"}:
                raise ValueError(f"choice answer {question_id!r} has unexpected fields")
            if "noul" in answer:
                raise ValueError(f"choice answer {question_id!r} cannot carry noul")
            probabilities = answer.get("probabilities")
            if not isinstance(probabilities, dict):
                raise ValueError(
                    f"answer {question_id!r} probabilities must be an object"
                )
            if not probabilities:
                # Only the legacy direction abstention accepts an empty choice map.
                if question_id != "direction":
                    raise ValueError(
                        f"choice answer {question_id!r} must cover its option values"
                    )
                continue
            if answer_type != "choice":
                raise ValueError(f"choice answer {question_id!r} must declare type choice")
            criteria = spec.get("criteria")
            if isinstance(criteria, dict) and criteria:
                required = set(criteria.keys())
            elif question_id == "direction":
                required = {"long", "short", "none"}
            else:
                raise ValueError(
                    f"choice question {question_id!r} criteria must be a non-empty object"
                )
            if set(probabilities.keys()) != required:
                raise ValueError(
                    f"choice answer {question_id!r} probabilities must cover exactly the option keys"
                )
            for option, probability in probabilities.items():
                number(probability, f"answer {question_id!r} probability {option!r}")
            choice = answer.get("choice")
            if not isinstance(choice, str) or choice not in required:
                raise ValueError(f"choice answer {question_id!r} must name a valid option")
            if float(probabilities[choice]) < max(float(v) for v in probabilities.values()):
                raise ValueError(f"choice answer {question_id!r} contradicts its probabilities")
            typed_confidence(answer, question_id)

        elif qtype == "score":
            if set(answer.keys()) - {
                "type", "probabilities", "score", "confidence", "legend"
            }:
                raise ValueError(f"score answer {question_id!r} has unexpected fields")
            if "noul" in answer:
                raise ValueError(f"score answer {question_id!r} cannot carry noul")
            probabilities = answer.get("probabilities")
            if not isinstance(probabilities, dict):
                raise ValueError(
                    f"answer {question_id!r} probabilities must be an object"
                )
            if not probabilities:
                raise ValueError(
                    f"score answer {question_id!r} probabilities must cover every level"
                )
            if answer_type != "score":
                raise ValueError(f"score answer {question_id!r} must declare type score")
            criteria = spec.get("criteria")
            if isinstance(criteria, list) and 2 <= len(criteria) <= 10:
                levels = len(criteria)
            elif question_id == "conviction":
                levels = 5
            else:
                raise ValueError(
                    f"score question {question_id!r} criteria must be a 2..10 ordered list"
                )
            indices: set[int] = set()
            for key, probability in probabilities.items():
                if isinstance(key, bool):
                    raise ValueError(f"score answer {question_id!r} level key is invalid")
                if isinstance(key, int):
                    index = key
                elif isinstance(key, str) and key.isdigit():
                    index = int(key)
                else:
                    raise ValueError(f"score answer {question_id!r} level key is invalid")
                if index < 0 or index >= levels or index in indices:
                    raise ValueError(f"score answer {question_id!r} level key is out of range")
                indices.add(index)
                number(probability, f"answer {question_id!r} level {index} probability")
            if indices != set(range(levels)):
                raise ValueError(
                    f"score answer {question_id!r} probabilities must cover every level"
                )
            score = answer.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"score answer {question_id!r} score is out of range")
            try:
                score_float = float(score)
            except OverflowError:
                raise ValueError(f"score answer {question_id!r} score is out of range")
            if not math.isfinite(score_float) or not 0.0 <= score_float <= float(levels - 1):
                raise ValueError(f"score answer {question_id!r} score is out of range")
            typed_confidence(answer, question_id)

        else:  # noul
            if set(answer.keys()) - {"type", "noul"}:
                raise ValueError(f"noul answer {question_id!r} has unexpected fields")
            if "probabilities" in answer:
                raise ValueError(f"noul answer {question_id!r} cannot carry probabilities")
            noul = answer.get("noul")
            if noul is None:
                raise ValueError(f"answer {question_id!r} is incomplete")
            number(noul, f"answer {question_id!r} noul")


def parse_typed_answers(
    answers: Any,
    coin: str,
    perception: Dict[str, Any],
    questions: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse a validated typed response; raise ValueError on bad envelopes."""
    validate_typed_answers(answers, questions)
    parsed = verdict_from_answers(answers, coin, perception)
    if not isinstance(parsed, dict) or parsed.get("verdict") not in {
        "LONG", "SHORT", "PASS", "VETO", "CLOSE"
    }:
        raise ValueError("typed answer mapper returned an invalid verdict")
    parsed = dict(parsed)
    # Callers need the exact response blob for archives; never trust a fake or
    # legacy mapper to supply this private key correctly.
    parsed["_answers"] = answers
    return parsed


# ── the research hook ──────────────────────────────────────────────────────

def decision_voice_verdict(
    coin: str,
    perception: Dict[str, Any],
    tf1h: Dict[str, Any],
    tf4h: Dict[str, Any],
    tf1d: Dict[str, Any],
    funding_raw: str,
    news: str,
    open_positions: List[Dict[str, Any]],
    win_rate: float,
    n_closes: int,
    primary_verdict: str,
    primary_confidence: float,
    primary_ms: int = 0,
) -> Optional[Dict[str, Any]]:
    """Historical decision-voice observer hook, retired from live routing and
    unwired by current research/executor/risk_gates. Run the observer for one
    offline research call; returns the row dict (for the analysis snapshot +
    session log), or None when disabled/failed.

    Best-effort end to end, exactly like _duelist_verdict: any fault logs a
    warning and returns None — a failed observer is 'no observation', never
    a PASS."""
    try:
        cfg = _dv_config()
        if cfg is None:
            return None
        held = any(p.get("coin") == coin for p in (open_positions or []))
        state = build_state(
            coin, perception, tf1h, tf4h, tf1d, funding_raw, news,
            open_positions, win_rate, n_closes,
            max_state_chars=cfg["max_state_chars"],
            fade_shape="fields" if cfg.get("fade_fields", True) else "names",
            emit_composite_score=bool(cfg.get("composite_score", False)),
            vwap_fields=bool(cfg.get("vwap_fields", False)),
            breakout_side_label=bool(cfg.get("breakout_side_label", False)),
        )
        questions = build_questions(held, news_live=_news_live(news))
        answers, wall_ms, server_ms = call_systemone(
            cfg["base_url"], cfg["api_key"], cfg["model"], state, questions,
            timeout_s=cfg["timeout_s"],
        )
        if answers is None:
            return None
        parsed = parse_typed_answers(answers, coin, perception, questions)
        answers = parsed.pop("_answers")

        # Observer conf calibration (see _dv_config): same scalar semantics as
        # the seat path — rescale dv_confidence, clamp at 1.0, 1.0 = no-op.
        mult = float(cfg.get("conf_multiplier") or 1.0)
        if mult != 1.0 and parsed["confidence"]:
            parsed["confidence"] = round(min(1.0, parsed["confidence"] * mult), 4)

        row = {
            "coin": coin,
            "perception_id": perception.get("id", "unknown"),
            "mode": str(read_agent_config().get("mode", "OFF")),
            "dv_model": cfg["model"],
            "primary_model": _primary_model_name(),
            "primary_verdict": primary_verdict,
            "primary_confidence": primary_confidence,
            "dv_verdict": parsed["verdict"],
            "dv_confidence": parsed["confidence"],
            "dv_side": parsed["side"],
            # The two SCALARS the live gates read (2026-10-07 clef-gate scope,
            # .hermes/plans/2026-10-07-clef-gate-close-voice-scope.md Change 1).
            # These must ride the analysis whitelist + the executor entry
            # context too — a field not in the whitelist silently never
            # reaches the executor (the 2026-08 pitfall). Raw probabilities
            # stay in `dv_answers` for offline threshold pricing.
            "dv_trap": float((answers.get("trap") or {}).get("noul", 0.0)),
            "dv_close_now": (answers.get("close_now") or {}).get("noul"),
            "dv_news_risk": parsed["news_risk"],
            "dv_reasoning": parsed["reasoning"][:300],
            "dv_answers": answers,
            "held": held,
            "mid": perception.get("mid"),
            "composite_score": perception.get("composite_score"),
            "primary_ms": int(primary_ms or 0),
            "dv_ms": wall_ms,
            "dv_server_ms": server_ms,
        }
        record_dv(row)

        # Archive the typed request/response in the prompt-log under its own
        # role so the replay tooling can price it later. The "prompt" here is
        # the state+questions JSON (self-contained — no reference row).
        try:
            from hermes_trader.agents import prompt_log
            prompt_log.record_call({
                "ts": int(time.time() * 1000),
                "coin": coin,
                "role": "decision_voice",
                "model": cfg["model"],
                "perception_id": perception.get("id", "unknown"),
                "mode": row["mode"],
                "mid": perception.get("mid"),
                "composite_score": perception.get("composite_score"),
                "prior_block_injected": False,
                "system_prompt": None,
                "user_message": json.dumps({"state": state, "questions": questions}),
                "raw_response": json.dumps(answers),
                "parsed": {
                    "verdict": parsed["verdict"],
                    "confidence": parsed["confidence"],
                    "side": parsed["side"],
                    "entry_px": parsed["entry_px"],
                    "stop_px": parsed["stop_px"],
                    "tp_px": parsed["tp_px"],
                    "reasoning": parsed["reasoning"][:2000],
                    "ai_down": False,
                    "close_guard_downgraded": False,
                },
                "wall_ms": wall_ms,
                "server_ms": server_ms,
            })
        except Exception:  # noqa: BLE001 — archive is best-effort
            pass

        logger.info(
            f"[dv] {coin}: primary {primary_verdict} (conf {primary_confidence:.2f}) "
            f"vs decision-voice {cfg['model']} {parsed['verdict']} "
            f"(conf {parsed['confidence']:.2f}, {wall_ms}ms"
            + (f", {server_ms}ms srv" if server_ms is not None else "")
            + f") — {'AGREE' if parsed['verdict'] == primary_verdict else 'SPLIT'}"
        )
        return row
    except Exception as e:  # noqa: BLE001 — the primary verdict is already in hand
        logger.warning(f"[dv] decision-voice hook failed for {coin} (non-fatal): {e!r}")
        return None


def _primary_model_name() -> str:
    try:
        from hermes_trader.agents.duel_store import effective_primary_model
        return effective_primary_model()
    except Exception:  # noqa: BLE001
        return "?"
