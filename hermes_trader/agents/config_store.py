"""Read/write the agent config at .agent-config.json."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable

logger = logging.getLogger(__name__)


_JSON_NUMBER_RE = re.compile(
    r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
)


def is_json_number_lexeme(lexeme: str) -> bool:
    """Return whether *lexeme* is exactly one JSON number, ASCII only."""
    return isinstance(lexeme, str) and _JSON_NUMBER_RE.fullmatch(lexeme) is not None


class JsonUnderflowFloat(float):
    """Float-compatible sentinel for a nonzero JSON number that underflowed.

    The original lexeme lets the new neutral and confidence-floor gates
    distinguish a tiny malformed bar from an explicit numeric zero. Unrelated
    config consumers retain normal float behavior; config_jsonable serializes
    lossless source text only for those keys and converts unrelated sentinels
    back to plain floats.
    """

    lexeme: str
    _float_value: float

    def __new__(cls, lexeme: str) -> "JsonUnderflowFloat":
        obj = super().__new__(cls, float(lexeme))
        obj.lexeme = lexeme
        obj._float_value = float(lexeme)
        return obj

    def __float__(self) -> float:
        return self._float_value

    def __repr__(self) -> str:
        return self.lexeme


def is_nonzero_underflow(raw: Any) -> bool:
    """Identify numeric values or lexemes that float() turns into zero."""
    if isinstance(raw, JsonUnderflowFloat):
        return True
    if not isinstance(raw, str):
        return False
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return False
    if value != 0.0:
        return False
    significand = raw.strip().lower().split("e", 1)[0]
    # Python's float() accepts Unicode decimal digits.  Inspect their numeric
    # values too, rather than treating only ASCII 1-9 as a nonzero significand.
    for char in significand:
        if char.isdecimal() and unicodedata.decimal(char) != 0:
            return True
    return False


def _json_number_zero_significand(raw: str) -> bool:
    """Whether an exact JSON-number lexeme has a mathematical-zero mantissa."""
    significand = raw.lower().split("e", 1)[0]
    return not any(
        char.isdecimal() and unicodedata.decimal(char) != 0
        for char in significand
    )


def parse_confidence_floor(
        raw: Any, *, allow_zero: bool = True,
        strict_snapshot: bool = False) -> Any:
    """Parse a finite confidence floor in [0, 1], or return ``None``.

    Strings must be exact ASCII JSON-number lexemes.  In particular, Python-only
    forms such as padded whitespace, a leading plus, ``.65``, and Unicode digits
    are malformed rather than alternate spellings accepted by ``float()``.
    Booleans, non-finite values, overflow, and nonzero underflow are rejected;
    mathematical zero remains available to callers that intentionally allow it.
    ``strict_snapshot`` additionally accepts zero-significand lexemes whose
    extreme exponent Decimal cannot represent, without changing ordinary
    resolver/profile fallback behavior.
    """
    if isinstance(raw, bool) or isinstance(raw, JsonUnderflowFloat):
        return None
    if isinstance(raw, str):
        if not raw.isascii() or not is_json_number_lexeme(raw):
            return None
        if strict_snapshot and _json_number_zero_significand(raw):
            # Decimal rejects exponents outside its context even when the
            # significand is mathematically zero.  Handle that case lexically,
            # preserving the sign of explicit negative zero.
            value = -0.0 if raw.startswith("-") else 0.0
        else:
            try:
                decimal_value = Decimal(raw)
                value = float(decimal_value)
            except (InvalidOperation, TypeError, ValueError, OverflowError):
                return None
            if not decimal_value.is_finite():
                return None
            if value == 0.0 and decimal_value != 0:
                return None
    elif isinstance(raw, (int, float)):
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
    else:
        return None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    if value == 0.0 and not allow_zero:
        return None
    return value


_NEUTRAL_ALIASES = {
    "neutralCrowdedWithMinConf": "neutral_crowded_with_min_conf",
    "neutralCrowdedWithShadow": "neutral_crowded_with_shadow",
}
_NEUTRAL_CONFIG_KEYS = {
    "neutral_crowded_with_min_conf", "neutral_crowded_with_shadow",
    *_NEUTRAL_ALIASES,
}
# These keys feed a minimum-confidence floor through the resolver, aligned
# override, runner/profile overlays, or a nested gate-bar container.  Preserve
# their source text so a write/read round-trip cannot turn an underflowed
# nonzero bar into the documented numeric-zero gate-off value.
_CONFIDENCE_FLOOR_KEYS = frozenset({
    "min_ai_confidence", "minAiConfidence",
    "aligned_min_conf", "alignedMinConf",
    "min_confidence", "minConfidence", "min_conf", "minConf",
    "min_long_confidence", "minLongConfidence",
    "min_short_confidence", "minShortConfidence",
    "entry_min_confidence", "entryMinConfidence",
    "entry_min_short_confidence", "entryMinShortConfidence",
    "counter_regime_min_conf", "counterRegimeMinConf",
    "crowded_with_min_conf", "crowdedWithMinConf",
    "bypass_low_volume_min_conf", "bypassLowVolumeMinConf",
    "conf_bar", "confBar", "escape_min_conf", "escapeMinConf",
    "neutral_low_conf_max", "neutralLowConfMax",
})
# Cohort admission values are confidence floors keyed by "<model>/<tag>".
# Preserve their source text as well; the map itself is not a scalar floor.
_LOSSLESS_CONFIG_KEYS = (
    _NEUTRAL_CONFIG_KEYS | _CONFIDENCE_FLOOR_KEYS | {"cohort_admissions"}
)
_NEUTRAL_CONFLICT = "<conflicting neutral config aliases>"


class _RawNeutralConfig(dict):
    """A dict with non-enumerated raw neutral values for strict snapshots.

    Ordinary consumers see the same mapping keys and legacy coercions.  The
    attribute is metadata only; it is never serialized as a config field.
    """

    def __init__(self, value=(), raw_neutral=None):
        super().__init__(value)
        self._raw_neutral = raw_neutral


def _raw_neutral_values(config: Any) -> Dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    return {
        key: config[key] for key in _NEUTRAL_CONFIG_KEYS if key in config
    }


def _wrap_raw_neutral(value: Any) -> Any:
    """Copy config containers while retaining raw neutral producer values."""
    if isinstance(value, dict):
        out = _RawNeutralConfig(
            value, raw_neutral=_raw_neutral_values(value))
        for key, item in value.items():
            out[key] = _wrap_raw_neutral(item)
        return out
    if isinstance(value, list):
        return [_wrap_raw_neutral(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_wrap_raw_neutral(item) for item in value)
    return value


def copy_config_preserving_raw_neutral(config: Any) -> Any:
    """Shallow-copy a config dict without dropping raw-neutral metadata."""
    if not isinstance(config, dict):
        return config
    raw = getattr(config, "_raw_neutral", None)
    if raw is None:
        return dict(config)
    return _RawNeutralConfig(config, raw_neutral=raw)


def inherit_raw_neutral_provenance(target: Any, source: Any) -> Any:
    """Carry source raw-neutral metadata through a snapshot copy."""
    raw = getattr(source, "_raw_neutral", None)
    if raw is None or not isinstance(target, dict):
        return target
    return _RawNeutralConfig(target, raw_neutral=raw)


_MISSING = object()


def _copy_raw_neutral_value(value: Any, source: Any, allow_plain: bool) -> Any:
    """Copy one winning value without retaining the loser's raw metadata."""
    if not isinstance(value, dict) or not isinstance(source, dict):
        return value
    raw = getattr(source, "_raw_neutral", None)
    if raw is None:
        if not allow_plain:
            return dict(value)
        raw = _raw_neutral_values(source)
    out = _RawNeutralConfig(value, raw_neutral=raw)
    for key, item in value.items():
        if key in source:
            out[key] = _copy_raw_neutral_value(
                item, source[key], allow_plain)
    return out


def _neutral_group_present(
        mapping: Dict[str, Any], raw: Any, canonical: str) -> bool:
    """Whether a mapping or its raw provenance names this neutral setting."""
    if any(canonical_config_key(key) == canonical for key in mapping):
        return True
    return bool(raw) and any(
        canonical_config_key(key) == canonical for key in raw)


def _neutral_group_items(mapping: Dict[str, Any], canonical: str) -> Dict[str, Any]:
    """Return one source's values for a canonical neutral setting.

    A single winning spelling is retained.  Multiple spellings from one source
    go through the existing conflict-aware canonicalizer; across sources the
    caller selects the winning source first, so a loser cannot create a conflict.
    """
    items = {
        key: mapping[key] for key in mapping
        if canonical_config_key(key) == canonical
    }
    if len(items) > 1:
        return canonicalize_neutral_keys(items)
    return items


def _neutral_group_raw(source: Any, canonical: str) -> Dict[str, Any]:
    """Return raw values belonging only to the selected winning source."""
    source_raw = getattr(source, "_raw_neutral", None)
    if source_raw is None:
        return _neutral_group_items(source, canonical)
    return {
        key: value for key, value in source_raw.items()
        if canonical_config_key(key) == canonical
    }


def merge_raw_neutral_provenance(
        target: Any, base: Any, overlay: Any, *,
        nested_keys: Iterable[str] = ()) -> Any:
    """Merge ordinary values and raw provenance with overlay precedence.

    ``target`` is the already-merged ordinary mapping.  Exact keys in
    ``overlay`` win; ``nested_keys`` names values merged as ``{**base, **bar}``.
    Neutral snake/camel spellings are groups for precedence purposes: a winning
    overlay removes every losing alias from both the mapping and raw metadata.
    Multiple raw spellings within the winning source still go through the
    existing conflict-aware canonicalizer, so malformed or conflicting raw
    producer values remain fail-closed.
    """
    if not isinstance(target, dict):
        return target
    base = base if isinstance(base, dict) else {}
    overlay = overlay if isinstance(overlay, dict) else {}
    target_raw = getattr(target, "_raw_neutral", None)
    base_raw = getattr(base, "_raw_neutral", None)
    overlay_raw = getattr(overlay, "_raw_neutral", None)
    has_raw = (target_raw is not None or base_raw is not None
               or overlay_raw is not None)
    nested_keys = frozenset(nested_keys)
    if not has_raw:
        return target

    raw = dict(target_raw or {})
    out = _RawNeutralConfig(target, raw_neutral=raw)
    canonical_groups = set()
    for source, source_raw in (
            (target, target_raw), (base, base_raw), (overlay, overlay_raw)):
        for key in list(source) + list(source_raw or {}):
            canonical = canonical_config_key(key)
            if canonical in _NEUTRAL_CONFIG_KEYS:
                canonical_groups.add(canonical)

    for canonical in canonical_groups:
        if _neutral_group_present(overlay, overlay_raw, canonical):
            winner = overlay
        elif _neutral_group_present(base, base_raw, canonical):
            winner = base
        else:
            winner = target
        group_raw = _neutral_group_raw(winner, canonical)
        # Raw aliases can survive an earlier canonicalization.  Reconstruct
        # from them when there are several, preserving conflict detection.
        if len(group_raw) > 1:
            group_items = canonicalize_neutral_keys(group_raw)
        else:
            group_items = _neutral_group_items(winner, canonical)
            if not group_items and group_raw:
                group_items = canonicalize_neutral_keys(group_raw)
        for key in list(out):
            if canonical_config_key(key) == canonical:
                out.pop(key)
        for key in list(raw):
            if canonical_config_key(key) == canonical:
                raw.pop(key)
        out.update(group_items)
        raw.update(group_raw)

    for key, item in target.items():
        if canonical_config_key(key) in _NEUTRAL_CONFIG_KEYS:
            continue
        base_item = base.get(key, _MISSING)
        overlay_item = overlay.get(key, _MISSING)
        if (key in nested_keys and isinstance(base_item, dict)
                and isinstance(overlay_item, dict)):
            out[key] = merge_raw_neutral_provenance(
                item, base_item, overlay_item)
        elif overlay_item is not _MISSING:
            out[key] = _copy_raw_neutral_value(
                item, overlay_item, has_raw)
        elif base_item is not _MISSING:
            out[key] = _copy_raw_neutral_value(
                item, base_item, has_raw)
    out._raw_neutral = raw
    return out


def _drop_shadowed_neutral_gate_bars(
        merged: Any, bars: Dict[str, Any]) -> Any:
    """Remove duplicate nested aliases superseded by a direct profile bar.

    A profile may put a neutral bar directly in ``gate_bars``; the legacy
    overlay promotes that bar to the top level.  If the base also carries a
    nested copy under another spelling, retaining it would both duplicate the
    setting and reintroduce a malformed losing raw value.  The winning direct
    bar supersedes that nested copy.  Nested gate blocks are handled by the
    recursive provenance merge instead.
    """
    if not isinstance(merged, dict):
        return merged
    nested = merged.get("gate_bars")
    if not isinstance(nested, dict):
        return merged
    nested = copy_config_preserving_raw_neutral(nested)
    nested_raw = getattr(nested, "_raw_neutral", None)
    raw = dict(nested_raw) if nested_raw is not None else None
    for key in bars:
        canonical = canonical_config_key(key)
        if canonical not in _NEUTRAL_CONFIG_KEYS:
            continue
        for nested_key in list(nested):
            if canonical_config_key(nested_key) == canonical:
                nested.pop(nested_key)
        if raw is not None:
            for raw_key in list(raw):
                if canonical_config_key(raw_key) == canonical:
                    raw.pop(raw_key)
    if isinstance(nested, _RawNeutralConfig) and raw is not None:
        nested._raw_neutral = raw
    merged["gate_bars"] = nested
    return merged


def canonical_config_key(key: Any) -> Any:
    """Map a supported neutral-crowd alias to its canonical snake key."""
    return _NEUTRAL_ALIASES.get(key, key) if isinstance(key, str) else key


def is_neutral_config_key(key: Any) -> bool:
    """Return whether *key* is a lossless neutral-crowd config alias."""
    return isinstance(key, str) and key in _NEUTRAL_CONFIG_KEYS


def is_lossless_config_key(key: Any) -> bool:
    """Return whether a config key requires lossless numeric source text."""
    return isinstance(key, str) and key in _LOSSLESS_CONFIG_KEYS


_ALIAS_INVALID = object()


def _numeric_alias_value(raw: Any) -> Any:
    """Return the finite numeric value used by the neutral bar, if any."""
    if isinstance(raw, bool) or isinstance(raw, JsonUnderflowFloat):
        return _ALIAS_INVALID
    if isinstance(raw, (int, float)):
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return _ALIAS_INVALID
        return value if math.isfinite(value) else _ALIAS_INVALID
    if isinstance(raw, str) and raw.isascii():
        try:
            value = float(raw.strip())
        except (TypeError, ValueError, OverflowError):
            return _ALIAS_INVALID
        if value == 0.0:
            significand = raw.strip().lower().split("e", 1)[0]
            if any(char in "123456789" for char in significand):
                return _ALIAS_INVALID
        return value if math.isfinite(value) else _ALIAS_INVALID
    return _ALIAS_INVALID


def _shadow_alias_value(raw: Any) -> Any:
    """Return the boolean coercion used by neutral shadow, if unambiguous."""
    if isinstance(raw, JsonUnderflowFloat):
        return _ALIAS_INVALID
    if raw is None:
        return True  # _as_bool(raw, True) default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value in ("true", "1", "yes", "on"):
            return True
        if value in ("false", "0", "no", "off"):
            return False
        return _ALIAS_INVALID
    if isinstance(raw, (int, float)):
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return _ALIAS_INVALID
        return raw != 0 if math.isfinite(value) else _ALIAS_INVALID
    return _ALIAS_INVALID


def _same_neutral_value(left: Any, right: Any, key: Any = None) -> bool:
    """Compare aliases using the selected key's accepted coercion rules."""
    if key == "neutral_crowded_with_min_conf":
        if isinstance(left, JsonUnderflowFloat) or isinstance(right, JsonUnderflowFloat):
            return (isinstance(left, JsonUnderflowFloat)
                    and isinstance(right, JsonUnderflowFloat)
                    and left.lexeme == right.lexeme)
        left_value = _numeric_alias_value(left)
        right_value = _numeric_alias_value(right)
        if left_value is not _ALIAS_INVALID and right_value is not _ALIAS_INVALID:
            return left_value == right_value
    elif key == "neutral_crowded_with_shadow":
        left_value = _shadow_alias_value(left)
        right_value = _shadow_alias_value(right)
        if left_value is not _ALIAS_INVALID and right_value is not _ALIAS_INVALID:
            return left_value == right_value
    if type(left) is not type(right):
        return False
    if isinstance(left, JsonUnderflowFloat):
        return left.lexeme == right.lexeme
    if isinstance(left, float):
        return left == right or (math.isnan(left) and math.isnan(right))
    try:
        return bool(left == right)
    except Exception:
        return False


def canonicalize_neutral_keys(config: Any) -> Any:
    """Collapse neutral snake/camel aliases without choosing a conflict.

    A conflicting pair becomes an ASCII malformed marker. The restrictive gate
    therefore fails closed (or defaults to shadow), rather than silently
    selecting whichever alias happened to be written first.
    """
    if not isinstance(config, dict):
        return config
    raw_neutral = getattr(config, "_raw_neutral", None)
    out = dict(config)
    if raw_neutral is not None:
        out = _RawNeutralConfig(out, raw_neutral=raw_neutral)
    for alias, canonical in _NEUTRAL_ALIASES.items():
        if alias not in config:
            continue
        if canonical not in config:
            out[canonical] = config[alias]
        elif not _same_neutral_value(config[canonical], config[alias], canonical):
            out[canonical] = _NEUTRAL_CONFLICT
        out.pop(alias, None)
    return out


def config_jsonable(value: Any, key: Any = None) -> Any:
    """Make config JSON-safe without changing unrelated numeric semantics.

    Lossless neutral/confidence scalar values retain underflow/non-finite
    source text as strings; unrelated underflow sentinels become ordinary
    floats again. Dict keys are canonicalized so aliases cannot survive as
    duplicate effective settings.
    """
    if isinstance(value, JsonUnderflowFloat):
        return (value.lexeme if is_lossless_config_key(key)
                else float(value))
    if (isinstance(value, float) and is_lossless_config_key(key)
            and not math.isfinite(value)):
        return str(value)
    if isinstance(value, dict):
        normalized = canonicalize_neutral_keys(value)
        return {
            config_jsonable(item_key): config_jsonable(
                item,
                key if (
                    is_neutral_config_key(key) or key == "cohort_admissions"
                ) else item_key,
            )
            for item_key, item in normalized.items()
        }
    if isinstance(value, list):
        return [config_jsonable(item, key) for item in value]
    if isinstance(value, tuple):
        return tuple(config_jsonable(item, key) for item in value)
    return value


def parse_json_float(lexeme: str) -> Any:
    """Parse an ASCII JSON number without losing nonzero values to underflow.

    Nonzero lexemes that become signed zero are wrapped with their source text;
    ordinary values and mathematical zeroes remain ordinary floats. Python's
    Unicode-digit and other non-JSON float extensions are rejected.
    """
    if not is_json_number_lexeme(lexeme):
        raise ValueError(f"not a JSON number lexeme: {lexeme!r}")
    value = float(lexeme)
    if value != 0.0:
        return value
    # JSON's significand is everything before e/E. A nonzero digit there means
    # the mathematical value is nonzero even when float() underflowed it.
    significand = lexeme.lower().split("e", 1)[0]
    if any(char in "123456789" for char in significand):
        return JsonUnderflowFloat(lexeme)
    return value


def parse_scalar_float(lexeme: str) -> Any:
    """Parse an ASCII CLI/dashboard float without losing underflow lexemes.

    Unlike the JSON parser, this retains the historical acceptance of ASCII
    Python float forms; non-ASCII numeric extensions are rejected so they stay
    strings and are handled as malformed by restrictive gates.
    """
    if not isinstance(lexeme, str) or not lexeme.isascii():
        raise ValueError(f"not an ASCII scalar number: {lexeme!r}")
    value = float(lexeme)
    if value == 0.0:
        significand = lexeme.lower().split("e", 1)[0]
        if any(char in "123456789" for char in significand):
            return JsonUnderflowFloat(lexeme)
    return value


# Use absolute path based on this file's location (hermes-trader project root)
# __file__ = .../hermes-trader/hermes_trader/agents/config_store.py
# Go up 3 levels: agents/ → hermes_trader/ → hermes-trader/
# Override with HERMES_AGENT_CONFIG_FILE when deploying behind a mounted volume.
_CONFIG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.environ.get(
    "HERMES_AGENT_CONFIG_FILE",
    os.path.join(_CONFIG_DIR, ".agent-config.json"),
)

# ── Model profiles (config-repo split 2026-10-14) ────────────────────────
# Model-SPECIFIC tuning (model id, sampling, per-engine trap thresholds,
# fade-shape choice, per-model endpoint) lives in one file per model under
# MODEL_CONFIG_DIR, referenced from the main JSON by name:
#
#   "llm": { "primary_engine": {"engine": "systemone",
#                               "model_profile": "decision2-lux-9b", ...} }
#
# and config-models/decision2-lux-9b.json holds the tuning. Merge rule:
# the profile file is the BASE, inline slot keys OVERRIDE it (so an
# emergency one-off override never requires editing the profile). A slot
# without "model_profile" is returned untouched — fully back-compat.
# Fail-open: unreadable/corrupt profile logs LOUD and degrades to the
# inline keys only (a seat with no model key then behaves per its own
# absent-config policy, e.g. primary_engine_config stays "llm").
MODEL_CONFIG_DIR = os.environ.get(
    "MODEL_CONFIG_DIR",
    os.path.join(os.path.dirname(CONFIG_PATH) or ".", "config-models"),
)


def read_model_profile(name: str) -> Dict[str, Any]:
    """Read config-models/<name>.json. Fail-open: {} on any problem, with a
    LOUD log — callers merge it as the base layer."""
    name = str(name or "").strip()
    if not name or "/" in name or "\\" in name or name.startswith("."):
        logger.warning(f"[config] model_profile name {name!r} invalid — ignored")
        return {}
    path = os.path.join(MODEL_CONFIG_DIR, f"{name}.json")
    try:
        with open(path, "r") as f:
            profile = json.load(f, parse_float=parse_json_float)
        if isinstance(profile, dict):
            return _wrap_raw_neutral(profile)
        logger.warning(f"[config] model profile {path} is not an object — ignored")
    except FileNotFoundError:
        logger.warning(
            f"[config] model_profile '{name}' not found at {path} — using inline "
            f"slot keys ONLY (a seat needing model/base_url goes to its absent-config policy)"
        )
    except Exception as e:  # noqa: BLE001 — fail-open by contract
        logger.warning(f"[config] model profile {path} unreadable ({e}) — ignored")
    return {}


def read_model_profile_for_model(model_name: str) -> Dict[str, Any]:
    """Resolve a seat's ANSWERING model name to its profile file.

    The analysis dict carries the model name (engine slot "model" /
    llm.primary.model), which may differ from the profile FILE name (e.g.
    "Qwen3.8-27B-..." lives in qwen3.8-27b-iq2xs.json). Match order: exact
    file name, then any profile whose "model" key matches
    case-insensitively. Fail-open: {} when nothing matches (silent — this
    runs on every analysis; a seat simply having no profile is normal).
    """
    name = str(model_name or "").strip()
    if not name or "\\" in name or name.startswith("."):
        return {}
    low = name.lower()
    # A slash-bearing response model (e.g. a llama-server GGUF path) is never
    # used as a path component; it is matched only against the fixed profile
    # files' "model" values. Exact filename resolution remains limited to
    # slash-free names and the configured MODEL_CONFIG_DIR.
    if "/" not in name and os.path.exists(
        os.path.join(MODEL_CONFIG_DIR, f"{name}.json")
    ):
        return read_model_profile(name)
    try:
        entries = sorted(os.listdir(MODEL_CONFIG_DIR))
    except OSError:
        return {}
    for fn in entries:
        if not fn.endswith(".json"):
            continue
        prof = read_model_profile(fn[:-5])
        if str(prof.get("model") or "").strip().lower() == low:
            return prof
    return {}


def resolve_model_slot(slot: Any) -> Any:
    """Expand a slot's ``model_profile`` reference (hot, no cache).

    Returns the slot unchanged when it isn't a dict or names no profile.
    Otherwise: {**profile_file, **inline_keys_minus_model_profile}. Never
    raises — a missing/corrupt profile logs and returns the inline keys.
    """
    if not isinstance(slot, dict) or "model_profile" not in slot:
        return slot
    inline = {k: v for k, v in slot.items() if k != "model_profile"}
    profile = read_model_profile(slot.get("model_profile") or "")
    merged = copy_config_preserving_raw_neutral(profile)
    merged.update(inline)
    return merge_raw_neutral_provenance(merged, profile, slot)


def apply_seat_gate_bars(config: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Overlay a seat's OWN gate bars from its model profile (t_623a4dcf).

    A profile file (config-models/<seat>.json) may carry a ``gate_bars``
    block keyed EXACTLY like the main config's gate keys:

        "gate_bars": {
            "min_ai_confidence": 0.65,
            "runner_entry_gate": {"min_short_confidence": 0.65},
            "overextension_gate": {"min_conf": 0.90}
        }

    Precedence: the profile's gate_bars OVERRIDE the config block; the
    config block stays the fallback for unprofiled seats — byte-identical
    behavior when nothing matches. Dict values merge at SUB-KEY level so
    non-bar siblings (mode, shadow_mode, drift_confirmed_release,
    cohort_admissions...) survive untouched; scalars replace.

    The lookup keys on the ANSWERING model whose conf the bar is compared
    against (same weld as the state_admission clause in risk_gates) — a bar
    that compares against a DIFFERENT seat's conf belongs in THAT seat's
    profile (for example, a primary-conviction escape bar lives in the
    primary-engine profile).
    Distinct from the profile's entry_min_confidence /
    entry_min_short_confidence seat bars (runner-gate sub-floor admission,
    2026-10-13/16): gate_bars sets the EFFECTIVE bar itself.
    Hot (no cache, per-decision), fail-open: absent/unreadable profile or a
    seat with no gate_bars returns the SAME config object untouched.
    """
    if not isinstance(config, dict):
        return config
    name = str(model_name or "").strip()
    if not name:
        return config
    bars = canonicalize_neutral_keys(
        read_model_profile_for_model(name).get("gate_bars")
    )
    if not isinstance(bars, dict) or not bars:
        return config
    out = canonicalize_neutral_keys(copy_config_preserving_raw_neutral(config))
    nested_keys = set()

    # Tape-age SHORT quality bar is a global entry filter (owner ruling
    # 2026-12-17/18): seat-profile gate_bars must not override/loosen it
    # (reviewer adversarial probe 2026-12-18). Ignore that key loudly.
    _PROTECTED_SEAT_GATE_BARS = frozenset({"tape_age_gate"})
    overlay = copy_config_preserving_raw_neutral(bars)
    for key in list(overlay):
        if canonical_config_key(key) in _PROTECTED_SEAT_GATE_BARS:
            overlay.pop(key, None)
    for key, bar in bars.items():
        key = canonical_config_key(key)
        if key in _PROTECTED_SEAT_GATE_BARS:
            logger.warning(
                f"[config] seat gate_bars {key} ignored for {name} — "
                "global SHORT quality bar stays top-level"
            )
            continue
        if is_neutral_config_key(key):
            bar = canonicalize_neutral_keys(bar)
        base = out.get(key)
        if isinstance(base, dict) and isinstance(bar, dict):
            out[key] = {**base, **bar}
            nested_keys.add(key)
        else:
            out[key] = bar
    merged = merge_raw_neutral_provenance(
        out, config, overlay, nested_keys=nested_keys)
    return _drop_shadowed_neutral_gate_bars(merged, bars)


def seat_gate_cfg(config: Dict[str, Any], key: str, model_name: str,
                  default: Any = None) -> Any:
    """Single-gate-key convenience over apply_seat_gate_bars (same
    contract: hot, fail-open, profile overrides the config block)."""
    merged = apply_seat_gate_bars(config, model_name)
    if is_neutral_config_key(key):
        merged = canonicalize_neutral_keys(merged)
        key = canonical_config_key(key)
    return merged.get(key, default) if isinstance(merged, dict) else default


# Confidence-floor precedence (owner ruling 2026-11-24, kanban t_5cc67821 /
# t_40bcf04d). A general (side-agnostic) bar at config level is fine, but a
# config-level SIDE-SPECIFIC bar must override it, and a SIDE-SPECIFIC bar in
# the answering seat's own profile (config-models/<seat>.json) has the HIGHEST
# precedence — "mammoth's JSON must win". Before this ruling the classic
# confidence gate read only the general bar (`min_ai_confidence`), so it
# silently re-blocked everything a seat's side-specific bar was set to admit:
# measured on the mammoth-1 seat era, 1,210 deduped `confidence 0.6x < 0.65`
# refusals against **0** `short confidence` refusals, i.e. the profile's
# entry_min_short_confidence 0.60 never bound outside the cohort-admission lane.
_SEAT_SIDE_BAR_KEYS: Dict[str, str] = {
    "long": "entry_min_confidence",
    "short": "entry_min_short_confidence",
}
_CONFIG_SIDE_BAR_KEYS: Dict[str, str] = {
    "long": "min_long_confidence",    # optional; unset in live config today
    "short": "min_short_confidence",
}


def effective_conf_floor(
    config: Dict[str, Any],
    side: Any,
    model_name: str = "",
    *,
    general_key: str = "min_ai_confidence",
    gate_key: str = "runner_entry_gate",
    default_general: float = 0.8,
) -> Any:
    """Resolve THE confidence floor for one side, with no ambiguity.

    Precedence (highest first):
      1. answering seat's profile side bar — ``entry_min_short_confidence``
         (short) / ``entry_min_confidence`` (long);
      2. config-level side bar — ``<gate_key>.min_short_confidence`` (short) /
         ``<gate_key>.min_long_confidence`` (long), already seat-overlaid when
         the caller passed an ``apply_seat_gate_bars`` result;
      3. general side-agnostic bar — ``config[general_key]`` (profile
         ``gate_bars`` overlaid), else ``default_general``.

    Returns ``(floor, source)`` with source in ``{"seat_profile",
    "config_side", "general"}`` so callers can report WHICH tier bound without
    extra log lines. Fail-open at every tier: unknown side, absent/unreadable
    profile, missing or malformed (non-numeric, out of (0, 1]) value = fall
    through to the next tier, so an unprofiled seat stays byte-identical.

    ONE deliberate asymmetry at tier 3: the general bar keeps the tolerance the
    pre-resolver call (`risk_gates._cfg`) had — a camelCase key is accepted and
    **0.0 is a legitimate value meaning "this gate is off"**, the live way to
    disable it. Rejecting 0.0 there would silently RAISE a deliberately-zero bar
    to ``default_general``, i.e. fail closed in a direction nobody asked for.
    Tiers 1-2 keep the (0, 1] guard: a side-specific bar of 0 is far more likely
    a typo than an intent to switch the floor off, and "no extra floor for this
    side" is expressed by deleting the key, not by setting 0.
    """
    def _num(raw: Any, allow_zero: bool = False) -> Any:
        return parse_confidence_floor(raw, allow_zero=allow_zero)

    side_l = str(side or "").strip().lower()

    if side_l in _SEAT_SIDE_BAR_KEYS and model_name:
        prof = read_model_profile_for_model(str(model_name)) or {}
        val = _num(prof.get(_SEAT_SIDE_BAR_KEYS[side_l]))
        if val is not None:
            return val, "seat_profile"

    gate = config.get(gate_key) if isinstance(config, dict) else None
    if side_l in _CONFIG_SIDE_BAR_KEYS and isinstance(gate, dict):
        val = _num(gate.get(_CONFIG_SIDE_BAR_KEYS[side_l]))
        if val is not None:
            return val, "config_side"

    val = _num(_general_bar_raw(config, general_key), allow_zero=True)
    if val is not None:
        return val, "general"
    return float(default_general), "general"


def _general_bar_raw(config: Any, general_key: str) -> Any:
    """Read the general (side-agnostic) bar tolerating snake_case or camelCase,
    mirroring ``risk_gates._cfg`` so the tier-3 lookup accepts exactly what the
    pre-resolver call accepted (incl. an explicit 0.0 = gate off)."""
    if not isinstance(config, dict):
        return None
    if general_key in config:
        return config[general_key]
    parts = general_key.split("_")
    camel = parts[0] + "".join(p.capitalize() for p in parts[1:])
    return config.get(camel)


DEFAULT_CONFIG: Dict[str, Any] = {"mode": "OFF"}

# Documented block shape for the LLM slots (hot-read at call time by the
# duel_store/research helpers — model swap + settings are a same-inode config
# flip, no recreate). NESTED per-slot shape; the flat keys remain as legacy
# per-key fallbacks:
#
#   "llm": {
#       "primary": {                     # env fallbacks: LLM_MODEL / LLM_MAX_TOKENS
#           "model": "<primary model id>",
#           "sampling": {...},           # primary POST-body sampling
#           "max_tokens": 8192,          # primary completion budget
#           "chat_template_kwargs": {...}  # optional; passed to the model
#                                         # server verbatim (e.g.
#                                         # {"enable_thinking": false})
#       },
#       "duelist": {                     # env fallbacks: LLM_DUEL_MODEL /
#                                        # LLM_DUEL_BASE_URL /
#                                        # LLM_DUEL_MAX_TOKENS; absent
#                                        # everywhere = duelist off
#           "model": "<duelist id>",
#           "model_profile": "<config-models/name>",  # merged under the inline
#           "base_url": "http://…",      # optional: a seat served by a
#                                        # DIFFERENT box travels with its
#                                        # profile (never a key — creds stay
#                                        # in .env.local)
#           "sampling": {...},           # duelist POST-body sampling
#           "max_tokens": 8192,          # duelist completion budget (inherits
#                                        # the primary's resolved value)
#           "chat_template_kwargs": {...},  # e.g. {"enable_thinking": false}
#
#           # Seat-backup (t_848eb1c4): tried only when the named seat yields no
#           # answer. Its OWN profile, so model/base_url/budget/sampling/template
#           # kwargs all travel with it — the backup is usually a different box.
#           # It NEVER inherits the named seat's base_url, and with no endpoint
#           # resolvable (profile / LLM_DUEL_BASE_URL / LLM_BASE_URL) the backup
#           # is DISABLED rather than defaulting to the public endpoint.
#           "fallback": {"model_profile": "<config-models/name>"},
#
#           # Failure breaker (only consulted when a fallback exists): after
#           # `threshold` consecutive failures the failing seat is skipped for
#           # `cooldown_s` while the backup answers; a success resets it. With
#           # NO backup the breaker is inert (never drop data to save latency).
#           "fallback_breaker": {"threshold": 3, "cooldown_s": 600},
#       }
#   }
#
# Legacy flat keys (still honored, per-key, below the nested slot keys):
# llm.model, llm.duelist_model, llm.sampling, llm.duelist_sampling,
# llm.max_tokens, llm.duelist_max_tokens.
#
# Endpoint/key stay in .env.local (LLM_BASE_URL, LLM_API_KEY,
# LLM_DUEL_BASE_URL, LLM_DUEL_API_KEY). The max-tokens env vars remain as
# FALLBACKS — the config keys above win when present.


def read_agent_config() -> Dict[str, Any]:
    """Read the agent config from .agent-config.json."""
    try:
        with open(CONFIG_PATH, "r") as f:
            raw = json.load(f, parse_float=parse_json_float)
            return canonicalize_neutral_keys(_wrap_raw_neutral(raw))
    except (FileNotFoundError, json.JSONDecodeError):
        return dict(DEFAULT_CONFIG)


def write_agent_config(cfg: Dict[str, Any]) -> None:
    """Write the agent config atomically without losing underflow lexemes."""
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(config_jsonable(cfg), f, indent=2)
    os.replace(tmp, CONFIG_PATH)
    logger.info(f"[config] written {len(cfg)} keys to {CONFIG_PATH}")
