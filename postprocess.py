"""
Spokn - 100% Offline Two-Stage Post-Processing Pipeline

Modes:
- "off":   Raw Whisper text + corrections.json whole-word replacements.
- "clean": Instant deterministic local cleanup (filler removal, stutter collapse,
           punctuation/spacing normalization) + corrections.json.
- "smart": Stage 1 deterministic cleanup + Stage 2 on-device Ollama LLM formatting
           for self-corrections, spoken lists, and sentence structure (strictly loopback).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse
import urllib.request

import config


VALID_MODES: tuple[str, ...] = tuple(getattr(config, "POSTPROCESS_MODES", ("off", "clean", "smart")))
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# Standalone hesitation fillers (never matches inside words like "umbrella" or "earth")
_FILLER_RE = re.compile(
    r"(?:^|(?<=[\s,;:\-\(\[\"']))"
    r"(?:u+m+|u+h+|a+h+|e+r+m*|h+m+|m+m+)"
    r"(?:[,\.\!\?]*)"
    r"(?=$|[\s,;:\-\)\]\.\!\?\"'])",
    flags=re.IGNORECASE,
)

# Immediate duplicated word stutter ("I I think", "the the", "we, we need")
_STUTTER_RE = re.compile(r"\b([A-Za-z']{1,20})(?:[\s,]+)\1\b", flags=re.IGNORECASE)

# Stray punctuation artifacts left behind after removing fillers
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,\.\!\?;:])")
_MULTI_COMMA_RE = re.compile(r"(?:,\s*){2,}")
_COMMA_BEFORE_END_RE = re.compile(r",\s*([\.\!\?])")
_LEADING_PUNCT_RE = re.compile(r"^[\s,;:]+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# LLM preamble/chatter patterns that indicate hallucinated wrapper text
_PREAMBLE_PREFIXES = (
    "here is",
    "here's",
    "sure,",
    "sure!",
    "cleaned transcription:",
    "cleaned text:",
    "formatted text:",
    "output:",
)

_SELF_CORRECTION_CUES = (
    "sorry",
    "i mean",
    "no wait",
    "wait no",
    "actually",
    "scratch that",
    "never mind",
    "change that",
    "change to",
    "correction",
)

SMART_SYSTEM_PROMPT = """You are an on-device speech-to-text formatter. Rewrite the dictated transcript into clean, ready-to-paste text.

Rules:
1. Remove verbal fillers (um, uh, ah, er, you know, like when used as filler) and stutters.
2. Resolve self-corrections: if the speaker corrects themselves (e.g. "sorry", "I mean", "no wait", "change that to", "scratch that"), keep ONLY the final intended version.
3. Format spoken lists: if the speaker enumerates tasks, items, or a schedule (e.g. "things I have to do today...", "first... second...", times/steps), format the items as a clean Markdown bullet list ("- item") with a short intro line if spoken.
4. Fix punctuation, capitalization, and run-on sentences while preserving the speaker's exact meaning, tone, and technical terms.
5. Output ONLY the final formatted text. No quotes, no preamble, no explanations.

Example 1 (self-correction):
Input: Send the report to Alex, sorry I mean Sarah, by uh Friday at 3.
Output: Send the report to Sarah by Friday at 3.

Example 2 (spoken list):
Input: The things that I have to do today is go to university at 9, at 12 I have to go to the library and from 12 to 2 I have to write my assignment at the library.
Output: Things I have to do today:
- 9:00: Go to university
- 12:00: Go to the library
- 12:00–2:00: Write my assignment at the library"""


def normalize_mode(mode: str | None) -> str:
    """Return a validated post-processing mode, defaulting to config.DEFAULT_POSTPROCESS_MODE."""
    candidate = (mode or "").strip().lower()
    if candidate in VALID_MODES:
        return candidate
    default = getattr(config, "DEFAULT_POSTPROCESS_MODE", "clean")
    return default if default in VALID_MODES else "clean"


def next_mode(current_mode: str) -> str:
    """Cycle cleanly through off -> clean -> smart -> off."""
    norm = normalize_mode(current_mode)
    idx = VALID_MODES.index(norm)
    return VALID_MODES[(idx + 1) % len(VALID_MODES)]


def get_settings_file_path() -> Path:
    """Return the user-scoped settings.json path inside Application Support."""
    return config.get_data_file("settings.json")


def load_postprocess_mode(settings_path: Path | None = None) -> str:
    """Load persisted postprocess_mode from settings.json, falling back to default."""
    path = settings_path or get_settings_file_path()
    if not path.exists():
        return normalize_mode(None)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return normalize_mode(data.get("postprocess_mode"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[{config.APP_NAME}] Warning reading settings.json: {exc}", flush=True)
    return normalize_mode(None)


def save_postprocess_mode(mode: str, settings_path: Path | None = None) -> str:
    """Persist postprocess_mode to settings.json with 0600 permissions."""
    norm = normalize_mode(mode)
    path = settings_path or get_settings_file_path()
    data: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}
    data["postprocess_mode"] = norm
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.chmod(path, 0o600)
    except OSError as exc:
        print(f"[{config.APP_NAME}] Warning writing settings.json: {exc}", flush=True)
    return norm


def apply_corrections(text: str, corrections_path: Path | None = None) -> str:
    """Apply whole-word case-insensitive replacements from corrections.json."""
    if not text or not isinstance(text, str):
        return ""

    path = corrections_path or config.get_data_file("corrections.json", seed_from_resource=True)
    if not path.exists():
        return text

    try:
        with open(path, "r", encoding="utf-8") as f:
            replacements: dict[str, str] = json.load(f)
    except Exception as exc:
        print(f"[{config.APP_NAME}] Warning reading corrections.json: {exc}", flush=True)
        return text

    corrected = text
    for pattern, replacement in replacements.items():
        regex = rf"\b{re.escape(pattern)}\b"
        corrected = re.sub(regex, replacement, corrected, flags=re.IGNORECASE)
    return corrected


def clean_deterministic(text: str) -> str:
    """Stage 1: Instant local regex cleanup for fillers, stutters, and punctuation artifacts."""
    if not text or not text.strip():
        return ""

    cleaned = text.strip()
    cleaned = _FILLER_RE.sub("", cleaned)

    # Collapse repeated word stutters (apply twice to handle triple stutters like "I I I")
    cleaned = _STUTTER_RE.sub(r"\1", cleaned)
    cleaned = _STUTTER_RE.sub(r"\1", cleaned)

    # Normalize punctuation & whitespace artifacts
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_COMMA_RE.sub(", ", cleaned)
    cleaned = _COMMA_BEFORE_END_RE.sub(r"\1", cleaned)
    cleaned = _LEADING_PUNCT_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()

    # Capitalize the first alphabetic character if a leading filler was stripped
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]

    return cleaned


def is_loopback_url(url: str) -> bool:
    """Return True only when url targets the local machine (enforces 100% offline execution)."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        return parsed.scheme in ("http", "https") and host in _LOOPBACK_HOSTS
    except Exception:
        return False


def _is_safe_rewrite(original: str, candidate: str) -> bool:
    """Guardrail rejecting empty, chatty, or wildly hallucinated LLM rewrites."""
    if not candidate or not candidate.strip():
        return False

    lower_cand = candidate.strip().lower()
    if any(lower_cand.startswith(prefix) for prefix in _PREAMBLE_PREFIXES):
        return False

    orig_words = len(original.split())
    cand_words = len(candidate.split())
    if orig_words == 0:
        return False

    # Reject large length explosions (hallucinated extra commentary)
    if cand_words > int(orig_words * 1.45) + 8:
        return False

    # Reject severe truncation unless input contains a self-correction cue
    lower_orig = original.lower()
    has_correction_cue = any(cue in lower_orig for cue in _SELF_CORRECTION_CUES)
    if orig_words >= 8 and not has_correction_cue and cand_words < max(2, int(orig_words * 0.35)):
        return False

    return True


def format_with_ollama(text: str) -> str:
    """Stage 2: On-device Ollama formatting for self-corrections and spoken lists.

    Strictly loopback-only. Falls back to the Stage 1 input if Ollama is offline,
    times out, or fails the hallucination guardrail.
    """
    if not text or not text.strip():
        return text

    min_words = int(getattr(config, "SMART_FORMAT_MIN_WORDS", 4))
    if len(text.split()) < min_words:
        return text

    url = getattr(config, "OLLAMA_URL", "http://localhost:11434/api/generate")
    if not is_loopback_url(url):
        print(
            f"[{config.APP_NAME}] Refused non-local OLLAMA_URL ({url}); keeping offline Stage 1 output.",
            flush=True,
        )
        return text

    payload = json.dumps({
        "model": getattr(config, "OLLAMA_MODEL", "llama3.2:3b"),
        "prompt": f"Input: {text}\nOutput:",
        "system": SMART_SYSTEM_PROMPT,
        "stream": False,
        "keep_alive": getattr(config, "OLLAMA_KEEP_ALIVE", "10m"),
        "options": {
            "temperature": 0.1,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        timeout_sec = float(getattr(config, "OLLAMA_TIMEOUT", 6.0))
        with urllib.request.urlopen(req, timeout=timeout_sec) as response:
            if response.status == 200:
                body = json.loads(response.read().decode("utf-8"))
                cleaned = str(body.get("response", "")).strip()
                if (cleaned.startswith('"') and cleaned.endswith('"')) or (
                    cleaned.startswith("'") and cleaned.endswith("'")
                ):
                    cleaned = cleaned[1:-1].strip()
                if _is_safe_rewrite(text, cleaned):
                    return cleaned
                print(
                    f"[{config.APP_NAME}] Smart Format output rejected by guardrail. Using Clean output.",
                    flush=True,
                )
    except Exception as exc:
        print(
            f"[{config.APP_NAME}] Smart Format bypassed ({exc}). Using Clean output.",
            flush=True,
        )

    return text


def process_transcript(
    text: str,
    mode: str | None = None,
    corrections_path: Path | None = None,
) -> str:
    """Run the configured offline post-processing pipeline on a Whisper transcript."""
    if not text or not isinstance(text, str):
        return ""

    active_mode = normalize_mode(mode)
    result = apply_corrections(text, corrections_path=corrections_path)

    if active_mode == "off":
        return result.strip()

    result = clean_deterministic(result)
    if active_mode == "clean":
        return result

    return format_with_ollama(result)
