"""
cv_extract.py — Convert the Q&A transcript into a structured CV using M3.

Also handles the post-extraction follow-up selection: M3 analyzes the draft
CV and the transcript, then picks ONE follow-up question to ask (or none).
"""
import os
import json
import logging
import requests
from typing import Optional

log = logging.getLogger(__name__)

# Reuse the prompt template from prompts/questions.py
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from prompts.questions import (
    EXTRACTION_PROMPT,
    get_followup_selection_prompt,
    FOLLOWUP_BY_ID,
)

# M3 chat completions endpoint. The env var carries the FULL URL
# (no auto-appending) so Railway/prod configs can't silently produce
# 404s by setting a "base" without the right path.
LMM_URL = os.getenv("MINIMAX_CHAT_URL", "https://api.minimax.io/v1/chat/completions")
# Backward-compat: if MINIMAX_BASE_URL is set, append /chat/completions
# UNLESS it already ends with that path. Old env files used this var.
_base = os.getenv("MINIMAX_BASE_URL")
if _base and os.getenv("MINIMAX_CHAT_URL") is None:
    if _base.rstrip("/").endswith("/chat/completions"):
        LMM_URL = _base
    else:
        LMM_URL = _base.rstrip("/") + "/chat/completions"
log.info(f"M3 chat completions URL: {LMM_URL}")
LMM_MODEL = os.getenv("MINIMAX_MODEL", "MiniMax-M3")


def _api_key() -> Optional[str]:
    # Try MiniMax API key first, then fall back to the TTS key (they may be the
    # same key on a MiniMax "All-in-One" plan).
    return os.getenv("MINIMAX_API_KEY") or os.getenv("MINIMAX_TTS_KEY")


def _call_m3(prompt: str, max_tokens: int = 4000, temperature: float = 0.3, timeout: int = 60) -> Optional[str]:
    """
    Call M3 chat completions and return the raw content string.
    Returns None on any error. The full M3 response is logged on failure
    so we never lose info to a silent break.

    Pass thinking={"type": "disabled"} to skip M3's reasoning step — much faster
    for structured extraction tasks where thinking adds latency without value.
    """
    api_key = _api_key()
    if not api_key:
        log.warning("No MiniMax API key — M3 call skipped")
        return None
    try:
        r = requests.post(
            LMM_URL,
            headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            },
            json={
                "model": LMM_MODEL,
                "messages": [
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "thinking": {"type": "disabled"},  # skip reasoning for JSON tasks
            },
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()

        # Defensive: log the full M3 response shape if anything is off
        if "choices" not in data or not data["choices"]:
            log.error(f"M3 returned no choices. Full response: {json.dumps(data)[:800]}")
            return None
        msg = data["choices"][0].get("message", {})
        content = msg.get("content")
        if content is None:
            log.error(f"M3 returned no content. Message: {json.dumps(msg)[:500]}, full: {json.dumps(data)[:800]}")
            return None
        return content.strip()
    except requests.HTTPError as e:
        log.error(f"M3 HTTP {e.response.status_code} on {LMM_URL}: {e.response.text[:500]}")
        return None
    except Exception as e:
        log.error(f"M3 call failed: {type(e).__name__}: {e} | url={LMM_URL}")
        return None


def _parse_json_lenient(content: str) -> Optional[dict]:
    """
    Try hard to parse M3's content as JSON. Handles:
    - Pure JSON
    - ```json ... ``` fenced
    - Prose before/after the JSON
    - Multi-line indented JSON
    - Trailing commas (Python's json.loads is strict; raw_decode is more forgiving)
    """
    if not content:
        return None
    s = content.strip()

    # Strip code fences if M3 wrapped the JSON
    if s.startswith("```"):
        parts = s.split("```")
        for p in parts:
            stripped = p.strip()
            if stripped.startswith("json"):
                stripped = stripped[4:].strip()
            if stripped.startswith("{"):
                s = stripped
                break

    # Find the first { and last } to get the JSON block (ignores pre/post prose)
    first_brace = s.find("{")
    last_brace = s.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        s = s[first_brace:last_brace + 1]

    # Try strict parse first
    try:
        obj = json.loads(s)
        return obj
    except json.JSONDecodeError as e:
        log.warning(f"Strict JSON parse failed: {e}. Attempting raw_decode recovery.")

    # Fallback: use raw_decode to skip leading garbage and parse the first complete object
    try:
        decoder = json.JSONDecoder()
        obj, end = decoder.raw_decode(s)
        # DeepSeek review fix #8: warn if M3 emitted content after the JSON
        # object (a sign the model added commentary we should investigate).
        tail = s[end:].strip()
        if tail:
            log.warning(
                f"raw_decode ignored trailing content ({len(tail)} chars after JSON): "
                f"{tail[:200]!r}"
            )
        return obj
    except json.JSONDecodeError as e:
        pass

    # Last-ditch: aggressive strip from the first {
    try:
        idx = s.find("{")
        decoder = json.JSONDecoder()
        obj, end = decoder.raw_decode(s[idx:])
        tail = (s[idx:])[end:].strip()
        if tail:
            log.warning(
                f"Recovered via aggressive strip at offset {idx}; trailing content "
                f"({len(tail)} chars): {tail[:200]!r}"
            )
        else:
            log.warning(f"Recovered via aggressive strip at offset {idx}.")
        return obj
    except Exception as e:
        log.error(f"CV JSON recovery failed: {e}\nRaw head: {s[:300]}\nRaw tail: {s[-300:]}")
        return None


def extract_cv(transcript: list) -> Optional[dict]:
    """
    Given a list of {"q": ..., "a": ...} turns, return structured CV dict.
    Returns None on failure.
    """
    api_key = _api_key()
    if not api_key:
        log.warning("No MiniMax API key — CV extraction disabled")
        return None

    transcript_text = "\n\n".join(
        f"Q: {turn.get('q', '').strip()}\nA: {turn.get('a', '').strip()}"
        for turn in transcript
    )

    # NB: braces in the schema are escaped ({{ / }}). The only real
    # placeholder is {transcript}. .format() is safe unless the transcript
    # contains a brace-identifier pattern (e.g. user literally types {name}).
    # DeepSeek MEDIUM #5: fall back to .replace() if .format() raises
    # KeyError due to a transcript-side brace expression. This is cheap.
    try:
        prompt = EXTRACTION_PROMPT.format(transcript=transcript_text)
    except KeyError as e:
        log.warning(f"EXTRACTION_PROMPT.format() KeyError({e}); falling back to .replace()")
        prompt = EXTRACTION_PROMPT.replace("{transcript}", transcript_text)
    content = _call_m3(prompt, max_tokens=4000, temperature=0.3, timeout=90)
    if not content:
        return None
    return _parse_json_lenient(content)


def select_followup(cv: dict, transcript: list) -> dict:
    """
    After extracting a draft CV, ask M3 whether a follow-up question is needed
    and if so, which one to ask (returns a FOLLOWUP_LIBRARY entry).

    Returns:
        {"needs_followup": bool,
         "followup": <FOLLOWUP_LIBRARY entry> or None,
         "reasoning": "..."}
    """
    api_key = _api_key()
    if not api_key:
        return {"needs_followup": False, "followup": None, "reasoning": "no API key"}

    # Pass cv + transcript into the prompt builder; the builder uses
    # .replace() (not .format()) so JSON braces in the prompt stay literal.
    # See ENRICH_PROMPT comment for the same pattern.
    prompt = get_followup_selection_prompt(cv=cv, transcript=transcript)

    content = _call_m3(prompt, max_tokens=400, temperature=0.2, timeout=60)
    if not content:
        return {"needs_followup": False, "followup": None, "reasoning": "API call failed"}

    parsed = _parse_json_lenient(content)
    if not parsed:
        return {"needs_followup": False, "followup": None, "reasoning": "JSON parse failed"}

    # DeepSeek HIGH #2: bool("false") is True. Accept only actual True or
    # the string "true" (case-insensitive). Reject everything else.
    need_raw = parsed.get("needs_followup")
    needs = need_raw is True or (isinstance(need_raw, str) and need_raw.strip().lower() == "true")
    followup_id = (parsed.get("followup_id") or "").strip()
    reasoning = (parsed.get("reasoning") or "").strip() or "no reasoning given"

    if not needs or not followup_id:
        return {"needs_followup": False, "followup": None, "reasoning": reasoning}

    followup = FOLLOWUP_BY_ID.get(followup_id)
    if not followup:
        # M3 returned an unknown id — log and skip
        log.warning(f"M3 returned unknown followup_id: {followup_id!r}")
        return {"needs_followup": False, "followup": None, "reasoning": f"unknown id: {followup_id}"}

    return {"needs_followup": True, "followup": followup, "reasoning": reasoning}
