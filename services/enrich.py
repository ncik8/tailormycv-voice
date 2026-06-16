"""
enrich.py — Second-pass CV enhancement.

After the user's 7 answers are extracted into a structured CV, this pass
takes that CV + the original transcript and returns a richer version.

The user asked specifically: "some people can't extract information from
what they do. They don't know what is important details."

So we DO:
- Extract IMPLIED skills from casual mentions (newsletter → content strategy)
- Add TRANSFERABLE bullets they probably did but didn't mention
  (running a newsletter implies: audience development, content calendar,
  email tooling, growth metrics)
- Tighten the summary into a punchy 2-3 line professional pitch
- Surface relevant tools/platforms buried in their answers
- Add standard CV sections they may have forgotten (cert dates, languages)

We DON'T:
- Invent jobs they never had
- Claim numbers they didn't say
- Add skills that have ZERO signal in the transcript
- Force things in — everything is removable by the user

User removals are tracked in the session JSON so we don't re-suggest the
same thing after a manual edit.
"""
import json
import logging
import os
import re
import sys
from typing import Optional

import requests

log = logging.getLogger(__name__)

# Reuse the parser + the LMM call from cv_extract (no duplication of hardening)
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from services.cv_extract import _api_key, _call_m3, _parse_json_lenient
from prompts.questions import ENRICH_PROMPT

LMM_URL = os.getenv("MINIMAX_BASE_URL", "https://api.minimax.io/v1") + "/chat/completions"
LMM_MODEL = os.getenv("MINIMAX_MODEL", "MiniMax-M3")


def _is_thin(cv: dict) -> bool:
    """
    Two-track trigger: enrich automatically when the CV is too thin to ship.
    Heuristic: fewer than 3 experience entries OR fewer than 5 skills.
    Returns True if the user would clearly benefit from enrichment.
    """
    if not cv:
        return True
    n_exp = len(cv.get("experience") or [])
    n_skills = len(cv.get("skills") or [])
    n_highlights = sum(len(e.get("highlights") or []) for e in (cv.get("experience") or []))
    summary = (cv.get("summary") or "").strip()
    return (
        n_exp < 3
        or n_skills < 5
        or n_highlights < 3
        or len(summary) < 80
    )


def _bullet_tokens(s: str) -> set:
    """Tokenize a bullet for fuzzy-match dedup. Strip stopwords + punctuation,
    lowercase, keep content words."""
    stop = {"the", "a", "an", "to", "of", "in", "on", "at", "for", "and", "or",
            "with", "by", "from", "as", "is", "was", "were", "are", "be", "been",
            "that", "this", "it", "its", "into", "around", "about", "over",
            "up", "down", "out", "off", "all", "their", "his", "her"}
    words = re.findall(r"[a-z0-9]+", (s or "").lower())
    return {w for w in words if w not in stop and len(w) > 2}


def _is_near_dup(a: str, b: str, min_shared: int = 4) -> bool:
    """Two bullets are near-duplicates if they share >= 4 content tokens
    (after stopword removal). This catches M3 rephrasings of the same
    fact (e.g. "Fixed Android crash affecting 10% of users" vs
    "Identified and resolved a critical Android crash bug, restoring
    stability for roughly 10% of impacted users" share 5 tokens:
    android, bug, crash, critical, users) without false-positives on
    genuinely different bullets (which share 0-1 content words)."""
    ta, tb = _bullet_tokens(a), _bullet_tokens(b)
    if not ta or not tb:
        return False
    return len(ta & tb) >= min_shared


def _merge_enrichment(base: dict, enriched: dict, removals: dict) -> dict:
    """
    Merge the enrichment into the base CV, respecting user removals.

    Strategy:
    - Skills: union of base + enriched, minus any in removals['skills']
    - Tools: same
    - Highlights: append enriched ones that aren't already in base, minus removals
    - Summary: REPLACE base.summary with enriched.summary (enriched is always sharper)
    - Education / certs / projects: enrich can add missing dates/links, never remove

    This means user can REMOVE a skill/bullet and it won't come back.

    NB: M3 may return experience entries in a different order than base, or omit
    entries that exist in base. We match by company+title rather than by index
    (DeepSeek review HIGH #1: positional merge loses data on reorder).
    """
    import copy
    out = copy.deepcopy(base)  # safer than json-roundtrip if base ever has non-JSON types

    # Defensive type checks (DeepSeek review LOW #7)
    if not isinstance(base, dict):
        log.error(f"_merge_enrichment: base is not a dict (type={type(base).__name__}); returning base as-is")
        return base
    if not isinstance(enriched, dict):
        log.error(f"_merge_enrichment: enriched is not a dict (type={type(enriched).__name__}); returning base as-is")
        return base

    removals = removals or {}
    if not isinstance(removals, dict):
        log.error(f"_merge_enrichment: removals is not a dict; ignoring")
        removals = {}
    removed_skills = {s.strip().lower() for s in removals.get("skills", [])}
    removed_bullets = {b.strip().lower() for b in removals.get("bullets", [])}

    # --- Skills: union, dedup, filter removals ---
    base_skills = list(out.get("skills") or [])
    base_tools = list(out.get("tools") or [])
    enriched_skills = list(enriched.get("skills") or [])
    enriched_tools = list(enriched.get("tools") or [])

    def _merge_unique(a, b, removed, fuzzy: bool = False):
        # NB: items may be None if M3 emits null entries. Coerce first.
        seen_lower = {(x or "").strip().lower() for x in a}
        result = list(a)
        for item in b:
            k = (item or "").strip().lower()
            if not k:
                continue
            if k in seen_lower:
                continue
            if k in removed:
                continue
            if fuzzy and any(_is_near_dup(item, existing) for existing in result):
                log.debug(f"  dedup fuzzy: skipping near-duplicate bullet: {item[:80]!r}")
                continue
            result.append(item)
            seen_lower.add(k)
        return result

    out["skills"] = _merge_unique(base_skills, enriched_skills, removed_skills)
    out["tools"] = _merge_unique(base_tools, enriched_tools, removed_skills)

    # --- Summary: always replace with the enriched one (it's the punchier version) ---
    if enriched.get("summary"):
        out["summary"] = enriched["summary"]

    # --- Experience: match by company+title, then fill highlights + context.
    # DeepSeek HIGH #1: positional index alignment breaks when M3 reorders
    # or omits entries. We merge by key (company+title) and APPEND new
    # enriched entries that don't match any base entry.
    base_exp = list(out.get("experience") or [])
    enriched_exp = list(enriched.get("experience") or [])

    def _exp_key(e: dict) -> str:
        # Use company+title as the join key, lowercased + stripped.
        return (
            (e.get("company") or "").strip().lower()
            + "|"
            + (e.get("title") or "").strip().lower()
        )

    base_keys = {_exp_key(e): e for e in base_exp if e}
    used_enriched = set()
    for e_new in enriched_exp:
        if not e_new:
            continue
        k = _exp_key(e_new)
        e_old = base_keys.get(k)
        if e_old is None:
            # New entry from enrich — only add if it has a company or title
            # (otherwise it's a meaningless empty)
            if e_new.get("company") or e_new.get("title") or e_new.get("highlights"):
                base_exp.append(e_new)
            used_enriched.add(id(e_new))
            continue
        # Merge into existing. Fuzzy-dedup highlights so M3 rephrasings of
        # the same bullet don't appear twice (e.g. "Fixed Android crash bug
        # affecting 10% of users" vs "Identified and resolved a critical
        # Android crash bug, restoring stability for roughly 10% of users").
        old_highlights = list(e_old.get("highlights") or [])
        new_highlights = list(e_new.get("highlights") or [])
        old_seen = {(h or "").strip().lower() for h in old_highlights}
        for h in new_highlights:
            kk = (h or "").strip().lower()
            if not kk:
                continue
            if kk in old_seen:
                continue
            if kk in removed_bullets:
                continue
            if any(_is_near_dup(h, existing) for existing in old_highlights):
                log.debug(f"  dedup fuzzy: skipping near-duplicate highlight in {e_old.get('company')}: {h[:80]!r}")
                continue
            old_highlights.append(h)
            old_seen.add(kk)
        e_old["highlights"] = old_highlights
        # Fill in missing context (e.g. "Series A startup" inferred from transcript)
        if not e_old.get("context") and e_new.get("context"):
            e_old["context"] = e_new["context"]
        # Fill in missing start/end (user said "3 years" → infer start date)
        for fld in ("start", "end", "location"):
            if not e_old.get(fld) and e_new.get(fld):
                e_old[fld] = e_new[fld]
        used_enriched.add(id(e_new))
    out["experience"] = base_exp

    # --- Final dedup pass: clean up near-duplicates that may have slipped in
    # from M3's verbose BASE extraction (not just from enrichment). M3 often
    # returns 2-3 ways of saying the same thing in its initial CV, e.g.
    # "Support senior engineers through bug fixing and feature development"
    # and "Pair with senior engineers on feature development, accelerating
    # delivery by taking ownership" — same idea, different words.
    _dedup_highlights(out.get("experience"))

    # --- Education: enrich may add years/schools (never remove) ---
    # DeepSeek MEDIUM #2: the previous version only filled missing fields on
    # matching school+degree pairs, silently dropping new entries the LLM
    # inferred (e.g. "self-taught data science" from transcript). Now we
    # also APPEND unmatched enriched entries.
    if enriched.get("education") and not out.get("education"):
        out["education"] = list(enriched["education"])
    elif enriched.get("education") and out.get("education"):
        # Merge missing fields. NB: .get(k, "") returns None if the key
        # exists with value null, so we always coerce with `or ""` first.
        base_ed = out["education"]
        matched_keys = set()
        for e_new in enriched["education"]:
            if not e_new:  # DeepSeek HIGH #1: guard against null list items
                continue
            # If base has a school+degree match, fill in missing year
            match_idx = None
            for i, e_old in enumerate(base_ed):
                if (e_new.get("school") or "").lower() == (e_old.get("school") or "").lower() and \
                   (e_new.get("degree") or "").lower() == (e_old.get("degree") or "").lower():
                    match_idx = i
                    matched_keys.add(i)
                    for k in ("year", "notes"):
                        if not e_old.get(k) and e_new.get(k):
                            e_old[k] = e_new[k]
                    break
            if match_idx is None:
                # Unmatched enriched entry — append it (DeepSeek MEDIUM #2)
                if e_new.get("school") or e_new.get("degree"):
                    base_ed.append(dict(e_new))

    # --- Certifications: union ---
    if enriched.get("certifications"):
        base_certs = list(out.get("certifications") or [])
        seen = {(c or "").strip().lower() for c in base_certs}
        for c in enriched["certifications"]:
            k = (c or "").strip().lower()
            if k and k not in seen:
                base_certs.append(c)
                seen.add(k)
        out["certifications"] = base_certs

    # --- Projects: enrich can flesh out thin descriptions ---
    if enriched.get("projects") and out.get("projects"):
        for p_new in enriched["projects"]:
            if not p_new:  # DeepSeek HIGH #1: guard against null list items
                continue
            for p_old in out["projects"]:
                if (p_new.get("name") or "").lower() == (p_old.get("name") or "").lower():
                    if not p_old.get("description") or len(p_old.get("description", "")) < 30:
                        if p_new.get("description") and len(p_new["description"]) > len(p_old.get("description", "")):
                            p_old["description"] = p_new["description"]

    # --- Languages: add inferred if user said "bilingual" etc ---
    if enriched.get("languages"):
        base_langs = list(out.get("languages") or [])
        seen = {(l or "").strip().lower() for l in base_langs}
        for l in enriched["languages"]:
            k = (l or "").strip().lower()
            if k and k not in seen:
                base_langs.append(l)
                seen.add(k)
        out["languages"] = base_langs

    return out


def _dedup_highlights(experience: list) -> None:
    """Fuzzy-dedup highlights within each experience entry. M3's extraction
    is naturally verbose — it often returns 2-3 ways of saying the same thing
    (e.g. 'Support senior engineers through bug fixing and feature development'
    and 'Pair with senior engineers on feature development, accelerating
    delivery by taking ownership'). This cleans up the merged CV in place."""
    if not experience:
        return
    for e in experience:
        if not isinstance(e, dict):
            continue
        hl = e.get("highlights")
        if not hl or not isinstance(hl, list):
            continue
        kept = []
        for h in hl:
            if not h or not isinstance(h, str):
                continue
            if any(_is_near_dup(h, k) for k in kept):
                log.debug(f"  dedup fuzzy (final pass): dropping {h[:80]!r}")
                continue
            kept.append(h)
        e["highlights"] = kept


def enrich_cv(cv: dict, transcript: list, removals: Optional[dict] = None) -> Optional[dict]:
    """
    Run the enrichment pass. Returns the merged CV (original + new content
    from M3, minus any user removals), or None if the API call fails.

    Args:
        cv: the structured CV from extract_cv()
        transcript: list of {"q": ..., "a": ...} turns (same format as extract_cv)
        removals: dict like {"skills": ["foo"], "bullets": ["bar"]} — these
                  were removed by the user and should not be re-added
    """
    # Defensive type checks (DeepSeek LOW #7)
    if not isinstance(cv, dict):
        log.error(f"enrich_cv: cv is not a dict (type={type(cv).__name__}); returning None")
        return None
    if not isinstance(transcript, list):
        log.error(f"enrich_cv: transcript is not a list (type={type(transcript).__name__}); returning None")
        return None
    if removals is not None and not isinstance(removals, dict):
        log.error(f"enrich_cv: removals is not a dict; treating as empty")
        removals = {}
    api_key = _api_key()
    if not api_key:
        log.warning("No MiniMax API key — enrichment disabled")
        return None

    transcript_text = "\n\n".join(
        f"Q: {turn.get('q', '').strip()}\nA: {turn.get('a', '').strip()}"
        for turn in transcript
    )
    cv_text = json.dumps(cv, indent=2, default=str)
    removals_text = json.dumps(removals or {}, indent=2)

    prompt = (
        ENRICH_PROMPT
        .replace("__CV__", cv_text)
        .replace("__TRANSCRIPT__", transcript_text)
        .replace("__REMOVALS__", removals_text)
    )

    t0_log = "enrichment call"
    log.info(f"{t0_log} starting ({len(cv_text)} chars cv, {len(transcript_text)} chars transcript)")
    try:
        content = _call_m3(prompt, max_tokens=4000, temperature=0.4, timeout=90)
    except Exception as e:
        log.exception(f"{t0_log} failed: {e}")
        return None

    if not content:
        log.warning(f"{t0_log} returned empty content")
        return None

    enriched = _parse_json_lenient(content)
    if not enriched:
        log.error(f"enrichment JSON parse failed. Content length: {len(content)} chars. First 80 chars (no PII redaction): {content[:80]!r}")
        return None

    log.info(f"{t0_log} parsed OK | new skills={len(enriched.get('skills',[]))} new highlights={sum(len(e.get('highlights',[]) or []) for e in enriched.get('experience',[]))}")
    return _merge_enrichment(cv, enriched, removals or {})
