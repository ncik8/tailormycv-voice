"""
tailormycv-voice — voice-driven CV builder for the "I don't have a CV" segment.

Runs locally on :9135. No deployment required for testing.
The 7 questions live in prompts/questions.py.
"""
import os
import json
import uuid
import re
import fcntl
import logging
import traceback
import contextlib
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for, session
from flask_cors import CORS
from dotenv import load_dotenv


# === Input validation (DeepSeek review fix #1) ===
# Sessions are addressed by a server-issued UUID, but the client passes it
# back in URLs and form fields. A naive f-string build like
#     SESSIONS_DIR / f"{sid}.json"
# lets a sid of "../etc/passwd" escape the recordings/ directory. We must
# reject anything that isn't a safe character set before touching the FS.
_SID_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")


def _valid_sid(sid: str) -> bool:
    return bool(sid) and bool(_SID_RE.match(sid))

# Bring in services and prompts (sibling dirs)
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.cv_extract import extract_cv, select_followup
from services.enrich import enrich_cv, _is_thin
from prompts.questions import (
    QUESTION_FLOW, GREETING, CLOSING, CTA_AFTER_PREVIEW,
    FOLLOWUP_BY_ID,
)
from services.tts import synthesize as tts_synthesize, VOICE_ID, TTS_MODEL, VOICE_ID as TTS_VOICE_ID
from services.stt import transcribe_bytes as stt_transcribe_bytes

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("voice")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SESSIONS_DIR = Path(BASE_DIR) / "recordings"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"), static_folder=os.path.join(BASE_DIR, "static"))
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.secret_key = os.getenv("FLASK_SECRET_KEY")
if not app.secret_key:
    # Hard fail in production; allow dev fallback only when FLASK_ENV=development
    if os.getenv("FLASK_ENV") == "development":
        app.secret_key = "dev-secret-key-change-me"
        log.warning("FLASK_SECRET_KEY not set — using dev fallback. DO NOT USE IN PRODUCTION.")
    else:
        raise RuntimeError(
            "FLASK_SECRET_KEY env var is required. Set it in .env before starting the server."
        )
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB
CORS(app)


# === Session storage (in-memory + JSON file backup) ===

def _session_path(sid: str) -> Path:
    return SESSIONS_DIR / f"{sid}.json"


def _debug_log_path(sid: str) -> Path:
    return SESSIONS_DIR / f"{sid}.log"


def _load_session_unlocked(sid: str) -> dict:
    """Read session JSON without acquiring a lock. Caller must hold the lock."""
    p = _session_path(sid)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError as e:
            # DeepSeek M4: do not silently return an empty session. Rename the
            # corrupt file out of the way so the user can recover if needed,
            # and start fresh with an explicit warning.
            corrupt_path = p.with_suffix(p.suffix + ".corrupt")
            try:
                p.rename(corrupt_path)
            except OSError:
                pass
            log.warning(
                f"Corrupt session JSON for sid={sid!r}: {e}. "
                f"Renamed to {corrupt_path.name} and starting fresh."
            )
        except Exception as e:
            # Unexpected I/O error — log it and propagate so the request fails
            # loudly instead of silently losing user progress.
            log.exception(f"Unexpected error loading session sid={sid!r}: {e}")
            raise
    return {"id": sid, "created_at": datetime.now().isoformat(), "transcript": [], "cv": None}


@contextlib.contextmanager
def _with_session(sid: str):
    """
    DeepSeek H1 fix: hold an exclusive flock across the full read-modify-write
    cycle. The previous design locked only the write, so two concurrent
    requests would both load the same data, mutate independently, and the
    second save would clobber the first.

    Usage:
        with _with_session(sid) as sess:
            sess["transcript"].append(...)
            # auto-saved on context exit
    """
    if not _valid_sid(sid):
        raise ValueError(f"Refusing to access session with invalid sid: {sid!r}")
    p = _session_path(sid)
    lock_path = SESSIONS_DIR / f"{sid}.lock"
    lockf = open(lock_path, "w")
    try:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        sess = _load_session_unlocked(sid)
        try:
            yield sess
            # Auto-save on successful exit (even if no mutation — safe, idempotent)
            p.write_text(json.dumps(sess, indent=2, default=str))
        except Exception:
            # Don't save partial / mid-flight mutations if the caller raised
            log.exception(f"Mutation failed for sid={sid!r}; discarding changes")
            raise
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
    finally:
        lockf.close()


def _load_session_ro(sid: str) -> dict:
    """
    Read-only session load for endpoints that don't mutate. Acquires the lock
    briefly so we never see a half-written file. Use _with_session for any
    read-modify-write.
    """
    if not _valid_sid(sid):
        raise ValueError(f"Refusing to load session with invalid sid: {sid!r}")
    lock_path = SESSIONS_DIR / f"{sid}.lock"
    lockf = open(lock_path, "w")
    try:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        return _load_session_unlocked(sid)
    finally:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
        lockf.close()


def _dbg(sid: str, stage: str, message: str, level: str = "INFO", error: Exception = None) -> None:
    """
    Append a debug entry to per-session log file.
    Stages: boot, greeting, question, stt, cv_extract, preview, save, error
    """
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"{ts} | {level:5s} | {stage:13s} | {message}"
    if error is not None:
        line += f" | {type(error).__name__}: {error}"
        line += f" | {traceback.format_exc().splitlines()[-1] if traceback.format_exc() else ''}"
    try:
        with open(_debug_log_path(sid), "a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    # Mirror to stdout
    if level == "ERROR":
        log.error(line)
    elif level == "WARN":
        log.warning(line)
    else:
        log.info(line)


# === Routes ===

@app.route("/")
def index():
    """Landing page — the start of the voice CV builder."""
    app.logger.info(f"[REQ] GET /  remote={request.remote_addr} ua={request.headers.get('User-Agent','?')[:60]}")
    return render_template("index.html", question_count=len(QUESTION_FLOW), voice_id=VOICE_ID)


@app.route("/healthz")
def healthz():
    """Health check endpoint."""
    return jsonify({"status": "ok", "questions": len(QUESTION_FLOW), "voice": VOICE_ID, "model": TTS_MODEL})


@app.route("/talk/<sid>")
def talk(sid: str):
    """The talk UI for a given session."""
    # DeepSeek review fix #1: validate sid before reading any file
    if not _valid_sid(sid):
        return "Invalid session id", 400
    sess = _load_session_ro(sid)
    _dbg(sid, "boot", f"talk page loaded | tts_voice={TTS_VOICE_ID} | user_agent={request.headers.get('User-Agent', '?')[:60]}")
    return render_template("talk.html", sid=sid, greeting=GREETING, questions=QUESTION_FLOW)


@app.route("/api/question/<int:idx>")
def get_question(idx: int):
    """
    Get a question by index. Returns text + TTS audio path.
    TTS is cached by text content so repeated calls are instant.
    """
    sid = request.args.get("sid", "?")
    # DeepSeek review fix #6: validate sid consistently (only used in logging,
    # but a future code change could promote this to a path operation).
    if sid != "?" and not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    if idx < 0 or idx >= len(QUESTION_FLOW):
        _dbg(sid, "question", f"out of range: {idx}", level="WARN")
        return jsonify({"error": "Question index out of range"}), 404
    q = QUESTION_FLOW[idx]
    _dbg(sid, "question", f"Q{idx + 1}/{len(QUESTION_FLOW)} [{q['id']}] section={q['section']} hint={'yes' if q.get('hint') else 'no'}")
    t0 = datetime.now()
    audio_path = tts_synthesize(q["question"])
    dt_ms = int((datetime.now() - t0).total_seconds() * 1000)
    _dbg(sid, "question", f"  TTS: {'cached' if audio_path else 'no_audio'} ({dt_ms}ms)")
    return jsonify({
        "index": idx,
        "id": q["id"],
        "section": q["section"],
        "text": q["question"],
        "hint": q.get("hint"),
        "audio_url": f"/static/audio/{audio_path.name}" if audio_path else None,
        "has_followups": bool(q.get("followups")),
    })


@app.route("/api/tts", methods=["POST"])
def tts_for_text():
    """
    Synthesize arbitrary text to audio. Used for follow-up questions that
    aren't in the fixed QUESTION_FLOW. Cached by text content.
    Body (JSON): {text: "..."}
    """
    data = request.get_json(force=True) if request.is_json else (request.form.to_dict() if request.form else {})
    text = (data.get("text") if data else "").strip() if data else ""
    if not text:
        return jsonify({"error": "Missing text"}), 400
    if len(text) > 1000:
        return jsonify({"error": "Text too long (max 1000 chars)"}), 400

    audio_path = tts_synthesize(text)
    return jsonify({
        "audio_url": f"/static/audio/{audio_path.name}" if audio_path else None,
        "text": text,
    })


@app.route("/api/greeting")
def get_greeting():
    """Get the greeting audio for the start of the talk."""
    sid = request.args.get("sid", "?")
    # DeepSeek review fix #1: greeting audio has no per-session state, but
    # validate the sid so we log it consistently and never feed an unsanitised
    # value into a future code path.
    if sid != "?" and not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    _dbg(sid, "greeting", f"GREETING served | voice={TTS_VOICE_ID}")
    t0 = datetime.now()
    audio_path = tts_synthesize(GREETING)
    dt_ms = int((datetime.now() - t0).total_seconds() * 1000)
    _dbg(sid, "greeting", f"  TTS: {'cached' if audio_path else 'no_audio'} ({dt_ms}ms)")
    return jsonify({
        "text": GREETING,
        "audio_url": f"/static/audio/{audio_path.name}" if audio_path else None,
    })


@app.route("/api/answer", methods=["POST"])
def post_answer():
    """
    Receive a recorded answer (audio blob), transcribe it, store in session.
    Body: form-data with 'audio' (file) and 'sid' (session id) and 'index' (question index).
    Index can be 0..len(QUESTION_FLOW)-1 for the fixed Q's, or
    'followup:<id>' for a followup answer (saved as the followup's transcript entry).
    """
    sid = request.form.get("sid", "").strip()
    idx_raw = request.form.get("index", "-1").strip()

    # DeepSeek review fix #1: reject path-traversal sids before anything else
    if not _valid_sid(sid):
        _dbg(sid or "?", "stt", f"invalid sid rejected: {sid!r}", level="WARN")
        return jsonify({"error": "Invalid session id"}), 400

    # Index can be a number (0..len(QUESTION_FLOW)-1) or "followup:<id>"
    is_followup = False
    followup_id = None
    if idx_raw.startswith("followup:"):
        is_followup = True
        followup_id = idx_raw.split(":", 1)[1].strip()
        # DeepSeek review fix #2: only accept followup ids that M3 actually
        # returned. Otherwise a malicious client could try to dump audio into
        # an arbitrary key in our session JSON.
        if followup_id not in FOLLOWUP_BY_ID:
            _dbg(sid, "stt", f"unknown followup_id: {followup_id!r}", level="WARN")
            return jsonify({"error": f"Unknown followup id: {followup_id!r}"}), 400
        # Map to a numeric index for storage: use len(QUESTION_FLOW) as base,
        # but really we store against the followup's question text
        try:
            sess_pre = _load_session_ro(sid)
            f_decision = sess_pre.get("followup_decision", {}).get("followup")
            # DeepSeek review fix #7: f_decision can be None if the client
            # races ahead of /api/finish completing. Guard before attribute access.
            if f_decision and f_decision.get("id") == followup_id:
                idx = len(QUESTION_FLOW)  # synthetic idx for the followup
            else:
                expected = f_decision.get("id") if f_decision else "none"
                _dbg(sid, "stt", f"followup id mismatch: form={followup_id}, expected={expected}", level="ERROR")
                return jsonify({"error": "Followup id mismatch — call /api/finish first"}), 400
        except Exception as e:
            return jsonify({"error": f"Session lookup failed: {e}"}), 500
    else:
        try:
            idx = int(idx_raw)
        except ValueError:
            _dbg(sid, "stt", f"invalid index: {idx_raw}", level="ERROR")
            return jsonify({"error": "Invalid question index"}), 400

    if "audio" not in request.files:
        _dbg(sid, "stt", f"Q{idx}: no audio in request", level="ERROR")
        return jsonify({"error": "No audio file"}), 400
    if idx < 0:
        _dbg(sid, "stt", f"Q{idx}: index out of range", level="ERROR")
        return jsonify({"error": "Question index out of range"}), 404

    # For regular (non-followup) indices, validate against QUESTION_FLOW
    if not is_followup and idx >= len(QUESTION_FLOW):
        _dbg(sid, "stt", f"Q{idx}: index out of range", level="ERROR")
        return jsonify({"error": "Question index out of range"}), 404

    audio_file = request.files["audio"]
    audio_bytes = audio_file.read()
    if not audio_bytes:
        _dbg(sid, "stt", f"Q{idx}: empty audio", level="WARN")
        return jsonify({"error": "Empty audio"}), 400

    # Determine suffix from the actual upload (so wav stays wav, webm stays webm)
    suffix = ".webm"  # default
    if audio_file.filename and "." in audio_file.filename:
        suffix = "." + audio_file.filename.rsplit(".", 1)[-1].lower()
        if len(suffix) > 5 or not suffix[1:].isalnum():
            suffix = ".webm"  # safety

    # Save raw audio to disk for later debugging / replay
    audio_path = SESSIONS_DIR / f"{sid}_q{idx}{suffix}"
    audio_path.write_bytes(audio_bytes)
    _dbg(sid, "stt", f"Q{idx + 1}/{len(QUESTION_FLOW)}: received {len(audio_bytes)} bytes ({len(audio_bytes)/1024:.1f} KB) | saved to {audio_path.name}")

    # Transcribe
    t0 = datetime.now()
    transcript_text = stt_transcribe_bytes(audio_bytes, suffix=suffix)
    dt_ms = int((datetime.now() - t0).total_seconds() * 1000)
    if transcript_text:
        _dbg(sid, "stt", f"  → OK in {dt_ms}ms: \"{transcript_text[:100]}{'...' if len(transcript_text) > 100 else ''}\"")
    else:
        _dbg(sid, "stt", f"  → NULL in {dt_ms}ms (audio too quiet? whisper model not loaded?)", level="WARN")

    # Persist — APPEND to existing answer (for "add more" re-records).
    # DeepSeek H1: hold the lock across the full read-modify-write to prevent
    # concurrent tabs from clobbering each other.
    with _with_session(sid) as sess:
        # Pad transcript to length idx+1 if needed (in case of out-of-order)
        while len(sess["transcript"]) <= idx:
            sess["transcript"].append({"q": "", "a": "", "attempts": []})

        existing = sess["transcript"][idx]
        if is_followup:
            # The followup's question text isn't in QUESTION_FLOW — pull from the
            # followup_decision we stored in the session
            f_decision = sess.get("followup_decision", {}).get("followup", {})
            existing["q"] = f_decision.get("question", f"(followup: {followup_id})")
            # DeepSeek review fix #5: use dedicated marker keys (not a synthetic
            # numeric idx that happens to equal len(QUESTION_FLOW)). The numeric
            # idx stays the same for storage, but is_followup + followup_id are
            # the authoritative "this is a followup entry" signal.
            existing["is_followup"] = True
            existing["followup_id"] = followup_id
        else:
            existing["q"] = QUESTION_FLOW[idx]["question"]

        # If user said "append" and there's already an answer, concatenate
        append_mode = request.form.get("append", "false").lower() == "true"
        previous_a = existing.get("a", "") or ""
        new_chunk = transcript_text or ""

        if append_mode and previous_a and new_chunk:
            # Smart join: capitalize, add space if needed
            joiner = " " if not previous_a.endswith((" ", "\n")) else ""
            combined = previous_a.rstrip() + joiner + new_chunk
            existing["a"] = combined
            action = "appended"
        elif new_chunk:
            existing["a"] = new_chunk
            action = "replaced" if previous_a else "first_record"
        else:
            # Empty audio — keep previous answer
            action = "empty_kept_previous"

        existing["transcribed"] = existing.get("transcribed", False) or (new_chunk is not None)
        existing["audio_path"] = str(audio_path)

        # Track attempts for debugging / re-record counter
        existing.setdefault("attempts", []).append({
            "at": datetime.now().isoformat(),
            "audio_path": str(audio_path),
            "transcript": new_chunk,
            "transcribed_ok": new_chunk is not None,
            "mode": "append" if append_mode else "replace",
        })

        sess["updated_at"] = datetime.now().isoformat()

    _dbg(sid, "stt", f"  → persisted | action={action} | total_a_chars={len(existing['a'])} | attempts={len(existing['attempts'])}")

    return jsonify({
        "index": idx,
        "transcript": new_chunk,
        "transcribed": new_chunk is not None,
        "total_transcript": existing["a"],
        "attempts": len(existing["attempts"]),
        "action": action,
    })


@app.route("/api/answer/edit", methods=["POST"])
def edit_answer():
    """
    User manually edited the STT transcript. Save the edit.
    Body (JSON): {sid, index, transcript}
    Records the edit in the attempts[] history with mode="manual_edit".
    """
    data = request.get_json(force=True) if request.is_json else (request.form.to_dict() if request.form else {})
    sid = (data.get("sid") or "").strip() if data else ""
    idx_raw = (data.get("index") if data else None)
    new_text = (data.get("transcript") if data else None) or ""
    # DeepSeek review fix #1: validate sid at endpoint boundary
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    try:
        idx = int(idx_raw) if idx_raw is not None else -1
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid index"}), 400

    if idx < 0 or idx >= len(QUESTION_FLOW):
        return jsonify({"error": "Index out of range"}), 404

    # DeepSeek H1: hold lock across read-modify-write
    with _with_session(sid) as sess:
        while len(sess["transcript"]) <= idx:
            sess["transcript"].append({"q": "", "a": "", "attempts": []})

        entry = sess["transcript"][idx]
        old_text = entry.get("a", "") or ""
        entry["q"] = QUESTION_FLOW[idx]["question"]
        entry["a"] = new_text
        entry["transcribed"] = bool(new_text)  # user-written, considered valid
        entry["manually_edited"] = True

        # Track the edit in attempts history
        entry.setdefault("attempts", []).append({
            "at": datetime.now().isoformat(),
            "transcript": new_text,
            "transcribed_ok": True,
            "mode": "manual_edit",
            "previous_text": old_text,
        })
        sess["updated_at"] = datetime.now().isoformat()

    _dbg(sid, "stt", f"  manual edit | Q{idx + 1} | old={len(old_text)} chars → new={len(new_text)} chars")

    return jsonify({
        "index": idx,
        "transcript": new_text,
        "saved_chars": len(new_text),
        "was_edited": old_text != new_text,
    })


def _fallback_cv_from_transcript(transcript: list) -> dict:
    """
    Build a minimal CV from the raw transcript when M3 extraction fails.
    Everything goes in the summary field as a single block — the user can
    edit it freely. This is a "you spoke, here's your words, now go fix it"
    safety net, not a real CV.
    """
    if not transcript:
        return {}
    answered = [t for t in transcript if t.get("a", "").strip()]
    if not answered:
        return {}

    sections = []
    for t in answered:
        q = t.get("q", "").strip()
        a = t.get("a", "").strip()
        if not a:
            continue
        sections.append(f"**{q}**\n{a}")

    return {
        "personal": {"name": "", "location": "", "title": ""},
        "summary": "⚠️ We had trouble turning your answers into a structured CV. Here's exactly what you said — please edit, restructure, or paste in your real details:\n\n" + "\n\n".join(sections),
        "experience": [],
        "skills": [],
        "tools": [],
        "education": [],
        "certifications": [],
        "languages": [],
        "projects": [],
        "interests": [],
        "_extraction_fallback": True,  # flag for the UI to show a banner
    }


@app.route("/api/finish", methods=["POST"])
def finish():
    """
    All 7 questions answered. Run CV extraction via M3, then ask M3 to pick
    a follow-up question (or none). Returns the CV + the chosen follow-up.
    """
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    if not sid:
        sid = session.get("voice_sid", "")

    # DeepSeek review fix #1: validate sid before any FS or session work
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400

    # DeepSeek H1: read transcript under a brief lock, do the slow M3 call
    # OUTSIDE the lock, then re-acquire the lock to persist the result. Holding
    # the lock across the 10+ second M3 call would block every other request
    # for the same session. The trade-off: a second /api/finish racing us
    # could both extract CVs in parallel and the later write wins. That's
    # acceptable — both extractions would produce the same transcript.
    sess = _load_session_ro(sid)
    transcript = sess.get("transcript", [])
    if not transcript:
        _dbg(sid, "cv_extract", "no transcript to extract from", level="ERROR")
        return jsonify({"error": "No transcript to extract from"}), 400

    answered = sum(1 for t in transcript if t.get("a"))
    _dbg(sid, "cv_extract", f"starting | {answered}/{len(transcript)} questions answered | chars_in_transcript={sum(len(t.get('a','')) for t in transcript)}")

    t0 = datetime.now()
    try:
        cv = extract_cv(transcript)
    except Exception:
        # DeepSeek M1: don't leak exception details to the client. Log full
        # info server-side, return a generic message.
        log.exception(f"CV extraction failed for sid={sid!r}")
        return jsonify({"error": "Internal error during CV extraction"}), 500

    dt_ms = int((datetime.now() - t0).total_seconds() * 1000)
    if not cv:
        # M3 extraction failed. Instead of 500-ing, build a minimal fallback CV
        # from the raw transcript so the user gets SOMETHING they can edit.
        # This way a kid/garbled transcript still produces a working page.
        _dbg(sid, "cv_extract", f"  → M3 returned NULL in {dt_ms}ms — building fallback CV from raw transcript", level="WARN")
        cv = _fallback_cv_from_transcript(transcript)
        if not cv:
            return jsonify({"error": "CV extraction failed (M3 returned no parseable response) and transcript was empty"}), 500

    # Validate shape
    sections_present = [k for k in ["personal", "summary", "experience", "skills", "education", "projects"] if cv.get(k)]
    _dbg(sid, "cv_extract", f"  → OK in {dt_ms}ms | sections={sections_present} | name={cv.get('personal', {}).get('name', '?')}")

    # === Dynamic follow-up selection (still outside the lock) ===
    followup_result = None
    if os.getenv("DISABLE_FOLLOWUP", "0") != "1":
        t0 = datetime.now()
        try:
            followup_result = select_followup(cv, transcript)
        except Exception:
            log.exception(f"Followup selection failed for sid={sid!r}")
            followup_result = {"needs_followup": False, "followup": None, "reasoning": "selection failed"}

        dt_ms = int((datetime.now() - t0).total_seconds() * 1000)
        if followup_result.get("needs_followup") and followup_result.get("followup"):
            f = followup_result["followup"]
            _dbg(sid, "cv_extract", f"  followup selected in {dt_ms}ms: {f['id']} | reason: {followup_result.get('reasoning', '?')}")
        else:
            _dbg(sid, "cv_extract", f"  no followup needed in {dt_ms}ms | reason: {followup_result.get('reasoning', '?')}")

    # DeepSeek H1 second-pass fix: re-read the transcript inside the write
    # block so a late /api/answer that mutated during the M3 call is folded
    # in. We re-extract if the transcript changed (still in the lock, so the
    # second extract is also serialised). For the common case where nothing
    # changed, we reuse the CV we already built.
    #
    # DeepSeek H1 first-pass concern: holding the lock across the 10+ second
    # M3 call would block every other request for the same session. The
    # current design avoids that, at the cost of one wasted M3 call in the
    # rare race window.
    with _with_session(sid) as sess:
        # Re-read the live transcript (which may have grown while we extracted)
        fresh_transcript = sess.get("transcript", [])
        if len(fresh_transcript) != len(transcript) or any(
            a != b.get("a", "")
            for a, b in zip([t.get("a", "") for t in transcript], fresh_transcript)
        ):
            # Transcript changed during extraction — re-extract (inside the lock
            # so no one else can race in while we do).
            log.warning(
                f"Transcript changed during CV extraction for sid={sid!r}; "
                f"re-extracting with fresh data."
            )
            try:
                cv = extract_cv(fresh_transcript)
            except Exception:
                log.exception(f"CV re-extraction on race for sid={sid!r}")
                # Fall back to the original CV we already have
            # Re-select followup if CV changed
            if cv and os.getenv("DISABLE_FOLLOWUP", "0") != "1":
                try:
                    followup_result = select_followup(cv, fresh_transcript)
                except Exception:
                    log.exception(f"Re-followup failed for sid={sid!r}")
                    followup_result = None
            transcript = fresh_transcript

        # === Enrichment is NEVER auto-applied. ===
        # Nick's decision (June 12 2026): "show the Enhance button just once on
        # all CVs." The button always appears on the preview; user clicks it
        # once if they want it. No auto-enrichment on thin CVs. The AI does
        # its best on extraction, then the user decides whether to spend
        # another 10s + $0.02 on a second-pass enhancement.
        enrichment_applied = False

        sess["cv"] = cv
        sess["finished_at"] = datetime.now().isoformat()
        sess["followup_decision"] = followup_result
        sess["enrichment_applied"] = enrichment_applied
        sess["updated_at"] = datetime.now().isoformat()

    # Build response — include the followup if M3 picked one
    resp = {
        "cv": cv,
        "closing": CLOSING,
        "cta": CTA_AFTER_PREVIEW,
        "followup": followup_result.get("followup") if followup_result and followup_result.get("needs_followup") else None,
        "followup_reasoning": followup_result.get("reasoning") if followup_result else None,
        "enrichment_applied": enrichment_applied,
        # Show the Enhance button on every preview. After the user clicks it
        # once, /api/enrich sets enrichment_applied=True, and the frontend
        # hides the button.
        "can_enhance": not enrichment_applied,
    }
    return jsonify(resp)


@app.route("/api/followup", methods=["POST"])
def followup_answer():
    """
    User answered (or skipped) the dynamic follow-up question.
    Re-runs CV extraction with the follow-up answer folded into the transcript.
    """
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    # DeepSeek review fix #1: validate sid
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400

    # DeepSeek H1: read ro, extract outside lock, persist with lock (same as finish)
    sess = _load_session_ro(sid)
    followup = sess.get("followup_decision", {}).get("followup") if sess.get("followup_decision") else None
    if not followup:
        return jsonify({"error": "No pending followup for this session"}), 400

    # The frontend recorded this as a regular /api/answer (with index=7 or higher).
    # We just need to re-run extraction with the new transcript.
    transcript = sess.get("transcript", [])
    if not any(t.get("q", "").strip() == followup["question"] for t in transcript):
        return jsonify({"error": "Followup question hasn't been answered yet"}), 400

    t0 = datetime.now()
    try:
        cv = extract_cv(transcript)
    except Exception:
        # DeepSeek M1: generic error, details logged server-side
        log.exception(f"CV re-extraction failed for sid={sid!r}")
        return jsonify({"error": "Internal error during CV re-extraction"}), 500

    dt_ms = int((datetime.now() - t0).total_seconds() * 1000)
    if not cv:
        return jsonify({"error": "CV re-extraction returned None"}), 500

    with _with_session(sid) as sess:
        sess["cv"] = cv
        sess["followup_completed_at"] = datetime.now().isoformat()
        sess["updated_at"] = datetime.now().isoformat()

    _dbg(sid, "cv_extract", f"followup CV re-extracted in {dt_ms}ms after {followup['id']}")

    return jsonify({"cv": cv, "closing": CLOSING, "cta": CTA_AFTER_PREVIEW})


@app.route("/api/followup/skip", methods=["POST"])
def followup_skip():
    """User declined the follow-up. Just close out the session with the existing CV."""
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    # DeepSeek review fix #1: validate sid
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400

    # DeepSeek H1: read ro first to check CV exists, then persist with lock
    sess_ro = _load_session_ro(sid)
    if not sess_ro.get("cv"):
        return jsonify({"error": "No CV extracted yet — call /api/finish first"}), 400

    with _with_session(sid) as sess:
        sess["followup_skipped_at"] = datetime.now().isoformat()
    _dbg(sid, "cv_extract", "followup skipped by user")
    return jsonify({"ok": True, "cv": sess_ro.get("cv")})


@app.route("/preview/<sid>")
def preview(sid: str):
    """Show the extracted CV preview + CTAs."""
    # DeepSeek review fix #1: validate sid before any file read
    if not _valid_sid(sid):
        return "Invalid session id", 400
    sess = _load_session_ro(sid)
    cv = sess.get("cv")
    if not cv:
        _dbg(sid, "preview", "no CV found, redirecting to /", level="WARN")
        return redirect(url_for("index"))
    transcript = sess.get("transcript", [])
    edited_count = sum(1 for t in transcript if t.get("manually_edited"))
    enrichment_applied = sess.get("enrichment_applied", False)
    can_enhance = not enrichment_applied
    _dbg(sid, "preview", f"rendering preview | name={cv.get('personal', {}).get('name', '?')} | voice={VOICE_ID} | edited_questions={edited_count}/{len(transcript)} | enriched={enrichment_applied}")
    return render_template("preview.html", sid=sid, cv=cv, cta=CTA_AFTER_PREVIEW, voice_id=VOICE_ID,
                          transcript=transcript, questions=QUESTION_FLOW, edited_count=edited_count,
                          enrichment_applied=enrichment_applied, can_enhance=can_enhance)


@app.route("/api/cv/<sid>")
def get_cv(sid: str):
    """Get the raw CV JSON for a session."""
    # DeepSeek review fix #1: validate sid
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    sess = _load_session_ro(sid)
    return jsonify({
        "cv": sess.get("cv") or {},
        "enrichment_applied": sess.get("enrichment_applied", False),
        "can_enhance": not sess.get("enrichment_applied", False),
    })


@app.route("/api/enrich", methods=["POST"])
def enrich_endpoint():
    """
    User-triggered enrichment (the "Enhance my CV" button on preview).
    One-shot: the frontend hides the button after this returns, so the user
    can only click it once per session. The endpoint itself does not block
    re-runs (defense-in-depth) — if the frontend somehow re-clicks, this
    will just re-enrich on top of the already-enriched CV.

    Body (JSON): {sid}
    """
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400

    sess_ro = _load_session_ro(sid)
    if not sess_ro.get("cv"):
        return jsonify({"error": "No CV yet — call /api/finish first"}), 400

    # Defence-in-depth: if the user already triggered enrichment, log a
    # warning and refuse. The frontend should hide the button after the
    # first click — if we see a second call, something is wrong client-side.
    if sess_ro.get("enrichment_applied"):
        _dbg(sid, "enrich", "rejected: enrichment already applied (frontend should hide button)", level="WARN")
        return jsonify({
            "error": "Enhance was already used on this CV. Edit skills or bullets directly to make further changes.",
            "enrichment_applied": True,
        }), 400

    transcript = sess_ro.get("transcript", [])
    base_cv = sess_ro["cv"]
    removals = sess_ro.get("enrich_removals", {})

    t0 = datetime.now()
    try:
        enriched = enrich_cv(base_cv, transcript, removals=removals)
    except Exception:
        log.exception(f"User-triggered enrichment failed for sid={sid!r}")
        return jsonify({"error": "Enrichment failed"}), 500

    if not enriched:
        return jsonify({"error": "Enrichment returned no result"}), 500

    with _with_session(sid) as sess:
        sess["cv"] = enriched
        sess["enrichment_applied"] = True
        sess["updated_at"] = datetime.now().isoformat()

    dt = int((datetime.now() - t0).total_seconds() * 1000)
    _dbg(sid, "cv_extract", f"user-triggered enrichment merged in {dt}ms")
    return jsonify({"cv": enriched, "enrichment_applied": True})


@app.route("/api/cv/remove-skill", methods=["POST"])
def remove_skill():
    """
    User removed a skill from the preview. Track it so enrichment won't re-add.

    Body (JSON): {sid, skill}
    """
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    skill = (data.get("skill") if data else "").strip() if data else ""
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    if not skill:
        return jsonify({"error": "Missing skill"}), 400

    with _with_session(sid) as sess:
        cv = sess.get("cv") or {}
        # Remove from skills + tools (user may have seen it under either label)
        before = {"skills": len(cv.get("skills") or []), "tools": len(cv.get("tools") or [])}
        cv["skills"] = [s for s in (cv.get("skills") or []) if s.strip().lower() != skill.strip().lower()]
        cv["tools"] = [s for s in (cv.get("tools") or []) if s.strip().lower() != skill.strip().lower()]
        # Track so we don't re-add on next enrichment
        removals = sess.get("enrich_removals") or {"skills": [], "bullets": []}
        removals.setdefault("skills", [])
        if skill.strip().lower() not in {r.strip().lower() for r in removals["skills"]}:
            removals["skills"].append(skill)
        sess["enrich_removals"] = removals
        sess["cv"] = cv
        sess["updated_at"] = datetime.now().isoformat()

    after = {"skills": len(cv.get("skills") or []), "tools": len(cv.get("tools") or [])}
    _dbg(sid, "preview", f"removed skill={skill!r} | skills {before['skills']}→{after['skills']} | tools {before['tools']}→{after['tools']}")
    return jsonify({"ok": True, "cv": cv, "removed": skill})


@app.route("/api/cv/remove-bullet", methods=["POST"])
def remove_bullet():
    """
    User removed a highlight bullet from the preview. Track it so enrichment
    won't re-add.

    Body (JSON): {sid, exp_index, bullet}
    """
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    bullet = (data.get("bullet") if data else "").strip() if data else ""
    try:
        exp_index = int(data.get("exp_index", -1)) if data else -1
    except (TypeError, ValueError):
        exp_index = -1
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    if not bullet or exp_index < 0:
        return jsonify({"error": "Missing bullet or exp_index"}), 400

    with _with_session(sid) as sess:
        cv = sess.get("cv") or {}
        exp_list = cv.get("experience") or []
        if exp_index >= len(exp_list):
            return jsonify({"error": "exp_index out of range"}), 400
        exp = exp_list[exp_index]
        before = len(exp.get("highlights") or [])
        exp["highlights"] = [
            h for h in (exp.get("highlights") or [])
            if h.strip().lower() != bullet.strip().lower()
        ]
        after = len(exp["highlights"])
        # Track for re-enrichment
        removals = sess.get("enrich_removals") or {"skills": [], "bullets": []}
        removals.setdefault("bullets", [])
        if bullet.strip().lower() not in {r.strip().lower() for r in removals["bullets"]}:
            removals["bullets"].append(bullet)
        sess["enrich_removals"] = removals
        sess["cv"] = cv
        sess["updated_at"] = datetime.now().isoformat()

    _dbg(sid, "preview", f"removed bullet from exp[{exp_index}] | {before}→{after} | {bullet[:60]!r}")
    return jsonify({"ok": True, "cv": cv, "removed": bullet, "exp_index": exp_index})


@app.route("/api/cv/edit-skill", methods=["POST"])
def edit_skill():
    """
    User renamed a skill in the preview. Track the rename so enrichment
    doesn't add back the old name.

    Body (JSON): {sid, old, new}
    """
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    old = (data.get("old") if data else "").strip() if data else ""
    new = (data.get("new") if data else "").strip() if data else ""
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    if not old or not new:
        return jsonify({"error": "Missing old or new"}), 400

    with _with_session(sid) as sess:
        cv = sess.get("cv") or {}
        for field in ("skills", "tools"):
            items = cv.get(field) or []
            for i, s in enumerate(items):
                if s.strip().lower() == old.strip().lower():
                    items[i] = new
        # Track old name in removals so enrichment won't re-add it
        removals = sess.get("enrich_removals") or {"skills": [], "bullets": []}
        removals.setdefault("skills", [])
        if old.strip().lower() not in {r.strip().lower() for r in removals["skills"]}:
            removals["skills"].append(old)
        sess["enrich_removals"] = removals
        sess["cv"] = cv
        sess["updated_at"] = datetime.now().isoformat()

    _dbg(sid, "preview", f"renamed skill {old!r} → {new!r}")
    return jsonify({"ok": True, "cv": cv})


@app.route("/api/cv/edit-name", methods=["POST"])
def edit_name():
    """
    User corrected/added their name in the preview. Persist to cv.personal.name.
    Body (JSON): {sid, name}
    """
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    name = (data.get("name") if data else "").strip() if data else ""
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    if not name:
        return jsonify({"error": "Name cannot be empty"}), 400

    with _with_session(sid) as sess:
        cv = sess.get("cv") or {}
        cv.setdefault("personal", {})
        cv["personal"]["name"] = name
        sess["cv"] = cv
        sess["updated_at"] = datetime.now().isoformat()

    _dbg(sid, "preview", f"set name={name!r}")
    return jsonify({"ok": True, "cv": cv})


@app.route("/print/<sid>")
def print_view(sid):
    """Clean print-friendly CV view. Auto-triggers window.print() for PDF export."""
    if not _valid_sid(sid):
        return "Invalid session", 400
    with _with_session(sid) as sess:
        cv = sess.get("cv") or {}
    return render_template("print.html", cv=cv, sid=sid)


@app.route("/api/cv/edit-bullet", methods=["POST"])
def edit_bullet():
    """
    User edited a highlight bullet in the preview. Track the original wording
    in removals so enrichment won't re-add it.

    Body (JSON): {sid, exp_index, old, new}
    """
    data = request.get_json(force=True) if request.is_json else request.form
    sid = (data.get("sid") if data else "").strip() if data else ""
    old = (data.get("old") if data else "").strip() if data else ""
    new = (data.get("new") if data else "").strip() if data else ""
    try:
        exp_index = int(data.get("exp_index", -1)) if data else -1
    except (TypeError, ValueError):
        exp_index = -1
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400
    if not old or not new or exp_index < 0:
        return jsonify({"error": "Missing old/new/exp_index"}), 400

    with _with_session(sid) as sess:
        cv = sess.get("cv") or {}
        exp_list = cv.get("experience") or []
        if exp_index >= len(exp_list):
            return jsonify({"error": "exp_index out of range"}), 400
        highlights = exp_list[exp_index].get("highlights") or []
        for i, h in enumerate(highlights):
            if h.strip().lower() == old.strip().lower():
                highlights[i] = new
        # Track old wording in removals
        removals = sess.get("enrich_removals") or {"skills": [], "bullets": []}
        removals.setdefault("bullets", [])
        if old.strip().lower() not in {r.strip().lower() for r in removals["bullets"]}:
            removals["bullets"].append(old)
        sess["enrich_removals"] = removals
        sess["cv"] = cv
        sess["updated_at"] = datetime.now().isoformat()

    _dbg(sid, "preview", f"edited bullet exp[{exp_index}] | {old[:40]!r} → {new[:40]!r}")
    return jsonify({"ok": True, "cv": cv})


@app.route("/api/debug/<sid>")
def get_debug_log(sid: str):
    """Return the server-side debug log for a session.

    DeepSeek HIGH: this endpoint exposes the full transcript (PII). In
    production, gate it behind a shared token in the Authorization header.
    Set DEBUG_AUTH_TOKEN in .env to enable the check. In dev (no token set)
    the endpoint stays open for convenience.
    """
    if not _valid_sid(sid):
        return jsonify({"error": "Invalid session id"}), 400

    expected = os.getenv("DEBUG_AUTH_TOKEN")
    if expected:
        # Constant-time compare to avoid timing leaks
        import hmac
        provided = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(provided, expected):
            log.warning(f"Debug endpoint auth failed for sid={sid!r}")
            return jsonify({"error": "Unauthorized"}), 401

    p = _debug_log_path(sid)
    if not p.exists():
        return jsonify({"lines": [], "exists": False})
    try:
        content = p.read_text()
        lines = content.splitlines()
        return jsonify({
            "lines": lines,
            "exists": True,
            "size_bytes": len(content),
        })
    except Exception:
        # DeepSeek M1: don't leak error details to client
        log.exception(f"Failed to read debug log for sid={sid!r}")
        return jsonify({"error": "Could not read debug log"}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "9135"))
    log.info(f"Starting voice CV builder on http://127.0.0.1:{port} | TTS voice: {VOICE_ID}")
    app.run(host="127.0.0.1", port=port, debug=True, use_reloader=False)
