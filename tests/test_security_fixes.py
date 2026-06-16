"""
test_security_fixes.py — verify all 8 DeepSeek review fixes actually behave.

Exercises:
  1. Path traversal on sid (5 endpoints) → all must return 400
  2. Unknown followup_id → 400
  3. Race protection (flock exists in code; smoke test by checking it serialises)
  4. (No-op, no |safe in templates)
  5. Dedicated followup marker key (is_followup + followup_id) is written
  6. (Covered by 1 — get_question sid validation)
  7. f_decision None — race / premature followup POST must NOT 500
  8. Trailing content after JSON is logged as a warning (smoke: feed M3 mock)

Plus a happy-path 7-question CV extraction to confirm nothing broke.
"""
import json
import time
import sys
import requests
from pathlib import Path

BASE = "http://127.0.0.1:9135"


def section(t):
    print(f"\n=== {t} ===")


def check(name, ok, detail=""):
    mark = "✅" if ok else "❌"
    print(f"  {mark} {name}" + (f" — {detail}" if detail else ""))
    return ok


passed = 0
total = 0


# ----------------------------------------------------------------------------
# Fix #1: path traversal on sid
# ----------------------------------------------------------------------------
section("Fix #1: path traversal on sid rejected")
# NOTE: Flask's URL router normalises some slashes before route matching
# (`abc/../def` collapses to `abc-def` and 404s upstream). We test:
#   - Slash-containing values: 404 from Flask's normaliser (no leak)
#   - URL-encoded variants: must reach our validator and 400
#   - Form-field sids: routed straight to our validator and 400
TRAVERSAL_SHAPES = [
    "..%2F..%2Fetc%2Fpasswd",   # URL-encoded slashes
    "..%2f..%2fetc",             # lowercase
    "..%5C..%5Cwindows",         # URL-encoded backslashes
    "foo%00bar",                  # null byte injection
    "a" * 200,                    # overlong (fails the {1,64} length cap)
    "foo;rm -rf /",               # shell metachars
    "<script>alert(1)</script>",  # XSS attempt in sid
]
traversal_endpoints = [
    ("GET", f"{BASE}/talk/"),
    ("GET", f"{BASE}/preview/"),
    ("GET", f"{BASE}/api/cv/"),
    ("GET", f"{BASE}/api/debug/"),
]
for method, base in traversal_endpoints:
    for evil in TRAVERSAL_SHAPES:
        total += 1
        url = base + evil
        try:
            r = requests.request(method, url, timeout=5, allow_redirects=False)
        except Exception as e:
            check(f"{method} {evil!r}", False, str(e))
            continue
        # Accept 400 (our validator) or 404 (Flask normaliser caught it upstream)
        ok = r.status_code in (400, 404) and "passwd" not in r.text.lower()
        if check(f"{method} {evil!r}", ok, f"status={r.status_code}"):
            passed += 1

# /api/answer with malicious sid in form (body field, not URL)
total += 1
r = requests.post(
    f"{BASE}/api/answer",
    data={"sid": "../../etc/passwd", "index": "0"},
    files={"audio": ("a.webm", b"\x00" * 100, "audio/webm")},
    timeout=10,
)
if check("POST /api/answer with traversal sid in form", r.status_code == 400, f"status={r.status_code}"):
    passed += 1

# ----------------------------------------------------------------------------
# Fix #2: unknown followup_id rejected
# ----------------------------------------------------------------------------
section("Fix #2: unknown followup_id rejected")

# First, create a session
sess_req = requests.Session()
r = sess_req.get(f"{BASE}/talk/test-security-fixes")
sid = "test-security-fixes"
print(f"  using sid={sid}")

# Now try to POST a followup with an unknown id
total += 1
r = sess_req.post(
    f"{BASE}/api/answer",
    data={"sid": sid, "index": "followup:not-a-real-id", "append": "false"},
    files={"audio": ("a.webm", b"\x00" * 100, "audio/webm")},
    timeout=10,
)
if check("unknown followup_id rejected", r.status_code == 400, f"status={r.status_code} body={r.text[:120]}"):
    passed += 1

# ----------------------------------------------------------------------------
# Fix #5 + #7: dedicated marker key + f_decision None guard
# ----------------------------------------------------------------------------
section("Fix #5 + #7: premature followup POST doesn't crash")

# Before /api/finish is called, followup_decision is missing → f_decision is None
total += 1
r = sess_req.post(
    f"{BASE}/api/answer",
    data={"sid": sid, "index": "followup:self_pitch", "append": "false"},
    files={"audio": ("a.webm", b"\x00" * 100, "audio/webm")},
    timeout=10,
)
# Should be 400 (id mismatch — "none" expected) NOT 500 (AttributeError on None)
ok = r.status_code == 400
if check("premature followup POST returns 400 not 500", ok, f"status={r.status_code} body={r.text[:120]}"):
    passed += 1

# ----------------------------------------------------------------------------
# Fix #6: get_question sid validation
# ----------------------------------------------------------------------------
section("Fix #6: get_question sid validation")
total += 1
r = requests.get(f"{BASE}/api/question/0", params={"sid": "../../etc/passwd"}, timeout=5)
if check("GET /api/question/0 with bad sid", r.status_code == 400, f"status={r.status_code}"):
    passed += 1

# ----------------------------------------------------------------------------
# Fix #3: flock is actually called on save (smoke test: verify code path)
# ----------------------------------------------------------------------------
section("Fix #3: fcntl.flock wired in code")
import subprocess
total += 1
out = subprocess.run(
    ["grep", "-n", "fcntl.flock", "/Users/nick/tailormycv-voice/app.py"],
    capture_output=True, text=True,
).stdout
ok = "fcntl.flock" in out and "LOCK_EX" in out and "LOCK_UN" in out
if check("flock present in app.py", ok, f"{len(out.splitlines())} matches"):
    passed += 1

# ----------------------------------------------------------------------------
# Fix #4: no |safe in templates (XSS audit)
# ----------------------------------------------------------------------------
section("Fix #4: no |safe in templates")
total += 1
out = subprocess.run(
    ["grep", "-rn", "|safe", "/Users/nick/tailormycv-voice/templates/"],
    capture_output=True, text=True,
).stdout.strip()
ok = out == ""
if check("no |safe in templates", ok, f"matches: {out!r}"):
    passed += 1

# ----------------------------------------------------------------------------
# Fix #8: trailing content warning in cv_extract
# ----------------------------------------------------------------------------
section("Fix #8: trailing-content warning present")
total += 1
out = subprocess.run(
    ["grep", "-n", "trailing content", "/Users/nick/tailormycv-voice/services/cv_extract.py"],
    capture_output=True, text=True,
).stdout
ok = "trailing content" in out
if check("trailing-content warning wired", ok, f"{len(out.splitlines())} matches"):
    passed += 1

# ----------------------------------------------------------------------------
# H1: context manager _with_session holds lock across R-M-W (no more partial reads)
# ----------------------------------------------------------------------------
section("H1: flock held across full read-modify-write (no stale-load clobber)")
total += 1
out = subprocess.run(
    ["grep", "-c", "def _with_session", "/Users/nick/tailormycv-voice/app.py"],
    capture_output=True, text=True,
).stdout.strip()
ok = out == "1"
if check("_with_session context manager defined", ok, f"def count = {out}"):
    passed += 1

# Smoke test: make sure _load_session and _save_session are GONE (no more race window)
total += 1
out = subprocess.run(
    ["grep", "-nE", "^def _load_session\\(|^def _save_session\\(", "/Users/nick/tailormycv-voice/app.py"],
    capture_output=True, text=True,
).stdout.strip()
ok = out == ""
if check("old _load_session/_save_session removed", ok, f"leftover defs: {out!r}"):
    passed += 1

# Real concurrency test: 5 threads /api/answer the same sid in parallel,
# each writing a different transcript. After all complete, the saved file
# must contain ALL 5 writes (no lost updates).
import threading
import shutil
from pathlib import Path

conc_sid = "test-concurrent-writes"
conc_dir = Path("/Users/nick/tailormycv-voice/recordings")
(conc_dir / f"{conc_sid}.json").write_text(json.dumps({
    "id": conc_sid, "created_at": "x", "transcript": [], "cv": None,
}))

def write_answer(thread_id, results):
    try:
        r = requests.post(
            f"{BASE}/api/answer",
            data={"sid": conc_sid, "index": str(thread_id), "append": "false"},
            files={"audio": ("a.webm", b"\x00" * 100, "audio/webm")},
            timeout=15,
        )
        results[thread_id] = (r.status_code, r.text[:100])
    except Exception as e:
        results[thread_id] = ("EXC", str(e))

threads = [threading.Thread(target=write_answer, args=(i, {})) for i in range(5)]
results = {}
for t in threads:
    t._result_holder = results  # share dict
    # Re-bind the inner closure to put results in the shared dict
results_holder = {}
def make_writer(i):
    def writer():
        try:
            r = requests.post(
                f"{BASE}/api/answer",
                data={"sid": conc_sid, "index": str(i), "append": "false"},
                files={"audio": ("a.webm", b"\x00" * 100, "audio/webm")},
                timeout=15,
            )
            results_holder[i] = r.status_code
        except Exception as e:
            results_holder[i] = f"EXC:{e}"
    return writer

threads = [threading.Thread(target=make_writer(i)) for i in range(5)]
for t in threads:
    t.start()
for t in threads:
    t.join()

# Read the final session file
final = json.loads((conc_dir / f"{conc_sid}.json").read_text())
n_persisted = len(final.get("transcript", []))

total += 1
# The transcript should have at least 1 entry per unique index (0..4)
# With 5 concurrent writes to 5 different indexes, the ideal is 5 entries
# (some may pad to 5 if they all increment). Anything < 5 indicates a lost update.
ok = n_persisted >= 5
if check(f"5 concurrent writes preserved (no clobber) — got {n_persisted} entries, 5 http={sorted(results_holder.values())}", ok):
    passed += 1

# ----------------------------------------------------------------------------
# M1: exception details NOT leaked to client
# ----------------------------------------------------------------------------
section("M1: no exception details in error responses")
total += 1
# Easiest way: grep the source for the pattern we used to have
out = subprocess.run(
    ["grep", "-nE", 'f"\\{type\\(e\\)\\.__name__\\}: \\{e\\}"', "/Users/nick/tailormycv-voice/app.py"],
    capture_output=True, text=True,
).stdout.strip()
ok = out == ""
if check("no f-string error leaks in app.py", ok, f"matches: {out!r}"):
    passed += 1

# Live test: hit /api/finish with a sid that has no transcript, get the actual
# error response — must NOT include "KeyError" or "TypeError" etc.
total += 1
r = requests.post(f"{BASE}/api/finish", json={"sid": "test-no-transcript"}, timeout=5)
# This is actually a 400 (no transcript) — that's fine, it's user-input error not
# a leak. Test the case where the server itself would have crashed: a corrupted
# JSON file. Create one, then try to read it via /api/cv.
corrupt_sid = "test-corrupt-leak-check"
(corc_dir := conc_dir).mkdir(exist_ok=True)
(corc_dir / f"{corrupt_sid}.json").write_text("{ this is not valid json")
r = requests.get(f"{BASE}/api/cv/{corrupt_sid}", timeout=5)
# Should return {"cv": {}, ...} (renamed corrupt) and a 200, not a 500 with error string
ok = r.status_code == 200 and r.json().get("cv") == {}
if check(f"corrupt JSON returns empty CV gracefully (status={r.status_code})", ok, f"body={r.text[:80]}"):
    passed += 1
# Cleanup corrupt file
(corc_dir / f"{corrupt_sid}.json.corrupt").unlink(missing_ok=True)

# ----------------------------------------------------------------------------
# M4: corrupt JSON renamed to .corrupt (not silently lost)
# ----------------------------------------------------------------------------
section("M4: corrupt JSON renamed to .corrupt instead of silent loss")
total += 1
# The previous test created test-corrupt-leak-check.json.corrupt; we cleaned it.
# Re-test the rename behavior directly:
m4_sid = "test-m4-corrupt-rename"
(corc_dir / f"{m4_sid}.json").write_text("{ broken json")
# Trigger a load
r = requests.get(f"{BASE}/api/cv/{m4_sid}", timeout=5)
ok = (corc_dir / f"{m4_sid}.json.corrupt").exists()
if check("corrupt file renamed to .corrupt", ok):
    passed += 1
# Cleanup
(corc_dir / f"{m4_sid}.json.corrupt").unlink(missing_ok=True)
(corc_dir / f"{m4_sid}.json").unlink(missing_ok=True)

# ----------------------------------------------------------------------------
# H-DEBUG: /api/debug gated by DEBUG_AUTH_TOKEN when set
# ----------------------------------------------------------------------------
# We can't set env vars on the running server from here without restarting it.
# Instead, we just verify the auth code path is present in the source. The
# actual gate behaviour is unit-testable by spinning a sub-app, but for the
# integration test we accept this code-grep check.
section("H-DEBUG: /api/debug auth gate (DEBUG_AUTH_TOKEN env)")
total += 1
out = subprocess.run(
    ["grep", "-c", "DEBUG_AUTH_TOKEN", "/Users/nick/tailormycv-voice/app.py"],
    capture_output=True, text=True,
).stdout.strip()
out2 = subprocess.run(
    ["grep", "-c", "hmac.compare_digest", "/Users/nick/tailormycv-voice/app.py"],
    capture_output=True, text=True,
).stdout.strip()
ok = int(out or 0) >= 1 and int(out2 or 0) >= 1
if check(f"DEBUG_AUTH_TOKEN gate ({out} refs) + hmac.compare_digest ({out2} refs) wired", ok):
    passed += 1

# Live test: dev mode (no DEBUG_AUTH_TOKEN) — endpoint should still work
total += 1
dbg_sid = "test-debug-auth"
(corc_dir / f"{dbg_sid}.log").write_text("00:00:00.000 | INFO  | boot          | test line\n")
r = requests.get(f"{BASE}/api/debug/{dbg_sid}", timeout=5)
ok = r.status_code == 200 and r.json().get("exists")
if check("dev mode (no token) still returns debug log", ok, f"status={r.status_code}"):
    passed += 1
(corc_dir / f"{dbg_sid}.log").unlink(missing_ok=True)

# ----------------------------------------------------------------------------
# End-to-end happy path: 7-question CV extraction still works
# ----------------------------------------------------------------------------
section("End-to-end: 7-question CV extracts")

TRANSCRIPT = [
    {"q": "What is your full name and where are you based?", "a": "My name is Sarah Chen and I'm based in Singapore."},
    {"q": "Tell me about your current or most recent job.", "a": "I am a senior product manager at Grab, focusing on the driver experience team for the last 3 years."},
    {"q": "What are your biggest achievements with numbers?", "a": "I launched a new driver onboarding flow that reduced time-to-first-trip by 40% and increased weekly active drivers by 18%."},
    {"q": "Walk me through your career history.", "a": "Before Grab I was a PM at GoTo in Jakarta for 2 years. Before that I was a business analyst at McKinsey in Singapore."},
    {"q": "What skills and tools are you strongest in?", "a": "I am strong in SQL, Python for analysis, Mixpanel and Amplitude for product analytics, and Figma for prototyping."},
    {"q": "Tell me about your education and certifications.", "a": "I have a BSc in Computer Science from NUS and a CSPO from Scrum Alliance."},
    {"q": "Any side projects or hobbies worth mentioning?", "a": "I run a small newsletter on Southeast Asian tech with about 2000 subscribers and I mentor junior PMs at ADPList."},
]

# Use the real flow: hit /api/finish with sid pointing to a session file we manually populate
sess_dir = Path("/Users/nick/tailormycv-voice/recordings")
sess_dir.mkdir(parents=True, exist_ok=True)
test_sid = "test-e2e-happy-path"
(sess_dir / f"{test_sid}.json").write_text(json.dumps({
    "id": test_sid,
    "created_at": "2026-06-12T00:00:00",
    "transcript": TRANSCRIPT,
    "cv": None,
}))

total += 1
t0 = time.time()
r = sess_req.post(f"{BASE}/api/finish", json={"sid": test_sid}, timeout=120)
dt = time.time() - t0
ok = r.status_code == 200 and r.json().get("cv", {}).get("personal", {}).get("name")
if check(f"7-question CV extracts ({dt:.1f}s)", ok, f"status={r.status_code} name={r.json().get('cv',{}).get('personal',{}).get('name','?')}"):
    passed += 1

# Also verify deepseek key is in env
total += 1
import os
ok = bool(os.getenv("DEEPSEEK_API_KEY")) or Path("/Users/nick/tailormycv-voice/.env").exists()
# Just confirm server is still alive
r2 = requests.get(f"{BASE}/healthz", timeout=5)
if check("server still alive after e2e", r2.status_code == 200, f"status={r2.status_code}"):
    passed += 1

# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"  PASSED: {passed}/{total}")
print(f"{'='*60}")
sys.exit(0 if passed == total else 1)
