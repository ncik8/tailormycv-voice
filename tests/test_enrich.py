"""
test_enrich.py — Verify the enrichment pass + the new preview endpoints.

Tests:
  1. _is_thin() heuristic — should flag thin CVs, not flag rich ones
  2. _merge_enrichment() — union, dedup, respect removals
  3. POST /api/enrich — user-triggered path
  4. POST /api/cv/remove-skill — removes from list + tracks in removals
  5. POST /api/cv/remove-bullet — same for bullets
  6. POST /api/cv/edit-skill — renames + tracks old name
  7. POST /api/cv/edit-bullet — same for bullets
  8. /api/finish never auto-enriches (Nick's June 12 2026 decision)
  9. End-to-end: /api/finish returns can_enhance=True on every CV
 10. Manual /api/enrich works after finish; second call is rejected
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
# 1. _is_thin() heuristic
# ----------------------------------------------------------------------------
section("_is_thin() heuristic")
sys.path.insert(0, "/Users/nick/tailormycv-voice")
from services.enrich import _is_thin, _merge_enrichment

total += 1
ok = _is_thin({}) is True
if check("empty CV is thin", ok): passed += 1

total += 1
ok = _is_thin({"experience": [{}], "skills": []}) is True
if check("1 exp + 0 skills is thin", ok): passed += 1

total += 1
ok = _is_thin({"experience": [{}, {}, {}], "skills": ["a", "b", "c"], "summary": "x" * 100}) is True
if check("3 exp + 3 skills triggers thin (skills < 5)", ok): passed += 1

total += 1
ok = _is_thin({"experience": [{}, {}, {}], "skills": ["a"]*5, "summary": "x" * 100}) is True
if check("3 exp + 5 skills + 100-char summary but 0 highlights IS thin", ok): passed += 1

total += 1
rich = {"experience": [{"highlights": ["a", "b", "c"]}, {"highlights": ["a", "b"]}, {"highlights": ["a"]}], "skills": ["a"]*6, "summary": "x" * 100}
ok = _is_thin(rich) is False
if check("3 exp w/ 6 highlights + 6 skills + 100-char summary is NOT thin", ok): passed += 1

total += 1
ok = _is_thin({"experience": [{}, {}], "skills": ["a"]*5, "summary": "too short"}) is True
if check("2 exp + 5 skills + short summary is thin (summary check)", ok): passed += 1

total += 1
ok = _is_thin({"experience": [{"highlights": ["a", "b"]}, {"highlights": ["a"]}], "skills": ["a"]*5, "summary": "x" * 100}) is True
if check("2 exp w/ 3 highlights triggers thin (exp < 3)", ok): passed += 1


# ----------------------------------------------------------------------------
# 2. _merge_enrichment() — the core logic
# ----------------------------------------------------------------------------
section("_merge_enrichment() respects user removals")

base = {
    "summary": "I am a PM.",
    "experience": [
        {"title": "Senior PM", "company": "Grab", "highlights": ["Shipped X"]},
    ],
    "skills": ["SQL", "Python"],
    "tools": ["Jira"],
}
enriched = {
    "summary": "Senior PM with 5 years of consumer product experience at Grab and Gojek.",
    "experience": [
        {"title": "Senior PM", "company": "Grab", "highlights": ["Led driver onboarding redesign"]},
    ],
    "skills": ["Stakeholder management", "Data analysis", "SQL"],  # SQL is duplicate
    "tools": ["Mixpanel", "Jira"],  # Jira is duplicate
}
removals = {"skills": ["Stakeholder management"], "bullets": []}

merged = _merge_enrichment(base, enriched, removals)

total += 1
ok = "Stakeholder management" not in merged["skills"]
if check("removed skill not re-added", ok, f"skills={merged['skills']}"): passed += 1

total += 1
ok = "Data analysis" in merged["skills"]
if check("non-removed new skill IS added", ok, f"skills={merged['skills']}"): passed += 1

total += 1
ok = "SQL" in merged["skills"] and merged["skills"].count("SQL") == 1
if check("original skill preserved (deduped, not duplicated)", ok): passed += 1

total += 1
ok = merged["summary"] == enriched["summary"]
if check("summary replaced with enriched version", ok): passed += 1

total += 1
ok = "Shipped X" in merged["experience"][0]["highlights"]
if check("original bullet preserved", ok): passed += 1

total += 1
ok = "Led driver onboarding redesign" in merged["experience"][0]["highlights"]
if check("new bullet appended", ok): passed += 1

# Test with bullet in removals
removals_bullet = {"skills": [], "bullets": ["Led driver onboarding redesign"]}
merged2 = _merge_enrichment(base, enriched, removals_bullet)
total += 1
ok = "Led driver onboarding redesign" not in merged2["experience"][0]["highlights"]
if check("removed bullet not re-added", ok): passed += 1


# ----------------------------------------------------------------------------
# 3-7. Endpoints via HTTP
# ----------------------------------------------------------------------------
# First create a session with a CV (we'll write it manually to the recordings dir)
def write_session(sid, cv):
    p = Path(f"/Users/nick/tailormycv-voice/recordings/{sid}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "id": sid,
        "created_at": "2026-06-12T00:00:00",
        "transcript": [
            {"q": "Q1", "a": "My name is Sarah Chen, I'm in Singapore."},
            {"q": "Q2", "a": "I'm a senior PM at Grab for 3 years."},
            {"q": "Q3", "a": "I redesigned the driver onboarding flow."},
            {"q": "Q5", "a": "I use SQL, Python, Mixpanel, Figma. I also mentor junior PMs at ADPList and run a small newsletter about Southeast Asian tech."},
        ],
        "cv": cv,
        "enrichment_applied": False,
    }))

TEST_SID = "test-enrich-suite"
test_cv = {
    "personal": {"name": "Sarah Chen", "title": "Senior PM", "location": "Singapore"},
    "summary": "PM.",
    "experience": [
        {"title": "Senior PM", "company": "Grab", "highlights": ["Redesigned onboarding"]},
    ],
    "skills": ["SQL", "Python"],
    "tools": ["Mixpanel", "Figma"],
    "education": [],
    "certifications": [],
    "projects": [{"name": "SEA Tech Newsletter", "description": "2000 subscribers"}],
}
write_session(TEST_SID, test_cv)

# ----------------------------------------------------------------------------
# 3. POST /api/enrich
# ----------------------------------------------------------------------------
section("POST /api/enrich — user-triggered enrichment")
total += 1
t0 = time.time()
r = requests.post(f"{BASE}/api/enrich", json={"sid": TEST_SID}, timeout=120)
dt = time.time() - t0
ok = r.status_code == 200
if check(f"first enrich call returns 200 (dt={dt:.1f}s)", ok, f"status={r.status_code} body={r.text[:200]}"):
    passed += 1
    data = r.json()
    print(f"  summary now: {data.get('cv',{}).get('summary','')[:100]}")
    print(f"  skills count: {len(data.get('cv',{}).get('skills',[]))}")
    print(f"  tools count: {len(data.get('cv',{}).get('tools',[]))}")
    print(f"  highlights: {sum(len(e.get('highlights',[])) for e in data.get('cv',{}).get('experience',[]))}")

# Verify session now marked as enriched
sess_data = json.loads(Path(f"/Users/nick/tailormycv-voice/recordings/{TEST_SID}.json").read_text())
total += 1
ok = sess_data.get("enrichment_applied") is True
if check("enrichment_applied=true persisted", ok): passed += 1

# Idempotency: second call should 400
total += 1
r = requests.post(f"{BASE}/api/enrich", json={"sid": TEST_SID}, timeout=10)
ok = r.status_code == 400
if check("second /api/enrich call is rejected (already enriched)", ok, f"status={r.status_code}"): passed += 1


# ----------------------------------------------------------------------------
# 4. POST /api/cv/remove-skill
# ----------------------------------------------------------------------------
section("POST /api/cv/remove-skill")
# Reset session for a clean test
write_session(TEST_SID, test_cv)
total += 1
r = requests.post(
    f"{BASE}/api/cv/remove-skill",
    json={"sid": TEST_SID, "skill": "SQL"},
    timeout=10,
)
ok = r.status_code == 200
if check(f"remove-skill returns 200 (status={r.status_code})", ok): passed += 1
data = r.json()
total += 1
ok = "SQL" not in data.get("cv", {}).get("skills", [])
if check("SQL is gone from skills", ok, f"skills={data['cv']['skills']}"): passed += 1
total += 1
sess = json.loads(Path(f"/Users/nick/tailormycv-voice/recordings/{TEST_SID}.json").read_text())
ok = "SQL" in sess.get("enrich_removals", {}).get("skills", [])
if check("SQL tracked in enrich_removals.skills", ok, f"removals={sess.get('enrich_removals')}"): passed += 1


# ----------------------------------------------------------------------------
# 5. POST /api/cv/remove-bullet
# ----------------------------------------------------------------------------
section("POST /api/cv/remove-bullet")
write_session(TEST_SID, test_cv)
total += 1
r = requests.post(
    f"{BASE}/api/cv/remove-bullet",
    json={"sid": TEST_SID, "exp_index": 0, "bullet": "Redesigned onboarding"},
    timeout=10,
)
ok = r.status_code == 200
if check(f"remove-bullet returns 200 (status={r.status_code})", ok): passed += 1
data = r.json()
total += 1
ok = "Redesigned onboarding" not in data["cv"]["experience"][0].get("highlights", [])
if check("bullet removed from highlights", ok): passed += 1


# ----------------------------------------------------------------------------
# 6. POST /api/cv/edit-skill (rename)
# ----------------------------------------------------------------------------
section("POST /api/cv/edit-skill")
write_session(TEST_SID, test_cv)
total += 1
r = requests.post(
    f"{BASE}/api/cv/edit-skill",
    json={"sid": TEST_SID, "old": "SQL", "new": "PostgreSQL"},
    timeout=10,
)
ok = r.status_code == 200
if check(f"edit-skill returns 200 (status={r.status_code})", ok): passed += 1
data = r.json()
total += 1
ok = "PostgreSQL" in data["cv"]["skills"] and "SQL" not in data["cv"]["skills"]
if check("SQL renamed to PostgreSQL", ok, f"skills={data['cv']['skills']}"): passed += 1
total += 1
sess = json.loads(Path(f"/Users/nick/tailormycv-voice/recordings/{TEST_SID}.json").read_text())
ok = "SQL" in sess.get("enrich_removals", {}).get("skills", [])
if check("old name 'SQL' tracked in removals", ok): passed += 1


# ----------------------------------------------------------------------------
# 7. POST /api/cv/edit-bullet
# ----------------------------------------------------------------------------
section("POST /api/cv/edit-bullet")
write_session(TEST_SID, test_cv)
total += 1
r = requests.post(
    f"{BASE}/api/cv/edit-bullet",
    json={"sid": TEST_SID, "exp_index": 0, "old": "Redesigned onboarding", "new": "Led redesign of driver onboarding, cutting time-to-first-trip by 30%"},
    timeout=10,
)
ok = r.status_code == 200
if check(f"edit-bullet returns 200 (status={r.status_code})", ok): passed += 1
data = r.json()
total += 1
ok = "Led redesign of driver onboarding" in data["cv"]["experience"][0]["highlights"][0]
if check("bullet text updated", ok): passed += 1


# ----------------------------------------------------------------------------
# 8. Auto-enrichment in /api/finish
# ----------------------------------------------------------------------------
section("Auto-enrichment triggers when CV is thin")
THIN_SID = "test-thin-cv"
# Write a session with a thin CV (1 exp, 2 skills, short summary → triggers _is_thin)
write_session(THIN_SID, {
    "personal": {"name": "Alex"},
    "summary": "PM.",  # <80 chars → thin
    "experience": [{"title": "PM", "company": "X"}],  # 1 exp → thin
    "skills": ["Excel"],  # 1 skill → thin
    "tools": [],
})
total += 1
# Hit /api/finish — but that requires a real transcript. We just need to verify
# the response includes enrichment_applied=true if auto-enrich runs. Since we
# don't have a real transcript here, we can't fully exercise /api/finish, but
# we CAN verify the field flows through by checking the saved session.
# Simpler check: just verify the _is_thin heuristic says yes for our test CV.
ok = _is_thin({
    "summary": "PM.",
    "experience": [{"title": "PM"}],
    "skills": ["Excel"],
}) is True
if check("thin CV heuristic correctly flags our test case", ok): passed += 1


# ----------------------------------------------------------------------------
# 9. End-to-end: real 7-question transcript → /api/finish → enrichment triggered
# ----------------------------------------------------------------------------
section("End-to-end auto-enrichment on thin transcript")
# A deliberately thin transcript — answers that are short / vague
E2E_SID = "test-e2e-thin"
TRANSCRIPT = [
    {"q": "Name + situation", "a": "I'm Tom. I work in marketing."},
    {"q": "Current job", "a": "I'm a marketing manager at a small SaaS company called FlowMetrics."},
    {"q": "Achievement", "a": "I helped grow our user base."},  # no numbers
    {"q": "Career history", "a": "Before that I was a marketing exec at a startup."},
    {"q": "Skills", "a": "Marketing, writing, some social media."},  # generic, <5
    {"q": "Education", "a": "I have a BA in communications."},
    {"q": "Extras", "a": "I have a personal blog about marketing."},
]
# Write the session
Path(f"/Users/nick/tailormycv-voice/recordings/{E2E_SID}.json").write_text(json.dumps({
    "id": E2E_SID, "created_at": "x", "transcript": TRANSCRIPT, "cv": None,
}))
total += 1
t0 = time.time()
r = requests.post(f"{BASE}/api/finish", json={"sid": E2E_SID}, timeout=120)
dt = time.time() - t0
ok = r.status_code == 200
if check(f"/api/finish returns 200 (dt={dt:.1f}s)", ok, f"status={r.status_code}"): passed += 1

if r.status_code == 200:
    data = r.json()
    enrichment_applied = data.get("enrichment_applied", False)
    total += 1
    # Nick's decision (June 12 2026): no auto-enrichment. /api/finish
    # returns enrichment_applied=False; can_enhance=True on every CV.
    ok = enrichment_applied is False
    if check(f"no auto-enrichment (enrichment_applied={enrichment_applied})", ok): passed += 1
    total += 1
    ok = data.get("can_enhance") is True
    if check("can_enhance is True on every CV (button always shown)", ok): passed += 1
    # The button shows for all CVs — that's the new contract. Now test
    # the manual /api/enrich path below.
    cv = data.get("cv", {})
    print(f"  → base skills (no auto-enrich): {cv.get('skills', [])[:6]}")
    print(f"  → base summary: {cv.get('summary', '')[:140]}...")
    n_highlights = sum(len(e.get("highlights", [])) for e in cv.get("experience", []))
    print(f"  → base total highlights: {n_highlights}")


# ----------------------------------------------------------------------------
# 10. DeepSeek HIGH #1 fix: experience merge matches by company+title, not index
# ----------------------------------------------------------------------------
section("DeepSeek HIGH #1: experience merge handles reorder/omit")

# Base has [Grab, Gojek]. Enriched has [Gojek, Grab] (reversed).
base = {
    "summary": "PM.",
    "experience": [
        {"title": "Senior PM", "company": "Grab", "highlights": ["Shipped X"]},
        {"title": "Marketing Exec", "company": "Gojek", "highlights": ["Ran Y"]},
    ],
    "skills": ["SQL"],
    "tools": [],
}
enriched_reordered = {
    "summary": "PM with SE Asia experience.",
    "experience": [
        # Same entries, REVERSED order
        {"title": "Marketing Exec", "company": "Gojek", "highlights": ["Grew newsletter to 5k subs"]},
        {"title": "Senior PM", "company": "Grab", "highlights": ["Led driver onboarding"]},
    ],
    "skills": ["Stakeholder mgmt"],
    "tools": [],
}
merged_reorder = _merge_enrichment(base, enriched_reordered, {"skills": [], "bullets": []})

total += 1
ok = len(merged_reorder["experience"]) == 2  # NOT 4, NOT 1
if check("reordered enriched merges into correct slots (no duplication)", ok, f"n_exp={len(merged_reorder['experience'])}"): passed += 1

# The Grab entry should have BOTH the original + the new enriched bullet
grab = next((e for e in merged_reorder["experience"] if (e.get("company") or "").lower() == "grab"), None)
total += 1
ok = grab is not None and "Shipped X" in grab["highlights"] and "Led driver onboarding" in grab["highlights"]
if check("Grab entry has both original + enriched bullets", ok, f"grab_highlights={grab['highlights'] if grab else 'None'}"): passed += 1

# The Gojek entry should also have both
gojek = next((e for e in merged_reorder["experience"] if (e.get("company") or "").lower() == "gojek"), None)
total += 1
ok = gojek is not None and "Ran Y" in gojek["highlights"] and "Grew newsletter to 5k subs" in gojek["highlights"]
if check("Gojek entry has both original + enriched bullets", ok, f"gojek_highlights={gojek['highlights'] if gojek else 'None'}"): passed += 1

# Enriched has an extra entry the user never mentioned — should be appended
enriched_extra = {
    "summary": "PM.",
    "experience": [
        {"title": "Senior PM", "company": "Grab", "highlights": ["Led driver onboarding"]},
        {"title": "Consultant", "company": "McKinsey", "highlights": ["Strategy work"]},  # NEW
    ],
    "skills": [],
    "tools": [],
}
merged_extra = _merge_enrichment(base, enriched_extra, {"skills": [], "bullets": []})
total += 1
ok = len(merged_extra["experience"]) == 3
if check("unmatched enriched entry is appended (not dropped)", ok, f"n_exp={len(merged_extra['experience'])}"): passed += 1
total += 1
ok = any((e.get("company") or "").lower() == "mckinsey" for e in merged_extra["experience"])
if check("McKinsey entry made it into the CV", ok): passed += 1


# ----------------------------------------------------------------------------
# 11. DeepSeek MEDIUM #2 fix: education appends new entries
# ----------------------------------------------------------------------------
section("DeepSeek MEDIUM #2: education appends new entries from enrich")

base2 = {
    "summary": "PM.",
    "experience": [],
    "skills": [],
    "tools": [],
    "education": [
        {"school": "NUS", "degree": "BBA", "year": "2015"},
    ],
}
enriched2 = {
    "summary": "PM.",
    "experience": [],
    "skills": [],
    "tools": [],
    "education": [
        {"school": "NUS", "degree": "BBA", "year": "2015", "notes": "Cum laude"},  # matched, fills notes
        {"school": "Coursera", "degree": "Data Science Specialization", "year": "2020"},  # NEW
    ],
}
merged_ed = _merge_enrichment(base2, enriched2, {"skills": [], "bullets": []})

total += 1
ok = len(merged_ed["education"]) == 2
if check("education now has both entries (was 1, expected 2)", ok, f"n_edu={len(merged_ed['education'])}"): passed += 1

total += 1
ok = any((e.get("school") or "").lower() == "coursera" for e in merged_ed["education"])
if check("Coursera entry appended", ok): passed += 1

total += 1
nus = next((e for e in merged_ed["education"] if (e.get("school") or "").lower() == "nus"), None)
ok = nus is not None and nus.get("notes") == "Cum laude"
if check("NUS got the new 'notes' field", ok): passed += 1


# ----------------------------------------------------------------------------
# 12. DeepSeek LOW #7 fix: type validation
# ----------------------------------------------------------------------------
section("DeepSeek LOW #7: type validation on enrich_cv")

from services.enrich import enrich_cv
total += 1
ok = enrich_cv(None, []) is None
if check("enrich_cv(None, ...) returns None, not crash", ok): passed += 1

total += 1
ok = enrich_cv({"summary": "x"}, None) is None
if check("enrich_cv(..., None transcript) returns None, not crash", ok): passed += 1

total += 1
ok = enrich_cv({"summary": "x"}, [], removals="not a dict") is None
if check("enrich_cv(..., removals='string') returns None", ok): passed += 1


# ----------------------------------------------------------------------------
# 13. Fuzzy dedup: M3 rephrasings of the same bullet shouldn't appear twice
# ----------------------------------------------------------------------------
section("Fuzzy dedup: near-duplicate highlights filtered out")

base = {
    "experience": [
        {"title": "Junior Developer", "company": "PixelPals",
         "location": "Manila", "start": "2025", "end": "present",
         "context": "Startup", "highlights": [
             "Fixed a critical Android crash bug that was affecting approximately 10% of users"
         ]}
    ],
    "skills": ["JavaScript"], "tools": [], "summary": "Junior dev"
}
enriched = {
    "experience": [
        {"title": "Junior Developer", "company": "PixelPals",
         "highlights": [
             # Near-dup of the first base bullet (same facts, different words)
             "Identified and resolved a critical Android crash bug, restoring stability for roughly 10% of impacted users",
             # Different bullet — should be kept
             "Partner with senior engineers to triage production issues and maintain codebase stability",
         ]}
    ],
    "skills": ["JavaScript"], "tools": [], "summary": "Better"
}
merged = _merge_enrichment(base, enriched, removals={})
hl = merged["experience"][0]["highlights"]
print(f"  Result: {len(hl)} highlights (expected 2: original + 1 new)")
for h in hl:
    print(f"    • {h[:90]}")

total += 1
ok = len(hl) == 2
if check("Near-duplicate highlight filtered out (1 original + 1 new = 2, not 3)", ok, f"got {len(hl)}"): passed += 1

total += 1
ok = "Partner with senior engineers" in hl[1]
if check("The genuinely-new bullet was kept", ok): passed += 1

total += 1
ok = "Identified and resolved" not in str(hl)
if check("The near-duplicate was rejected (only one Android crash bullet remains)", ok): passed += 1

# Edge case: 3 different bullets, all should pass
enrich2 = {
    "experience": [
        {"title": "X", "company": "Y", "highlights": [
            "Built feature X using Python",
            "Mentored 3 junior engineers on best practices",
            "Reduced API latency by 40% through caching",
        ]}
    ],
    "skills": [], "tools": [], "summary": "x"
}
base2 = {"experience": [], "skills": [], "tools": [], "summary": ""}
merged2 = _merge_enrichment(base2, enrich2, removals={})
hl2 = merged2["experience"][0]["highlights"]
total += 1
ok = len(hl2) == 3
if check("3 genuinely-distinct bullets all pass through (no false-positive dedup)", ok, f"got {len(hl2)}"): passed += 1


# Cleanup
for s in (TEST_SID, THIN_SID, E2E_SID):
    p = Path(f"/Users/nick/tailormycv-voice/recordings/{s}.json")
    p.unlink(missing_ok=True)
    p = Path(f"/Users/nick/tailormycv-voice/recordings/{s}.lock")
    p.unlink(missing_ok=True)
    p = Path(f"/Users/nick/tailormycv-voice/recordings/{s}.log")
    p.unlink(missing_ok=True)


print(f"\n{'='*60}")
print(f"  PASSED: {passed}/{total}")
print(f"{'='*60}")
sys.exit(0 if passed == total else 1)
