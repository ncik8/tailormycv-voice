# Voice CV Builder — Question Flow
# 7 questions, ~5 min total. Designed for the "I don't have a CV" segment.
# Source: synthesis of CV best practices — quantified outcomes, action verbs,
# ATS-friendly structure, conversational onboarding patterns.

import json

QUESTION_FLOW = [
    {
        "id": "intro",
        "section": "Personal",
        "question": "Let's start simple — what's your full name, where are you based, and what's your current situation? For example, are you working, looking for a new role, studying, or taking a break?",
        "hint": "Tell me your name, where you are, and your situation — as much as feels right.",
        "followups": [
            "What's the city or country?",
            "Got it — and your situation right now?",
        ],
        "extract_to": ["personal.name", "personal.location", "personal.status"],
        "skip_if": None,
    },
    {
        "id": "current_job",
        "section": "Experience (current)",
        "question": "Tell me about your current or most recent job. What's the job title, who do you work for, and how long have you been there?",
        "hint": "Tell me what you're doing right now, what you have to say about it, what it actually entails day-to-day — and what your duties are.",
        "followups": [
            "How long roughly? Months, years?",
            "What kind of company — startup, big tech, agency, something else?",
        ],
        "extract_to": ["experience[0].title", "experience[0].company", "experience[0].duration", "experience[0].context"],
        "skip_if": "no_job_yet",
    },
    {
        "id": "achievement",
        "section": "Experience (current) — quantified",
        "question": "Now the important bit — what's something you did in that job that you're really proud of? Don't be modest. Give me numbers, results, anything measurable. For example: I increased sales by 40 percent, or I shipped a feature used by 50,000 people, or I trained a team of five.",
        "hint": "Numbers, scale, before/after — anything that shows the impact. Two or three examples is even better.",
        "followups": [
            "Any numbers? How much did it grow, by when, for how many people?",
            "What was the impact on the team or the business?",
        ],
        "extract_to": ["experience[0].highlights[]", "experience[0].metrics"],
        "skip_if": "no_job_yet",
    },
    {
        "id": "career_history",
        "section": "Experience (past)",
        "question": "Before that, what were you doing? Walk me backwards through your career — just a line or two per role. If you're early in your career, mention any internships, freelance work, or big projects.",
        "hint": "Tell me what you did, what you had to say about it, and what it actually involved.",
        "followups": [
            "What about before that?",
            "Any internships, freelance, or side work worth mentioning?",
        ],
        "extract_to": ["experience[1+].title", "experience[1+].company", "experience[1+].duration", "experience[1+].highlights[]"],
        "skip_if": None,
    },
    {
        "id": "skills",
        "section": "Skills",
        "question": "What tools, technologies, or skills should a future employer know you have? Mention anything — software, programming languages, design tools, or even soft skills like running meetings, writing, or mentoring. There's no wrong answer here.",
        "hint": "Tools, technologies, and also the soft stuff — what makes you good at your job, what you enjoy, what you're known for.",
        "followups": [
            "Anything else? Don't hold back — this is the part recruiters actually scan for.",
            "Any tools you use day to day?",
        ],
        "extract_to": ["skills[]", "tools[]"],
        "skip_if": None,
    },
    {
        "id": "education",
        "section": "Education + Training",
        "question": "Tell me about your education — degrees, schools, years. And any courses, certifications, bootcamps, or training that's worth a mention?",
        "hint": "Degrees, schools, years. And any courses or certs you've done since — even online ones count.",
        "followups": [
            "Any professional certifications? AWS, Google, PMP, anything like that?",
            "When did you finish — or are you still studying?",
        ],
        "extract_to": ["education[]", "certifications[]"],
        "skip_if": None,
    },
    {
        "id": "extras",
        "section": "Extras",
        "question": "Last one — what else should a future employer know about you? Side projects, GitHub, volunteer work, languages you speak, hobbies that show who you are?",
        "hint": "Projects, hobbies, languages, links — anything that makes you, you.",
        "followups": [
            "Anything else worth a mention?",
            "Any links — portfolio, GitHub, LinkedIn, personal site?",
        ],
        "extract_to": ["projects[]", "languages[]", "interests[]", "personal.links"],
        "skip_if": None,
    },
]


EXTRACTION_PROMPT = """You are a CV parser. You will be given a conversation transcript where a user answered 7 questions verbally to build their CV. Extract the structured CV data.

Return ONLY valid JSON matching this schema (no markdown, no explanation, no code fences — just the raw JSON object):

{{
  "personal": {{
    "name": "<full name>",
    "location": "<city, country or 'Remote'>",
    "status": "<employed | looking | studying | break | other>",
    "title": "<best inferred professional title, e.g. 'Senior Software Engineer'>",
    "email": "<if mentioned>",
    "phone": "<if mentioned>",
    "linkedin": "<if mentioned>",
    "github": "<if mentioned>",
    "website": "<if mentioned>"
  }},
  "summary": "<2-3 sentence professional summary in first person, achievements-focused. Use action verbs, not 'passionate about'.>",
  "experience": [
    {{
      "title": "<job name>",
      "company": "<company name>",
      "location": "<if mentioned>",
      "start": "<YYYY-MM or YYYY or 'present'>",
      "end": "<YYYY-MM or YYYY or 'present'>",
      "context": "<1 line: company type, size, industry>",
      "highlights": ["<quantified achievement 1>", "<quantified achievement 2>"]
    }}
  ],
  "skills": ["<skill 1>", "<skill 2>"],
  "tools": ["<tool 1>", "<tool 2>"],
  "education": [
    {{
      "degree": "<degree name>",
      "school": "<school name>",
      "year": "<graduation year or 'present'>"
    }}
  ],
  "certifications": ["<cert 1>"],
  "projects": [
    {{"name": "<project name>", "description": "<1 line>"}}
  ],
  "languages": ["<language>: <level, e.g. 'English: native'>"],
  "interests": ["<interest 1>"]
}}

Rules:
- Use null for missing fields, never invent
- If a section was skipped or user said "none", use empty array [] or null
- Summary MUST be written in first person and highlight 1-2 strongest achievements
- Highlights must be quantified where possible (numbers, %, scale)
- Order experience reverse-chronological (most recent first)
- If dates are vague (e.g. "since 2020"), use YYYY format
- Transcript uses 'Q:' for question, 'A:' for answer. Q1=intro, Q2=current_job, Q3=achievement, Q4=career_history, Q5=skills, Q6=education, Q7=extras

TRANSCRIPT:
{transcript}
"""


GREETING = "Hi there. My goal is to help you make a really good CV. So with each question I ask, can you give as much detail as possible? There's no problem with whatever you say. Just keep recording — I'm listening, and I'll produce a really good CV from your answers. Are you ready?"

CLOSING = "That's it — I've got all your information. Give me a few seconds to make your CV. Once it's done, you can edit any details that don't look right. One important thing: these days, most recruiters expect a CV tailored to each specific job. Save yours to RezMyCV when you're done, then use the tailoring function to match it to any job description in minutes."

CTA_AFTER_PREVIEW = "Nice work — your CV is ready. Review the details above and edit anything that doesn't sound like you. You can save it to RezMyCV (free) and use it to tailor to specific jobs, or just download the PDF for now."

# UX names (kept here so the prompt file is the single source of truth)
APP_NICKNAME = "talk"  # route name, breadcrumb, titles
APP_TITLE = "Building your CV by voice"


# === Follow-up question (post-Q7) ===
# The user said: "should be a question about 'if you are in an interview right
# now and the interviewer asked tell me about yourself and what makes you right
# for this job. what would you say?'" — that's the new Q8 below.
# M3 picks this (or one of the gap-fixers) if its analysis of the 7 fixed
# answers says a follow-up would improve the CV.

FOLLOWUP_SELF_PITCH = {
    "id": "self_pitch",
    "section": "Self-pitch (interview-style)",
    "question": "Last one — and this is the fun bit. Imagine you're in an interview right now, and the interviewer just said: \"Tell me about yourself, and what makes you right for this position.\" What would you say?",
    "hint": "Pretend the interview is happening now. Thirty to sixty seconds, first person. What you've done, and what you're after. Don't overthink it — just talk.",
    "why": "We're missing the punchy 3-line summary that makes a CV stand out. The 'tell me about yourself' answer is exactly that.",
    "extract_to": ["summary", "personal.value_prop"],
}

FOLLOWUP_CLARIFY_CURRENT = {
    "id": "clarify_current",
    "section": "Clarify current role",
    "question": "Quick one — can you say more about what you do day to day? Title and company are good, but what does the actual work look like?",
    "hint": "Walk me through a typical day or week. What do you actually deliver?",
    "why": "Your current role could use more detail — recruiters scan for responsibilities, not just titles.",
    "extract_to": ["experience[0].responsibilities", "experience[0].context"],
}

FOLLOWUP_MORE_METRICS = {
    "id": "more_metrics",
    "section": "Quantified achievements",
    "question": "Numbers are the strongest part of a CV. Can you give me one or two more results with numbers? Think percentages, dollars, users, time saved — anything measurable.",
    "hint": "Pick one or two wins. Even small numbers help: five reports, three launches, twenty percent faster.",
    "why": "We don't have enough quantified outcomes yet. Recruiters scan for numbers first.",
    "extract_to": ["experience[*].highlights[]", "experience[*].metrics"],
}

FOLLOWUP_SPECIFIC_SKILLS = {
    "id": "specific_skills",
    "section": "Specific tools & skills",
    "question": "What specific tools, software, or technologies do you use day to day? Even the boring ones — Excel, Slack, Jira, anything.",
    "hint": "Software, languages, frameworks, platforms. Even a laundry list is fine.",
    "why": "The skills section was too generic. ATS systems and recruiters both look for specific tool names.",
    "extract_to": ["skills[]", "tools[]"],
}

FOLLOWUP_EDUCATION = {
    "id": "education_catchup",
    "section": "Education quick",
    "question": "Did you miss education, or is it just a short answer? Degrees, schools, years — even one line helps.",
    "hint": "School, degree, year. Or 'still studying at X'.",
    "why": "Education section is empty or unclear.",
    "extract_to": ["education[]"],
}

# M3 picks AT MOST ONE of these.
FOLLOWUP_LIBRARY = [
    FOLLOWUP_SELF_PITCH,
    FOLLOWUP_CLARIFY_CURRENT,
    FOLLOWUP_MORE_METRICS,
    FOLLOWUP_SPECIFIC_SKILLS,
    FOLLOWUP_EDUCATION,
]

# Map id -> question dict for fast lookup
FOLLOWUP_BY_ID = {f["id"]: f for f in FOLLOWUP_LIBRARY}


# Prompt for picking the follow-up. Returns the id of one of FOLLOWUP_LIBRARY,
# or empty string if no follow-up is needed.
FOLLOWUP_SELECTION_PROMPT = """You are reviewing a CV-builder transcript to decide if a follow-up question is needed.

The user answered 7 fixed questions. You extracted a draft CV from those answers. Now decide if a single follow-up would meaningfully improve the CV.

The 7 fixed questions were:
  Q1: intro (name, location, status)
  Q2: current_job (title, company, duration)
  Q3: achievement (quantified outcome)
  Q4: career_history (previous roles)
  Q5: skills (tools, technologies, soft skills)
  Q6: education (degrees, certs)
  Q7: extras (projects, languages, links)

Return ONLY valid JSON (no markdown, no prose, no code fences):

{{{{
  "needs_followup": true | false,
  "followup_id": "<one of: {followup_ids} | empty string if needs_followup is false>",
  "reasoning": "<one sentence explaining the decision>"
}}}}

Rules:
- If the draft CV is solid enough to ship, set needs_followup = false and followup_id = ""
- Only set needs_followup = true if a single follow-up would clearly improve the CV
- Pick self_pitch if the summary is missing, weak, or just restates the job title (this is the most common pick)
- Pick clarify_current if the current job has no responsibilities or context
- Pick more_metrics if there are 0-1 quantified outcomes across ALL roles
- Pick specific_skills if skills are generic phrases like "problem solving" with no tools
- Pick education_catchup if education is empty
- Do not invent gaps. If the user already gave a strong answer, skip.

DRAFT CV:
{cv}

ORIGINAL TRANSCRIPT:
{transcript}
"""


def get_followup_selection_prompt(cv: dict = None, transcript: list = None) -> str:
    """
    Build the follow-up selection prompt with the current followup IDs, CV, and
    transcript filled in.

    Uses .replace() for all three sentinels (not .format()) so JSON braces in
    the prompt stay literal. See ENRICH_PROMPT for the same pattern.
    """
    ids = ", ".join(f['id'] for f in FOLLOWUP_LIBRARY)
    p = FOLLOWUP_SELECTION_PROMPT
    p = p.replace("{followup_ids}", ids)
    p = p.replace("{cv}", json.dumps(cv or {}, indent=2, default=str))
    p = p.replace("{transcript}", _transcript_to_text(transcript or []))
    return p


def _transcript_to_text(transcript: list) -> str:
    """Render the transcript as readable Q/A text for prompts."""
    lines = []
    for t in transcript:
        q = t.get("q", "").strip()
        a = t.get("a", "").strip()
        if q and a:
            lines.append(f"Q: {q}\nA: {a}")
        elif a:
            lines.append(f"Q: ?\nA: {a}")
    return "\n\n".join(lines)


# === Enrichment prompt (post-extraction second pass) ===
# Nick's exact ask: "some people can't extract information from what they do.
# They don't know what is important details."
#
# This prompt takes the user's structured CV + raw transcript and asks M3 to
# INFER the value the user didn't know to put on their CV. Not invention —
# extraction of implied skill from casual mentions.
#
# Three sentinels (__CV__, __TRANSCRIPT__, __REMOVALS__) are placeholders
# that get replaced via .replace() in enrich.py. This avoids the .format()
# KeyError trap that hits every time we put a JSON schema in a prompt.

ENRICH_PROMPT = """You are a senior CV coach reviewing a first-draft CV from a candidate who built it by talking for 5 minutes. Your job: surface the value the candidate didn't know to mention.

The user said: "some people can't extract information from what they do. They don't know what is important details." That's who you're coaching. Be generous but honest — extract from WHAT THEY SAID, never invent.

YOUR JOB:
1. EXTRACT IMPLIED SKILLS from casual mentions.
   - "I run a small newsletter" → content strategy, audience development, email marketing, basic HTML/email tooling, growth metrics
   - "I mentor junior people" → leadership, coaching, knowledge transfer, communication
   - "I organized a team offsite" → project management, logistics, budgeting, vendor management
   - "I handle client calls" → stakeholder management, customer success, communication
   - "I write our internal docs" → technical writing, knowledge management

2. ADD TRANSFERABLE BULLETS to experience entries where the user said something but didn't quantify or frame it.
   - "I redesigned our onboarding" → "Redesigned user onboarding flow, improving time-to-first-value for new users"
   - "I worked with sales" → "Partnered with sales team on customer feedback loops"
   - But NEVER add numbers they didn't say. "40% improvement" is invented; "improved the metric" is inferred.

3. TIGHTEN THE SUMMARY into 2-3 punchy sentences in first person. Lead with strongest signal. No "passionate about".

4. SURFACE TOOLS buried in their answers.
   - "I track things in spreadsheets" → "Excel / Google Sheets" goes in tools (NOT in skills — tools = specific software)

5. ADD MISSING METADATA that's recoverable from context.
   - If they said "I'm a senior PM at Grab for 3 years" and start is missing → infer "3 years ago" as start.
   - But mark it as inferred vs stated — only infer when context is unambiguous.

DO NOT:
- Invent jobs they never had
- Claim specific numbers they didn't give
- Add skills that have ZERO signal in the transcript
- Force things in — the user can remove anything you add

CRITICAL — REMOVALS:
The user has already removed the following items from a previous version of this CV. DO NOT re-add them or near-duplicates:
__REMOVALS__

The user removed these because they don't apply or they disagree. Respect that.

DRAFT CV (what the system extracted from their words):
__CV__

ORIGINAL TRANSCRIPT (their actual words):
__TRANSCRIPT__

Return ONLY valid JSON matching this exact schema (no markdown, no explanation, no code fences — just the raw JSON object):

{{
  "summary": "<improved 2-3 sentence summary, first person, sharp>",
  "skills": ["<skill 1>", "<skill 2>"],
  "tools": ["<tool 1>", "<tool 2>"],
  "experience": [
    {{
      "title": "<existing or inferred>",
      "company": "<existing or inferred>",
      "context": "<1 line company/scale context, infer if missing>",
      "highlights": ["<new bullet>", "<new bullet>"]
    }}
  ],
  "education": [{{"degree": "<>", "school": "<>", "year": "<>"}}],
  "certifications": ["<cert 1>"],
  "languages": ["<language>: <level>"]
}}

Rules:
- All output fields are ENHANCEMENTS ONLY. If you have nothing to add to a section, return an empty array or empty string.
- Skills and tools must be UNIQUE. Do not repeat what the draft already has.
- Highlights must be NEW bullets only (not duplicates of existing ones in the draft).
- The summary MUST replace the draft summary if yours is sharper.
- Respect the REMOVALS list absolutely — do not re-add or paraphrase removed items.
- Use action verbs: led, shipped, redesigned, partnered, owned, drove, built, launched, grew, scaled, mentored.
- Keep bullets to one line each. Recruiter-friendly language, not corporate jargon.

Return the JSON now:
"""
