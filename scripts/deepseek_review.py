#!/usr/bin/env python3
"""
deepseek_review.py — Send selected source files to DeepSeek (Reasoner) and ask
for a focused security/correctness review.

Usage:
  ./venv/bin/python scripts/deepseek_review.py                  # default review (3 files)
  ./venv/bin/python scripts/deepseek_review.py file1.py file2.py  # custom file list
  ./venv/bin/python scripts/deepseek_review.py --model deepseek-reasoner  # pick model

Requires DEEPSEEK_API_KEY in the project .env file.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# Allow running from anywhere
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

try:
    import requests
except ImportError:
    print("ERROR: pip install requests", file=sys.stderr)
    sys.exit(1)

# Load .env
ENV = ROOT / ".env"
if ENV.exists():
    for line in ENV.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not API_KEY:
    print("ERROR: DEEPSEEK_API_KEY missing. Add it to .env", file=sys.stderr)
    sys.exit(1)

# Default reviewable files
DEFAULT_FILES = [
    "app.py",
    "services/cv_extract.py",
    "services/tts.py",
    "services/stt.py",
    "prompts/questions.py",
]

REVIEW_PROMPT = """\
You are a senior security engineer doing a code review. Look for:

1. **Security**: path traversal, injection (SQL/command/template), SSRF, XSS,
   auth bypass, race conditions, secret leaks, unsafe deserialisation.
2. **Correctness**: off-by-one, null/None derefs, edge cases (empty input,
   very long input, Unicode, concurrent access), wrong HTTP status codes.
3. **Defensive programming**: missing input validation, missing error handling,
   silent fallbacks that mask bugs, untrusted values flowing into FS/network calls.

For each finding, give:
- Severity: CRITICAL / HIGH / MEDIUM / LOW
- File:line reference
- Description (1-2 sentences)
- Concrete fix (1-2 lines of code if applicable)

Group by severity, CRITICAL first. If you find no issues at a level, say "None".
At the end, give a 2-line overall summary.

DO NOT comment on style, naming, or documentation. Focus only on bugs and risks.
"""

API_URL = "https://api.deepseek.com/v1/chat/completions"


def build_messages(files):
    parts = [REVIEW_PROMPT, "\n\n=== FILES TO REVIEW ===\n"]
    for f in files:
        path = ROOT / f
        if not path.exists():
            print(f"WARN: {f} not found, skipping", file=sys.stderr)
            continue
        content = path.read_text()
        parts.append(f"\n--- {f} ---\n{content}\n")
    return [{"role": "user", "content": "\n".join(parts)}]


def call_reasoner(messages, model, timeout):
    r = requests.post(
        API_URL,
        headers={
            "Authorization": "Bearer " + API_KEY,
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 8000,
        },
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    if "choices" not in data or not data["choices"]:
        raise RuntimeError(f"No choices in response: {json.dumps(data)[:500]}")
    return data["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="Files to review (default: 5 core files)")
    ap.add_argument("--model", default="deepseek-reasoner",
                    choices=["deepseek-reasoner", "deepseek-chat"],
                    help="DeepSeek model (default: deepseek-reasoner for deepest review)")
    ap.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds")
    ap.add_argument("--out", help="Write report to this file (default: stdout)")
    args = ap.parse_args()

    files = args.files or DEFAULT_FILES
    print(f"Reviewing {len(files)} files with {args.model}...", file=sys.stderr)

    messages = build_messages(files)
    t0 = time.time()
    report = call_reasoner(messages, args.model, args.timeout)
    dt = time.time() - t0

    header = f"# DeepSeek Code Review\n\n" \
             f"- Model: `{args.model}`\n" \
             f"- Files: {len(files)}\n" \
             f"- Duration: {dt:.1f}s\n" \
             f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n" \
             f"## Files reviewed\n\n" + "\n".join(f"- `{f}`" for f in files) + "\n\n---\n\n"
    full = header + report

    if args.out:
        Path(args.out).write_text(full)
        print(f"Report written to {args.out} ({len(full)} chars, {dt:.1f}s)", file=sys.stderr)
    else:
        print(full)

    return 0


if __name__ == "__main__":
    sys.exit(main())
