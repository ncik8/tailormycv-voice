"""
warmup_audio.py — Pre-generate TTS for all interview questions + greeting.

Run once when:
  - First deploying the app to a new environment
  - The question text in prompts/questions.py changes
  - You switch to a new TTS voice

Files are cached in static/audio/ by sha256 of (model + voice + text).
The backend already returns the cached path instantly on repeat calls —
this script just makes sure the FIRST user also gets instant audio.

Usage:
    ./venv/bin/python scripts/warmup_audio.py
"""
import os
import sys

# Make project root importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from prompts.questions import QUESTION_FLOW, GREETING
from services.tts import synthesize, AUDIO_CACHE_DIR

ITEMS = [("greeting", GREETING)] + [(q["id"], q["question"]) for q in QUESTION_FLOW]


def main():
    api_key = os.getenv("MINIMAX_API_KEY")
    if not api_key or len(api_key) < 20:
        print("⚠  No real MiniMax TTS key in .env (MINIMAX_API_KEY).")
        print("   Backend TTS will return null and the browser falls back to Web Speech API.")
        print("   Run this script again after setting a real TTS secret key in .env.")
        print("   Expected: 51+ char string starting with 'eyJ' (JWT-style).")
        print("   NOT: 13-char 'sk-cp-...' (that's the coding-plan key for chat only).")
        print()
        return 1

    print(f"Cache dir: {AUDIO_CACHE_DIR}")
    print(f"Warming up {len(ITEMS)} audio files...")
    print()

    for idx, (qid, text) in enumerate(ITEMS):
        # Truncate to fit in log
        preview = text[:60] + ("..." if len(text) > 60 else "")
        print(f"  [{idx + 1}/{len(ITEMS)}] {qid:18s}  {preview}")
        path = synthesize(text, force=False)
        if path and path.exists():
            size_kb = path.stat().st_size / 1024
            print(f"               ✓ {path.name}  ({size_kb:.1f} KB)")
        else:
            print(f"               ✗ failed (check API key + TTS URL)")

    print()
    print(f"Done. {len(ITEMS)} files in {AUDIO_CACHE_DIR}")
    print("Subsequent /api/question/<n> and /api/greeting calls will serve these instantly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
