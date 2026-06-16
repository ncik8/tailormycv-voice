"""
tts.py — Text-to-Speech via MiniMax (M3 plan, speech-01-turbo model).
Uses Henry's voice (English_Trustworth_Man) from the main instance.
"""
import os
import hashlib
import logging
import requests
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

AUDIO_CACHE_DIR = Path(__file__).parent.parent / "static" / "audio"
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Per hermes tts_tool.py:
#   DEFAULT_MINIMAX_BASE_URL = "https://api.minimax.io/v1/t2a_v2"
#   DEFAULT_MINIMAX_MODEL     = "speech-02-hd"
# Endpoint returns JSON with hex-encoded audio in result.data.audio.
# Coding-plan keys (sk-cp-...) work here when scoped by GroupId.
TTS_MODEL = "speech-02-hd"
VOICE_ID = "English_WiseScholar"  # Nick picked this one — formal/British-leaning
TTS_URL = os.getenv("MINIMAX_TTS_URL", "https://api.minimax.io/v1/t2a_v2")


def _api_key() -> Optional[str]:
    """Get the MiniMax API key. Prefers MINIMAX_TTS_KEY, falls back to MINIMAX_API_KEY."""
    return os.getenv("MINIMAX_TTS_KEY") or os.getenv("MINIMAX_API_KEY")


def _cache_path(text: str) -> Path:
    """Hash the text to get a stable cache filename."""
    h = hashlib.sha256(f"{TTS_MODEL}:{VOICE_ID}:{text}".encode()).hexdigest()[:16]
    return AUDIO_CACHE_DIR / f"{h}.mp3"


def synthesize(text: str, force: bool = False) -> Optional[Path]:
    """
    Synthesize text to speech, return path to MP3 file.
    Cached by text content — repeated questions return instantly.
    Returns None on failure.
    """
    if not text or not text.strip():
        return None

    cache = _cache_path(text)
    if cache.exists() and not force:
        return cache

    api_key = _api_key()
    if not api_key:
        log.warning("No MiniMax API key — TTS disabled")
        return None

    # MiniMax TTS API per memory: ~10s per call max at 32000 sample rate.
    # 7 questions × ~30 chars each = 210 chars total. Each call < 2s audio.
    if len(text) > 600:
        log.warning(f"Text too long for TTS ({len(text)} chars), truncating")
        text = text[:600]

    # The t2a_v2 endpoint takes the same JSON shape but is the actual TTS path
    # (vs /v1/text_to_speech which returns 404). Audio comes back as HEX.
    payload = {
        "model": TTS_MODEL,
        "text": text,
        "voice_setting": {
            "voice_id": VOICE_ID,
            "speed": 1.0,
            "vol": 1.0,
            "pitch": 0,
            "emotion": "neutral",
        },
        "audio_setting": {
            "sample_rate": 32000,
            "bitrate": 128000,
            "format": "mp3",
            "channel": 1,
        },
    }

    # MiniMax scopes TTS by GroupId query param (when present on the account).
    # Pull from env if set.
    url = TTS_URL
    group_id = os.getenv("MINIMAX_GROUP_ID", "").strip()
    if group_id and "GroupId=" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}GroupId={group_id}"

    try:
        r = requests.post(
            url,
            headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()

        # Response shape (MiniMax): { "data": { "audio": "<hex string>" } }
        if "data" not in data or "audio" not in data["data"]:
            log.error(f"TTS response missing audio: {data}")
            return None

        audio_bytes = bytes.fromhex(data["data"]["audio"])
        cache.write_bytes(audio_bytes)
        log.info(f"TTS cached: {cache.name} ({len(audio_bytes)} bytes)")
        return cache
    except Exception as e:
        log.error(f"TTS request failed: {e}")
        return None
