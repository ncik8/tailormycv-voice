"""
stt.py — Speech-to-Text using faster-whisper (local, free, on Nick's 64GB Mac).
Falls back gracefully if whisper isn't installed.
"""
import os
import tempfile
import time
import logging
from typing import Optional

log = logging.getLogger(__name__)

_model = None
_model_loaded = False
_model_load_attempts = 0
_model_last_error = None


def _get_model():
    """Lazy-load the faster-whisper model on first use. Retries on failure."""
    global _model, _model_loaded, _model_load_attempts, _model_last_error
    if _model_loaded:
        return _model
    # If we previously failed, retry after 30s (transient errors recover)
    if _model_load_attempts > 0 and _model_last_error is not None:
        if time.time() - _model_last_error < 30:
            return None
        log.info("Retrying faster-whisper load after backoff...")
    try:
        from faster_whisper import WhisperModel
        # Whisper model: 'base' (140MB, fast, poor with kids/noise),
        # 'small' (466MB, much better — recommended for kids/accents),
        # 'medium' (1.5GB, very good, slower first load)
        # On a 64GB Mac, 'small' is the sweet spot — way better accuracy
        # than base with a one-time 466MB download.
        model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
        _model = WhisperModel(model_size, device="cpu", compute_type="int8")
        _model_loaded = True
        log.info(f"Whisper model '{model_size}' loaded")
        return _model
    except Exception as e:
        _model_load_attempts += 1
        _model_last_error = time.time()
        log.warning(f"faster-whisper load failed (attempt {_model_load_attempts}): {e}")
        return None


def transcribe(audio_path: str, language: str = "en") -> Optional[str]:
    """
    Transcribe an audio file to text. Returns None if STT unavailable.

    Args:
        audio_path: Path to audio file (webm, wav, mp3 — whatever MediaRecorder produces)
        language:   ISO 639-1 code, default 'en'

    Returns:
        Transcribed text, or None on failure.
    """
    model = _get_model()
    if model is None:
        return None
    try:
        # vad_filter can discard soft voices or audio with background noise.
        # Disabled by default; set WHISPER_VAD=1 to re-enable.
        vad = os.getenv("WHISPER_VAD", "0") == "1"
        segments, info = model.transcribe(
            audio_path,
            language=language,
            vad_filter=vad,
            beam_size=1,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text:
            log.info(f"Whisper OK: {len(text)} chars, lang={info.language}, prob={info.language_probability:.2f}")
        return text or None
    except Exception as e:
        log.error(f"Whisper transcription failed: {e}")
        return None


def transcribe_bytes(audio_bytes: bytes, suffix: str = ".webm", language: str = "en") -> Optional[str]:
    """
    Transcribe raw audio bytes (e.g. from MediaRecorder blob).
    Writes to a temp file, transcribes, cleans up.
    """
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        try:
            return transcribe(tmp_path, language=language)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    except Exception as e:
        log.error(f"transcribe_bytes failed: {e}")
        return None
