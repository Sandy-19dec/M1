"""
Mentor — Speech-to-Text (STT) Stage.

Providers:
  1. Groq Whisper (`whisper-large-v3-turbo`) via async HTTP API (~200-300 ms)
  2. Local `faster-whisper` CPU fallback (when installed)
  3. `SpeechRecognition` Google fallback for WAV when Groq key is unset (dev convenience)

Also normalizes Hindi/English/Hinglish transcriptions consistently.
"""
from __future__ import annotations
import asyncio
import io
import os
import re
import tempfile
import time
import unicodedata

import httpx

from config import get_settings
from models.schemas import STTResult
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()

_GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def _detect_audio_format(audio_bytes: bytes) -> tuple[str, str]:
    """Inspect magic bytes so Whisper receives the exact filename & MIME type."""
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return "audio.wav", "audio/wav"
    if len(audio_bytes) >= 4 and audio_bytes[:4] == b"OggS":
        return "audio.ogg", "audio/ogg"
    if len(audio_bytes) >= 3 and (audio_bytes[:3] == b"ID3" or audio_bytes[:2] == b"\xff\xfb"):
        return "audio.mp3", "audio/mpeg"
    if len(audio_bytes) >= 4 and audio_bytes[:4] == b"fLaC":
        return "audio.flac", "audio/flac"
    return "audio.webm", "audio/webm"


def normalize_transcript(text: str) -> str:
    """Normalize Unicode (NFC) and clean extraneous STT spacing for Hinglish/EN/HI."""
    normalized = unicodedata.normalize("NFC", text or "")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


async def transcribe(audio_bytes: bytes, language_hint: str = "en") -> STTResult:
    """
    Transcribe raw audio bytes (WAV, WebM, OGG, MP3) into normalized text.
    """
    if not audio_bytes or len(audio_bytes) < 64:
        return STTResult(text="", language_detected=language_hint, duration_ms=0.0, provider="empty")

    provider = settings.stt_provider.lower()
    if provider == "groq" and settings.groq_api_key and not settings.groq_api_key.startswith("gsk_..."):
        res = await _transcribe_groq_http(audio_bytes, language_hint)
        if res.text:
            return res

    # Fallback 1: faster-whisper (local CPU)
    try:
        return await _transcribe_faster_whisper(audio_bytes, language_hint)
    except Exception:
        pass

    # Fallback 2: SpeechRecognition on WAV bytes (no API key needed)
    return await _transcribe_sr_fallback(audio_bytes, language_hint)


async def _transcribe_groq_http(audio_bytes: bytes, language_hint: str) -> STTResult:
    """Call Groq Whisper API directly over async httpx (no SDK version lock-in)."""
    t0 = time.monotonic()
    filename, mime_type = _detect_audio_format(audio_bytes)

    # For Hinglish code-switching, omit strict language lock when user chooses Hindi
    # or pass prompt guidance so Whisper keeps natural Devanagari/Latin phrasing.
    prompt_hint = (
        "Conversation may naturally mix English and Hindi (Hinglish)."
        if language_hint == "hi"
        else "Empathetic English or Hinglish speech."
    )
    data: dict[str, str] = {
        "model": settings.groq_stt_model,
        "response_format": "verbose_json",
        "prompt": prompt_hint,
    }
    if language_hint == "en":
        data["language"] = "en"

    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                _GROQ_TRANSCRIPTION_URL,
                headers=headers,
                data=data,
                files={"file": (filename, audio_bytes, mime_type)},
            )
            resp.raise_for_status()
            payload = resp.json()

        duration_ms = (time.monotonic() - t0) * 1000
        text = normalize_transcript(payload.get("text", ""))
        detected = payload.get("language", language_hint) or language_hint
        log.info("STT-Groq OK", extra={"duration_ms": round(duration_ms, 1), "lang": detected})
        return STTResult(
            text=text,
            language_detected=detected,
            duration_ms=round(duration_ms, 2),
            provider="groq",
        )
    except Exception as exc:
        log.error("STT-Groq failed", extra={"error": str(exc)})
        return STTResult(text="", language_detected=language_hint, duration_ms=0.0, provider="groq_error")


async def _transcribe_faster_whisper(audio_bytes: bytes, language_hint: str) -> STTResult:
    """Local Faster-Whisper CPU inference inside a worker thread."""
    t0 = time.monotonic()
    filename, _ = _detect_audio_format(audio_bytes)
    suffix = "." + filename.split(".")[-1]

    def _run() -> str:
        from faster_whisper import WhisperModel  # type: ignore

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            model = WhisperModel(settings.local_whisper_model, device="cpu", compute_type="int8")
            segments, _ = model.transcribe(tmp_path, language=language_hint)
            return " ".join(seg.text for seg in segments)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    text = normalize_transcript(await asyncio.to_thread(_run))
    duration_ms = (time.monotonic() - t0) * 1000
    log.info("STT-FasterWhisper OK", extra={"duration_ms": round(duration_ms, 1)})
    return STTResult(
        text=text,
        language_detected=language_hint,
        duration_ms=round(duration_ms, 2),
        provider="faster_whisper",
    )


async def _transcribe_sr_fallback(audio_bytes: bytes, language_hint: str) -> STTResult:
    """Best-effort WAV fallback via SpeechRecognition when neither Groq nor faster-whisper is active."""
    t0 = time.monotonic()
    filename, _ = _detect_audio_format(audio_bytes)
    if not filename.endswith(".wav"):
        return STTResult(text="", language_detected=language_hint, duration_ms=0.0, provider="none")

    def _run() -> str:
        import speech_recognition as sr  # type: ignore

        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio = recognizer.record(source)
        lang_code = "hi-IN" if language_hint == "hi" else "en-IN"
        return recognizer.recognize_google(audio, language=lang_code)

    try:
        text = normalize_transcript(await asyncio.to_thread(_run))
        duration_ms = (time.monotonic() - t0) * 1000
        return STTResult(
            text=text,
            language_detected=language_hint,
            duration_ms=round(duration_ms, 2),
            provider="speech_recognition",
        )
    except Exception:
        return STTResult(text="", language_detected=language_hint, duration_ms=0.0, provider="none")
