"""
Mentor — Text-to-Speech (TTS) Stage.

Synthesizes each complete sentence to a standalone valid MP3 buffer so the
browser AudioContext can decode and play each sentence seamlessly without
partial-frame codec failures.

Primary: Edge-TTS (`en-IN-NeerjaNeural` / `hi-IN-SwaraNeural`)
Fallback: gTTS (when edge-tts is not installed or offline)
"""
from __future__ import annotations
import asyncio
import io
import time

from config import get_settings
from models.schemas import Language
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()


def _get_voice(language: Language) -> str:
    return settings.tts_voice_hindi if language == Language.HI else settings.tts_voice_english


async def synthesize_to_bytes(text: str, language: Language) -> bytes:
    """
    Convert a single complete sentence into a valid MP3 byte buffer.
    """
    clean = (text or "").strip()
    if not clean:
        return b""

    t0 = time.monotonic()
    voice = _get_voice(language)

    # 1. Primary: Edge-TTS (natural Indian neural voices)
    try:
        import edge_tts  # type: ignore

        communicate = edge_tts.Communicate(clean, voice=voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        audio_bytes = buf.getvalue()
        if audio_bytes:
            log.info(
                "TTS Edge OK",
                extra={"voice": voice, "bytes": len(audio_bytes), "ms": round((time.monotonic() - t0) * 1000, 1)},
            )
            return audio_bytes
    except Exception as exc:
        log.info("Edge-TTS unavailable — using gTTS fallback", extra={"reason": str(exc)})

    # 2. Fallback: gTTS (already available in standard Python install)
    def _run_gtts() -> bytes:
        from gtts import gTTS  # type: ignore

        lang_code = "hi" if language == Language.HI else "en"
        tld = "com" if language == Language.HI else "co.in"
        tts = gTTS(text=clean, lang=lang_code, tld=tld, slow=False)
        out = io.BytesIO()
        tts.write_to_fp(out)
        return out.getvalue()

    try:
        audio_bytes = await asyncio.to_thread(_run_gtts)
        log.info(
            "TTS gTTS OK",
            extra={"bytes": len(audio_bytes), "ms": round((time.monotonic() - t0) * 1000, 1)},
        )
        return audio_bytes
    except Exception as exc:
        log.warning("TTS synthesis failed (text-only turn)", extra={"error": str(exc)})
        return b""
