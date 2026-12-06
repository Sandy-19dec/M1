"""
Mentor — Text-to-Speech (TTS) Stage (Female 'She' & Male 'He' Voices).

Primary: Edge-TTS neural voices:
  - Female (She): en-IN-NeerjaNeural (EN), hi-IN-SwaraNeural (HI)
  - Male   (He):  en-IN-PrabhatNeural (EN), hi-IN-MadhurNeural (HI)
Fallback: gTTS (or browser SpeechSynthesis with gender preference when offline)
"""
from __future__ import annotations
import asyncio
import io
import time

from config import get_settings
from models.schemas import Language, VoiceGender
from utils.logger import get_logger

log = get_logger(__name__)


def get_voice_name(language: Language, voice_gender: VoiceGender = VoiceGender.FEMALE) -> str:
    s = get_settings()
    if voice_gender == VoiceGender.MALE:
        return s.tts_voice_hindi_male if language == Language.HI else s.tts_voice_english_male
    return s.tts_voice_hindi if language == Language.HI else s.tts_voice_english


async def synthesize_to_bytes(
    text: str,
    language: Language,
    voice_gender: VoiceGender = VoiceGender.FEMALE,
) -> bytes:
    """Convert a single complete sentence into a valid MP3 byte buffer."""
    clean = (text or "").strip()
    if not clean:
        return b""

    t0 = time.monotonic()
    voice = get_voice_name(language, voice_gender)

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
    except Exception:
        pass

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
        log.info("TTS gTTS OK", extra={"bytes": len(audio_bytes), "ms": round((time.monotonic() - t0) * 1000, 1)})
        return audio_bytes
    except Exception as exc:
        log.warning("TTS offline fallback (browser speechSynthesis)", extra={"error": str(exc)})
        return b""
