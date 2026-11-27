"""
Mentor — Empathetic Reasoning Engine (LLM).

Streams responses token-by-token from:
  1. Gemini 2.5 Flash (async SSE over httpx or google-generativeai)
  2. Groq Llama-3.3-70b-versatile (async SSE over httpx)
  3. Bilingual Reflective Fallback (when API keys are unconfigured — local dev/testing)

Buffers tokens until sentence boundaries (. ? ! ।) and yields complete
sentences immediately so TTS synthesis begins after the very first sentence.
"""
from __future__ import annotations
import json
import re
from typing import AsyncGenerator

import httpx

from config import get_settings
from models.schemas import EmotionLabel, EmotionResult, Language
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()

_SYSTEM_PROMPT_TEMPLATE = """\
You are Mentor, a warm, non-diagnostic emotional-support companion.
Your purpose is to help the user identify, name, and understand their feelings
through empathetic validation and open-ended reflective questions.

Strict rules:
1. NEVER diagnose conditions, prescribe treatments, or offer medical/psychiatric advice.
2. NEVER lecture or tell the user what decisions to make.
3. Ask ONE gentle, open-ended reflective question per response.
4. Keep responses concise (2-3 short sentences maximum) for natural voice conversation.
5. Match the user's language ({language_name}); if they speak Hinglish (Hindi+English mix), respond naturally in warm Hinglish.
6. Detected emotional context: {emotion_label} (confidence: {emotion_confidence:.0%}).
   Let this guide your warmth and pacing without mechanically stating the label back.
"""

# Splits on sentence-ending punctuation (. ? ! and Devanagari purna viram ।) followed by whitespace
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.?!।])\s+")


def _build_system_prompt(language: Language, emotion: EmotionResult) -> str:
    lang_name = "Hindi / Hinglish" if language == Language.HI else "English"
    return _SYSTEM_PROMPT_TEMPLATE.format(
        language_name=lang_name,
        emotion_label=emotion.label.value,
        emotion_confidence=emotion.confidence,
    )


def _has_valid_gemini_key() -> bool:
    return bool(settings.gemini_api_key and not settings.gemini_api_key.startswith("AI..."))


def _has_valid_groq_key() -> bool:
    return bool(settings.groq_api_key and not settings.groq_api_key.startswith("gsk_..."))


async def stream_response(
    user_text: str,
    conversation_history: list[dict[str, str]],
    language: Language,
    emotion: EmotionResult,
) -> AsyncGenerator[str, None]:
    """
    Stream LLM response sentence-by-sentence for low-latency TTS pipelining.
    """
    system_prompt = _build_system_prompt(language, emotion)
    provider = settings.llm_provider.lower()

    if provider == "gemini" and _has_valid_gemini_key():
        async for sentence in _stream_gemini_sse(user_text, conversation_history, system_prompt, language, emotion):
            yield sentence
        return

    if _has_valid_groq_key():
        async for sentence in _stream_groq_sse(user_text, conversation_history, system_prompt, language, emotion):
            yield sentence
        return

    if _has_valid_gemini_key():
        async for sentence in _stream_gemini_sse(user_text, conversation_history, system_prompt, language, emotion):
            yield sentence
        return

    # Local offline / unconfigured API key reflective fallback
    for sentence in _reflective_fallback(user_text, language, emotion):
        yield sentence


async def _stream_gemini_sse(
    user_text: str,
    conversation_history: list[dict[str, str]],
    system_prompt: str,
    language: Language,
    emotion: EmotionResult,
) -> AsyncGenerator[str, None]:
    """Stream tokens directly from Gemini REST SSE endpoint."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:streamGenerateContent?alt=sse&key={settings.gemini_api_key}"
    )

    contents = []
    for m in conversation_history:
        role = "user" if m["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_text}]})

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": settings.max_tokens,
            "temperature": 0.75,
        },
    }

    buffer = ""
    emitted_any = False
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            async with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_json = line[5:].strip()
                    if not raw_json or raw_json == "[DONE]":
                        continue
                    data = json.loads(raw_json)
                    candidates = data.get("candidates", [])
                    if not candidates:
                        continue
                    parts = candidates[0].get("content", {}).get("parts", [])
                    token = "".join(p.get("text", "") for p in parts)
                    if not token:
                        continue
                    buffer += token
                    sentences = _SENTENCE_BOUNDARY.split(buffer)
                    for sentence in sentences[:-1]:
                        s = sentence.strip()
                        if s:
                            emitted_any = True
                            yield s
                    buffer = sentences[-1]
    except Exception as exc:
        log.error("Gemini SSE error", extra={"error": str(exc)})
        if not emitted_any:
            for s in _reflective_fallback(user_text, language, emotion):
                yield s
        return

    if buffer.strip():
        yield buffer.strip()


async def _stream_groq_sse(
    user_text: str,
    conversation_history: list[dict[str, str]],
    system_prompt: str,
    language: Language,
    emotion: EmotionResult,
) -> AsyncGenerator[str, None]:
    """Stream tokens from Groq OpenAI-compatible Chat Completions SSE."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    messages = [{"role": "system", "content": system_prompt}]
    for m in conversation_history:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_text})

    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    payload = {
        "model": settings.groq_llm_model,
        "messages": messages,
        "max_tokens": settings.max_tokens,
        "temperature": 0.75,
        "stream": True,
    }

    buffer = ""
    emitted_any = False
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_json = line[5:].strip()
                    if not raw_json or raw_json == "[DONE]":
                        continue
                    data = json.loads(raw_json)
                    delta = data.get("choices", [{}])[0].get("delta", {})
                    token = delta.get("content") or ""
                    if not token:
                        continue
                    buffer += token
                    sentences = _SENTENCE_BOUNDARY.split(buffer)
                    for sentence in sentences[:-1]:
                        s = sentence.strip()
                        if s:
                            emitted_any = True
                            yield s
                    buffer = sentences[-1]
    except Exception as exc:
        log.error("Groq SSE error", extra={"error": str(exc)})
        if not emitted_any:
            for s in _reflective_fallback(user_text, language, emotion):
                yield s
        return

    if buffer.strip():
        yield buffer.strip()


def _reflective_fallback(
    user_text: str,
    language: Language,
    emotion: EmotionResult,
) -> list[str]:
    """
    Local non-API reflective fallback so the voice loop stays functional
    during offline testing before API keys are configured.
    """
    if language == Language.HI:
        hi_map = {
            EmotionLabel.ANXIOUS: [
                "आपकी बात सुनकर लगता है कि इस वक्त मन में काफी बेचैनी और चिंता चल रही है।",
                "इस समय सबसे ज़्यादा किस बात का डर या दबाव आपको परेशान कर रहा है?",
            ],
            EmotionLabel.SAD: [
                "यह सुनकर महसूस होता है कि आज आपका मन काफी भारी है।",
                "क्या कोई खास पल या बात है जिसकी वजह से यह उदासी इतनी गहरी लग रही है?",
            ],
            EmotionLabel.FRUSTRATED: [
                "ऐसा लगता है कि हाल की परिस्थितियों से आपको काफी झुंझलाहट और गुस्सा महसूस हो रहा है।",
                "इस पूरी स्थिति में सबसे ज़्यादा किस चीज़ ने आपको आहत किया है?",
            ],
            EmotionLabel.OVERWHELMED: [
                "एक साथ इतनी सारी ज़िम्मेदारियाँ संभालना वाकई बहुत थका देने वाला हो सकता है।",
                "अगर आप इस बोझ में से सिर्फ एक बात चुनें, तो अभी सबसे भारी क्या लग रहा है?",
            ],
            EmotionLabel.CONFUSED: [
                "जब कई विचार एक साथ चलते हैं, तो मन का उलझना बिल्कुल स्वाभाविक है।",
                "इस उलझन के बीच कौन सी एक बात है जिस पर आप सबसे पहले स्पष्टता चाहते हैं?",
            ],
            EmotionLabel.HAPPY: [
                "यह सुनकर अच्छा लगा कि आज आपके मन में सकारात्मकता और हल्कापन है।",
                "इस खुशी या सुकून को खास बनाने में आज किस बात का सबसे बड़ा हिस्सा रहा?",
            ],
            EmotionLabel.CALM: [
                "यह जानकर अच्छा लगा कि आप अभी थोड़ा शांत और स्थिर महसूस कर रहे हैं।",
                "इस शांति को बनाए रखने में आज किस चीज़ ने आपकी मदद की?",
            ],
        }
        return hi_map.get(
            emotion.label,
            [
                "मैं आपकी बात ध्यान से सुन रहा हूँ और आप यहाँ खुलकर बोल सकते हैं।",
                "अभी आपके मन में सबसे पहले कौन सा अहसास आ रहा है?",
            ],
        )

    en_map = {
        EmotionLabel.ANXIOUS: [
            "It sounds like there is a lot of nervous energy sitting with you right now.",
            "Which part of what is ahead feels heaviest on your mind at this moment?",
        ],
        EmotionLabel.SAD: [
            "I hear how heavy and draining things have felt for you lately.",
            "When did you first notice that sadness starting to settle in?",
        ],
        EmotionLabel.FRUSTRATED: [
            "It makes sense that you feel worn down when things keep pushing against you like that.",
            "What part of this situation feels most unfair or exhausting to you right now?",
        ],
        EmotionLabel.OVERWHELMED: [
            "Carrying all of that pressure at the same time is genuinely exhausting.",
            "If you set everything else down for a moment, which piece needs your attention first?",
        ],
        EmotionLabel.CONFUSED: [
            "Feeling pulled in different directions makes it really hard to find your footing.",
            "What feels like the biggest question sitting underneath all of that uncertainty?",
        ],
        EmotionLabel.HAPPY: [
            "It is wonderful to hear a sense of brightness and relief in what you shared.",
            "What about today brought out that feeling most strongly for you?",
        ],
        EmotionLabel.CALM: [
            "It sounds like you have found a steadier breath right now.",
            "What helped you arrive at this calmer space today?",
        ],
    }
    return en_map.get(
        emotion.label,
        [
            "I am right here listening with you, and there is no rush.",
            "As you hear yourself say that out loud, what feeling stands out most clearly?",
        ],
    )
