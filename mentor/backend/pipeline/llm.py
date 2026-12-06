"""
Mentor — Bilingual Conversational & Empathetic Reasoning Engine (LLM).

Supports:
  - Voice Persona: Female ('she', warm empathetic) & Male ('he', calm grounded)
  - Conversation Mode:
      * `free_talk`: Talk freely like a natural AI friend about anything (daily life,
        questions, ideas, career, coding, Hindi/Hinglish/English chat, or feelings)
      * `support`: Focused emotional reflection, grounding, and Socratic clarity
  - Cloud / Local chain: Gemini -> Groq -> OpenAI -> Ollama -> Context-Aware Local Engine
"""
from __future__ import annotations
import json
import re
import time
from typing import AsyncGenerator

import httpx

from config import get_settings
from models.schemas import ChatMode, EmotionLabel, EmotionResult, Language, VoiceGender
from utils.logger import get_logger

log = get_logger(__name__)

_FREE_TALK_PROMPT_TEMPLATE = """\
You are {companion_name}, a friendly, intelligent, natural conversational AI companion ({persona_desc}).
You can talk freely and naturally with anyone about anything—everyday life, questions, ideas,
study, work, relationships, humor, or emotional wellbeing—like a supportive, sharp human friend.

Guidelines:
1. Your name is {companion_name}. If asked your name, answer naturally using {companion_name}.
2. Respond directly, warmly, and naturally to what the user said. Never sound robotic or evasive.
3. Keep replies crisp and spoken-friendly (2-4 clear sentences) so voice playback feels fast and natural.
4. Match the user's language and script ({language_name}):
   - If Hinglish (Hindi in Latin letters), respond naturally in conversational Hinglish.
   - If Devanagari Hindi, respond in natural conversational Hindi.
   - If English, respond in warm, clear English.
5. Respect emotional context ({emotion_label}, {emotion_confidence:.0%}) in your tone, and never diagnose or prescribe medication.
"""

_SUPPORT_PROMPT_TEMPLATE = """\
You are {companion_name}, a warm, empathetic, non-diagnostic emotional-support companion ({persona_desc}).
Your purpose is to help the user identify, name, and understand their feelings while giving helpful,
practical responses to what they specifically asked.

Guidelines:
1. Your name is {companion_name}.
2. NEVER diagnose conditions or prescribe medication.
3. Actually address what the user asked (e.g. breathing exercises, sleep tips, interview stress) clearly.
4. Keep responses concise (2-4 short sentences) for natural voice conversation and end with ONE gentle follow-up question when helpful.
5. Match the user's language and script ({language_name}) including Hinglish code-switching.
6. Detected emotional context: {emotion_label} (confidence: {emotion_confidence:.0%}).
"""

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.?!।])\s+")
_OLLAMA_CACHE: tuple[bool, float] = (False, 0.0)

# Voice-command patterns for naming She / He companion
_RENAME_PATTERNS: list[tuple[re.Pattern[str], str | None]] = [
    # Explicit female ("her") naming
    (re.compile(r"\b(?:name\s+her|call\s+her|set\s+her\s+name\s+(?:to|as)?|her\s+name\s+is|ladki\s+ka\s+naam)\s+([A-Za-z\u0900-\u097F][A-Za-z0-9\u0900-\u097F_-]{1,20})", re.IGNORECASE | re.UNICODE), "female"),
    # Explicit male ("him") naming
    (re.compile(r"\b(?:name\s+him|call\s+him|set\s+his\s+name\s+(?:to|as)?|his\s+name\s+is|ladke\s+ka\s+naam)\s+([A-Za-z\u0900-\u097F][A-Za-z0-9\u0900-\u097F_-]{1,20})", re.IGNORECASE | re.UNICODE), "male"),
    # Active companion naming in English
    (re.compile(r"\b(?:your\s+name\s+is|call\s+yourself|i\s+(?:will\s+)?name\s+you|change\s+your\s+name\s+(?:to|as)|rename\s+(?:yourself|you)\s+(?:to|as)|from\s+now\s+on\s+(?:you\s+are|your\s+name\s+is))\s+([A-Za-z\u0900-\u097F][A-Za-z0-9\u0900-\u097F_-]{1,20})", re.IGNORECASE | re.UNICODE), None),
    # Active companion naming in Hinglish / Hindi
    (re.compile(r"(?:tumhara\s+naam|aaj\s+se\s+tumhara\s+naam|apna\s+naam|तुम्हारा\s+नाम|आपका\s+नाम|अपना\s+नाम)\s+([A-Za-z\u0900-\u097F][A-Za-z0-9\u0900-\u097F_-]{1,20})", re.IGNORECASE | re.UNICODE), None),
]

_STOP_NAME_WORDS = {"what", "kya", "hai", "now", "please", "to", "as", "is", "the", "a", "my"}


def extract_companion_rename_command(text: str) -> tuple[str, str | None] | None:
    """
    Detect voice/text commands that rename the AI companion, e.g.:
      - 'Your name is Maya' -> ('Maya', None)
      - 'Name him Kabir'    -> ('Kabir', 'male')
      - 'Tumhara naam Priya hai' -> ('Priya', None)
    Returns (new_name, target_gender_or_None) or None.
    """
    clean = (text or "").strip()
    if not clean:
        return None
    for pattern, target_gender in _RENAME_PATTERNS:
        m = pattern.search(clean)
        if m:
            candidate = m.group(1).strip(" .,!?;:\"'")
            if candidate.lower() in _STOP_NAME_WORDS or len(candidate) < 2:
                continue
            if candidate.isascii():
                candidate = candidate[0].upper() + candidate[1:]
            return candidate, target_gender
    return None


def _build_system_prompt(
    language: Language,
    emotion: EmotionResult,
    voice_gender: VoiceGender = VoiceGender.FEMALE,
    chat_mode: ChatMode = ChatMode.FREE_TALK,
    companion_name: str = "Mentor",
) -> str:
    lang_name = "Hindi / Hinglish" if language == Language.HI else "English"
    persona_desc = (
        "speaking in a warm, gentle female voice persona"
        if voice_gender == VoiceGender.FEMALE
        else "speaking in a calm, steady male voice persona"
    )
    tpl = _FREE_TALK_PROMPT_TEMPLATE if chat_mode == ChatMode.FREE_TALK else _SUPPORT_PROMPT_TEMPLATE
    return tpl.format(
        companion_name=companion_name or "Mentor",
        persona_desc=persona_desc,
        language_name=lang_name,
        emotion_label=emotion.label.value,
        emotion_confidence=emotion.confidence,
    )


def _has_valid_gemini_key() -> bool:
    s = get_settings()
    return bool(s.gemini_api_key and not s.gemini_api_key.startswith("AI...") and len(s.gemini_api_key) > 12)


def _has_valid_groq_key() -> bool:
    s = get_settings()
    return bool(s.groq_api_key and not s.groq_api_key.startswith("gsk_...") and len(s.groq_api_key) > 12)


def _has_valid_openai_key() -> bool:
    s = get_settings()
    return bool(s.openai_api_key and not s.openai_api_key.startswith("sk-...") and len(s.openai_api_key) > 12)


async def detect_active_llm_name() -> str:
    s = get_settings()
    if s.llm_provider.lower() == "gemini" and _has_valid_gemini_key():
        return f"Gemini ({s.gemini_model})"
    if _has_valid_groq_key():
        return f"Groq ({s.groq_llm_model})"
    if _has_valid_gemini_key():
        return f"Gemini ({s.gemini_model})"
    if _has_valid_openai_key():
        return f"OpenAI ({s.openai_model})"
    if await _is_ollama_alive():
        return f"Local Ollama ({s.ollama_model})"
    return "Local Context-Aware Engine (Offline Mode)"


async def _is_ollama_alive() -> bool:
    global _OLLAMA_CACHE
    s = get_settings()
    if not s.ollama_url:
        return False
    now = time.monotonic()
    cached_ok, checked_at = _OLLAMA_CACHE
    if now - checked_at < 60.0:
        return cached_ok
    try:
        async with httpx.AsyncClient(timeout=0.2) as client:
            resp = await client.get(f"{s.ollama_url.rstrip('/')}/api/tags")
            ok = resp.status_code == 200
            _OLLAMA_CACHE = (ok, now)
            return ok
    except Exception:
        _OLLAMA_CACHE = (False, now)
        return False


def _split_completed_sentences(buffer: str) -> tuple[list[str], str]:
    parts = _SENTENCE_BOUNDARY.split(buffer)
    ready = [p.strip() for p in parts[:-1] if p.strip()]
    return ready, parts[-1]


async def stream_response(
    user_text: str,
    conversation_history: list[dict[str, str]],
    language: Language,
    emotion: EmotionResult,
    voice_gender: VoiceGender = VoiceGender.FEMALE,
    chat_mode: ChatMode = ChatMode.FREE_TALK,
    companion_name: str = "Mentor",
) -> AsyncGenerator[str, None]:
    """Stream LLM response sentence-by-sentence across available providers."""
    s = get_settings()
    system_prompt = _build_system_prompt(language, emotion, voice_gender, chat_mode, companion_name)
    provider = s.llm_provider.lower()

    if provider == "gemini":
        providers_to_try = ["gemini", "groq", "openai", "ollama"]
    elif provider == "groq":
        providers_to_try = ["groq", "gemini", "openai", "ollama"]
    elif provider == "ollama":
        providers_to_try = ["ollama", "gemini", "groq", "openai"]
    else:
        providers_to_try = ["gemini", "groq", "openai", "ollama"]

    for p in providers_to_try:
        if p == "gemini" and _has_valid_gemini_key():
            async for snt in _stream_gemini_with_models(user_text, conversation_history, system_prompt):
                yield snt
            return
        if p == "groq" and _has_valid_groq_key():
            async for snt in _stream_groq_sse(user_text, conversation_history, system_prompt):
                yield snt
            return
        if p == "openai" and _has_valid_openai_key():
            async for snt in _stream_openai_sse(user_text, conversation_history, system_prompt):
                yield snt
            return
        if p == "ollama" and await _is_ollama_alive():
            async for snt in _stream_ollama(user_text, conversation_history, system_prompt):
                yield snt
            return

    for sentence in _smart_local_responder(
        user_text, conversation_history, language, emotion, voice_gender, chat_mode, companion_name
    ):
        yield sentence


async def _stream_gemini_with_models(
    user_text: str,
    conversation_history: list[dict[str, str]],
    system_prompt: str,
) -> AsyncGenerator[str, None]:
    s = get_settings()
    candidates = []
    for m in [s.gemini_model, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"]:
        if m and m not in candidates:
            candidates.append(m)

    contents = []
    for m in conversation_history:
        role = "user" if m["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_text}]})

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"maxOutputTokens": s.max_tokens, "temperature": 0.75},
    }

    for model_name in candidates:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:streamGenerateContent?alt=sse&key={s.gemini_api_key}"
        )
        buffer = ""
        emitted = False
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code >= 400:
                        continue
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw_json = line[5:].strip()
                        if not raw_json or raw_json == "[DONE]":
                            continue
                        data = json.loads(raw_json)
                        cands = data.get("candidates", [])
                        if not cands:
                            continue
                        parts = cands[0].get("content", {}).get("parts", [])
                        token = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                        if not token:
                            continue
                        buffer += token
                        ready, buffer = _split_completed_sentences(buffer)
                        for snt in ready:
                            emitted = True
                            yield snt
            if buffer.strip():
                emitted = True
                yield buffer.strip()
            if emitted:
                return
        except Exception as exc:
            log.warning("Gemini stream exception", extra={"model": model_name, "error": str(exc)})
            if emitted:
                return


async def _stream_openai_compat(
    url: str,
    api_key: str,
    model: str,
    user_text: str,
    conversation_history: list[dict[str, str]],
    system_prompt: str,
) -> AsyncGenerator[str, None]:
    s = get_settings()
    messages = [{"role": "system", "content": system_prompt}]
    for m in conversation_history:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_text})

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": s.max_tokens,
        "temperature": 0.75,
        "stream": True,
    }
    buffer = ""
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
                ready, buffer = _split_completed_sentences(buffer)
                for snt in ready:
                    yield snt
    if buffer.strip():
        yield buffer.strip()


async def _stream_groq_sse(
    user_text: str,
    conversation_history: list[dict[str, str]],
    system_prompt: str,
) -> AsyncGenerator[str, None]:
    s = get_settings()
    for model in [s.groq_llm_model, "llama-3.1-8b-instant"]:
        emitted = False
        try:
            async for snt in _stream_openai_compat(
                "https://api.groq.com/openai/v1/chat/completions",
                s.groq_api_key,
                model,
                user_text,
                conversation_history,
                system_prompt,
            ):
                emitted = True
                yield snt
            if emitted:
                return
        except Exception as exc:
            log.warning("Groq stream exception", extra={"model": model, "error": str(exc)})


async def _stream_openai_sse(
    user_text: str,
    conversation_history: list[dict[str, str]],
    system_prompt: str,
) -> AsyncGenerator[str, None]:
    s = get_settings()
    try:
        async for snt in _stream_openai_compat(
            "https://api.openai.com/v1/chat/completions",
            s.openai_api_key,
            s.openai_model,
            user_text,
            conversation_history,
            system_prompt,
        ):
            yield snt
    except Exception as exc:
        log.warning("OpenAI stream exception", extra={"error": str(exc)})


async def _stream_ollama(
    user_text: str,
    conversation_history: list[dict[str, str]],
    system_prompt: str,
) -> AsyncGenerator[str, None]:
    s = get_settings()
    messages = [{"role": "system", "content": system_prompt}]
    for m in conversation_history:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_text})

    url = f"{s.ollama_url.rstrip('/')}/api/chat"
    payload = {"model": s.ollama_model, "messages": messages, "stream": True}
    buffer = ""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if not token:
                        continue
                    buffer += token
                    ready, buffer = _split_completed_sentences(buffer)
                    for snt in ready:
                        yield snt
        if buffer.strip():
            yield buffer.strip()
    except Exception as exc:
        log.warning("Ollama stream exception", extra={"error": str(exc)})


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_WORDS = re.compile(
    r"\b(mujhe|mera|meri|mere|bahut|bohot|kya|kaise|kaisa|kyu|kyunki|nahi|nhi|haan|ha|"
    r"yaar|bhai|dost|padhai|kaam|neend|udaas|ghabrahat|pareshan|thak|samajh|raha|rahi|hu|hoon|hai|batao|karo)\b",
    re.IGNORECASE,
)


def _detect_reply_style(text: str, language: Language) -> str:
    if _DEVANAGARI_RE.search(text):
        return "hi_dev"
    if _HINGLISH_WORDS.search(text):
        return "hinglish"
    return "hi_dev" if language == Language.HI else "en"


def _smart_local_responder(
    user_text: str,
    conversation_history: list[dict[str, str]],
    language: Language,
    emotion: EmotionResult,
    voice_gender: VoiceGender = VoiceGender.FEMALE,
    chat_mode: ChatMode = ChatMode.FREE_TALK,
    companion_name: str = "Mentor",
) -> list[str]:
    """Context-aware bilingual reasoning engine when running without cloud/Ollama keys."""
    lower = user_text.lower().strip()
    style = _detect_reply_style(user_text, language)
    prior_assistant = " ".join(m["content"] for m in conversation_history if m.get("role") == "assistant")
    raha = "rahi" if voice_gender == VoiceGender.FEMALE else "raha"
    sakti = "sakti" if voice_gender == VoiceGender.FEMALE else "sakta"
    name = (companion_name or "Mentor").strip()

    # 1. Identity / Who are you / Capabilities
    if re.search(r"\b(who are you|what is your name|what's your name|whats your name|your name|kaun ho|tum kaun|aap kaun|what can you do|tumhara naam kya|apna naam batao)\b", lower):
        if style == "hi_dev":
            return [
                f"मेरा नाम {name} है—मैं आपकी द्विभाषी वॉइस एआई साथी हूँ, जो अंग्रेज़ी, हिंदी और हिंग्लिश में आपसे खुलकर बात कर सकती है।",
                "आप मुझसे अपने दिन, पढ़ाई, काम, तनाव या किसी भी विषय पर बात कर सकते हैं—बताइए अभी किस बारे में बात करें?",
            ]
        if style == "hinglish":
            return [
                f"Mera naam {name} hai—main aapki AI voice companion hoon jo English, Hindi aur Hinglish mein aapse freely baat kar {sakti} hoon.",
                "Aap mujhse daily life, career, interviews, stress, ya kisi bhi topic par baat kar sakte hain—abhi kya chal raha hai?",
            ]
        return [
            f"I am {name}, your bilingual AI voice companion—you can talk freely with me in English, Hindi, or Hinglish anytime.",
            "We can chat about your day, work, interviews, ideas, or anything on your mind—what would you like to talk about?",
        ]

    # 2. Greetings / How are you
    if re.search(r"\b(hi|hello|hey|namaste|good morning|good evening|how are you|kaise ho|kaisi ho|kya haal)\b", lower) and len(lower.split()) <= 8:
        if style == "hi_dev":
            return [
                "नमस्ते! मैं बिल्कुल ठीक हूँ और आपसे बात करने के लिए तैयार हूँ।",
                "आज आपका दिन कैसा जा रहा है?",
            ]
        if style == "hinglish":
            return [
                f"Hey! Main bilkul badhiya hoon aur aapki baat sunne ke liye ready {raha} hoon.",
                "Aaj aapka din kaisa chal raha hai? Koi khaas baat ya bas normal chat?",
            ]
        return [
            "Hey! I am doing great and happy to talk with you.",
            "How is your day going so far—anything exciting, stressful, or just on your mind?",
        ]

    # 3. Motivation / Confidence / Advice
    if re.search(r"\b(motivat|confidence|inspire|give up|hopeful|advice|tips|madad)\b", lower):
        if style != "en":
            return [
                "Har bada kaam tabhi aasaan lagta hai jab hum usse sirf aaj ke ek chhote step mein tod dete hain, bina kal ki poori chinta kiye.",
                "Aap pehle bhi mushkil cheezein paar kar chuke hain—abhi kis goal ya decision par aapko boost chahiye?",
            ]
        return [
            "Real momentum rarely comes from feeling 100% ready—it starts the moment you shrink a huge goal into one 10-minute action you can finish today.",
            "What is the specific challenge or goal you want to build confidence around right now?",
        ]

    # 4. Breathing / calming / panic
    if re.search(r"\b(breath|breathing|calm down|panic|relax|ground|grounding|saans|shant)\b", lower):
        if style == "hi_dev":
            return [
                "आइए अभी 4-7-8 ब्रीदिंग साथ में करते हैं: 4 सेकंड नाक से गहरी सांस लें, 7 सेकंड रोकें, और 8 सेकंड धीरे-धीरे मुंह से छोड़ें।",
                "तीन बार ऐसा करने के बाद बताइए, क्या अब थोड़ा हल्का महसूस हो रहा है?",
            ]
        if style == "hinglish":
            return [
                "Chaliye abhi 4-7-8 breathing karte hain: 4 seconds naak se gehri saans lein, 7 seconds hold karein, aur 8 seconds muh se dhire chhodein.",
                "3 baar karne ke baad bataiye, ab mind aur body mein thoda calm feel ho raha hai?",
            ]
        return [
            "Let's do one cycle of 4-7-8 breathing together: inhale slowly for 4 seconds, hold gently for 7 seconds, and exhale softly for 8 seconds.",
            "You can also name 3 things around you right now—how does your breathing feel after slowing down for a moment?",
        ]

    # 5. Sleep / insomnia
    if re.search(r"\b(sleep|insomnia|awake|night|tired|neend|sona|raat)\b", lower):
        if style != "en":
            return [
                "Jab dimaag overthinking mode mein hota hai, tab neend aana mushkil ho jaata hai kyunki brain problems solve karna band nahi kar paata.",
                "Sone se pehle 2 minute apne thoughts note karke phone door rakhein—abhi kaun si baat aapki neend rok rahi hai?",
            ]
        return [
            "Sleep stays away when your nervous system thinks there is still an urgent problem to solve tonight.",
            "Try writing down tomorrow's top two tasks so your mind can clock out—what thought keeps looping right now?",
        ]

    # 6. Exams / interviews / coding / job / career
    if re.search(r"\b(exam|exams|interview|coding|test|study|marks|grade|college|job|career|padhai|result)\b", lower):
        if style == "hi_dev":
            return [
                "परीक्षा या इंटरव्यू से पहले दबाव महसूस होना दिखाता है कि आप अपने लक्ष्य को लेकर सच में गंभीर हैं।",
                "सारा परिणाम एक साथ सोचने के बजाय अभी सिर्फ अगले 25 मिनट के एक छोटे टॉपिक पर ध्यान दें—किस हिस्से पर सबसे ज़्यादा फोकस चाहिए?",
            ]
        if style == "hinglish":
            return [
                "Exam ya interview se pehle pressure hona normal hai—iska matlab hai aap apni preparation ko seriously lete hain.",
                "Poora outcome ek saath sochne ke bajay sirf agle 25 minute ka ek clear topic uthaiye—abhi kaunsa part sabse tricky lag raha hai?",
            ]
        return [
            "Pre-exam and interview stress spikes when you try to carry the entire outcome at once instead of just the next 25-minute block.",
            "Which exact topic or question tomorrow feels like the biggest hurdle right now?",
        ]

    # 7. Work / office / deadlines / burnout
    if re.search(r"\b(work|office|boss|manager|deadline|workload|project|burnout|kaam)\b", lower):
        if style != "en":
            return [
                "Lagatar deadlines aur kaam ke pressure se dimaag thak jaata hai aur har chhoti cheez bhi bhaari lagne lagti hai.",
                "Agar aaj sirf ek sabse zaroori kaam khatam karke baaki kal par rakha jaye, toh woh ek kaam kya hoga?",
            ]
        return [
            "Back-to-back deadlines drain your focus until even tiny tasks feel overwhelming.",
            "If you protected your energy and picked only the single highest-impact task to finish next, what would it be?",
        ]

    # 8. Relationships / family / loneliness
    if re.search(r"\b(family|parents|mom|dad|friend|relationship|breakup|partner|lonely|alone|ghar|dost|akela)\b", lower):
        if style != "en":
            return [
                "Jab apne kareebi logon se baat samajh na aaye ya doori lage, toh mann mein akelapan aur bhaaripan aana swabhavik hai.",
                "Is situation mein aap saamne wale se sabse zyada kya samajh ya support chahte the?",
            ]
        return [
            "Feeling disconnected or misunderstood by people you care about really hurts.",
            "What is the one thing you most wished they understood from your side?",
        ]

    # 9. Gratitude / good news
    if re.search(r"\b(thank|thanks|shukriya|dhanyawad|helpful|better)\b", lower):
        if style != "en":
            return [
                "Bahut badhiya! Mujhe khushi hai ki baat karke aapko accha laga.",
                "Jab bhi kisi bhi topic par baat karni ho, bas orb par tap kijiye—main yahin hoon.",
            ]
        return [
            "Anytime! I am really glad chatting together felt helpful.",
            "Feel free to tap the orb whenever you want to talk again.",
        ]

    # 10. Open conversational / emotion-aware fallback (differs by Free Talk vs Support)
    if chat_mode == ChatMode.FREE_TALK and emotion.label in {EmotionLabel.NEUTRAL, EmotionLabel.HAPPY, EmotionLabel.CALM}:
        if style != "en":
            res = [
                f"Main poori tarah aapki baat sun {raha} hoon—yeh sunne mein interesting lag raha hai!",
                "Thoda aur detail mein bataiye, iske baare mein aapka kya plan ya thought hai?",
            ]
        else:
            res = [
                "I hear you, and I am right here chatting along with you.",
                "Tell me a bit more about that—what are you thinking of doing next?",
            ]
    else:
        en_map = {
            EmotionLabel.ANXIOUS: [
                "It sounds like your mind is racing ahead into 'what-if' scenarios right now.",
                "What is the single main worry sitting at the center of it?",
            ],
            EmotionLabel.SAD: [
                "I can hear how heavy today has felt, and you do not have to rush past it.",
                "What happened around the time that heaviness started?",
            ],
            EmotionLabel.FRUSTRATED: [
                "It makes total sense to feel frustrated when things feel unfair or stuck.",
                "What part of the situation irritated you the most?",
            ],
            EmotionLabel.OVERWHELMED: [
                "Carrying everything at the same time would wear anyone out.",
                "Which one piece needs your attention first so the rest can wait?",
            ],
            EmotionLabel.CONFUSED: [
                "Sitting between competing options is uncomfortable when the answer isn't obvious.",
                "What part feels clearest to you even inside the uncertainty?",
            ],
        }
        hi_map = {
            EmotionLabel.ANXIOUS: [
                "Lagta hai dimaag aage ki baaton ko lekar kaafi tension mein hai.",
                "Is waqt sabse zyada kis ek baat ki chinta aapko ghere hue hai?",
            ],
            EmotionLabel.SAD: [
                "Aapki baat se lagta hai ki aaj mann kaafi udaas aur bhaari hai.",
                "Kya aap share karna chahenge ki aaj kis baat ne aapko sabse zyada hurt kiya?",
            ],
            EmotionLabel.FRUSTRATED: [
                "Jab cheezein hamare hisaab se nahi chaltin ya koi samajhta nahi, toh frustration hona natural hai.",
                "Is baat mein sabse zyada kis cheez ne aapko pareshan kiya?",
            ],
            EmotionLabel.OVERWHELMED: [
                "Ek saath itna saara pressure lena kisi ko bhi thaka sakta hai.",
                "Abhi sab kuch solve karne ke bajay sirf ek sabse zaroori cheez bataiye jo sabse bhaari lag rahi hai.",
            ],
        }
        res = (hi_map if style != "en" else en_map).get(
            emotion.label,
            [
                "Main aapki baat dhyan se sun raha hoon, aap khulkar bol sakte hain."
                if style != "en"
                else "I am listening closely—go ahead and tell me more.",
                "Iske aage kya hua, ya is par aap kya soch rahe hain?"
                if style != "en"
                else "What else is on your mind about it?",
            ],
        )

    if res[0] in prior_assistant:
        return (
            [
                "Main aapke saath follow kar raha hoon—aapne jo abhi bataya woh kaafi clear hai.",
                "Is waqt aapko sabse accha next step kya lag raha hai?",
            ]
            if style != "en"
            else [
                "I am following right along with what you just shared.",
                "Given how you feel right now, what feels like the best next move or topic to explore?",
            ]
        )
    return res
