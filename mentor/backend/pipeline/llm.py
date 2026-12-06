"""
Mentor — Empathetic Reasoning Engine (LLM).

Provider priority (auto-falls back cleanly if any model fails):
  1. Configured cloud LLM (Gemini 2.5 Flash / 2.0 Flash, Groq Llama 3.3, OpenAI)
  2. Local Ollama (auto-detected on http://localhost:11434 if running)
  3. Context-Aware Bilingual Reasoning Fallback (parses topic, intent, script,
     and conversation history so Mentor gives directly relevant answers & coping
     guidance even completely offline with zero API keys).
"""
from __future__ import annotations
import json
import re
import time
from typing import AsyncGenerator

import httpx

from config import get_settings
from models.schemas import EmotionLabel, EmotionResult, Language
from utils.logger import get_logger

log = get_logger(__name__)

_SYSTEM_PROMPT_TEMPLATE = """\
You are Mentor, a warm, empathetic, non-diagnostic emotional-support companion.
Your purpose is to genuinely understand what the user just said, answer their
questions directly and helpfully, and gently guide them toward emotional clarity.

Strict rules:
1. NEVER diagnose psychiatric disorders, prescribe medication, or claim clinical authority.
2. Actually respond to what the user specifically asked or shared (e.g., if they ask for
   a breathing exercise, sleep tips, interview calming strategies, or advice on overthinking,
   give a clear, practical, compassionate answer right away).
3. Keep responses concise (2-4 clear sentences) so voice playback sounds natural and fast.
4. End with ONE thoughtful, tailored follow-up question when appropriate (unless they just said thanks/bye).
5. Match the user's language and script ({language_name}):
   - If the user writes/speaks Hinglish (Hindi in Latin letters), reply naturally in warm Hinglish.
   - If Devanagari Hindi, reply in natural conversational Hindi.
   - If English, reply in warm clear English.
6. Detected emotional context: {emotion_label} (confidence: {emotion_confidence:.0%}).
"""

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.?!।])\s+")


def _build_system_prompt(language: Language, emotion: EmotionResult) -> str:
    lang_name = "Hindi / Hinglish" if language == Language.HI else "English"
    return _SYSTEM_PROMPT_TEMPLATE.format(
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
    """Return human-readable name of the currently active reasoning brain."""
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


_OLLAMA_CACHE: tuple[bool, float] = (False, 0.0)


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
) -> AsyncGenerator[str, None]:
    """Stream LLM response sentence-by-sentence across available providers."""
    s = get_settings()
    system_prompt = _build_system_prompt(language, emotion)
    provider = s.llm_provider.lower()

    providers_to_try: list[str] = []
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

    # Guaranteed smart local fallback when offline / no API key configured
    for sentence in _smart_local_responder(user_text, conversation_history, language, emotion):
        yield sentence


async def _stream_gemini_with_models(
    user_text: str,
    conversation_history: list[dict[str, str]],
    system_prompt: str,
) -> AsyncGenerator[str, None]:
    """Try configured Gemini model and auto-fallback to stable Flash variants on HTTP error."""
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
        "generationConfig": {
            "maxOutputTokens": s.max_tokens,
            "temperature": 0.7,
        },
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
                        log.warning("Gemini model failed", extra={"model": model_name, "status": resp.status_code})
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
                        # Filter out internal thought traces (Gemini 2.5 thinking models)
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
        "temperature": 0.7,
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


# ---------------------------------------------------------------------------
# Smart Context-Aware Bilingual Fallback (Offline / Zero-Key Mode)
# ---------------------------------------------------------------------------
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_WORDS = re.compile(
    r"\b(mujhe|mera|meri|mere|bahut|bohot|kya|kaise|kaisa|kyu|kyunki|nahi|nhi|haan|ha|"
    r"yaar|bhai|dost|padhai|kaam|neend|udaas|ghabrahat|pareshan|thak|samajh|raha|rahi|hu|hoon|hai)\b",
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
) -> list[str]:
    """
    Context-aware bilingual reasoning fallback when no cloud/Ollama LLM is active.
    Inspects user topic, actionable intent, language style, and prior assistant turns.
    """
    lower = user_text.lower()
    style = _detect_reply_style(user_text, language)
    prior_assistant = " ".join(m["content"] for m in conversation_history if m.get("role") == "assistant")

    # 1. Greetings & check-ins
    if re.search(r"\b(hi|hello|hey|namaste|good morning|good evening|how are you|kaise ho)\b", lower) and len(lower.split()) <= 8:
        if style == "hi_dev":
            return [
                "नमस्ते! मैं बिल्कुल ठीक हूँ और आपकी बात सुनने के लिए यहाँ हूँ।",
                "आज आपका मन कैसा महसूस कर रहा है, और आप किस बारे में बात करना चाहेंगे?",
            ]
        if style == "hinglish":
            return [
                "Hey! Main bilkul yahin hoon aur aapki baat sunne ke liye ready hoon.",
                "Aaj aap kaisa feel kar rahe hain, aur kis cheez ke baare mein baat karna chahenge?",
            ]
        return [
            "Hi! I am right here with you and glad you checked in.",
            "How is your mind feeling right now, and what is on top of your thoughts today?",
        ]

    # 2. Breathing / panic / instant calm down request
    if re.search(r"\b(breath|breathing|calm down|panic|relax|ground|grounding|saans|shant)\b", lower):
        if style == "hi_dev":
            return [
                "आइए अभी 4-7-8 ब्रीदिंग एक साथ करते हैं: 4 सेकंड नाक से गहरी सांस लें, 7 सेकंड रोकें, और 8 सेकंड धीरे-धीरे मुंह से छोड़ें।",
                "तीन बार ऐसा करने के बाद बताइए, क्या आपके कंधों और सीने में थोड़ा हल्कापन लग रहा है?",
            ]
        if style == "hinglish":
            return [
                "Chaliye abhi 4-7-8 breathing karte hain: 4 seconds naak se gehri saans lein, 7 seconds hold karein, aur 8 seconds muh se dhire chhodein.",
                "Yeh 3 baar repeat karne ke baad bataiye, ab body mein thoda halka lag raha hai?",
            ]
        return [
            "Let's do one quick cycle of 4-7-8 breathing together: inhale slowly through your nose for 4 seconds, hold for 7 seconds, and exhale gently for 8 seconds.",
            "If your thoughts are still racing, name 3 things you can see and 2 things you can touch right now—how does your chest feel after one slow breath?",
        ]

    # 3. Sleep / insomnia
    if re.search(r"\b(sleep|insomnia|awake|night|tired|neend|sona|raat)\b", lower):
        if style != "en":
            return [
                "Jab dimaag overthinking mode mein hota hai, tab neend aana mushkil ho jaata hai kyunki brain problem-solving band nahi kar paata.",
                "Aaj raat sone se pehle ek paper par apni sabse badi chinta likhkar alag rakh dein—abhi kaun si ek baat aapki neend rok rahi hai?",
            ]
        return [
            "When your nervous system stays on alert, sleep gets pushed away because your mind keeps trying to solve tomorrow tonight.",
            "Try writing down the one unfinished thought on paper so your brain knows it can pause until morning—what thought keeps looping right now?",
        ]

    # 4. Exams / interviews / coding / study / career
    if re.search(r"\b(exam|exams|interview|coding|test|study|marks|grade|college|job|career|padhai|result)\b", lower):
        if style == "hi_dev":
            return [
                "परीक्षा या इंटरव्यू से पहले दबाव महसूस होना दिखाता है कि आप अपने लक्ष्य को लेकर सच में गंभीर हैं।",
                "पूरी तैयारी एक साथ सोचने के बजाय अभी सिर्फ अगले एक छोटे कदम पर ध्यान दें—सबसे ज़्यादा डर किस हिस्से को लेकर लग रहा है?",
            ]
        if style == "hinglish":
            return [
                "Exam ya interview ka stress aana normal hai kyunki aap apne result ko seriously lete hain, lekin sara syllabus ya outcome ek saath mat dekhiye.",
                "Abhi sirf agle 25 minute ka ek chhota step decide karein—is waqt sabse zyada tension kis topic ya sawal ko lekar ho rahi hai?",
            ]
        return [
            "Pre-exam and interview nerves usually spike when you try to carry the entire outcome at once instead of just the next concrete step.",
            "Break it down to the single next 20-minute block—which specific topic or moment tomorrow feels most intimidating right now?",
        ]

    # 5. Work / office / deadlines / burnout
    if re.search(r"\b(work|office|boss|manager|deadline|workload|project|burnout|kaam)\b", lower):
        if style != "en":
            return [
                "Lagatar deadlines aur kaam ke pressure mein rehne se dimaag thak jaata hai aur har chhoti baat bhi bhaari lagne lagti hai.",
                "Agar aaj ke saare kaamon mein se sirf ek zaroori kaam chuna jaye aur baaki kal par rakhein, toh woh ek kaam kya hoga?",
            ]
        return [
            "Constant workload and tight deadlines drain your mental battery until even small tasks feel like mountains.",
            "If you gave yourself permission to protect just one boundary or tackle only the single highest-priority task today, what would that be?",
        ]

    # 6. Relationships / family / loneliness
    if re.search(r"\b(family|parents|mom|dad|friend|relationship|breakup|partner|lonely|alone|ghar|dost|akela)\b", lower):
        if style != "en":
            return [
                "Jab apne kareebi logon se baat samajh na aaye ya doori mehsoos ho, toh andar bahut akelapan aur dard lag sakta hai.",
                "Is rishte ya baat mein aap saamne wale se sabse zyada kya samajh ya support chahte the?",
            ]
        return [
            "Feeling unheard or disconnected from the people who matter most hurts deeply.",
            "Beneath the frustration or sadness, what is the one thing you most wished they had understood about you?",
        ]

    # 7. Overthinking / procrastination / focus
    if re.search(r"\b(overthink|overthinking|procrastinat|focus|concentrat|stuck|blank)\b", lower):
        if style != "en":
            return [
                "Overthinking aur procrastination aksar aalas nahi balki failure ke dar ya pressure ka reaction hota hai.",
                "Abhi sirf 5-minute rule try karein: bina perfection ke sirf 5 minute shuru karein—aapka dimaag kis dar ki wajah se atak raha hai?",
            ]
        return [
            "Procrastination and overthinking are rarely laziness—they are usually your brain trying to protect you from overwhelm or fear of getting it wrong.",
            "Shrink the starting line to a messy 5-minute draft—what specific worry is making it feel too heavy to begin?",
        ]

    # 8. Gratitude / positive closure
    if re.search(r"\b(thank|thanks|shukriya|dhanyawad|helpful|better)\b", lower):
        if style != "en":
            return [
                "Mujhe bahut khushi hui ki baat karke aapko thoda halka aur clear laga.",
                "Jab bhi aapko phir se baat karni ho, bas orb par tap kijiye—main yahin hoon.",
            ]
        return [
            "I am really glad taking a moment to talk helped bring a bit of clarity and relief.",
            "Take good care of yourself today, and tap the orb anytime you want to reflect again.",
        ]

    # 9. General emotion-aware response (avoids repeating prior fallback text)
    candidates = {
        EmotionLabel.ANXIOUS: [
            "It sounds like your mind is running ahead into 'what-if' scenarios right now.",
            "Notice your shoulders and jaw for a second and let them drop—what is the main thought driving that worry right now?",
        ],
        EmotionLabel.SAD: [
            "I can hear how heavy today has felt, and you don't have to rush past it.",
            "What happened around the time that heaviness started building up?",
        ],
        EmotionLabel.FRUSTRATED: [
            "It makes complete sense to feel frustrated when things feel unfair or out of your control.",
            "If you put into one plain sentence what annoyed or hurt you most, what would it be?",
        ],
        EmotionLabel.OVERWHELMED: [
            "Trying to carry everything simultaneously would wear anyone down.",
            "Let's pull out just one thread instead of fixing everything tonight—which piece is shouting loudest right now?",
        ],
        EmotionLabel.CONFUSED: [
            "Sitting in uncertainty is uncomfortable, especially when every option has a trade-off.",
            "What do you already know for sure, even inside the confusion?",
        ],
        EmotionLabel.HAPPY: [
            "It feels genuinely uplifting to hear that brightness in your voice.",
            "What part of today do you want to hold onto most?",
        ],
        EmotionLabel.CALM: [
            "You sound grounded and steady right now.",
            "What helped you protect that calm space today?",
        ],
    }.get(
        emotion.label,
        [
            "I am listening carefully—go ahead at your own pace.",
            "What feels like the most important thing on your mind right now?",
        ],
    )

    if style != "en":
        hi_candidates = {
            EmotionLabel.ANXIOUS: [
                "Aisa lag raha hai ki aapka dimaag aage hone wali baaton ko lekar kaafi tension mein hai.",
                "Is waqt sabse zyada kis ek baat ki chinta aapko ghere hue hai?",
            ],
            EmotionLabel.SAD: [
                "Aapki baat se lagta hai ki aaj mann kaafi udaas aur bhaari hai.",
                "Kya aap share karna chahenge ki aaj kis baat ne aapko sabse zyada hurt kiya?",
            ],
            EmotionLabel.FRUSTRATED: [
                "Jab cheezein hamare hisaab se nahi chaltin ya koi samajhta nahi, toh gussa aana bilkul natural hai.",
                "Is poori baat mein sabse zyada kis cheez ne aapko pareshan kiya?",
            ],
            EmotionLabel.OVERWHELMED: [
                "Ek saath itna saara load lena kisi ko bhi thaka sakta hai.",
                "Abhi sab kuch solve karne ke bajay sirf ek sabse zaroori cheez bataiye jo aapko sabse bhaari lag rahi hai.",
            ],
        }
        candidates = hi_candidates.get(
            emotion.label,
            [
                "Main aapki baat poori dhyan se sun raha hoon, aap aaram se share kar sakte hain.",
                "Is waqt aapke mann mein sabse pehle kaun sa vichar aa raha hai?",
            ],
        )

    # Anti-repetition check against prior turns
    if candidates[0] in prior_assistant:
        return [
            "Thank you for sharing more context—I am following along with what you are going through.",
            "From everything you just described, what small shift or support would help you most in the next hour?",
        ] if style == "en" else [
            "Shukriya aur khulkar batane ke liye—main aapki baat samajh raha hoon.",
            "Jo kuch aapne abhi share kiya, uske baad agle ek ghante mein aapko sabse zyada kis cheez se aaram milega?",
        ]

    return candidates
