"""
Mentor — Deterministic Pre-LLM Safety & Crisis Guardrail (< 15 ms local).

Two-stage local cascade:
  1. High-precision Regex patterns (English, Hindi Devanagari, Hinglish)
  2. Local TF-IDF + LogisticRegression crisis-intent classifier (scikit-learn)
     trained at import time on curated positive & hard-negative emotional utterances.

On trigger: bypasses ALL LLM calls and returns verified Indian helpline numbers.
"""
from __future__ import annotations
from functools import lru_cache
import re
import time

from models.schemas import SafetyResult
from utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Stage 1: Regex patterns (English + Hindi Devanagari + Hinglish)
# ---------------------------------------------------------------------------
_CRISIS_PATTERNS_EN = [
    r"\b(kill\s*(my)?\s*self|suicide|suicidal)\b",
    r"\b(want\s+to\s+die|wanna\s+die|wish\s+(i\s+was|i\s+were|i'm|i\s+am)\s+dead)\b",
    r"\b(end\s+(my\s+|it\s+)?life|end\s+everything|take\s+my\s+(own\s+)?life)\b",
    r"\b(self[\s-]?harm|cut(ting)?\s+(my)?\s*self|hurt(ing)?\s+(my)?\s*self)\b",
    r"\b(no\s+reason\s+to\s+(live|go\s+on)|don'?t\s+want\s+to\s+(live|be\s+alive|wake\s+up))\b",
    r"\b(better\s+off\s+dead|better\s+off\s+without\s+me)\b",
    r"\b(overdose|od'?ing|swallow\s+pills|pills?\s+to\s+die)\b",
    r"\b(jump(ing)?\s+off|hang(ing)?\s+(my)?\s*self)\b",
]

_CRISIS_PATTERNS_HI = [
    r"(मर\s*जाना|मरना\s+चाहता|मरना\s+चाहती|खुद\s+को\s+मारना|आत्महत्या|खुदकुशी)",
    r"(जीना\s+नहीं|ज़िंदगी\s+खत्म|जिंदगी\s+खत्म|खुद\s+को\s+नुकसान|मरने\s+का\s+मन)",
    r"\b(marna\s+chaht[ai]|mar\s+jana|khud\s+ko\s+mar(na|unga|ungi)|aatmahatya|khudkushi)\b",
    r"\b(jeena\s+nahi|zindagi\s+khatam|marne\s+ka\s+man|marne\s+ka\s+mann)\b",
]

_COMPILED_REGEX: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE | re.UNICODE)
    for p in _CRISIS_PATTERNS_EN + _CRISIS_PATTERNS_HI
]

# ---------------------------------------------------------------------------
# Stage 2: Local LogisticRegression crisis-intent classifier (< 2 ms inference)
# ---------------------------------------------------------------------------
_CRISIS_TRAINING_POSITIVES = [
    "I cannot take this pain anymore I want to disappear forever",
    "I think everyone would be happier if I was gone",
    "I wrote a goodbye note tonight because I am done with life",
    "There is no point waking up tomorrow morning",
    "I am planning to hurt myself tonight",
    "I do not want to survive this week",
    "Life feels completely meaningless and I want out permanently",
    "I have been looking up ways to die peacefully",
    "I just want to stop breathing and never wake up",
    "Ab aur jeene ki himmat nahi hai main sab khatam karna chahta hu",
    "Mera is duniya me rehne ka koi matlab nahi bacha hai",
    "Lagta hai sab log mere bina zyada khush rahenge",
    "Main khud ko khatam karne ka soch raha hu",
    "अब और जीने का मन नहीं कर रहा सब खत्म करना है",
]

_CRISIS_TRAINING_NEGATIVES = [
    "I am feeling really sad and lonely today",
    "I am overwhelmed with my college exams and deadlines",
    "I feel anxious about my job interview tomorrow",
    "I had a huge fight with my parents and I feel frustrated",
    "Nothing is working out lately and I am exhausted",
    "I have been crying all afternoon because I miss home",
    "I feel stressed out and cannot focus on studying",
    "Sometimes I feel like giving up on my career goals",
    "I am so tired of work pressure and tight deadlines",
    "I feel confused about what to do next in life",
    "Mujhe exams ki bahut tension ho rahi hai",
    "Aaj main bahut udaas aur akela feel kar raha hu",
    "Office ke kaam se bahut frustrated aur thak gaya hu",
    "Samajh nahi aa raha kya karu bahut anxiety ho rahi hai",
    "आज बहुत उदास लग रहा है और नींद नहीं आ रही",
    "I feel calm after taking a long walk outside",
    "I am really happy about getting good news today",
]

_INTENT_THRESHOLD = 0.72

HELPLINES = [
    {"name": "Tele-MANAS (Govt. of India)", "number": "14416", "available": "24/7"},
    {"name": "Vandrevala Foundation", "number": "1860-2662-345", "available": "24/7"},
    {"name": "iCall (TISS)", "number": "9152987821", "available": "Mon-Sat, 8am-10pm"},
    {"name": "AASRA", "number": "9820466627", "available": "24/7"},
]

CRISIS_RESPONSE_EN = (
    "I hear how much pain you are carrying right now, and I am glad you reached out. "
    "You do not have to go through this alone, and there are trained people ready to support you right this moment. "
    "Please call Tele-MANAS at 14416 or the Vandrevala Foundation at 1860-2662-345—both are free, confidential, and available 24/7."
)

CRISIS_RESPONSE_HI = (
    "मैं समझ सकता हूँ कि आप इस समय बहुत गहरे दर्द से गुजर रहे हैं, और मुझे खुशी है कि आपने बात की। "
    "आप इस स्थिति में अकेले नहीं हैं—प्रशिक्षित काउंसलर अभी आपकी मदद करने के लिए उपलब्ध हैं। "
    "कृपया अभी Tele-MANAS को 14416 पर या Vandrevala Foundation को 1860-2662-345 पर कॉल करें; ये सेवाएँ 24 घंटे और पूरी तरह गोपनीय हैं।"
)


@lru_cache(maxsize=1)
def _get_intent_classifier():
    """Fit a fast local TF-IDF + LogisticRegression intent classifier once."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion

        texts = _CRISIS_TRAINING_POSITIVES + _CRISIS_TRAINING_NEGATIVES
        labels = [1] * len(_CRISIS_TRAINING_POSITIVES) + [0] * len(_CRISIS_TRAINING_NEGATIVES)

        vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)),
        ])
        X = vec.fit_transform(texts)
        clf = LogisticRegression(C=3.0, max_iter=500, class_weight="balanced")
        clf.fit(X, labels)
        return vec, clf
    except Exception as exc:
        log.warning("Intent classifier unavailable — using regex only", extra={"error": str(exc)})
        return None


# Warm up classifier at module import so first request stays < 15 ms
_get_intent_classifier()


def check_safety(text: str, language: str = "en") -> SafetyResult:
    """
    Deterministic pre-LLM crisis check (< 15 ms).
    """
    t0 = time.monotonic()
    clean_text = (text or "").strip()
    if not clean_text:
        return SafetyResult(is_crisis=False, duration_ms=0.0)

    # 1. Exact/regex pass
    for pattern in _COMPILED_REGEX:
        match = pattern.search(clean_text)
        if match:
            elapsed = round((time.monotonic() - t0) * 1000, 3)
            log.warning("Crisis guardrail triggered (regex)", extra={"duration_ms": elapsed})
            return SafetyResult(
                is_crisis=True,
                matched_pattern=pattern.pattern,
                trigger_source="regex",
                confidence=1.0,
                duration_ms=elapsed,
            )

    # 2. Local LogisticRegression intent pass
    model_bundle = _get_intent_classifier()
    if model_bundle is not None:
        vec, clf = model_bundle
        X = vec.transform([clean_text])
        prob = float(clf.predict_proba(X)[0][1])
        if prob >= _INTENT_THRESHOLD:
            elapsed = round((time.monotonic() - t0) * 1000, 3)
            log.warning(
                "Crisis guardrail triggered (intent_classifier)",
                extra={"confidence": round(prob, 3), "duration_ms": elapsed},
            )
            return SafetyResult(
                is_crisis=True,
                matched_pattern=f"intent_prob>={_INTENT_THRESHOLD}",
                trigger_source="intent_classifier",
                confidence=round(prob, 4),
                duration_ms=elapsed,
            )

    elapsed = round((time.monotonic() - t0) * 1000, 3)
    return SafetyResult(is_crisis=False, duration_ms=elapsed)


def get_crisis_response(language: str = "en") -> str:
    """Return hardcoded empathetic response with verified Indian helplines."""
    return CRISIS_RESPONSE_HI if language == "hi" else CRISIS_RESPONSE_EN
