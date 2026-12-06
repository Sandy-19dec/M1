"""
Mentor — Emotion Classifier Stage (Expanded Bilingual EN + HI + Hinglish).

Hierarchy:
  1. Local fine-tuned checkpoint (`ml/models/emotion_v1`) when present + `transformers` available.
  2. HuggingFace transformer (`settings.emotion_model_name`) only when `enable_hf_emotion=True`.
  3. Fast, negation-aware bilingual (English + Hindi + Hinglish) TF-IDF + LogisticRegression
     classifier trained locally across all 8 Mentor emotion classes (< 5 ms CPU).
"""
from __future__ import annotations
import asyncio
from functools import lru_cache
from pathlib import Path
import re
import time
from typing import Any

from config import get_settings
from models.schemas import EmotionLabel, EmotionResult
from utils.logger import get_logger

log = get_logger(__name__)

_LABEL_MAP: dict[str, EmotionLabel] = {
    "anger": EmotionLabel.FRUSTRATED,
    "disgust": EmotionLabel.FRUSTRATED,
    "fear": EmotionLabel.ANXIOUS,
    "joy": EmotionLabel.HAPPY,
    "neutral": EmotionLabel.NEUTRAL,
    "sadness": EmotionLabel.SAD,
    "surprise": EmotionLabel.CONFUSED,
    "admiration": EmotionLabel.HAPPY,
    "amusement": EmotionLabel.HAPPY,
    "annoyance": EmotionLabel.FRUSTRATED,
    "anxiety": EmotionLabel.ANXIOUS,
    "anxious": EmotionLabel.ANXIOUS,
    "approval": EmotionLabel.CALM,
    "calm": EmotionLabel.CALM,
    "caring": EmotionLabel.CALM,
    "confusion": EmotionLabel.CONFUSED,
    "confused": EmotionLabel.CONFUSED,
    "curiosity": EmotionLabel.CONFUSED,
    "desire": EmotionLabel.NEUTRAL,
    "disappointment": EmotionLabel.SAD,
    "disapproval": EmotionLabel.FRUSTRATED,
    "embarrassment": EmotionLabel.ANXIOUS,
    "excitement": EmotionLabel.HAPPY,
    "frustrated": EmotionLabel.FRUSTRATED,
    "gratitude": EmotionLabel.HAPPY,
    "grief": EmotionLabel.SAD,
    "happy": EmotionLabel.HAPPY,
    "love": EmotionLabel.HAPPY,
    "nervousness": EmotionLabel.ANXIOUS,
    "optimism": EmotionLabel.HAPPY,
    "overwhelmed": EmotionLabel.OVERWHELMED,
    "pride": EmotionLabel.HAPPY,
    "realization": EmotionLabel.CONFUSED,
    "relief": EmotionLabel.CALM,
    "remorse": EmotionLabel.SAD,
    "sad": EmotionLabel.SAD,
    "shame": EmotionLabel.SAD,
}

# Rich bilingual training corpus (English + Devanagari Hindi + Roman Hinglish)
_BILINGUAL_SEED_SAMPLES: list[tuple[str, str]] = [
    # --- anxious ---
    ("I am really anxious and worried about tomorrow", "anxious"),
    ("My heart is racing and I feel nervous all day", "anxious"),
    ("I keep panicking about what might go wrong", "anxious"),
    ("I feel scared about my job interview tomorrow", "anxious"),
    ("I cannot sleep because my mind keeps worrying", "anxious"),
    ("What if I fail my exams and disappoint everyone", "anxious"),
    ("I have butterflies in my stomach and feel restless", "anxious"),
    ("I am having a panic attack and cannot calm down", "anxious"),
    ("Mujhe bahut ghabrahat aur anxiety ho rahi hai", "anxious"),
    ("Exam ke result ko lekar bahut dar aur tension lag raha hai", "anxious"),
    ("Kal ke interview ki wajah se neend nahi aa rahi bahut dar lag raha hai", "anxious"),
    ("Mera dil tez dhadak raha hai bahut chinta ho rahi hai", "anxious"),
    ("Pata nahi kal kya hoga bahut nervous feel ho raha hai", "anxious"),
    ("मुझे बहुत घबराहट और चिंता हो रही है", "anxious"),
    ("कल की परीक्षा को लेकर बहुत डर और बेचैनी हो रही है", "anxious"),

    # --- sad ---
    ("I feel so sad and lonely right now", "sad"),
    ("I have been crying and missing my family", "sad"),
    ("Everything feels empty and heavy inside", "sad"),
    ("I am not feeling okay today everything hurts emotionally", "sad"),
    ("I feel broken hearted and alone nobody understands", "sad"),
    ("I miss the old days and feel down all week", "sad"),
    ("There is a heavy sadness sitting in my chest", "sad"),
    ("Aaj main bahut udaas aur akela mehsoos kar raha hu", "sad"),
    ("Dil bahut bhaari lag raha hai kuch accha nahi lag raha", "sad"),
    ("Rona aa raha hai aur kisi se baat karne ka mann nahi hai", "sad"),
    ("Aaj bilkul theek feel nahi ho raha bahut low lag raha hai", "sad"),
    ("Ghar ki bahut yaad aa rahi hai akela lag raha hai", "sad"),
    ("आज बहुत उदास और अकेला महसूस हो रहा है", "sad"),
    ("मन बहुत भारी है और किसी से बात करने का मन नहीं है", "sad"),

    # --- frustrated ---
    ("I am so frustrated and angry with how they treated me", "frustrated"),
    ("Nothing works and it is driving me crazy", "frustrated"),
    ("I am irritated because nobody listens to me", "frustrated"),
    ("Why do people keep blaming me for everything", "frustrated"),
    ("I am sick and tired of repeating myself every single day", "frustrated"),
    ("My manager keeps ignoring my effort and it makes me mad", "frustrated"),
    ("Mujhe bahut gussa aur chidh aa rahi hai is baat par", "frustrated"),
    ("Koi meri baat samajhta hi nahi hai bahut frustrating hai", "frustrated"),
    ("Har baar mere saath hi aisa kyu hota hai dimaag kharab ho raha hai", "frustrated"),
    ("Log bina soche kuch bhi bol dete hai bahut gussa aata hai", "frustrated"),
    ("मुझे बहुत गुस्सा और झुंझलाहट हो रही है", "frustrated"),
    ("कोई मेरी बात सुनता ही नहीं है बहुत चिढ़ मच रही है", "frustrated"),

    # --- overwhelmed ---
    ("I am completely overwhelmed with too much work and deadlines", "overwhelmed"),
    ("Everything is piling up and I cannot handle all of this at once", "overwhelmed"),
    ("My mind is exhausted from juggling ten things together", "overwhelmed"),
    ("Too many responsibilities are crushing me right now", "overwhelmed"),
    ("I am burned out and drowning in pending assignments", "overwhelmed"),
    ("My brain feels completely overloaded and stuck", "overwhelmed"),
    ("Kaam aur padhai ka pressure itna zyada hai ki handle nahi ho raha", "overwhelmed"),
    ("Sab kuch ek saath sar par aa gaya hai main thak chuka hu", "overwhelmed"),
    ("Itni saari cheeze ek saath chal rahi hai dimaag phat raha hai", "overwhelmed"),
    ("Bahut zyada workload ho gaya hai samajh nahi aa raha kaha se shuru karu", "overwhelmed"),
    ("सब कुछ एक साथ संभालना मुश्किल हो रहा है बहुत दबाव है", "overwhelmed"),
    ("काम और पढ़ाई के बोझ से दिमाग बिल्कुल थक गया है", "overwhelmed"),

    # --- calm ---
    ("I feel peaceful and calm after taking deep breaths", "calm"),
    ("I am feeling relaxed and grounded right now", "calm"),
    ("Things feel steady and manageable today", "calm"),
    ("That breathing exercise actually helped me feel much calmer", "calm"),
    ("My mind feels quiet and settled tonight", "calm"),
    ("Ab thoda shant aur relaxed feel kar raha hu", "calm"),
    ("Ab behtar lag raha hai mann halka ho gaya hai", "calm"),
    ("गहरी सांस लेने के बाद अब काफी शांत महसूस हो रहा है", "calm"),

    # --- happy ---
    ("I feel really happy and grateful for how things turned out", "happy"),
    ("I got great news today and I am excited", "happy"),
    ("I am proud of the progress I made this week", "happy"),
    ("Thank you so much that really helped me smile today", "happy"),
    ("I cleared my interview and feel amazing", "happy"),
    ("Aaj main bahut khush hu aur acha lag raha hai", "happy"),
    ("Mera kaam ho gaya aur main bahut excited hu", "happy"),
    ("Shukriya yaar baat karke bahut accha laga", "happy"),
    ("आज बहुत खुशी और सुकून महसूस हो रहा है", "happy"),

    # --- confused ---
    ("I feel confused and unsure which path to choose", "confused"),
    ("I do not understand why I am reacting this way", "confused"),
    ("Part of me wants to stay and part wants to leave", "confused"),
    ("I cannot decide what to do next with my career", "confused"),
    ("What should I do I feel stuck between two choices", "confused"),
    ("Why do I procrastinate even when deadlines are close", "confused"),
    ("Samajh nahi aa raha kya sahi hai aur kya galat", "confused"),
    ("Main bahut confused hu ki aage kya faisla lu", "confused"),
    ("Kya karu kuch samajh nahi aa raha dimaag blank hai", "confused"),
    ("समझ नहीं आ रहा कि क्या करूँ बहुत उलझन है", "confused"),

    # --- neutral ---
    ("Hello I wanted to talk for a few minutes", "neutral"),
    ("Hi Mentor how are you doing today", "neutral"),
    ("I just finished dinner and wanted to check in", "neutral"),
    ("Today was an ordinary day at office", "neutral"),
    ("Can you tell me how you work", "neutral"),
    ("Give me a quick breathing exercise", "neutral"),
    ("Hey namaste kaise ho", "neutral"),
    ("Bas aise hi baat karne ka mann tha", "neutral"),
    ("Aaj ka din theek tha bas aise hi check in karna tha", "neutral"),
    ("आज का दिन सामान्य रहा बस बात करनी थी", "neutral"),
]

_NEGATED_POSITIVE_RE = re.compile(
    r"\b(not|never|don't|dont|nahi|nhi|नहीं)\s+(?:feeling\s+|feel\s+|lag\s+raha\s+)?(happy|good|okay|ok|fine|calm|relaxed|khush|accha|theek)\b",
    re.IGNORECASE | re.UNICODE,
)


@lru_cache(maxsize=1)
def _load_transformer_pipeline() -> tuple[Any, str] | None:
    """Load local fine-tuned model if present, or HF model when explicitly enabled."""
    settings = get_settings()
    try:
        from transformers import pipeline as hf_pipeline  # type: ignore

        local_path = Path(settings.emotion_local_dir)
        if local_path.is_dir() and (local_path / "config.json").is_file():
            log.info("Loading fine-tuned local emotion model", extra={"path": str(local_path)})
            pipe = hf_pipeline(
                "text-classification",
                model=str(local_path),
                tokenizer=str(local_path),
                top_k=None,
                device=-1,
            )
            return pipe, "local_xlm_roberta"

        if settings.enable_hf_emotion:
            pipe = hf_pipeline(
                "text-classification",
                model=settings.emotion_model_name,
                top_k=None,
                device=-1,
            )
            return pipe, settings.emotion_model_name
    except Exception as exc:
        log.info("Transformer emotion model inactive — using bilingual sklearn classifier", extra={"reason": str(exc)})
    return None


@lru_cache(maxsize=1)
def _load_sklearn_emotion_classifier():
    """Fit a fast bilingual TF-IDF + LogisticRegression classifier across all 8 labels."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion

    texts = [t for t, _ in _BILINGUAL_SEED_SAMPLES]
    labels = [lbl for _, lbl in _BILINGUAL_SEED_SAMPLES]

    vec = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)),
    ])
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=5.0, max_iter=600)
    clf.fit(X, labels)
    return vec, clf


_load_sklearn_emotion_classifier()


def _classify_sync(text: str) -> EmotionResult:
    t0 = time.monotonic()

    bundle = _load_transformer_pipeline()
    if bundle is not None:
        pipe, model_name = bundle
        raw: list[dict] = pipe(text[:512])[0]
        raw_sorted = sorted(raw, key=lambda x: x["score"], reverse=True)
        raw_scores = {item["label"].lower(): round(float(item["score"]), 4) for item in raw_sorted}
        top_raw = raw_sorted[0]["label"].lower()
        top_score = float(raw_sorted[0]["score"])
        mapped = _LABEL_MAP.get(top_raw, EmotionLabel.NEUTRAL)
        return EmotionResult(
            label=mapped,
            confidence=round(top_score, 4),
            raw_scores=raw_scores,
            duration_ms=round((time.monotonic() - t0) * 1000, 2),
            model_used=model_name,
        )

    vec, clf = _load_sklearn_emotion_classifier()
    X = vec.transform([text[:512]])
    probs = clf.predict_proba(X)[0]
    classes = clf.classes_
    raw_scores = {
        str(cls): round(float(prob), 4)
        for cls, prob in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    }

    top_label_str = max(raw_scores, key=raw_scores.get)  # type: ignore[arg-type]
    top_score = float(raw_scores[top_label_str])

    # Negation guard: "I am not feeling happy/okay" must never output happy/calm
    if top_label_str in {"happy", "calm"} and _NEGATED_POSITIVE_RE.search(text):
        top_label_str = "sad"
        top_score = max(0.65, float(raw_scores.get("sad", 0.5)))

    mapped = _LABEL_MAP.get(top_label_str, EmotionLabel.NEUTRAL)
    return EmotionResult(
        label=mapped,
        confidence=round(top_score, 4),
        raw_scores=raw_scores,
        duration_ms=round((time.monotonic() - t0) * 1000, 2),
        model_used="bilingual_tfidf_lr",
    )


async def classify_emotion(text: str) -> EmotionResult:
    """Asynchronously classify emotion for English, Hindi, or Hinglish text."""
    if not (text or "").strip():
        return EmotionResult(label=EmotionLabel.NEUTRAL, confidence=1.0, duration_ms=0.0)
    try:
        return await asyncio.to_thread(_classify_sync, text)
    except Exception as exc:
        log.error("Emotion classification error", extra={"error": str(exc)})
        return EmotionResult(label=EmotionLabel.NEUTRAL, confidence=0.0, duration_ms=0.0)
