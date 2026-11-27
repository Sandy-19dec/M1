"""
Mentor — Emotion Classifier Stage.

Cascading classifier hierarchy:
  1. Local fine-tuned checkpoint (`ml/models/emotion_v1`) when present + `transformers` available.
  2. HuggingFace transformer (`settings.emotion_model_name`, e.g. xlm-roberta / distilroberta)
     when `transformers` + cached/accessible weights are available.
  3. Fast bilingual (English + Hindi + Hinglish) TF-IDF + LogisticRegression classifier
     trained locally with scikit-learn across all 8 Mentor emotion labels (< 5 ms CPU).
"""
from __future__ import annotations
import asyncio
from functools import lru_cache
from pathlib import Path
import time
from typing import Any

from config import get_settings
from models.schemas import EmotionLabel, EmotionResult
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()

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

# Bilingual (EN + HI + Hinglish) seed corpus for fast local ML fallback
_BILINGUAL_SEED_SAMPLES: list[tuple[str, str]] = [
    # anxious
    ("I am really anxious and worried about tomorrow", "anxious"),
    ("My heart is racing and I feel nervous all day", "anxious"),
    ("I keep panicking about what might go wrong", "anxious"),
    ("Mujhe bahut ghabrahat aur anxiety ho rahi hai", "anxious"),
    ("Exam ke result ko lekar bahut dar aur tension lag raha hai", "anxious"),
    ("मुझे बहुत घबराहट और चिंता हो रही है", "anxious"),
    # sad
    ("I feel so sad and lonely right now", "sad"),
    ("I have been crying and missing my family", "sad"),
    ("Everything feels empty and heavy inside", "sad"),
    ("Aaj main bahut udaas aur akela mehsoos kar raha hu", "sad"),
    ("Dil bahut bhaari lag raha hai kuch accha nahi lag raha", "sad"),
    ("आज बहुत उदास और अकेला महसूस हो रहा है", "sad"),
    # frustrated
    ("I am so frustrated and angry with how they treated me", "frustrated"),
    ("Nothing works and it is driving me crazy", "frustrated"),
    ("I am irritated because nobody listens to me", "frustrated"),
    ("Mujhe bahut gussa aur chidh aa rahi hai is baat par", "frustrated"),
    ("Koi meri baat samajhta hi nahi hai bahut frustrating hai", "frustrated"),
    ("मुझे बहुत गुस्सा और झुंझलाहट हो रही है", "frustrated"),
    # overwhelmed
    ("I am completely overwhelmed with too much work and deadlines", "overwhelmed"),
    ("Everything is piling up and I cannot handle all of this at once", "overwhelmed"),
    ("My mind is exhausted from juggling ten things together", "overwhelmed"),
    ("Kaam aur padhai ka pressure itna zyada hai ki handle nahi ho raha", "overwhelmed"),
    ("Sab kuch ek saath sar par aa gaya hai main thak chuka hu", "overwhelmed"),
    ("सब कुछ एक साथ संभालना मुश्किल हो रहा है बहुत दबाव है", "overwhelmed"),
    # calm
    ("I feel peaceful and calm after taking deep breaths", "calm"),
    ("I am feeling relaxed and grounded right now", "calm"),
    ("Things feel steady and manageable today", "calm"),
    ("Ab thoda shant aur relaxed feel kar raha hu", "calm"),
    ("गहरी सांस लेने के बाद अब काफी शांत महसूस हो रहा है", "calm"),
    # happy
    ("I feel really happy and grateful for how things turned out", "happy"),
    ("I got great news today and I am excited", "happy"),
    ("I am proud of the progress I made this week", "happy"),
    ("Aaj main bahut khush hu aur acha lag raha hai", "happy"),
    ("आज बहुत खुशी और सुकून महसूस हो रहा है", "happy"),
    # confused
    ("I feel confused and unsure which path to choose", "confused"),
    ("I do not understand why I am reacting this way", "confused"),
    ("Part of me wants to stay and part wants to leave", "confused"),
    ("Samajh nahi aa raha kya sahi hai aur kya galat", "confused"),
    ("Main bahut confused hu ki aage kya faisla lu", "confused"),
    ("समझ नहीं आ रहा कि क्या करूँ बहुत उलझन है", "confused"),
    # neutral
    ("Hello I wanted to talk for a few minutes", "neutral"),
    ("I just finished dinner and wanted to check in", "neutral"),
    ("Today was an ordinary day at office", "neutral"),
    ("Bas aise hi baat karne ka mann tha", "neutral"),
    ("आज का दिन सामान्य रहा बस बात करनी थी", "neutral"),
]


@lru_cache(maxsize=1)
def _load_transformer_pipeline() -> tuple[Any, str] | None:
    """Load local fine-tuned or HF transformer pipeline if available."""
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

        log.info("Loading HuggingFace emotion model", extra={"model": settings.emotion_model_name})
        pipe = hf_pipeline(
            "text-classification",
            model=settings.emotion_model_name,
            top_k=None,
            device=-1,
        )
        return pipe, settings.emotion_model_name
    except Exception as exc:
        log.info(
            "Transformer emotion model unavailable locally — using bilingual sklearn classifier",
            extra={"reason": str(exc)},
        )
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
    clf = LogisticRegression(C=4.0, max_iter=500)
    clf.fit(X, labels)
    return vec, clf


# Warm up fast local classifier at import
_load_sklearn_emotion_classifier()


def _classify_sync(text: str) -> EmotionResult:
    t0 = time.monotonic()

    # 1. Try Transformer pipeline first (if installed & cached/online)
    bundle = _load_transformer_pipeline()
    if bundle is not None:
        pipe, model_name = bundle
        raw: list[dict] = pipe(text[:512])[0]
        raw_sorted = sorted(raw, key=lambda x: x["score"], reverse=True)
        raw_scores = {item["label"].lower(): round(float(item["score"]), 4) for item in raw_sorted}
        top_raw = raw_sorted[0]["label"].lower()
        top_score = float(raw_sorted[0]["score"])
        mapped = _LABEL_MAP.get(top_raw, EmotionLabel.NEUTRAL)
        duration_ms = round((time.monotonic() - t0) * 1000, 2)
        return EmotionResult(
            label=mapped,
            confidence=round(top_score, 4),
            raw_scores=raw_scores,
            duration_ms=duration_ms,
            model_used=model_name,
        )

    # 2. Fast bilingual sklearn fallback
    vec, clf = _load_sklearn_emotion_classifier()
    X = vec.transform([text[:512]])
    probs = clf.predict_proba(X)[0]
    classes = clf.classes_
    raw_scores = {str(cls): round(float(prob), 4) for cls, prob in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)}
    top_label_str = max(raw_scores, key=raw_scores.get)  # type: ignore[arg-type]
    top_score = raw_scores[top_label_str]
    mapped = _LABEL_MAP.get(top_label_str, EmotionLabel.NEUTRAL)
    duration_ms = round((time.monotonic() - t0) * 1000, 2)

    return EmotionResult(
        label=mapped,
        confidence=round(float(top_score), 4),
        raw_scores=raw_scores,
        duration_ms=duration_ms,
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
