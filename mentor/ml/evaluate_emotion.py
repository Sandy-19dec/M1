"""
Mentor ML — Emotion Classifier Evaluation Script.

Supports:
  1. Fine-tuned xlm-roberta checkpoint (`--model_dir ml/models/emotion_v1`)
  2. Built-in bilingual TF-IDF + LogisticRegression baseline (`--baseline`)

Outputs:
  - Precision / Recall / F1 classification report
  - ml/reports/metrics.json
  - ml/reports/confusion_matrix.png
"""
from __future__ import annotations
import argparse
import asyncio
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split


def _evaluate_transformer(model_dir: str, texts: list[str]) -> list[str]:
    from transformers import pipeline as hf_pipeline  # type: ignore

    pipe = hf_pipeline("text-classification", model=model_dir, tokenizer=model_dir, device=-1, top_k=1)
    preds: list[str] = []
    for i in range(0, len(texts), 32):
        batch = texts[i : i + 32]
        for res in pipe(batch, truncation=True, max_length=256):
            preds.append(res[0]["label"])
    return preds


def _evaluate_baseline(texts: list[str]) -> list[str]:
    backend_dir = Path(__file__).resolve().parent.parent / "backend"
    sys.path.insert(0, str(backend_dir))
    from pipeline.emotion import classify_emotion

    async def _run_all() -> list[str]:
        out = []
        for t in texts:
            res = await classify_emotion(t)
            out.append(res.label.value)
        return out

    return asyncio.run(_run_all())


def evaluate(model_dir: str, data_path: str | None, output_dir: str, baseline: bool = False) -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if data_path and Path(data_path).is_file():
        df = pd.read_csv(data_path).dropna(subset=["text", "label"])
        _, eval_df = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)
        texts = eval_df["text"].tolist()
        true_labels = eval_df["label"].tolist()
    else:
        # Built-in bilingual holdout test set when CSV hasn't been downloaded yet
        holdout = [
            ("I cannot stop worrying about failing my exam tomorrow", "anxious"),
            ("Mujhe kal ke result ki wajah se bahut ghabrahat ho rahi hai", "anxious"),
            ("I feel completely empty and have been crying all night", "sad"),
            ("Dil bahut udaas hai aaj kuch bhi accha nahi lag raha", "sad"),
            ("I am furious that nobody bothered to listen to me", "frustrated"),
            ("Office me baar baar ek hi galti par mujhe bahut gussa aa raha hai", "frustrated"),
            ("Too many deadlines are piling up and I cannot handle this anymore", "overwhelmed"),
            ("Padhai aur ghar ka pressure itna zyada hai ki sar phat raha hai", "overwhelmed"),
            ("Taking ten minutes to breathe helped me feel steady again", "calm"),
            ("Ab thoda shant aur relaxed mehsoos kar raha hu", "calm"),
            ("I finally got the acceptance email and I am thrilled", "happy"),
            ("Aaj bahut khushi mil rahi hai sab accha hua", "happy"),
            ("I have no idea which direction to take anymore", "confused"),
            ("Samajh nahi aa raha kya sahi faisla hoga", "confused"),
            ("I wanted to check in after finishing my dinner", "neutral"),
            ("Aaj ka din bilkul normal raha", "neutral"),
        ]
        texts = [t for t, _ in holdout]
        true_labels = [lbl for _, lbl in holdout]

    labels = sorted(list(set(true_labels)))
    if baseline or not (Path(model_dir) / "config.json").is_file():
        print("Evaluating built-in bilingual emotion classifier...")
        pred_labels = _evaluate_baseline(texts)
    else:
        print(f"Evaluating transformer checkpoint: {model_dir}...")
        pred_labels = _evaluate_transformer(model_dir, texts)

    report = classification_report(true_labels, pred_labels, labels=labels, zero_division=0)
    f1_w = float(f1_score(true_labels, pred_labels, average="weighted", zero_division=0))
    acc = float(accuracy_score(true_labels, pred_labels))
    cm = confusion_matrix(true_labels, pred_labels, labels=labels)

    print("\n=== Classification Report ===")
    print(report)
    print(f"Weighted F1: {f1_w:.4f} | Accuracy: {acc:.4f}")

    metrics_dict = {
        "accuracy": round(acc, 4),
        "f1_weighted": round(f1_w, 4),
        "num_eval_samples": len(texts),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }
    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Mentor Emotion Classifier — Confusion Matrix")
        plt.tight_layout()
        plt.savefig(out_path / "confusion_matrix.png", dpi=150)
        plt.close()
        print(f"Saved confusion matrix -> {out_path / 'confusion_matrix.png'}")
    except Exception as exc:
        print(f"Skipping plot: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Mentor emotion classifier")
    parser.add_argument("--model_dir", default="ml/models/emotion_v1")
    parser.add_argument("--data_path", default="ml/data/processed/emotion_train.csv")
    parser.add_argument("--output_dir", default="ml/reports")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    evaluate(args.model_dir, args.data_path, args.output_dir, baseline=args.baseline)
