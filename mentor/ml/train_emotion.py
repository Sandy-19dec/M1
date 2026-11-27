"""
Mentor ML — Fine-tune xlm-roberta-base on Mentor's 8-class emotion taxonomy.

Usage:
    python ml/train_emotion.py --epochs 3 --batch_size 16 --output_dir ml/models/emotion_v1
"""
from __future__ import annotations
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MENTOR_LABELS = ["anxious", "calm", "confused", "frustrated", "happy", "neutral", "overwhelmed", "sad"]
BASE_MODEL = "xlm-roberta-base"


def train(
    data_path: str,
    output_dir: str,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
) -> None:
    from datasets import Dataset, DatasetDict  # type: ignore
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (  # type: ignore
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EvalPrediction,
        Trainer,
        TrainingArguments,
    )

    df = pd.read_csv(data_path).dropna(subset=["text", "label"])
    df = df[df["label"].isin(MENTOR_LABELS)].copy()
    df["labels"] = df["label"].apply(MENTOR_LABELS.index)

    train_df, val_df = train_test_split(
        df, test_size=0.15, stratify=df["labels"], random_state=42
    )
    datasets = DatasetDict({
        "train": Dataset.from_pandas(train_df[["text", "labels"]], preserve_index=False),
        "validation": Dataset.from_pandas(val_df[["text", "labels"]], preserve_index=False),
    })

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenized = datasets.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=256),
        batched=True,
        remove_columns=["text"],
    )

    id2label = {i: label for i, label in enumerate(MENTOR_LABELS)}
    label2id = {label: i for i, label in enumerate(MENTOR_LABELS)}

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(MENTOR_LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "f1_weighted": round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4),
        }

    # Support both transformers <4.46 (`evaluation_strategy`) and >=4.46 (`eval_strategy`)
    sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"

    ta_kwargs = {
        "output_dir": output_dir,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1_weighted",
        "logging_steps": 50,
        "report_to": "none",
    }
    training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer if "processing_class" in inspect.signature(Trainer.__init__).parameters else None,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    out_path = Path(output_dir)
    with open(out_path / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"labels": MENTOR_LABELS, "id2label": id2label, "label2id": label2id}, f, indent=2)

    metrics = trainer.evaluate()
    print(f"Training complete. Eval metrics: {metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune xlm-roberta emotion classifier")
    parser.add_argument("--data_path", default="ml/data/processed/emotion_train.csv")
    parser.add_argument("--output_dir", default="ml/models/emotion_v1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    args = parser.parse_args()
    train(args.data_path, args.output_dir, args.epochs, args.batch_size, args.learning_rate)
