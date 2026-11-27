"""
Mentor ML — Download and prepare bilingual emotion training dataset.

Downloads GoEmotions (Google Research, 58k utterances, 27 emotions) and maps it
to Mentor's 8-class emotional reflection taxonomy, plus Hindi/Hinglish code-switched
samples so xlm-roberta-base preserves accuracy across bilingual turns.

Output: ml/data/processed/emotion_train.csv (columns: text, label)
"""
from __future__ import annotations
import csv
from pathlib import Path
import urllib.request

RAW_DIR = Path(__file__).parent / "raw"
PROCESSED_DIR = Path(__file__).parent / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

GOEMOTIONS_MAP = {
    "admiration": "happy",
    "amusement": "happy",
    "anger": "frustrated",
    "annoyance": "frustrated",
    "approval": "calm",
    "caring": "calm",
    "confusion": "confused",
    "curiosity": "confused",
    "desire": "neutral",
    "disappointment": "sad",
    "disapproval": "frustrated",
    "disgust": "frustrated",
    "embarrassment": "anxious",
    "excitement": "happy",
    "fear": "anxious",
    "gratitude": "happy",
    "grief": "sad",
    "joy": "happy",
    "love": "happy",
    "nervousness": "anxious",
    "optimism": "happy",
    "pride": "happy",
    "realization": "confused",
    "relief": "calm",
    "remorse": "sad",
    "sadness": "sad",
    "surprise": "confused",
    "neutral": "neutral",
}

HINDI_HINGLISH_AUGMENTATION = [
    ("Mujhe exams ko lekar bahut anxiety aur ghabrahat ho rahi hai", "anxious"),
    ("Kal ke interview ki wajah se neend nahi aa rahi bahut tension hai", "anxious"),
    ("मुझे कल के इंटरव्यू को लेकर बहुत चिंता और घबराहट हो रही है", "anxious"),
    ("Aaj dil bahut udaas aur akela lag raha hai", "sad"),
    ("Ghar walon ki yaad aa rahi hai aur rona aa raha hai", "sad"),
    ("आज मन बहुत उदास और भारी लग रहा है", "sad"),
    ("Koi meri baat samajhta hi nahi hai bahut gussa aa raha hai", "frustrated"),
    ("Office me roz ek hi problem se pareshan ho chuka hu", "frustrated"),
    ("मुझे इस बात पर बहुत गुस्सा और झुंझलाहट हो रही है", "frustrated"),
    ("Sab kaam ek saath aa gaya hai bilkul handle nahi ho raha", "overwhelmed"),
    ("Itna zyada pressure hai ki dimaag kaam karna band kar raha hai", "overwhelmed"),
    ("एक साथ इतने सारे दबाव संभालना मुश्किल हो रहा है", "overwhelmed"),
    ("Deep breath lene ke baad ab thoda shant feel ho raha hai", "calm"),
    ("अब थोड़ा शांत और स्थिर महसूस हो रहा है", "calm"),
    ("Aaj ka result dekh kar bahut khushi mili", "happy"),
    ("आज बहुत खुशी और सुकून महसूस हो रहा है", "happy"),
    ("Samajh nahi aa raha ki aage kaunsa decision lu", "confused"),
    ("समझ नहीं आ रहा क्या सही है और क्या गलत", "confused"),
    ("Bas aise hi aaj ka din share karna chahta tha", "neutral"),
    ("आज का दिन सामान्य रहा बस बात करनी थी", "neutral"),
]


def download_goemotions() -> None:
    base_url = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
    for fname in ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt"]:
        dest = RAW_DIR / fname
        if not dest.exists():
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(f"{base_url}/{fname}", dest)


def load_label_names() -> list[str]:
    with open(RAW_DIR / "emotions.txt", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def process_goemotions(labels: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for split in ["train", "dev", "test"]:
        tsv_path = RAW_DIR / f"{split}.tsv"
        if not tsv_path.exists():
            continue
        with open(tsv_path, encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for parts in reader:
                if len(parts) < 2:
                    continue
                text = parts[0].strip()
                indices = [int(x) for x in parts[1].split(",") if x.strip().isdigit()]
                if not indices:
                    continue
                raw_names = [labels[i].lower() for i in indices if i < len(labels)]
                # Co-occurring distress signals map cleanly to overwhelmed
                if (
                    ("fear" in raw_names or "nervousness" in raw_names)
                    and ("sadness" in raw_names or "anger" in raw_names or "annoyance" in raw_names)
                ):
                    mentor_label = "overwhelmed"
                else:
                    mentor_label = GOEMOTIONS_MAP.get(raw_names[0], "neutral")
                rows.append({"text": text, "label": mentor_label})

    for text, lbl in HINDI_HINGLISH_AUGMENTATION:
        rows.append({"text": text, "label": lbl})
    return rows


def save_processed(rows: list[dict[str, str]]) -> Path:
    out_path = PROCESSED_DIR / "emotion_train.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} samples -> {out_path}")
    return out_path


if __name__ == "__main__":
    download_goemotions()
    label_names = load_label_names()
    dataset_rows = process_goemotions(label_names)
    save_processed(dataset_rows)
