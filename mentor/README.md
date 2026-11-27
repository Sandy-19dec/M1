# Mentor — Bilingual Emotion-Aware Mental Health Voice Agent

> Phase 1: Bilingual Emotion-Aware Voice Pipeline + Deterministic Crisis Guardrail + Zero-Knowledge Pseudonymization

Mentor is a voice-first AI emotional-support companion supporting **English**, **Hindi**, and **Hinglish** code-switching. It keeps perceived latency low through sentence-boundary LLM-to-TTS streaming, enforces a deterministic pre-LLM crisis guardrail with Indian helpline routing, and guarantees zero raw transcript persistence even to administrators.

---

## Architecture Pipeline

```text
Audio (16kHz WAV / WebM)
  └─> STT (Groq whisper-large-v3-turbo / Faster-Whisper)
        └─> Deterministic Safety Guardrail (<15 ms: Regex + TF-IDF LogisticRegression)
              ├── [CRISIS] ──> Bypass LLM ──> Hardcoded Empathetic Audio + Helplines (Tele-MANAS 14416)
              └── [SAFE]   ──> Emotion Classifier (xlm-roberta / bilingual TF-IDF LR, 8 classes)
                                 └─> Empathetic Reasoning LLM (Gemini 2.5 Flash / Groq Llama SSE)
                                       └─> Sentence-Boundary Buffer (. ? ! ।)
                                             └─> Concurrent TTS Queue (Edge-TTS en-IN / hi-IN)
                                                   └─> WebSocket Binary MP3 Stream -> Client
```

---

## Privacy-by-Design Database Schema

| Table | Stored Fields | Access & Retention |
|-------|---------------|--------------------|
| `users` | `user_id` (UUID), `hashed_identity` (salted SHA-256), `preferred_language` | Auth service only; zero FK link to `sessions` |
| `sessions` | `anon_session_hash` (salted HMAC-SHA256), `detected_emotions`, `dominant_emotion`, `helpful_score`, timestamps | Admin & analytics only; zero trace back to `user_id` |
| `curated_training_samples` | `anon_session_hash`, `emotion_sequence`, `reflection_summary`, `helpful_score` | Phase 2 LoRA/QLoRA curation without raw transcripts |
| `transcripts` | **Never persisted** (PII-scrubbed, AES-256-GCM encrypted in Redis/RAM with 15-min TTL, wiped on exit) | Nobody (not even Admin) can read past confessions |

---

## Quick Start

### Option A: Instant Local Run (Python only — Zero-Build Web UI Included)
FastAPI serves an interactive Voice Orb web interface directly at `http://localhost:8000/`.

```bash
cd mentor/backend
cp .env.example .env          # optionally add GROQ_API_KEY and GEMINI_API_KEY
uvicorn main:app --reload --port 8000
```

> Without external API keys, Mentor automatically runs in local fallback mode (bilingual `scikit-learn` emotion + crisis intent classifiers, reflective bilingual fallback responses, and `gTTS` audio fallback) so you can test the entire UI & safety flow immediately.

### Option B: Full Stack with Docker + Next.js 14
```bash
cd mentor
cp .env.example .env
cp backend/.env.example backend/.env
docker-compose up -d --build
```

Then start the Next.js frontend:
```bash
cd mentor/frontend
cp .env.local.example .env.local
npm install
npm run dev                   # http://localhost:3000
```

---

## ML Training, Evaluation & Latency Benchmarks

```bash
# 1. Download GoEmotions + Hindi/Hinglish augmentation
python ml/data/download_data.py

# 2. Fine-tune xlm-roberta-base on Mentor's 8-class taxonomy
python ml/train_emotion.py --epochs 3 --output_dir ml/models/emotion_v1

# 3. Evaluate F1-score & confusion matrix (--baseline runs without downloading weights)
python ml/evaluate_emotion.py --baseline --output_dir ml/reports

# 4. Run 50-turn pipeline & safety latency benchmark
python ml/benchmark_pipeline.py
```

---

## Tests

```bash
cd mentor/backend
python -m unittest discover -s tests -p "test_*.py"
# or with pytest:
pytest tests/ -v
```
