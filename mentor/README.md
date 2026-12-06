# Mentor — Bilingual Emotion-Aware Mental Health Voice Agent

> Laptop & Mobile PWA Voice Companion · Real-Time Speech + Emotion + Crisis Guardrail + Zero-Knowledge Privacy

Mentor is a voice-first AI emotional-support companion supporting **English**, **Hindi**, and **Hinglish** code-switching across both **Laptop** and **Mobile** browsers.

---

## One-Click Launch (Laptop + Mobile with HTTPS & QR)

Double-click `mentor/start_mentor.bat` or run:

```powershell
C:\Python313\python.exe mentor\start_mentor.py
```

This automatically:
1. Starts the **Laptop UI** at `http://localhost:8000`
2. Generates a local SAN TLS certificate and starts the **Mobile HTTPS server** at `https://<your-LAN-IP>:8443` (required by Android Chrome & iOS Safari for microphone access over Wi-Fi)
3. Prints a **scannable QR code** in the terminal (and in the web UI's **Mobile QR** button) so you can open Mentor on your phone immediately
4. Installs cleanly as a **PWA** on laptop and mobile

---

## Key Features & Fixes

- **Dual-Engine Hearing (Laptop & Mobile)**:
  - Live Browser `SpeechRecognition` (`en-IN` / `hi-IN`) with real-time interim captions (works with zero API keys!)
  - Silent-gain 16kHz PCM16 WAV recorder with adaptive noise-floor VAD + Groq Whisper (`whisper-large-v3-turbo`) / `faster-whisper` support
  - Automatic echo guard pauses microphone listening while Mentor speaks
- **Smart Multi-Brain Reasoning**:
  - Supports **Gemini 2.5 Flash**, **Groq Llama 3.3**, **OpenAI**, **Local Ollama**, and a **Context-Aware Bilingual Offline Engine**
  - Configure keys directly from the **AI Setup** button in the web UI (`POST /api/settings/keys`)
- **Automation Built-In**:
  - **Auto-Loop Voice Mode**: Hands-free continuous conversation loop
  - **1-Tap Guided Routines**: 4-7-8 Stress Reset, 5-4-3-2-1 Grounding, Morning Check-In, Evening Wind-Down
  - **Daily Check-In Scheduler**: Browser notifications at your chosen morning & evening times
- **Deterministic Pre-LLM Crisis Guardrail (< 15 ms)**:
  - Regex + local TF-IDF `LogisticRegression` classifier routes crisis utterances directly to Indian helplines (**Tele-MANAS `14416`**, **Vandrevala Foundation `1860-2662-345`**, **iCall `9152987821`**, **AASRA `9820466627`**)
- **Zero-Knowledge Privacy**:
  - PII scrubbing (`scrub_pii`), AES-256-GCM / authenticated CTR encrypted ephemeral RAM/Redis memory, 15-min TTL, immediate wipe on disconnect, and zero raw transcript persistence

---

## Tests & Benchmarks

```powershell
cd mentor\backend
C:\Python313\python.exe -m unittest discover -s tests -p "test_*.py" -v

cd ..\
C:\Python313\python.exe ml\evaluate_emotion.py --baseline --output_dir ml\reports
C:\Python313\python.exe ml\benchmark_pipeline.py
```
