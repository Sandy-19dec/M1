---
title: Mentor Voice AI
emoji: "\U0001F399\uFE0F"
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# M1 — Mentor Bilingual Voice AI Companion

Free-deployable, laptop & mobile PWA voice AI companion supporting **She (Female)** & **He (Male)** neural voices, **Free Talk** & **Emotional Care** modes, English/Hindi/Hinglish code-switching, deterministic pre-LLM crisis guardrails, and zero-knowledge ephemeral privacy.

---

## Launch Free & Use Anywhere (3 Free Options)

### 1. Deploy Free on Render (No Credit Card, HTTPS + WebSockets)
Click below to deploy directly from `Sandy-19dec/M1`:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Sandy-19dec/M1)

1. Connect your GitHub account on Render.
2. Optionally add `GEMINI_API_KEY` and/or `GROQ_API_KEY` (or leave blank and enter them later inside the web UI's **AI Setup** button).
3. Render gives you a permanent `https://mentor-voice-ai.onrender.com` URL that works on **both laptop and mobile anywhere**.

### 2. Deploy Free on Hugging Face Spaces (16 GB RAM Free, No Credit Card)
1. Create a new Space at https://huggingface.co/new-space (`SDK: Docker`).
2. Push or mirror this repository (`Dockerfile` + `README.md` at repo root are already configured for port `7860`).
3. Add optional `GEMINI_API_KEY` / `GROQ_API_KEY` in Space Settings -> Variables & Secrets.

### 3. Instant Free Public HTTPS Link From Your Laptop (Zero Signup)
Double-click `mentor/start_public.bat` (or run `C:\Python313\python.exe mentor\start_public.py`).
- Uses Windows built-in `ssh` (`localhost.run`) to give you a live public **`https://....lhr.life`** link + QR code immediately—use it from your phone anywhere on 4G/5G or Wi-Fi!
- Or run `mentor/start_mentor.bat` for local Wi-Fi + laptop mode (`http://localhost:8000` & `https://<LAN-IP>:8443`).
