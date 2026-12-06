"""
Mentor — FastAPI Application Entry Point.

Supports:
  - Embedded Laptop & Mobile PWA Voice UI at `/`
  - Dual-stack HTTP (8000) + HTTPS LAN (8443) via `start_mentor.py`
  - Live AI Brain & Key configuration (`/api/capabilities`, `/api/settings/keys`)
  - Mobile QR pairing (`/api/qr`) + Guided Automation Routines (`/api/automation/routines`)
  - Full-duplex WebSocket pipeline (`/ws/{session_id}`)
"""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
import time
from typing import AsyncGenerator
import uuid

_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from config import get_settings, save_env_keys
from memory.db import (
    create_session_record,
    finalize_session_record,
    get_anonymized_analytics,
    init_db,
    record_crisis_event,
    record_feedback,
    upsert_user,
)
from memory.session import (
    append_history,
    clear_session,
    get_history,
    get_meta,
    get_session_emotions,
    record_turn_emotion,
    set_meta,
)
from models.schemas import (
    AutomationCheckinRequest,
    ChatMode,
    FeedbackRequest,
    FeedbackResponse,
    Language,
    LatencyMetrics,
    SessionEndRequest,
    SessionStartRequest,
    SessionStartResponse,
    SettingsUpdateRequest,
    TextTurnRequest,
    VoiceGender,
    WSMessageType,
)
from pipeline.emotion import classify_emotion
from pipeline.llm import detect_active_llm_name, extract_companion_rename_command, stream_response
from pipeline.safety import HELPLINES, check_safety, get_crisis_response
from pipeline.stt import has_valid_groq_stt, transcribe
from pipeline.tts import synthesize_to_bytes
from utils.crypto import hash_identity, hash_session_id
from utils.logger import get_logger
from utils.pii import scrub_pii
from utils.qr import render_qr_svg
from utils.tls import get_lan_ip

log = get_logger(__name__)

_STATIC_DIR = _BACKEND_DIR / "static"
_CERTS_DIR = _BACKEND_DIR / ".certs"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    s = get_settings()
    log.info("Mentor backend starting", extra={"version": s.app_version})
    await init_db()
    yield
    log.info("Mentor backend shutting down")


app = FastAPI(
    title="Mentor API",
    version="1.1.0",
    lifespan=lifespan,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _send_json(ws: WebSocket, msg_type: WSMessageType, payload: dict) -> None:
    await ws.send_text(json.dumps({"type": msg_type.value, "payload": payload}, ensure_ascii=False))


async def _process_text_turn(
    ws: WebSocket,
    session_id: str,
    anon_hash: str,
    user_text: str,
    language: Language,
    stt_ms: float,
    t_turn_start: float,
    voice_gender: VoiceGender = VoiceGender.FEMALE,
    chat_mode: ChatMode = ChatMode.FREE_TALK,
    companion_name: str = "Maya",
) -> bool:
    """Execute Safety -> Emotion -> Streaming LLM -> Pipelined TTS for one turn."""
    safety = check_safety(user_text, language=language.value)

    if safety.is_crisis:
        crisis_text = get_crisis_response(language=language.value)
        await record_crisis_event(
            anon_session_hash=anon_hash,
            trigger_source=safety.trigger_source or "regex",
            matched_pattern=safety.matched_pattern,
        )
        await _send_json(ws, WSMessageType.CRISIS, {
            "text": crisis_text,
            "trigger_source": safety.trigger_source,
            "safety_ms": safety.duration_ms,
            "helplines": HELPLINES,
        })
        t_tts = time.monotonic()
        audio_bytes = await synthesize_to_bytes(crisis_text, language, voice_gender)
        tts_ms = round((time.monotonic() - t_tts) * 1000, 2)
        if audio_bytes:
            await ws.send_bytes(audio_bytes)
        total_ms = round((time.monotonic() - t_turn_start) * 1000, 2)
        await _send_json(ws, WSMessageType.LATENCY, LatencyMetrics(
            stt_ms=stt_ms,
            safety_ms=safety.duration_ms,
            emotion_ms=0.0,
            llm_ttft_ms=0.0,
            tts_first_ms=tts_ms,
            e2e_first_audio_ms=total_ms,
            total_ms=total_ms,
        ).model_dump())
        await _send_json(ws, WSMessageType.TTS_DONE, {"crisis": True})
        return False

    emotion = await classify_emotion(user_text)
    await record_turn_emotion(session_id, emotion.label.value, emotion.confidence)

    await _send_json(ws, WSMessageType.EMOTION, {
        "label": emotion.label.value,
        "confidence": emotion.confidence,
        "raw_scores": emotion.raw_scores,
        "model_used": emotion.model_used,
        "duration_ms": emotion.duration_ms,
    })

    history = await get_history(session_id)
    scrubbed_input = scrub_pii(user_text)

    tts_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
    full_response_parts: list[str] = []
    timings: dict[str, float] = {
        "llm_ttft_ms": 0.0,
        "tts_first_ms": 0.0,
        "e2e_first_audio_ms": 0.0,
    }

    async def _llm_producer() -> None:
        t_llm_start = time.monotonic()
        idx = 0
        try:
            async for sentence in stream_response(
                user_text=scrubbed_input,
                conversation_history=history,
                language=language,
                emotion=emotion,
                voice_gender=voice_gender,
                chat_mode=chat_mode,
                companion_name=companion_name,
            ):
                if idx == 0:
                    timings["llm_ttft_ms"] = round((time.monotonic() - t_llm_start) * 1000, 2)
                full_response_parts.append(sentence)
                await _send_json(ws, WSMessageType.AGENT_CHUNK, {"text": sentence, "index": idx})
                await tts_queue.put((idx, sentence))
                idx += 1
        finally:
            await tts_queue.put(None)

    async def _tts_consumer() -> None:
        while True:
            item = await tts_queue.get()
            if item is None:
                break
            idx, sentence = item
            t_tts = time.monotonic()
            audio_bytes = await synthesize_to_bytes(sentence, language, voice_gender)
            synth_ms = round((time.monotonic() - t_tts) * 1000, 2)
            if idx == 0:
                timings["tts_first_ms"] = synth_ms
                timings["e2e_first_audio_ms"] = round((time.monotonic() - t_turn_start) * 1000, 2)
            if audio_bytes:
                await ws.send_bytes(audio_bytes)

    await asyncio.gather(_llm_producer(), _tts_consumer())

    full_response = " ".join(full_response_parts).strip()
    total_ms = round((time.monotonic() - t_turn_start) * 1000, 2)

    await _send_json(ws, WSMessageType.AGENT_TEXT, {"text": full_response})
    await _send_json(ws, WSMessageType.LATENCY, LatencyMetrics(
        stt_ms=round(stt_ms, 2),
        safety_ms=safety.duration_ms,
        emotion_ms=emotion.duration_ms,
        llm_ttft_ms=timings["llm_ttft_ms"],
        tts_first_ms=timings["tts_first_ms"],
        e2e_first_audio_ms=timings["e2e_first_audio_ms"] or total_ms,
        total_ms=total_ms,
    ).model_dump())
    await _send_json(ws, WSMessageType.TTS_DONE, {"crisis": False})

    await append_history(session_id, "user", scrubbed_input)
    await append_history(session_id, "assistant", full_response)
    return True


def _get_mobile_url(request: Request) -> str:
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    # If running on a public cloud / tunnel domain, share that public URL directly!
    if host and not host.startswith("localhost") and not host.startswith("127.0.0.1"):
        if host.endswith(":8000") or host.endswith(":8443") or "." in host.split(":")[0]:
            if proto == "https" or any(d in host for d in ("onrender.com", "hf.space", "koyeb.app", "railway.app", "lhr.life", "trycloudflare.com")):
                return f"https://{host.split(':')[0]}" if not host.endswith(":8443") else f"https://{host}"
    lan_ip = get_lan_ip()
    has_tls = (_CERTS_DIR / "mentor-cert.pem").is_file() and (_CERTS_DIR / "mentor-key.pem").is_file()
    if has_tls:
        return f"https://{lan_ip}:8443"
    port = request.url.port or 8000
    return f"http://{lan_ip}:{port}"


# ---------------------------------------------------------------------------
# Static PWA & Web App Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_embedded_ui():
    index_file = _STATIC_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return JSONResponse({"service": "Mentor API", "status": "ok"})


@app.get("/manifest.json")
async def serve_pwa_manifest():
    return JSONResponse({
        "name": "Mentor — Emotion-Aware Voice Companion",
        "short_name": "Mentor",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0a0a0f",
        "theme_color": "#7c6af7",
        "orientation": "portrait",
        "icons": [
            {
                "src": "/icon.svg",
                "sizes": "any",
                "type": "image/svg+xml",
                "purpose": "any maskable",
            }
        ],
    })


@app.get("/sw.js")
async def serve_service_worker():
    sw_file = _STATIC_DIR / "sw.js"
    if sw_file.is_file():
        return FileResponse(sw_file, media_type="application/javascript")
    return Response("", media_type="application/javascript")


@app.get("/icon.svg")
async def serve_icon():
    icon_file = _STATIC_DIR / "icon.svg"
    if icon_file.is_file():
        return FileResponse(icon_file, media_type="image/svg+xml")
    return Response("", media_type="image/svg+xml")


@app.get("/health")
async def health_check() -> dict:
    s = get_settings()
    return {"status": "ok", "version": s.app_version}


# ---------------------------------------------------------------------------
# Capabilities, Setup & Mobile QR Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/capabilities")
async def get_capabilities(request: Request) -> dict:
    s = get_settings()
    llm_name = await detect_active_llm_name()
    lan_ip = get_lan_ip()
    mobile_url = _get_mobile_url(request)
    return {
        "stt_server_ready": has_valid_groq_stt(),
        "stt_mode": "Groq Whisper (whisper-large-v3-turbo)" if has_valid_groq_stt() else "Browser Live Speech + Audio Fallback",
        "llm_name": llm_name,
        "llm_provider": s.llm_provider,
        "has_gemini_key": bool(s.gemini_api_key and not s.gemini_api_key.startswith("AI...") and len(s.gemini_api_key) > 12),
        "has_groq_key": has_valid_groq_stt(),
        "has_openai_key": bool(s.openai_api_key and not s.openai_api_key.startswith("sk-...") and len(s.openai_api_key) > 12),
        "ollama_url": s.ollama_url,
        "ollama_model": s.ollama_model,
        "lan_ip": lan_ip,
        "laptop_url": "http://localhost:8000",
        "mobile_url": mobile_url,
        "tls_ready": (_CERTS_DIR / "mentor-cert.pem").is_file(),
    }


@app.post("/api/settings/keys")
async def update_runtime_keys(req: SettingsUpdateRequest) -> dict:
    """Save user-provided AI keys/provider into backend/.env and hot-reload settings."""
    updates: dict[str, str] = {}
    if req.llm_provider:
        updates["LLM_PROVIDER"] = req.llm_provider.strip()
    if req.gemini_api_key is not None and req.gemini_api_key.strip():
        updates["GEMINI_API_KEY"] = req.gemini_api_key.strip()
    if req.groq_api_key is not None and req.groq_api_key.strip():
        updates["GROQ_API_KEY"] = req.groq_api_key.strip()
    if req.openai_api_key is not None and req.openai_api_key.strip():
        updates["OPENAI_API_KEY"] = req.openai_api_key.strip()
    if req.ollama_url is not None and req.ollama_url.strip():
        updates["OLLAMA_URL"] = req.ollama_url.strip()
    if req.ollama_model is not None and req.ollama_model.strip():
        updates["OLLAMA_MODEL"] = req.ollama_model.strip()

    if updates:
        save_env_keys(updates)
    llm_name = await detect_active_llm_name()
    return {
        "ok": True,
        "llm_name": llm_name,
        "stt_server_ready": has_valid_groq_stt(),
    }


@app.get("/api/qr")
async def get_mobile_qr(request: Request, url: str | None = None) -> Response:
    target = url or _get_mobile_url(request)
    svg = render_qr_svg(target)
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/automation/routines")
async def get_automation_routines() -> dict:
    """Guided automated wellness workflows available across laptop & mobile."""
    return {
        "routines": [
            {
                "id": "calm_478",
                "title": "4-7-8 Stress Reset",
                "en_prompt": "Guide me through a quick 4-7-8 breathing exercise to calm down right now.",
                "hi_prompt": "Abhi mujhe shant karne ke liye ek quick 4-7-8 breathing exercise guide karo.",
            },
            {
                "id": "ground_54321",
                "title": "5-4-3-2-1 Grounding",
                "en_prompt": "Help me do a 5-4-3-2-1 grounding exercise because my mind is racing.",
                "hi_prompt": "Mera dimaag bahut tez chal raha hai, mujhe 5-4-3-2-1 grounding karao.",
            },
            {
                "id": "morning_checkin",
                "title": "Morning Check-In",
                "en_prompt": "Let's do a 1-minute morning emotional check-in and set one gentle priority for today.",
                "hi_prompt": "Chaliye aaj subah ka 1-minute check-in karte hain aur ek gentle priority set karte hain.",
            },
            {
                "id": "evening_unwind",
                "title": "Evening Wind-Down",
                "en_prompt": "Help me unload today's stress and wind down so I can sleep peacefully tonight.",
                "hi_prompt": "Aaj ka sara stress halka karne aur achi neend ke liye wind down karne mein help karo.",
            },
        ]
    }


@app.post("/api/automation/checkin")
async def save_checkin_schedule(req: AutomationCheckinRequest) -> dict:
    return {
        "ok": True,
        "schedule": req.model_dump(),
        "note": "Schedule synced cleanly; browser notifications trigger reminders on your device.",
    }


# ---------------------------------------------------------------------------
# Session & Pipeline REST Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/session/start", response_model=SessionStartResponse)
async def session_start(req: SessionStartRequest) -> SessionStartResponse:
    if req.raw_identity:
        await upsert_user(hash_identity(req.raw_identity), req.language.value)
    elif req.hashed_identity:
        await upsert_user(req.hashed_identity, req.language.value)

    session_id = str(uuid.uuid4())
    anon_hash = hash_session_id(session_id)

    await create_session_record(anon_session_hash=anon_hash, language=req.language.value)
    await set_meta(
        session_id,
        anon_session_hash=anon_hash,
        language=req.language.value,
        voice_gender=req.voice_gender.value,
        chat_mode=req.chat_mode.value,
        female_name=req.female_name,
        male_name=req.male_name,
        turn_count=0,
    )
    return SessionStartResponse(
        session_id=session_id,
        anon_session_hash=anon_hash,
        language=req.language,
        voice_gender=req.voice_gender,
        chat_mode=req.chat_mode,
        female_name=req.female_name,
        male_name=req.male_name,
    )


@app.post("/api/session/end")
async def session_end(req: SessionEndRequest) -> dict:
    meta = await get_meta(req.session_id)
    anon_hash = meta.get("anon_session_hash") or hash_session_id(req.session_id)
    emotions = await get_session_emotions(req.session_id)
    turn_count = int(meta.get("turn_count", len(emotions)))
    language = str(meta.get("language", "en"))

    await finalize_session_record(
        anon_session_hash=anon_hash,
        emotions=emotions,
        turn_count=turn_count,
        language=language,
    )
    await clear_session(req.session_id)
    return {"ok": True}


@app.post("/api/session/feedback", response_model=FeedbackResponse)
async def session_feedback(req: FeedbackRequest) -> FeedbackResponse:
    anon_hash = hash_session_id(req.session_id)
    await record_feedback(anon_session_hash=anon_hash, helpful=req.helpful)
    await clear_session(req.session_id)
    return FeedbackResponse(ok=True)


@app.post("/api/turn/text")
async def rest_text_turn(req: TextTurnRequest) -> dict:
    t0 = time.monotonic()
    clean_text = scrub_pii(req.text)
    safety = check_safety(clean_text, language=req.language.value)
    if safety.is_crisis:
        anon_hash = hash_session_id(req.session_id)
        await record_crisis_event(
            anon_session_hash=anon_hash,
            trigger_source=safety.trigger_source or "regex",
            matched_pattern=safety.matched_pattern,
        )
        return {
            "is_crisis": True,
            "response": get_crisis_response(req.language.value),
            "helplines": HELPLINES,
            "safety": safety.model_dump(),
            "latency_ms": round((time.monotonic() - t0) * 1000, 2),
        }

    emotion = await classify_emotion(clean_text)
    history = await get_history(req.session_id)
    parts: list[str] = []
    t_llm = time.monotonic()
    ttft_ms = 0.0
    async for sentence in stream_response(
        clean_text,
        history,
        req.language,
        emotion,
        voice_gender=req.voice_gender,
        chat_mode=req.chat_mode,
        companion_name=req.companion_name or ("Maya" if req.voice_gender == VoiceGender.FEMALE else "Aarav"),
    ):
        if not parts:
            ttft_ms = round((time.monotonic() - t_llm) * 1000, 2)
        parts.append(sentence)
    reply = " ".join(parts).strip()

    await append_history(req.session_id, "user", clean_text)
    await append_history(req.session_id, "assistant", reply)
    await record_turn_emotion(req.session_id, emotion.label.value, emotion.confidence)

    return {
        "is_crisis": False,
        "emotion": emotion.model_dump(),
        "response": reply,
        "safety": safety.model_dump(),
        "llm_ttft_ms": ttft_ms,
        "latency_ms": round((time.monotonic() - t0) * 1000, 2),
    }


@app.get("/api/analytics/summary")
async def analytics_summary() -> dict:
    return await get_anonymized_analytics()


# ---------------------------------------------------------------------------
# WebSocket — Full-Duplex Voice Loop
# ---------------------------------------------------------------------------

@app.websocket("/ws/{session_id}")
async def voice_websocket(
    websocket: WebSocket,
    session_id: str,
    language: str = "en",
    voice_gender: str = "female",
    chat_mode: str = "free_talk",
    female_name: str = "Maya",
    male_name: str = "Aarav",
) -> None:
    await websocket.accept()
    lang = Language.HI if language == "hi" else Language.EN
    gender = VoiceGender.MALE if voice_gender == "male" else VoiceGender.FEMALE
    mode = ChatMode.SUPPORT if chat_mode == "support" else ChatMode.FREE_TALK
    female_nm = (female_name or "Maya").strip()[:24]
    male_nm = (male_name or "Aarav").strip()[:24]
    anon_hash = hash_session_id(session_id)
    await create_session_record(anon_session_hash=anon_hash, language=lang.value)

    audio_buffer = bytearray()
    turn_count = 0
    finalized = False

    def _active_name() -> str:
        return female_nm if gender == VoiceGender.FEMALE else male_nm

    async def _handle_rename_if_present(user_text: str, stt_ms: float, t_turn_start: float) -> bool:
        nonlocal gender, female_nm, male_nm
        cmd = extract_companion_rename_command(user_text)
        if not cmd:
            return False
        new_name, target_gender = cmd
        if target_gender == "female":
            gender = VoiceGender.FEMALE
            female_nm = new_name
        elif target_gender == "male":
            gender = VoiceGender.MALE
            male_nm = new_name
        else:
            if gender == VoiceGender.FEMALE:
                female_nm = new_name
            else:
                male_nm = new_name

        await set_meta(session_id, voice_gender=gender.value, female_name=female_nm, male_name=male_nm)
        await _send_json(websocket, WSMessageType.PERSONA_UPDATED, {
            "voice_gender": gender.value,
            "female_name": female_nm,
            "male_name": male_nm,
            "active_name": _active_name(),
        })
        if lang == Language.HI:
            reply = f"Bilkul! Aaj se mera naam {new_name} hai. Bataiye, hum kis baare mein baat karein?"
        else:
            reply = f"Love that name! From now on, you can call me {new_name}. What would you like to talk about?"

        await _send_json(websocket, WSMessageType.AGENT_TEXT, {"text": reply})
        t_tts = time.monotonic()
        audio_bytes = await synthesize_to_bytes(reply, lang, gender)
        tts_ms = round((time.monotonic() - t_tts) * 1000, 2)
        if audio_bytes:
            await websocket.send_bytes(audio_bytes)
        total_ms = round((time.monotonic() - t_turn_start) * 1000, 2)
        await _send_json(websocket, WSMessageType.LATENCY, LatencyMetrics(
            stt_ms=round(stt_ms, 2),
            safety_ms=0.0,
            emotion_ms=0.0,
            llm_ttft_ms=0.0,
            tts_first_ms=tts_ms,
            e2e_first_audio_ms=total_ms,
            total_ms=total_ms,
        ).model_dump())
        await _send_json(websocket, WSMessageType.TTS_DONE, {"crisis": False})
        await append_history(session_id, "user", scrub_pii(user_text))
        await append_history(session_id, "assistant", reply)
        return True

    async def _finalize() -> None:
        nonlocal finalized
        if finalized:
            return
        finalized = True
        emotions = await get_session_emotions(session_id)
        await finalize_session_record(
            anon_session_hash=anon_hash,
            emotions=emotions,
            turn_count=turn_count,
            language=lang.value,
        )
        await clear_session(session_id)

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"]:
                if len(audio_buffer) < 4_000_000:
                    audio_buffer.extend(message["bytes"])
                continue

            if "text" not in message:
                continue

            try:
                ctrl = json.loads(message["text"])
            except json.JSONDecodeError:
                continue

            msg_type = ctrl.get("type")
            payload = ctrl.get("payload") or {}

            if msg_type == WSMessageType.SET_LANGUAGE.value:
                lang = Language.HI if payload.get("language") == "hi" else Language.EN
                await set_meta(session_id, language=lang.value)
                continue

            if msg_type == WSMessageType.SET_PERSONA.value:
                if "voice_gender" in payload:
                    gender = VoiceGender.MALE if payload["voice_gender"] == "male" else VoiceGender.FEMALE
                if "chat_mode" in payload:
                    mode = ChatMode.SUPPORT if payload["chat_mode"] == "support" else ChatMode.FREE_TALK
                if payload.get("female_name"):
                    female_nm = str(payload["female_name"]).strip()[:24]
                if payload.get("male_name"):
                    male_nm = str(payload["male_name"]).strip()[:24]
                await set_meta(
                    session_id,
                    voice_gender=gender.value,
                    chat_mode=mode.value,
                    female_name=female_nm,
                    male_name=male_nm,
                )
                continue

            if msg_type == WSMessageType.SESSION_END.value:
                await _finalize()
                await _send_json(websocket, WSMessageType.FEEDBACK_PROMPT, {"session_id": session_id})
                break

            if msg_type == WSMessageType.TEXT_INPUT.value:
                user_text = str(payload.get("text", "")).strip()
                if not user_text:
                    continue
                t_turn = time.monotonic()
                turn_count += 1
                stt_ms = float(payload.get("stt_ms", 0.0))
                await set_meta(session_id, turn_count=turn_count, language=lang.value)
                await _send_json(websocket, WSMessageType.TRANSCRIPT, {
                    "text": scrub_pii(user_text),
                    "language": lang.value,
                    "duration_ms": stt_ms,
                })
                if await _handle_rename_if_present(user_text, stt_ms, t_turn):
                    continue
                await _process_text_turn(
                    ws=websocket,
                    session_id=session_id,
                    anon_hash=anon_hash,
                    user_text=user_text,
                    language=lang,
                    stt_ms=stt_ms,
                    t_turn_start=t_turn,
                    voice_gender=gender,
                    chat_mode=mode,
                    companion_name=_active_name(),
                )
                continue

            if msg_type == WSMessageType.AUDIO_END.value:
                audio_data = bytes(audio_buffer)
                audio_buffer.clear()
                if len(audio_data) < 256:
                    await _send_json(websocket, WSMessageType.TTS_DONE, {"empty": True})
                    continue

                t_turn = time.monotonic()
                stt_result = await transcribe(audio_data, language_hint=lang.value)
                user_text = stt_result.text.strip()
                if not user_text:
                    await _send_json(websocket, WSMessageType.ERROR, {
                        "detail": "Could not hear clear speech from audio. Tap the orb again or enable Browser Live Speech.",
                    })
                    continue

                turn_count += 1
                await set_meta(session_id, turn_count=turn_count, language=lang.value)
                await _send_json(websocket, WSMessageType.TRANSCRIPT, {
                    "text": scrub_pii(user_text),
                    "language": stt_result.language_detected,
                    "duration_ms": stt_result.duration_ms,
                })
                if await _handle_rename_if_present(user_text, stt_result.duration_ms, t_turn):
                    continue
                await _process_text_turn(
                    ws=websocket,
                    session_id=session_id,
                    anon_hash=anon_hash,
                    user_text=user_text,
                    language=lang,
                    stt_ms=stt_result.duration_ms,
                    t_turn_start=t_turn,
                    voice_gender=gender,
                    chat_mode=mode,
                    companion_name=_active_name(),
                )

    except WebSocketDisconnect:
        log.info("WebSocket disconnected")
    except Exception as exc:
        log.error("WebSocket pipeline error", extra={"error": str(exc)})
        try:
            await _send_json(websocket, WSMessageType.ERROR, {"detail": "Pipeline error occurred."})
        except Exception:
            pass
    finally:
        await _finalize()
