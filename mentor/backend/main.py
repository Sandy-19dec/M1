"""
Mentor — FastAPI Application Entry Point.

Supports running either:
  - from `mentor/backend/`: `uvicorn main:app --reload`
  - from `mentor/`:         `uvicorn backend.main:app --reload`

WebSocket Voice Pipeline:
  Client audio (WAV/WebM/PCM) or text -> STT -> Safety Guardrail (<15ms)
  -> Emotion Classifier -> LLM (sentence streaming) -> TTS (per-sentence MP3) -> Client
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

# Ensure `backend/` is importable regardless of working directory
_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from config import get_settings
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
    EmotionLabel,
    EmotionResult,
    FeedbackRequest,
    FeedbackResponse,
    Language,
    LatencyMetrics,
    SessionEndRequest,
    SessionStartRequest,
    SessionStartResponse,
    TextTurnRequest,
    WSMessageType,
)
from pipeline.emotion import classify_emotion
from pipeline.llm import stream_response
from pipeline.safety import HELPLINES, check_safety, get_crisis_response
from pipeline.stt import transcribe
from pipeline.tts import synthesize_to_bytes
from utils.crypto import hash_identity, hash_session_id
from utils.logger import get_logger
from utils.pii import scrub_pii

log = get_logger(__name__)
settings = get_settings()

_STATIC_DIR = _BACKEND_DIR / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    log.info("Mentor backend starting", extra={"version": settings.app_version})
    await init_db()
    yield
    log.info("Mentor backend shutting down")


app = FastAPI(
    title="Mentor API",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
) -> bool:
    """
    Execute Safety -> Emotion -> Streaming LLM -> Pipelined TTS for one turn.
    Returns True if a normal turn completed, False if crisis guardrail intercepted.
    """
    # Stage 2: Deterministic Pre-LLM Safety & Crisis Guardrail (< 15ms)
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
        audio_bytes = await synthesize_to_bytes(crisis_text, language)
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

    # Stage 3: Emotion Classifier
    emotion = await classify_emotion(user_text)
    await record_turn_emotion(session_id, emotion.label.value, emotion.confidence)

    await _send_json(ws, WSMessageType.EMOTION, {
        "label": emotion.label.value,
        "confidence": emotion.confidence,
        "raw_scores": emotion.raw_scores,
        "model_used": emotion.model_used,
        "duration_ms": emotion.duration_ms,
    })

    # Stage 4 & 5: Pipelined Sentence-Streaming LLM -> TTS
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
            audio_bytes = await synthesize_to_bytes(sentence, language)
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

    # Update encrypted ephemeral conversation memory
    await append_history(session_id, "user", scrubbed_input)
    await append_history(session_id, "assistant", full_response)
    return True


# ---------------------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_embedded_ui():
    """Serve the built-in zero-build Voice Orb UI when opening the backend directly."""
    index_file = _STATIC_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return JSONResponse({"service": "Mentor API", "status": "ok"})


@app.get("/health")
async def health_check() -> dict:
    return {"status": "ok", "version": settings.app_version}


@app.post("/api/session/start", response_model=SessionStartResponse)
async def session_start(req: SessionStartRequest) -> SessionStartResponse:
    """
    Create an ephemeral session and an unrelated salted-hashed DB record.
    Zero linkage between `users` and `sessions`.
    """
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
        turn_count=0,
    )

    log.info("Session started", extra={"language": req.language.value})
    return SessionStartResponse(
        session_id=session_id,
        anon_session_hash=anon_hash,
        language=req.language,
    )


@app.post("/api/session/end")
async def session_end(req: SessionEndRequest) -> dict:
    """Persist anonymized session metrics (no transcripts) and wipe ephemeral state."""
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
    """Store explicit post-session helpfulness score against anon_session_hash."""
    anon_hash = hash_session_id(req.session_id)
    await record_feedback(anon_session_hash=anon_hash, helpful=req.helpful)
    await clear_session(req.session_id)
    log.info("Session feedback recorded", extra={"helpful": req.helpful})
    return FeedbackResponse(ok=True)


@app.post("/api/turn/text")
async def rest_text_turn(req: TextTurnRequest) -> dict:
    """
    Synchronous JSON endpoint for testing/benchmarking the Safety -> Emotion -> LLM
    pipeline without WebSocket audio.
    """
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
    async for sentence in stream_response(clean_text, history, req.language, emotion):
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
    """Admin analytics view: proves zero raw transcript or identity access."""
    return await get_anonymized_analytics()


# ---------------------------------------------------------------------------
# WebSocket — Full-Duplex Voice Loop
# ---------------------------------------------------------------------------

@app.websocket("/ws/{session_id}")
async def voice_websocket(websocket: WebSocket, session_id: str, language: str = "en") -> None:
    """
    Full-duplex WebSocket voice pipeline.

    Client -> Server:
      - Binary frames: audio bytes for the current speech utterance
      - Text {"type": "audio_end"}: process buffered utterance audio through pipeline
      - Text {"type": "text_input", "payload": {"text": "..."}}: process text turn directly
      - Text {"type": "set_language", "payload": {"language": "en"|"hi"}}: switch language
      - Text {"type": "session_end"}: finalize & wipe ephemeral state

    Server -> Client:
      - Text JSON envelopes: transcript, emotion, crisis, agent_chunk, agent_text, latency, tts_done, error
      - Binary frames: complete MP3 audio buffers (one per synthesized sentence)
    """
    await websocket.accept()
    lang = Language.HI if language == "hi" else Language.EN
    anon_hash = hash_session_id(session_id)
    await create_session_record(anon_session_hash=anon_hash, language=lang.value)

    audio_buffer = bytearray()
    turn_count = 0
    finalized = False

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

            # --- Binary frame: accumulate audio for current utterance ---
            if "bytes" in message and message["bytes"]:
                # Cap single utterance buffer at 4 MB to protect RAM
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
                await set_meta(session_id, turn_count=turn_count, language=lang.value)
                await _send_json(websocket, WSMessageType.TRANSCRIPT, {
                    "text": scrub_pii(user_text),
                    "language": lang.value,
                    "duration_ms": 0.0,
                })
                await _process_text_turn(
                    ws=websocket,
                    session_id=session_id,
                    anon_hash=anon_hash,
                    user_text=user_text,
                    language=lang,
                    stt_ms=0.0,
                    t_turn_start=t_turn,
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
                        "detail": "Could not transcribe audio. Check GROQ_API_KEY or use text/SpeechRecognition.",
                    })
                    continue

                turn_count += 1
                await set_meta(session_id, turn_count=turn_count, language=lang.value)
                await _send_json(websocket, WSMessageType.TRANSCRIPT, {
                    "text": scrub_pii(user_text),
                    "language": stt_result.language_detected,
                    "duration_ms": stt_result.duration_ms,
                })
                await _process_text_turn(
                    ws=websocket,
                    session_id=session_id,
                    anon_hash=anon_hash,
                    user_text=user_text,
                    language=lang,
                    stt_ms=stt_result.duration_ms,
                    t_turn_start=t_turn,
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
