"""
Mentor — Pydantic request/response and pipeline schemas.
"""
from __future__ import annotations
from enum import Enum
import uuid
from pydantic import BaseModel, Field


class Language(str, Enum):
    EN = "en"
    HI = "hi"


class VoiceGender(str, Enum):
    FEMALE = "female"  # She
    MALE = "male"      # He


class ChatMode(str, Enum):
    FREE_TALK = "free_talk"  # Open friendly conversation on any topic
    SUPPORT = "support"      # Focused emotional reflection & grounding


class EmotionLabel(str, Enum):
    ANXIOUS = "anxious"
    SAD = "sad"
    FRUSTRATED = "frustrated"
    OVERWHELMED = "overwhelmed"
    CALM = "calm"
    HAPPY = "happy"
    CONFUSED = "confused"
    NEUTRAL = "neutral"


class WSMessageType(str, Enum):
    # Client -> Server
    AUDIO_CHUNK = "audio_chunk"
    AUDIO_END = "audio_end"
    TEXT_INPUT = "text_input"
    SET_LANGUAGE = "set_language"
    SET_PERSONA = "set_persona"
    SESSION_END = "session_end"
    # Server -> Client
    TRANSCRIPT = "transcript"
    EMOTION = "emotion"
    CRISIS = "crisis"
    AGENT_CHUNK = "agent_chunk"
    AGENT_TEXT = "agent_text"
    PERSONA_UPDATED = "persona_updated"
    TTS_AUDIO = "tts_audio"
    TTS_DONE = "tts_done"
    LATENCY = "latency"
    ERROR = "error"
    FEEDBACK_PROMPT = "feedback_prompt"


class SessionStartRequest(BaseModel):
    language: Language = Language.EN
    voice_gender: VoiceGender = VoiceGender.FEMALE
    chat_mode: ChatMode = ChatMode.FREE_TALK
    female_name: str = "Maya"
    male_name: str = "Aarav"
    raw_identity: str | None = None
    hashed_identity: str | None = None


class SessionStartResponse(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    anon_session_hash: str
    language: Language
    voice_gender: VoiceGender = VoiceGender.FEMALE
    chat_mode: ChatMode = ChatMode.FREE_TALK
    female_name: str = "Maya"
    male_name: str = "Aarav"


class TextTurnRequest(BaseModel):
    session_id: str
    text: str
    language: Language = Language.EN
    voice_gender: VoiceGender = VoiceGender.FEMALE
    chat_mode: ChatMode = ChatMode.FREE_TALK
    companion_name: str | None = None


class FeedbackRequest(BaseModel):
    session_id: str
    helpful: bool


class FeedbackResponse(BaseModel):
    ok: bool = True


class SessionEndRequest(BaseModel):
    session_id: str


class SettingsUpdateRequest(BaseModel):
    llm_provider: str | None = None
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_url: str | None = None
    ollama_model: str | None = None


class AutomationCheckinRequest(BaseModel):
    morning_time: str = "09:00"
    evening_time: str = "21:30"
    enabled: bool = True
    language: Language = Language.EN


class WSMessage(BaseModel):
    type: WSMessageType
    payload: dict = Field(default_factory=dict)


class STTResult(BaseModel):
    text: str
    language_detected: str = "en"
    duration_ms: float = 0.0
    provider: str = "none"


class EmotionResult(BaseModel):
    label: EmotionLabel = EmotionLabel.NEUTRAL
    confidence: float = 0.0
    raw_scores: dict[str, float] = Field(default_factory=dict)
    duration_ms: float = 0.0
    model_used: str = "fallback"


class SafetyResult(BaseModel):
    is_crisis: bool = False
    matched_pattern: str | None = None
    trigger_source: str | None = None
    confidence: float = 0.0
    duration_ms: float = 0.0


class LatencyMetrics(BaseModel):
    stt_ms: float = 0.0
    safety_ms: float = 0.0
    emotion_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    tts_first_ms: float = 0.0
    e2e_first_audio_ms: float = 0.0
    total_ms: float = 0.0


class PipelineResult(BaseModel):
    stt: STTResult
    safety: SafetyResult
    emotion: EmotionResult | None = None
    llm_response: str | None = None
    latency: LatencyMetrics = Field(default_factory=LatencyMetrics)
