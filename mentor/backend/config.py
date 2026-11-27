"""
Mentor — Centralised configuration.
Uses pydantic-settings when installed, with an automatic fallback to
pydantic.BaseModel + .env loader so the app works out-of-the-box.
"""
from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict  # type: ignore

    _HAS_PYDANTIC_SETTINGS = True
except ImportError:
    from pydantic import BaseModel as BaseSettings  # type: ignore

    SettingsConfigDict = None  # type: ignore
    _HAS_PYDANTIC_SETTINGS = False


def _load_dotenv_into_environ() -> None:
    """Load key=value pairs from .env if present (without overriding existing env)."""
    for candidate in [Path(".env"), Path(__file__).parent / ".env", Path(__file__).parent.parent / ".env"]:
        if candidate.is_file():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                val = v.strip().strip('"').strip("'")
                os.environ.setdefault(key, val)
            break


_load_dotenv_into_environ()


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    return int(val) if val is not None else default


def _env_float(key: str, default: float) -> float:
    val = os.environ.get(key)
    return float(val) if val is not None else default


class Settings(BaseSettings):
    if _HAS_PYDANTIC_SETTINGS:
        model_config = SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore",
        )

    # App
    app_name: str = Field(default_factory=lambda: _env_str("APP_NAME", "Mentor"))
    app_version: str = "1.0.0"
    debug: bool = Field(default_factory=lambda: _env_bool("DEBUG", False))

    # API Keys
    groq_api_key: str = Field(default_factory=lambda: _env_str("GROQ_API_KEY", ""))
    gemini_api_key: str = Field(default_factory=lambda: _env_str("GEMINI_API_KEY", ""))
    deepgram_api_key: str = Field(default_factory=lambda: _env_str("DEEPGRAM_API_KEY", ""))

    # Redis & Ephemeral Session Store
    redis_url: str = Field(default_factory=lambda: _env_str("REDIS_URL", "redis://localhost:6379/0"))
    session_ttl_seconds: int = Field(default_factory=lambda: _env_int("SESSION_TTL_SECONDS", 900))

    # Database (Postgres in prod/Docker; SQLite fallback automatically if unreachable)
    database_url: str = Field(
        default_factory=lambda: _env_str(
            "DATABASE_URL", "postgresql+asyncpg://mentor:mentor@localhost:5432/mentor"
        )
    )
    sqlite_fallback_path: str = Field(
        default_factory=lambda: _env_str(
            "SQLITE_FALLBACK_PATH", str(Path(__file__).parent / "mentor_local.db")
        )
    )

    # Emotion Classifier (local fine-tuned model -> HF xlm-roberta/distilroberta -> sklearn fallback)
    emotion_model_name: str = Field(
        default_factory=lambda: _env_str(
            "EMOTION_MODEL_NAME", "j-hartmann/emotion-english-distilroberta-base"
        )
    )
    emotion_local_dir: str = Field(
        default_factory=lambda: _env_str(
            "EMOTION_LOCAL_DIR",
            str(Path(__file__).resolve().parent.parent / "ml" / "models" / "emotion_v1"),
        )
    )
    emotion_confidence_threshold: float = Field(
        default_factory=lambda: _env_float("EMOTION_CONFIDENCE_THRESHOLD", 0.4)
    )

    # STT
    stt_provider: str = Field(default_factory=lambda: _env_str("STT_PROVIDER", "groq"))
    groq_stt_model: str = Field(
        default_factory=lambda: _env_str("GROQ_STT_MODEL", "whisper-large-v3-turbo")
    )
    local_whisper_model: str = Field(default_factory=lambda: _env_str("LOCAL_WHISPER_MODEL", "base"))

    # LLM
    llm_provider: str = Field(default_factory=lambda: _env_str("LLM_PROVIDER", "gemini"))
    gemini_model: str = Field(default_factory=lambda: _env_str("GEMINI_MODEL", "gemini-2.5-flash"))
    groq_llm_model: str = Field(
        default_factory=lambda: _env_str("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
    )
    max_tokens: int = Field(default_factory=lambda: _env_int("MAX_TOKENS", 300))

    # TTS
    tts_voice_english: str = Field(
        default_factory=lambda: _env_str("TTS_VOICE_ENGLISH", "en-IN-NeerjaNeural")
    )
    tts_voice_hindi: str = Field(
        default_factory=lambda: _env_str("TTS_VOICE_HINDI", "hi-IN-SwaraNeural")
    )

    # Privacy & Cryptography
    anon_hash_salt: str = Field(
        default_factory=lambda: _env_str("ANON_HASH_SALT", "change-me-in-production-32-chars!!")
    )
    ephemeral_encryption_key: str = Field(
        default_factory=lambda: _env_str("EPHEMERAL_ENCRYPTION_KEY", "")
    )

    # CORS
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
