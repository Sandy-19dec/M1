"""
Mentor — Centralised configuration.
Supports live reloading when API keys are updated via the Setup UI.
"""
from __future__ import annotations
from functools import lru_cache
import os
from pathlib import Path

from pydantic import Field

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict  # type: ignore

    _HAS_PYDANTIC_SETTINGS = True
except ImportError:
    from pydantic import BaseModel as BaseSettings  # type: ignore

    SettingsConfigDict = None  # type: ignore
    _HAS_PYDANTIC_SETTINGS = False

ENV_FILE_PATH = Path(__file__).resolve().parent / ".env"


def _load_dotenv_into_environ(override: bool = False) -> None:
    """Load key=value pairs from backend/.env (or workspace root .env)."""
    candidates = [ENV_FILE_PATH, Path(".env"), Path(__file__).resolve().parent.parent / ".env"]
    for candidate in candidates:
        if candidate.is_file():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                val = v.strip().strip('"').strip("'")
                if override:
                    os.environ[key] = val
                else:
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
            env_file=str(ENV_FILE_PATH),
            env_file_encoding="utf-8",
            extra="ignore",
        )

    # App
    app_name: str = Field(default_factory=lambda: _env_str("APP_NAME", "Mentor"))
    app_version: str = "1.1.0"
    debug: bool = Field(default_factory=lambda: _env_bool("DEBUG", False))

    # Cloud & Local AI Keys / Endpoints
    groq_api_key: str = Field(default_factory=lambda: _env_str("GROQ_API_KEY", ""))
    gemini_api_key: str = Field(default_factory=lambda: _env_str("GEMINI_API_KEY", ""))
    openai_api_key: str = Field(default_factory=lambda: _env_str("OPENAI_API_KEY", ""))
    deepgram_api_key: str = Field(default_factory=lambda: _env_str("DEEPGRAM_API_KEY", ""))
    ollama_url: str = Field(default_factory=lambda: _env_str("OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = Field(default_factory=lambda: _env_str("OLLAMA_MODEL", "llama3.2"))

    # Redis & Ephemeral Session Store
    redis_url: str = Field(default_factory=lambda: _env_str("REDIS_URL", "redis://localhost:6379/0"))
    session_ttl_seconds: int = Field(default_factory=lambda: _env_int("SESSION_TTL_SECONDS", 900))

    # Database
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

    # Emotion Classifier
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
    enable_hf_emotion: bool = Field(default_factory=lambda: _env_bool("ENABLE_HF_EMOTION", False))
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
    openai_model: str = Field(default_factory=lambda: _env_str("OPENAI_MODEL", "gpt-4o-mini"))
    max_tokens: int = Field(default_factory=lambda: _env_int("MAX_TOKENS", 350))

    # TTS (Female & Male Indian Neural Voices)
    tts_voice_english: str = Field(
        default_factory=lambda: _env_str("TTS_VOICE_ENGLISH", "en-IN-NeerjaNeural")
    )
    tts_voice_hindi: str = Field(
        default_factory=lambda: _env_str("TTS_VOICE_HINDI", "hi-IN-SwaraNeural")
    )
    tts_voice_english_male: str = Field(
        default_factory=lambda: _env_str("TTS_VOICE_ENGLISH_MALE", "en-IN-PrabhatNeural")
    )
    tts_voice_hindi_male: str = Field(
        default_factory=lambda: _env_str("TTS_VOICE_HINDI_MALE", "hi-IN-MadhurNeural")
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
        default_factory=lambda: ["*"]
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    """Reload settings from backend/.env after runtime configuration updates."""
    _load_dotenv_into_environ(override=True)
    get_settings.cache_clear()
    return get_settings()


def save_env_keys(updates: dict[str, str]) -> Settings:
    """Persist API keys/provider settings into backend/.env and reload."""
    existing_lines: list[str] = []
    if ENV_FILE_PATH.is_file():
        existing_lines = ENV_FILE_PATH.read_text(encoding="utf-8").splitlines()
    elif (ENV_FILE_PATH.parent / ".env.example").is_file():
        existing_lines = (ENV_FILE_PATH.parent / ".env.example").read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                new_lines.append(f"{key}={remaining.pop(key)}")
                continue
        new_lines.append(line)

    for key, val in remaining.items():
        new_lines.append(f"{key}={val}")

    ENV_FILE_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return reload_settings()
