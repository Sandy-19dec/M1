"""
Mentor — Zero-Knowledge Pseudonymized Persistent Store.

Supports:
  - PostgreSQL (SQLAlchemy 2.x + asyncpg) in Docker / production
  - Automatic local SQLite fallback (sqlite3 stdlib via asyncio.to_thread) when
    PostgreSQL or SQLAlchemy is unavailable locally.

Database Privacy Contract:
  users    -> user_id (UUID), hashed_identity (salted SHA-256), preferred_language.
  sessions -> anon_session_hash (salted SHA-256), detected_emotions, dominant_emotion,
              avg_emotion_confidence, helpful_score, language, turn_count, timestamps.
              ZERO foreign key or link back to users.user_id.
  curated_training_samples -> anonymized emotion-tag + reflection pattern pairs for Phase 2.
  transcripts -> NEVER stored in any persistent table.
"""
from __future__ import annotations
import asyncio
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any
import uuid

from config import get_settings
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()

_USE_SQLALCHEMY = False
_engine: Any = None
_AsyncSessionLocal: Any = None
_sqlite_path: Path = Path(settings.sqlite_fallback_path)

try:
    from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, func, select  # type: ignore
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine  # type: ignore
    from sqlalchemy.orm import DeclarativeBase  # type: ignore

    class Base(DeclarativeBase):
        pass

    class UserModel(Base):
        __tablename__ = "users"
        user_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
        hashed_identity = Column(String(64), unique=True, nullable=True, index=True)
        preferred_language = Column(String(5), default="en", nullable=False)
        created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    class SessionModel(Base):
        __tablename__ = "sessions"
        id = Column(Integer, primary_key=True, autoincrement=True)
        anon_session_hash = Column(String(64), unique=True, nullable=False, index=True)
        detected_emotions = Column(Text, default="[]", nullable=False)
        dominant_emotion = Column(String(32), default="neutral", nullable=False)
        avg_emotion_confidence = Column(Float, default=0.0, nullable=False)
        helpful_score = Column(Boolean, nullable=True)
        language = Column(String(5), default="en", nullable=False)
        turn_count = Column(Integer, default=0, nullable=False)
        created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
        ended_at = Column(DateTime(timezone=True), nullable=True)

    class CrisisEventModel(Base):
        __tablename__ = "crisis_events"
        id = Column(Integer, primary_key=True, autoincrement=True)
        anon_session_hash = Column(String(64), nullable=False, index=True)
        trigger_source = Column(String(32), default="regex", nullable=False)
        matched_pattern = Column(Text, nullable=True)
        created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    class CuratedSampleModel(Base):
        """Phase 2 fine-tuning dataset curation — NO raw transcripts, NO user_id."""
        __tablename__ = "curated_training_samples"
        id = Column(Integer, primary_key=True, autoincrement=True)
        anon_session_hash = Column(String(64), nullable=False, index=True)
        emotion_sequence = Column(Text, default="[]", nullable=False)
        dominant_emotion = Column(String(32), default="neutral", nullable=False)
        language = Column(String(5), default="en", nullable=False)
        helpful_score = Column(Boolean, nullable=True)
        reflection_summary = Column(Text, default="", nullable=False)
        created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    _HAS_SQLALCHEMY = True
except ImportError:
    _HAS_SQLALCHEMY = False


def _init_sqlite_sync(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    hashed_identity TEXT UNIQUE,
                    preferred_language TEXT NOT NULL DEFAULT 'en',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    anon_session_hash TEXT UNIQUE NOT NULL,
                    detected_emotions TEXT NOT NULL DEFAULT '[]',
                    dominant_emotion TEXT NOT NULL DEFAULT 'neutral',
                    avg_emotion_confidence REAL NOT NULL DEFAULT 0.0,
                    helpful_score INTEGER,
                    language TEXT NOT NULL DEFAULT 'en',
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    ended_at TEXT
                );
                CREATE TABLE IF NOT EXISTS crisis_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    anon_session_hash TEXT NOT NULL,
                    trigger_source TEXT NOT NULL DEFAULT 'regex',
                    matched_pattern TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS curated_training_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    anon_session_hash TEXT NOT NULL,
                    emotion_sequence TEXT NOT NULL DEFAULT '[]',
                    dominant_emotion TEXT NOT NULL DEFAULT 'neutral',
                    language TEXT NOT NULL DEFAULT 'en',
                    helpful_score INTEGER,
                    reflection_summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )


async def init_db() -> None:
    """Initialise Postgres when reachable, otherwise initialise local SQLite fallback."""
    global _USE_SQLALCHEMY, _engine, _AsyncSessionLocal
    if _HAS_SQLALCHEMY and settings.database_url.startswith("postgresql"):
        try:
            engine = create_async_engine(
                settings.database_url,
                echo=settings.debug,
                pool_pre_ping=True,
                connect_args={"timeout": 2},
            )
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            _engine = engine
            _AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
            _USE_SQLALCHEMY = True
            log.info("PostgreSQL database initialised")
            return
        except Exception as exc:
            log.info("PostgreSQL unavailable — using local SQLite store", extra={"reason": str(exc)})

    _USE_SQLALCHEMY = False
    await asyncio.to_thread(_init_sqlite_sync, _sqlite_path)
    log.info("SQLite database initialised", extra={"path": str(_sqlite_path)})


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def upsert_user(hashed_identity: str, preferred_language: str) -> str:
    """Create or return UUID for an authenticated/pseudonymized user (auth service only)."""
    if _USE_SQLALCHEMY and _AsyncSessionLocal is not None:
        async with _AsyncSessionLocal() as db:
            res = await db.execute(select(UserModel).where(UserModel.hashed_identity == hashed_identity))
            user = res.scalar_one_or_none()
            if user is None:
                user = UserModel(
                    user_id=str(uuid.uuid4()),
                    hashed_identity=hashed_identity,
                    preferred_language=preferred_language,
                )
                db.add(user)
                await db.commit()
            return user.user_id

    def _sync() -> str:
        with closing(sqlite3.connect(_sqlite_path)) as conn:
            with conn:
                row = conn.execute(
                    "SELECT user_id FROM users WHERE hashed_identity = ?", (hashed_identity,)
                ).fetchone()
                if row:
                    return str(row[0])
                uid = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO users (user_id, hashed_identity, preferred_language, created_at) VALUES (?, ?, ?, ?)",
                    (uid, hashed_identity, preferred_language, _now_iso()),
                )
                return uid

    return await asyncio.to_thread(_sync)


async def create_session_record(anon_session_hash: str, language: str) -> None:
    """Insert an anonymized session record (zero link to user_id)."""
    if _USE_SQLALCHEMY and _AsyncSessionLocal is not None:
        async with _AsyncSessionLocal() as db:
            res = await db.execute(
                select(SessionModel).where(SessionModel.anon_session_hash == anon_session_hash)
            )
            if res.scalar_one_or_none() is None:
                db.add(SessionModel(anon_session_hash=anon_session_hash, language=language))
                await db.commit()
        return

    def _sync() -> None:
        with closing(sqlite3.connect(_sqlite_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sessions (anon_session_hash, language, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (anon_session_hash, language, _now_iso()),
                )

    await asyncio.to_thread(_sync)


async def finalize_session_record(
    anon_session_hash: str,
    emotions: list[dict[str, Any]],
    turn_count: int,
    language: str,
) -> None:
    """
    Update anonymized session analytics and curate an anonymized Phase 2 training
    sample (emotion trajectory + non-PII pattern summary — zero raw transcripts).
    """
    labels = [e.get("label", "neutral") for e in emotions]
    confs = [float(e.get("confidence", 0.0)) for e in emotions]
    dominant = Counter(labels).most_common(1)[0][0] if labels else "neutral"
    avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
    emotions_json = json.dumps(emotions)
    summary = (
        f"bilingual_session({language}); turns={turn_count}; "
        f"trajectory={'->'.join(labels) if labels else 'none'}; dominant={dominant}"
    )

    if _USE_SQLALCHEMY and _AsyncSessionLocal is not None:
        async with _AsyncSessionLocal() as db:
            res = await db.execute(
                select(SessionModel).where(SessionModel.anon_session_hash == anon_session_hash)
            )
            sess = res.scalar_one_or_none()
            if sess is None:
                sess = SessionModel(anon_session_hash=anon_session_hash, language=language)
                db.add(sess)
            sess.detected_emotions = emotions_json
            sess.dominant_emotion = dominant
            sess.avg_emotion_confidence = avg_conf
            sess.turn_count = turn_count
            sess.ended_at = datetime.now(timezone.utc)
            if turn_count > 0:
                db.add(
                    CuratedSampleModel(
                        anon_session_hash=anon_session_hash,
                        emotion_sequence=json.dumps(labels),
                        dominant_emotion=dominant,
                        language=language,
                        helpful_score=sess.helpful_score,
                        reflection_summary=summary,
                    )
                )
            await db.commit()
        return

    def _sync() -> None:
        with closing(sqlite3.connect(_sqlite_path)) as conn:
            with conn:
                conn.execute(
                    """
                    UPDATE sessions
                    SET detected_emotions = ?, dominant_emotion = ?, avg_emotion_confidence = ?,
                        turn_count = ?, ended_at = ?
                    WHERE anon_session_hash = ?
                    """,
                    (emotions_json, dominant, avg_conf, turn_count, _now_iso(), anon_session_hash),
                )
                if turn_count > 0:
                    row = conn.execute(
                        "SELECT helpful_score FROM sessions WHERE anon_session_hash = ?",
                        (anon_session_hash,),
                    ).fetchone()
                    helpful_val = row[0] if row else None
                    conn.execute(
                        """
                        INSERT INTO curated_training_samples
                            (anon_session_hash, emotion_sequence, dominant_emotion, language, helpful_score, reflection_summary, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (anon_session_hash, json.dumps(labels), dominant, language, helpful_val, summary, _now_iso()),
                    )

    await asyncio.to_thread(_sync)


async def record_feedback(anon_session_hash: str, helpful: bool) -> None:
    """Save post-session helpful_score against anon_session_hash."""
    if _USE_SQLALCHEMY and _AsyncSessionLocal is not None:
        async with _AsyncSessionLocal() as db:
            res = await db.execute(
                select(SessionModel).where(SessionModel.anon_session_hash == anon_session_hash)
            )
            sess = res.scalar_one_or_none()
            if sess is not None:
                sess.helpful_score = helpful
            res2 = await db.execute(
                select(CuratedSampleModel).where(
                    CuratedSampleModel.anon_session_hash == anon_session_hash
                )
            )
            for sample in res2.scalars().all():
                sample.helpful_score = helpful
            await db.commit()
        return

    def _sync() -> None:
        val = 1 if helpful else 0
        with closing(sqlite3.connect(_sqlite_path)) as conn:
            with conn:
                conn.execute(
                    "UPDATE sessions SET helpful_score = ? WHERE anon_session_hash = ?",
                    (val, anon_session_hash),
                )
                conn.execute(
                    "UPDATE curated_training_samples SET helpful_score = ? WHERE anon_session_hash = ?",
                    (val, anon_session_hash),
                )

    await asyncio.to_thread(_sync)


async def record_crisis_event(
    anon_session_hash: str, trigger_source: str, matched_pattern: str | None
) -> None:
    """Log anonymized safety guardrail trigger (no raw utterance stored)."""
    if _USE_SQLALCHEMY and _AsyncSessionLocal is not None:
        async with _AsyncSessionLocal() as db:
            db.add(
                CrisisEventModel(
                    anon_session_hash=anon_session_hash,
                    trigger_source=trigger_source,
                    matched_pattern=matched_pattern,
                )
            )
            await db.commit()
        return

    def _sync() -> None:
        with closing(sqlite3.connect(_sqlite_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO crisis_events (anon_session_hash, trigger_source, matched_pattern, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (anon_session_hash, trigger_source, matched_pattern, _now_iso()),
                )

    await asyncio.to_thread(_sync)


async def get_anonymized_analytics() -> dict[str, Any]:
    """
    Admin / ML pipeline view: returns ONLY aggregated, anonymized metrics.
    Zero access to user identities or raw transcripts.
    """
    if _USE_SQLALCHEMY and _AsyncSessionLocal is not None:
        async with _AsyncSessionLocal() as db:
            res = await db.execute(select(SessionModel))
            sessions = res.scalars().all()
            crisis_res = await db.execute(select(CrisisEventModel))
            crisis_count = len(crisis_res.scalars().all())
            dist = Counter(s.dominant_emotion for s in sessions if s.turn_count > 0)
            scored = [s.helpful_score for s in sessions if s.helpful_score is not None]
            helpful_rate = round(sum(1 for x in scored if x) / len(scored), 4) if scored else None
            return {
                "total_sessions": len(sessions),
                "total_turns": sum(s.turn_count for s in sessions),
                "emotion_distribution": dict(dist),
                "helpful_rate": helpful_rate,
                "crisis_triggers_count": crisis_count,
                "raw_transcripts_stored": 0,
            }

    def _sync() -> dict[str, Any]:
        with closing(sqlite3.connect(_sqlite_path)) as conn:
            rows = conn.execute(
                "SELECT dominant_emotion, helpful_score, turn_count FROM sessions"
            ).fetchall()
            crisis_count = conn.execute("SELECT COUNT(*) FROM crisis_events").fetchone()[0]
        dist = Counter(r[0] for r in rows if r[2] and r[2] > 0)
        scored = [r[1] for r in rows if r[1] is not None]
        helpful_rate = round(sum(1 for x in scored if x) / len(scored), 4) if scored else None
        return {
            "total_sessions": len(rows),
            "total_turns": sum(int(r[2] or 0) for r in rows),
            "emotion_distribution": dict(dist),
            "helpful_rate": helpful_rate,
            "crisis_triggers_count": int(crisis_count),
            "raw_transcripts_stored": 0,
        }

    return await asyncio.to_thread(_sync)
