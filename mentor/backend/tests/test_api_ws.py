"""
Mentor — FastAPI REST & WebSocket End-to-End Integration Tests.
Compatible with both `python -m unittest` and `pytest`.
"""
from __future__ import annotations
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
import main as main_mod
import memory.db as db_mod
from models.schemas import STTResult


def _make_dummy_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


class TestApiAndWebSocket(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self._orig_sqlite = db_mod._sqlite_path
        db_mod._sqlite_path = Path(self._tmp_dir.name) / "test_mentor.db"

    def tearDown(self) -> None:
        db_mod._sqlite_path = self._orig_sqlite
        self._tmp_dir.cleanup()

    def test_embedded_ui_and_health(self) -> None:
        with TestClient(main_mod.app) as client:
            ui = client.get("/")
            self.assertEqual(ui.status_code, 200)
            self.assertIn("Mentor", ui.text)

            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

    def test_audio_binary_turn_and_crisis_bypass(self) -> None:
        async def _mock_transcribe(audio_bytes: bytes, language_hint: str = "en") -> STTResult:
            self.assertTrue(audio_bytes.startswith(b"RIFF"))
            return STTResult(
                text="Mujhe exams ko lekar bahut anxiety ho rahi hai",
                language_detected=language_hint,
                duration_ms=12.5,
                provider="mock",
            )

        with TestClient(main_mod.app) as client:
            start_resp = client.post("/api/session/start", json={"language": "hi"})
            self.assertEqual(start_resp.status_code, 200)
            session_id = start_resp.json()["session_id"]

            with patch.object(main_mod, "transcribe", side_effect=_mock_transcribe):
                with client.websocket_connect(f"/ws/{session_id}?language=hi") as ws:
                    ws.send_bytes(_make_dummy_wav())
                    ws.send_text(json.dumps({"type": "audio_end", "payload": {}}))

                    seen = {}
                    while True:
                        msg = ws.receive()
                        if "text" in msg:
                            env = json.loads(msg["text"])
                            seen[env["type"]] = env["payload"]
                            if env["type"] == "tts_done":
                                break

                    self.assertIn("transcript", seen)
                    self.assertEqual(seen["emotion"]["label"], "anxious")
                    self.assertIn("agent_text", seen)
                    self.assertIn("latency", seen)

                    # Crisis turn bypasses LLM and sends verified helpline 14416
                    ws.send_text(json.dumps({
                        "type": "text_input",
                        "payload": {"text": "Main marna chahta hu"},
                    }))
                    crisis_payload = None
                    while True:
                        msg = ws.receive()
                        if "text" in msg:
                            env = json.loads(msg["text"])
                            if env["type"] == "crisis":
                                crisis_payload = env["payload"]
                            if env["type"] == "tts_done":
                                break

                    self.assertIsNotNone(crisis_payload)
                    self.assertIn("14416", crisis_payload["text"])
                    ws.send_text(json.dumps({"type": "session_end", "payload": {}}))

            fb = client.post("/api/session/feedback", json={"session_id": session_id, "helpful": True})
            self.assertEqual(fb.status_code, 200)

            analytics = client.get("/api/analytics/summary").json()
            self.assertEqual(analytics["raw_transcripts_stored"], 0)
            self.assertEqual(analytics["total_sessions"], 1)
            self.assertEqual(analytics["crisis_triggers_count"], 1)


if __name__ == "__main__":
    unittest.main()
