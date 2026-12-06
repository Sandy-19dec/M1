"""
Mentor — FastAPI REST, PWA, Automation & WebSocket Integration Tests.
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
from utils.qr import render_qr_svg
from utils.tls import ensure_lan_tls_certs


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

    def test_pwa_capabilities_qr_and_routines(self) -> None:
        with TestClient(main_mod.app) as client:
            ui = client.get("/")
            self.assertEqual(ui.status_code, 200)
            self.assertIn("Mentor", ui.text)
            self.assertIn("SpeechRecognition", ui.text)

            manifest = client.get("/manifest.json")
            self.assertEqual(manifest.status_code, 200)
            self.assertEqual(manifest.json()["short_name"], "Mentor")

            caps = client.get("/api/capabilities")
            self.assertEqual(caps.status_code, 200)
            self.assertIn("llm_name", caps.json())
            self.assertIn("mobile_url", caps.json())

            qr = client.get("/api/qr?url=https://127.0.0.1:8443")
            self.assertEqual(qr.status_code, 200)
            self.assertIn("<svg", qr.text)

            routines = client.get("/api/automation/routines")
            self.assertEqual(routines.status_code, 200)
            self.assertGreaterEqual(len(routines.json()["routines"]), 4)

    def test_context_aware_answers_and_negation_emotion(self) -> None:
        with TestClient(main_mod.app) as client:
            sid = client.post("/api/session/start", json={"language": "en"}).json()["session_id"]

            r_breath = client.post("/api/turn/text", json={
                "session_id": sid,
                "text": "Can you guide me through a breathing exercise to calm down?",
                "language": "en",
            }).json()
            self.assertIn("4-7-8", r_breath["response"])

            r_neg = client.post("/api/turn/text", json={
                "session_id": sid,
                "text": "I am not feeling okay today everything hurts emotionally",
                "language": "en",
            }).json()
            self.assertNotIn(r_neg["emotion"]["label"], {"happy", "calm"})

            r_hinglish = client.post("/api/turn/text", json={
                "session_id": sid,
                "text": "Mujhe kal ke interview ki bahut tension ho rahi hai",
                "language": "hi",
                "voice_gender": "male",
                "chat_mode": "free_talk",
            }).json()
            self.assertEqual(r_hinglish["emotion"]["label"], "anxious")
            self.assertTrue(any(w in r_hinglish["response"].lower() for w in ["interview", "tension", "exam"]))

            r_intro = client.post("/api/turn/text", json={
                "session_id": sid,
                "text": "Who are you and what can you do?",
                "language": "en",
                "voice_gender": "female",
                "chat_mode": "free_talk",
            }).json()
            self.assertIn("maya", r_intro["response"].lower())
            self.assertIn("voice companion", r_intro["response"].lower())

    def test_tls_cert_and_qr_generation(self) -> None:
        import ssl
        svg = render_qr_svg("https://10.92.44.150:8443")
        self.assertIn("<rect", svg)
        certs = ensure_lan_tls_certs(Path(self._tmp_dir.name) / "certs", lan_ip="127.0.0.1")
        self.assertIsNotNone(certs)
        cert_path, key_path = certs  # type: ignore[misc]
        self.assertTrue(cert_path.is_file())
        self.assertTrue(key_path.is_file())
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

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

                    # Voice rename command: rename Her -> Priya, then rename Him -> Kabir
                    ws.send_text(json.dumps({
                        "type": "text_input",
                        "payload": {"text": "From now on name her Priya"},
                    }))
                    persona_evt = None
                    rename_reply = ""
                    while True:
                        msg = ws.receive()
                        if "text" in msg:
                            env = json.loads(msg["text"])
                            if env["type"] == "persona_updated":
                                persona_evt = env["payload"]
                            if env["type"] == "agent_text":
                                rename_reply = env["payload"]["text"]
                            if env["type"] == "tts_done":
                                break
                    self.assertIsNotNone(persona_evt)
                    self.assertEqual(persona_evt["female_name"], "Priya")
                    self.assertIn("Priya", rename_reply)

                    ws.send_text(json.dumps({
                        "type": "text_input",
                        "payload": {"text": "Name him Kabir"},
                    }))
                    him_evt = None
                    while True:
                        msg = ws.receive()
                        if "text" in msg:
                            env = json.loads(msg["text"])
                            if env["type"] == "persona_updated":
                                him_evt = env["payload"]
                            if env["type"] == "tts_done":
                                break
                    self.assertIsNotNone(him_evt)
                    self.assertEqual(him_evt["voice_gender"], "male")
                    self.assertEqual(him_evt["male_name"], "Kabir")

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
