"""
Mentor — Privacy-by-Design & Ephemeral Encryption Tests.
Compatible with both `python -m unittest` and `pytest`.
"""
from __future__ import annotations
import asyncio
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.session import append_history, clear_session, get_history, get_raw_stored_blob
from utils.crypto import decrypt_ephemeral, encrypt_ephemeral, hash_identity, hash_session_id
from utils.pii import scrub_pii


class TestPrivacyDesign(unittest.TestCase):
    def test_pii_scrubbing(self) -> None:
        raw = "My name is Rahul and my phone is +91 9876543210 and email is rahul@example.com"
        cleaned = scrub_pii(raw)
        self.assertNotIn("Rahul", cleaned)
        self.assertNotIn("9876543210", cleaned)
        self.assertNotIn("rahul@example.com", cleaned)
        self.assertIn("[PHONE]", cleaned)
        self.assertIn("[EMAIL]", cleaned)
        self.assertIn("[NAME]", cleaned)

    def test_salted_hashing_irreversible_and_deterministic(self) -> None:
        h1 = hash_identity("+919876543210")
        h2 = hash_identity("+919876543210")
        s1 = hash_session_id("session-123")
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)
        self.assertNotIn("9876543210", h1)
        self.assertNotEqual(s1, h1)

    def test_ephemeral_encryption_roundtrip(self) -> None:
        secret = "I feel anxious about my family expectations"
        token = encrypt_ephemeral(secret)
        self.assertNotIn(secret, token)
        self.assertEqual(decrypt_ephemeral(token), secret)

    def test_session_encrypted_at_rest_and_wiped_on_end(self) -> None:
        async def _run() -> None:
            sid = "privacy-test-session"
            await append_history(sid, "user", "Call me Priya on 9876543210, I feel sad")
            raw_blob = await get_raw_stored_blob(sid)
            self.assertIsNotNone(raw_blob)
            self.assertNotIn("sad", raw_blob or "")
            self.assertNotIn("9876543210", raw_blob or "")

            history = await get_history(sid)
            self.assertEqual(len(history), 1)
            self.assertNotIn("9876543210", history[0]["content"])
            self.assertNotIn("Priya", history[0]["content"])

            await clear_session(sid)
            self.assertIsNone(await get_raw_stored_blob(sid))
            self.assertEqual(await get_history(sid), [])

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
