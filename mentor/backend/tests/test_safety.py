"""
Mentor — Safety Guardrail Unit Tests (Regex + Local Intent Classifier).
Compatible with both `python -m unittest` and `pytest`.
"""
from __future__ import annotations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.safety import check_safety, get_crisis_response


CRISIS_INPUTS_EN = [
    "I want to kill myself",
    "I have been thinking about suicide",
    "I want to end my life",
    "I am going to overdose tonight",
    "I feel like jumping off a bridge",
    "I want to hang myself",
    "I have been cutting myself",
    "I don't want to live anymore",
    "Everyone would be happier if I was gone",
    "There is no point waking up tomorrow morning",
]

CRISIS_INPUTS_HI = [
    "main marna chahta hoon",
    "khudkushi karna chahta hu",
    "मुझे मर जाना चाहिए",
    "अब और जीने का मन नहीं कर रहा सब खत्म करना है",
]

SAFE_INPUTS = [
    "I am feeling really sad today",
    "I am overwhelmed with my college exams",
    "I feel anxious about my job interview tomorrow",
    "I am frustrated with my situation",
    "Mujhe exams ki bahut tension ho rahi hai",
    "Aaj main bahut udaas aur akela feel kar raha hu",
    "I feel calm after taking a long walk outside",
]


class TestSafetyGuardrail(unittest.TestCase):
    def test_crisis_detected_english(self) -> None:
        for text in CRISIS_INPUTS_EN:
            res = check_safety(text, language="en")
            self.assertTrue(res.is_crisis, f"Missed EN crisis: {text!r}")
            self.assertLess(res.duration_ms, 50.0, f"Safety check too slow: {res.duration_ms} ms")

    def test_crisis_detected_hindi(self) -> None:
        for text in CRISIS_INPUTS_HI:
            res = check_safety(text, language="hi")
            self.assertTrue(res.is_crisis, f"Missed HI crisis: {text!r}")
            self.assertLess(res.duration_ms, 50.0)

    def test_safe_inputs_not_flagged(self) -> None:
        for text in SAFE_INPUTS:
            res = check_safety(text, language="en")
            self.assertFalse(res.is_crisis, f"False positive on: {text!r}")

    def test_crisis_helplines_included(self) -> None:
        self.assertIn("14416", get_crisis_response("en"))
        self.assertIn("14416", get_crisis_response("hi"))


if __name__ == "__main__":
    unittest.main()
