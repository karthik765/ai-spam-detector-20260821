"""Unit tests for the naive Bayes spam detector."""
import unittest
from spam_detector import SpamDetector, tokens

DOCS = [
    "win free money now click here", "claim your prize today urgent",
    "meeting rescheduled to 3pm tomorrow", "project report attached please review",
    "cheap pills discount offer limited time", "lunch at the cafe on friday?",
]
LABELS = [1, 1, 0, 0, 1, 0]

class TestSpamDetector(unittest.TestCase):
    def setUp(self):
        self.m = SpamDetector()
        self.m.fit(DOCS, LABELS)

    def test_tokens(self):
        self.assertEqual(tokens("Hi! It's 3pm."), ["hi", "it's", "3pm"])

    def test_prior(self):
        self.assertEqual(self.m.p_spam, 0.5)

    def test_predicts_training_docs(self):
        for d, l in zip(DOCS, LABELS):
            self.assertEqual(self.m.predict(d)[0], l)

    def test_threshold_blocks(self):
        m = SpamDetector(threshold=1.0)
        m.fit(DOCS, LABELS)
        self.assertEqual(m.predict("win free money")[0], 0)

if __name__ == "__main__":
    unittest.main()
