# Spam Detector

Naive Bayes classifier that distinguishes spam from ham email. Trains on bag-of-words features with Laplace smoothing, logs token probabilities, and predicts with a tunable spam threshold.

## Structure

- `main.py` - Demo: train on labeled mail and classify it.
- `spam_detector.py` - Naive Bayes spam classifier (pure Python).
- `test_spam_detector.py` - Unit tests for the naive Bayes spam detector.

## Run

```bash
python main.py
```

## Tests

```bash
python -m unittest discover
```

No external dependencies required.
