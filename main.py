"""Demo: train on labeled mail and classify it."""
from spam_detector import SpamDetector

if __name__ == "__main__":
    docs = [
        "win free money now click here", "claim your prize today urgent",
        "meeting rescheduled to 3pm tomorrow", "project report attached please review",
        "cheap pills discount offer limited time", "lunch at the cafe on friday?",
    ]
    labels = [1, 1, 0, 0, 1, 0]
    m = SpamDetector()
    m.fit(docs, labels)
    for d in docs:
        pred, p = m.predict(d)
        print(f"{'SPAM' if pred else 'ham '} (p={p:.2f})  {d}")
