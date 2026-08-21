"""Naive Bayes spam classifier (pure Python)."""
import math, re
from collections import Counter, defaultdict

def tokens(text: str):
    return re.findall(r"[a-z0-9']+", text.lower())

class SpamDetector:
    def __init__(self, threshold=0.5):
        self.p_word_spam = defaultdict(float)
        self.p_word_ham = defaultdict(float)
        self.p_spam = 0.5
        self.threshold = threshold

    def fit(self, docs, labels):
        spam = [d for d, l in zip(docs, labels) if l == 1]
        ham = [d for d, l in zip(docs, labels) if l == 0]
        self.p_spam = len(spam) / len(docs)
        cs, ch = Counter(), Counter()
        for d in spam:
            cs.update(tokens(d))
        for d in ham:
            ch.update(tokens(d))
        vs, vh = sum(cs.values()), sum(ch.values())
        vocab = set(cs) | set(ch)
        for w in vocab:
            self.p_word_spam[w] = (cs[w] + 1) / (vs + len(vocab))
            self.p_word_ham[w] = (ch[w] + 1) / (vh + len(vocab))

    def predict(self, doc):
        log_spam = math.log(self.p_spam)
        log_ham = math.log(1 - self.p_spam)
        for w in tokens(doc):
            log_spam += math.log(self.p_word_spam.get(w, 1e-6))
            log_ham += math.log(self.p_word_ham.get(w, 1e-6))
        p = 1 / (1 + math.exp(log_ham - log_spam))
        return int(p >= self.threshold), p
