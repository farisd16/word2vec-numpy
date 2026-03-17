import numpy as np
from collections import Counter


class Vocabulary:
    def __init__(self, tokens, min_count=5):
        self.word_counts = Counter(tokens)
        self.words = [w for w, c in self.word_counts.items() if c >= min_count]

        self.word_to_idx = {w: i for i, w in enumerate(self.words)}
        self.idx_to_word = {i: w for w, i in self.word_to_idx.items()}

        self.vocab_size = len(self.words)

        freqs = np.array([self.word_counts[w] for w in self.words], dtype=np.float64)
        alpha = 0.75

        self.neg_sampling_dist = freqs**alpha
        self.neg_sampling_dist /= self.neg_sampling_dist.sum()

    def encode(self, tokens):
        return [self.word_to_idx[w] for w in tokens if w in self.word_to_idx]

    def sample_negatives(self, k):
        return np.random.choice(
            self.vocab_size, size=k, p=self.neg_sampling_dist, replace=False
        )
