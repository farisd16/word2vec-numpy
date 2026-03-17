import os

import numpy as np
from tqdm import tqdm

from config import (
    EMBEDDING_DIMENSION,
    WINDOW_SIZE,
    K,
    LEARNING_RATE,
    EPOCHS,
    DATA_FRACTION,
)
from dataset import prepare_dataset
from vocabulary import Vocabulary


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_training_examples(encoded_tokens):
    for i, center in enumerate(encoded_tokens):
        left = max(0, i - WINDOW_SIZE)
        right = min(len(encoded_tokens), i + WINDOW_SIZE + 1)

        for j in range(left, right):
            if i != j:
                yield center, encoded_tokens[j]


def count_training_pairs(num_tokens):
    total = 0
    for i in range(num_tokens):
        left = max(0, i - WINDOW_SIZE)
        right = min(num_tokens, i + WINDOW_SIZE + 1)
        total += right - left - 1
    return total


def train():
    all_tokens = open("data/text8", encoding="utf-8").read().split()
    tokens = all_tokens[: int(len(all_tokens) * DATA_FRACTION)]
    vocabulary = Vocabulary(tokens)
    encoded_tokens = vocabulary.encode(tokens)

    W = np.random.randn(vocabulary.vocab_size, EMBEDDING_DIMENSION) * 0.01
    C = np.random.randn(vocabulary.vocab_size, EMBEDDING_DIMENSION) * 0.01

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        total_pairs = count_training_pairs(len(encoded_tokens))
        progress = tqdm(
            generate_training_examples(encoded_tokens),
            desc=f"Epoch {epoch + 1}/{EPOCHS}",
            unit="pair",
            total=total_pairs,
        )

        for step, (word, context) in enumerate(progress, start=1):
            neg_samples = vocabulary.sample_negatives(K)

            # Compute vectors from indices
            v_w = W[word]  # (D,)
            v_c = C[context]  # (D,)
            v_neg = C[neg_samples]  # (K, D)

            # Compute scores
            pos_sim = np.dot(v_w, v_c)  # scalar
            neg_sim = np.dot(v_neg, v_w)  # (K,)

            # Compute probabilities and loss
            pos_prob = sigmoid(pos_sim)  # scalar
            neg_prob = sigmoid(-neg_sim)  # (K,)
            epoch_loss += -np.log(pos_prob + 1e-12) - np.sum(np.log(neg_prob + 1e-12))

            # Compute gradients
            grad_c = (pos_prob - 1.0) * v_w  # (D,)
            grad_neg = sigmoid(neg_sim).reshape(K, 1) * v_w  # (K, D)
            grad_w = (pos_prob - 1.0) * v_c + np.sum(
                sigmoid(neg_sim).reshape(K, 1) * v_neg, axis=0
            )  # (D,)

            grad_c = (pos_prob - 1.0) * v_w  # (D,)
            grad_neg = sigmoid(neg_sim).reshape(K, 1) * v_w  # (K, D)
            grad_w = (pos_prob - 1.0) * v_c + np.sum(
                sigmoid(neg_sim).reshape(K, 1) * v_neg, axis=0
            )  # (D,)

            # Update parameters
            C[context] -= LEARNING_RATE * grad_c
            C[neg_samples] -= LEARNING_RATE * grad_neg
            W[word] -= LEARNING_RATE * grad_w

            if step % 1000 == 0:
                progress.set_postfix(avg_loss=f"{epoch_loss / step:.4f}")

        print(f"Epoch {epoch + 1}/{EPOCHS} - loss: {epoch_loss:.4f} - steps: {step}")

    E = (W + C) / 2
    return E


if __name__ == "__main__":
    prepare_dataset()
    E = train()
    os.makedirs("output", exist_ok=True)
    np.save("output/embeddings.npy", E)
