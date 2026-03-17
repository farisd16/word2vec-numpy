import argparse

import numpy as np

from config import DATA_FRACTION
from vocabulary import Vocabulary


def load_vocabulary(data_path, data_fraction):
    all_tokens = open(data_path, encoding="utf-8").read().split()
    tokens = all_tokens[: int(len(all_tokens) * data_fraction)]
    return Vocabulary(tokens)


def load_embeddings(embeddings_path):
    return np.load(embeddings_path)


def nearest_neighbors(word, embeddings, vocabulary, top_k=10):
    if word not in vocabulary.word_to_idx:
        raise ValueError(f"Word '{word}' not found in vocabulary.")

    if embeddings.shape[0] != vocabulary.vocab_size:
        raise ValueError(
            "Embedding row count does not match vocabulary size. "
            f"embeddings={embeddings.shape[0]}, vocab={vocabulary.vocab_size}"
        )

    query_idx = vocabulary.word_to_idx[word]
    query_vector = embeddings[query_idx]

    emb_norm = np.linalg.norm(embeddings, axis=1) + 1e-12
    query_norm = np.linalg.norm(query_vector) + 1e-12

    similarities = (embeddings @ query_vector) / (emb_norm * query_norm)
    similarities[query_idx] = -np.inf

    neighbor_indices = np.argsort(similarities)[::-1][:top_k]
    return [
        (vocabulary.idx_to_word[i], float(similarities[i])) for i in neighbor_indices
    ]


def analogy(a, b, c, embeddings, vocabulary, top_k=10):
    for word in (a, b, c):
        if word not in vocabulary.word_to_idx:
            raise ValueError(f"Word '{word}' not found in vocabulary.")

    if embeddings.shape[0] != vocabulary.vocab_size:
        raise ValueError(
            "Embedding row count does not match vocabulary size. "
            f"embeddings={embeddings.shape[0]}, vocab={vocabulary.vocab_size}"
        )

    idx_a = vocabulary.word_to_idx[a]
    idx_b = vocabulary.word_to_idx[b]
    idx_c = vocabulary.word_to_idx[c]

    query_vector = embeddings[idx_a] - embeddings[idx_b] + embeddings[idx_c]

    emb_norm = np.linalg.norm(embeddings, axis=1) + 1e-12
    query_norm = np.linalg.norm(query_vector) + 1e-12
    similarities = (embeddings @ query_vector) / (emb_norm * query_norm)

    similarities[idx_a] = -np.inf
    similarities[idx_b] = -np.inf
    similarities[idx_c] = -np.inf

    neighbor_indices = np.argsort(similarities)[::-1][:top_k]
    return [
        (vocabulary.idx_to_word[i], float(similarities[i])) for i in neighbor_indices
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Find nearest neighbors in trained Word2Vec embeddings"
    )
    parser.add_argument(
        "word", nargs="?", help="Query word for nearest-neighbor search"
    )
    parser.add_argument(
        "--top-k", type=int, default=10, help="Number of neighbors to return"
    )
    parser.add_argument(
        "--embeddings", default="output/embeddings.npy", help="Path to .npy embeddings"
    )
    parser.add_argument(
        "--data", default="data/text8", help="Path to tokenized training corpus"
    )
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=DATA_FRACTION,
        help="Fraction of corpus to use for rebuilding vocabulary (must match training)",
    )
    parser.add_argument(
        "--analogy",
        nargs=3,
        metavar=("A", "B", "C"),
        help="Solve analogy A - B + C (example: --analogy king man woman)",
    )
    args = parser.parse_args()

    vocabulary = load_vocabulary(args.data, args.data_fraction)
    embeddings = load_embeddings(args.embeddings)

    if args.analogy is not None:
        a, b, c = args.analogy
        neighbors = analogy(a, b, c, embeddings, vocabulary, top_k=args.top_k)
        print(f"Analogy: {a} - {b} + {c}")
        print(f"Top {args.top_k} candidates:")
    else:
        if not args.word:
            parser.error("Provide a query word or use --analogy A B C")
        neighbors = nearest_neighbors(
            args.word, embeddings, vocabulary, top_k=args.top_k
        )
        print(f"Query: {args.word}")
        print(f"Top {args.top_k} nearest neighbors:")

    for rank, (neighbor, score) in enumerate(neighbors, start=1):
        print(f"{rank:>2}. {neighbor:<20} cosine={score:.4f}")


if __name__ == "__main__":
    main()
