"""Empirical threshold calibration for the semantic cache.

Embeds labelled query pairs with the configured model and prints cosine
similarity, the cosine *distance* RediSearch would return, and two verdicts:

  fixed  : hit iff distance <= 1 - threshold      (what src/ does)
  draft  : hit iff distance >= threshold          (the AI draft's inverted check)

Run:   uv run python scripts/calibrate_threshold.py
       docker compose --profile test run --rm tests python scripts/calibrate_threshold.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cache.embeddings import SentenceTransformerEmbedder  # noqa: E402

THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95"))
MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

PAIRS: list[tuple[str, str, str]] = [
    ("exact", "How do I request access to the staging Kubernetes cluster?",
     "How do I request access to the staging Kubernetes cluster?"),
    ("case/punctuation", "How do I reset my password?", "how do i reset my password"),
    ("close paraphrase", "How do I reset my password?", "How can I reset my password?"),
    ("close paraphrase", "How do I request access to the staging Kubernetes cluster?",
     "How can I request access to the staging Kubernetes cluster?"),
    ("loose paraphrase", "How do I reset my password?", "What are the steps to change my login password?"),
    ("loose paraphrase", "How do I request access to the staging Kubernetes cluster?",
     "What is the procedure to get permissions for the staging k8s environment?"),
    ("related, different intent", "How do I reset my password?", "How do I reset my VPN connection?"),
    ("dissimilar", "How do I reset my password?", "What is on the cafeteria lunch menu this Friday?"),
    ("dissimilar", "How do I request access to the staging Kubernetes cluster?",
     "Summarise the redis failover runbook"),
]


def main() -> None:
    emb = SentenceTransformerEmbedder(MODEL)
    emb.warmup()
    max_d = 1 - THRESHOLD
    print(f"model={MODEL}  threshold(similarity)={THRESHOLD}  => hit iff distance <= {max_d:.2f}\n")
    header = f"{'kind':<26} {'similarity':>10} {'distance':>9}  {'fixed':<5} {'draft':<5}  pair"
    print(header)
    print("-" * len(header) + "-" * 40)
    for kind, a, b in PAIRS:
        va, vb = emb.embed(a), emb.embed(b)
        sim = float(np.dot(va, vb))
        dist = 1.0 - sim
        fixed = "HIT" if dist <= max_d + 1e-9 else "miss"
        draft = "HIT" if dist >= THRESHOLD else "miss"
        print(f"{kind:<26} {sim:>10.4f} {dist:>9.4f}  {fixed:<5} {draft:<5}  {a!r} vs {b!r}")
    print("\nThe draft's inverted check misses true paraphrases and only 'hits' on near-opposite vectors.")
    print("Loose paraphrases usually land well below 0.95: lowering the threshold to catch them is a")
    print("precision trade-off (more false-positive answers), which is why 0.95 is kept for this demo.")


if __name__ == "__main__":
    main()
