"""F3 step 2 — request classes chat / rag / code: the rule and its k-means cross-check (pure, numpy only)."""

from __future__ import annotations

from itertools import permutations

import numpy as np

CLASSES = ("chat", "rag", "code")
RAG_MIN_PROMPT = 2048  # long prompt (retrieved context) …
RAG_MAX_OUT = 100  # … and a short answer
THRESHOLDS = (1024, 2048, 4096)  # sensitivity check on the prompt threshold


def classify(source: str, in_tok: int, out_tok: int, rag_min_prompt: int = RAG_MIN_PROMPT) -> str:
    """azure-code → code; long prompt + short output → rag; everything else → chat."""
    if source == "azure-code":
        return "code"
    if in_tok >= rag_min_prompt and out_tok <= RAG_MAX_OUT:
        return "rag"
    return "chat"


def kmeans(x: np.ndarray, k: int = 3, iters: int = 50, seed: int = 0) -> np.ndarray:
    """Plain Lloyd k-means, k-means++-style spread init. Returns one cluster id per row."""
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    for _ in range(k - 1):
        d2 = np.min([((x - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    c = np.array(centers)
    for _ in range(iters):
        labels = ((x[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
        new = np.array([x[labels == j].mean(0) if (labels == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return labels


def agreement(labels: np.ndarray, rule: np.ndarray, k: int = 3) -> float:
    """Share of rows where cluster id and rule class match, under the best one-to-one cluster→class mapping.

    labels: ints 0..k-1 · rule: ints 0..k-1 (index into CLASSES).
    """
    table = np.zeros((k, k), dtype=np.int64)
    np.add.at(table, (labels, rule), 1)
    best = max(sum(table[i, p[i]] for i in range(k)) for p in permutations(range(k)))
    return float(best) / len(labels)
