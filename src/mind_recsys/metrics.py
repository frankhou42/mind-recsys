from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def mrr(labels: Sequence[int]) -> float:
    for rank, label in enumerate(labels, 1):
        if label:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(labels: Sequence[int], k: int) -> float:
    actual = sum(label / math.log2(rank + 2) for rank, label in enumerate(labels[:k]))
    ideal_labels = sorted(labels, reverse=True)
    ideal = sum(label / math.log2(rank + 2) for rank, label in enumerate(ideal_labels[:k]))
    return actual / ideal if ideal else 0.0


def latency_summary(samples_ms: Sequence[float]) -> dict[str, float]:
    values = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "mean_ms": float(values.mean()),
    }

