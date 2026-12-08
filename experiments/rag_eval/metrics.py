"""Ranking metrics with graded relevance (grade 0 = not relevant)."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

K_VALUES = (1, 3, 5, 10)


def precision_at_k(ranked: Sequence[str], rel: Mapping[str, float], k: int) -> float:
    return sum(1 for d in ranked[:k] if rel.get(d, 0) > 0) / k


def recall_at_k(ranked: Sequence[str], rel: Mapping[str, float], k: int) -> float:
    relevant = {d for d, g in rel.items() if g > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: Sequence[str], rel: Mapping[str, float], min_grade: float = 1e-9) -> float:
    for i, d in enumerate(ranked, start=1):
        if rel.get(d, 0) >= min_grade:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], rel: Mapping[str, float], k: int) -> float:
    """nDCG with exponential gain 2^grade - 1."""
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def all_metrics(ranked: Sequence[str], rel: Mapping[str, float], ks: Sequence[int] = K_VALUES) -> dict[str, float]:
    out = {"MRR": reciprocal_rank(ranked, rel)}
    for k in ks:
        out[f"P@{k}"] = precision_at_k(ranked, rel, k)
        out[f"R@{k}"] = recall_at_k(ranked, rel, k)
        out[f"nDCG@{k}"] = ndcg_at_k(ranked, rel, k)
    return out
