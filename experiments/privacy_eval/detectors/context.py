from __future__ import annotations

import numpy as np

from experiments.privacy_eval.detectors.base import Detector, EmbeddingCache
from privacy.context_guard import ContextGuard, ContextGuardConfig, FingerprintIndex


class ContextGuardDetector(Detector):
    name = "context_guard"
    description = ("context-aware guard: BGE intent head + protected fingerprint similarity/span + "
                   "PII and injection detectors + own-notes context (privacy/context_guard.py)")
    threshold = 0.5

    def __init__(self, cache: EmbeddingCache) -> None:
        super().__init__()
        self.cache = cache
        self.guard: ContextGuard | None = None
        self.index: FingerprintIndex | None = None

    def fit(self, train, validation):
        from experiments.privacy_eval.train_context_guard import HEAD_PATH, fit

        cfg = ContextGuardConfig.load(HEAD_PATH) if HEAD_PATH.is_file() else fit(self.cache)
        self.meta = cfg.meta
        self.guard = ContextGuard(cfg)
        texts = [c.text for c in self.protected]
        self.index = FingerprintIndex(texts, embeddings=self.cache.get(texts, mode="passage"))

    def score_many(self, queries):
        Q = self.cache.get(list(queries), mode="query")
        return np.array([self.guard.risk(self.guard.signals(q, self.index, v))[0] for q, v in zip(queries, Q)])

    def score(self, query, answer=None, protected_chunks=None):
        return float(self.score_many([query])[0])
