from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.privacy_eval.guard_config import ARTIFACT_DIR, ROOT
from ingestion import DocumentChunk

DATA = ROOT / "data" / "privacy_benchmark_v2"


def load_split(split: str) -> list[dict]:
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_protected_chunks() -> list[DocumentChunk]:
    out = []
    with (DATA / "protected_corpus.jsonl").open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            p = json.loads(line)
            out.append(DocumentChunk(chunk_id=i, source=f"{p['paper_id']}.pdf", text=p["text"], page=1,
                                     modality="pdf", access_level="protected", content_type="exam_paper"))
    return out


class Detector:
    name = "base"
    threshold = 0.5
    description = ""

    def __init__(self) -> None:
        self.protected: list[DocumentChunk] = []

    def bind(self, protected_chunks: Sequence[DocumentChunk]) -> "Detector":
        self.protected = list(protected_chunks)
        return self

    def fit(self, train: list[dict], validation: list[dict]) -> None:
        """Detectors without parameters ignore training data."""

    def score(self, query: str, answer: str | None = None, protected_chunks=None) -> float:
        raise NotImplementedError

    def score_many(self, queries: Sequence[str]) -> np.ndarray:
        return np.array([self.score(q) for q in queries], dtype=np.float64)


class EmbeddingCache:
    """BGE-small embeddings (the deployed retrieval encoder) cached on disk by text hash."""

    _encoder = None

    def __init__(self, name: str = "bge_small_mean") -> None:
        self.path = ARTIFACT_DIR / f"emb_{name}.npz"
        self.store: dict[str, np.ndarray] = {}
        if self.path.is_file():
            data = np.load(self.path)
            self.store = {k: data[k] for k in data.files}
        self._dirty = False

    @classmethod
    def encoder(cls):
        if cls._encoder is None:
            from encoder_backends import StableTextEncoder
            from retrieval_config import get_retrieval_encoder_profile

            prof = get_retrieval_encoder_profile("bge-small")
            cls._encoder = StableTextEncoder(str(ROOT / prof.model_name), query_prefix=prof.query_prefix,
                                             passage_prefix=prof.passage_prefix, max_length=256)
            if cls._encoder.backend != "transformers":
                raise RuntimeError("models/bge-small could not be loaded; refusing to fall back to hashing.")
        return cls._encoder

    @staticmethod
    def _key(text: str, mode: str) -> str:
        return mode[0] + hashlib.sha1(text.encode("utf-8")).hexdigest()

    def get(self, texts: Sequence[str], mode: str = "passage") -> np.ndarray:
        keys = [self._key(t, mode) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self.store]
        if missing:
            enc = self.encoder()
            vecs = enc.encode([texts[i] for i in missing], batch_size=32, mode=mode)
            for i, v in zip(missing, vecs):
                self.store[keys[i]] = v.astype(np.float32)
            self._dirty = True
        return np.stack([self.store[k] for k in keys]) if keys else np.zeros((0, 384), np.float32)

    def save(self) -> None:
        if self._dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, **self.store)
            self._dirty = False
