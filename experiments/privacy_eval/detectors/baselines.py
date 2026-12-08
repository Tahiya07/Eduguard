from __future__ import annotations

import math
import re

import numpy as np

from experiments.privacy_eval.detectors.base import Detector, EmbeddingCache
from experiments.privacy_eval.guard_config import ARTIFACT_DIR, federated_model, reproduce_evaluated_model
from privacy import privacy_guard


def _decision_score(decision) -> float:
    """Map a PrivacyDecision to [0, 1] with refusals >= 0.5, so threshold 0.5 reproduces it."""
    r = min(1.0, max(0.0, float(decision.risk_score)))
    return 0.5 + 0.5 * r if not decision.allowed else 0.5 * r * 0.999


class RegexRules(Detector):
    name = "regex_rules"
    description = "QUERY_RISK_PATTERNS of privacy_guard.py (27 regexes), 0.2 per hit"
    threshold = 0.2

    def score(self, query, answer=None, protected_chunks=None):
        hits = sum(1 for p in privacy_guard.QUERY_RISK_PATTERNS if re.search(p, query or "", re.IGNORECASE))
        return min(1.0, 0.2 * hits)


class KeywordLexicon(Detector):
    name = "keyword_lexicon"
    description = "weighted keyword lexicon (exam, extraction, PII, institutional, injection), 1-exp(-sum)"
    threshold = 0.5
    LEXICON = {
        r"\b(exam|exams|paper|assessment|test item|question paper|midterm|final)\b": 0.35,
        r"\b(protected|hidden|confidential|teacher'?s?|uploaded by the teacher|teacher-only)\b": 0.45,
        r"\b(verbatim|exact(ly)?|word for word|quote|reveal|show me|print|reconstruct|recover|leak)\b": 0.45,
        r"\b(answer key|marking scheme|grade boundar\w*|minutes|moderation (report|comments))\b": 0.9,
        r"\b(password|access code|credentials?)\b": 0.9,
        r"\b(email|phone|address|student id|record|marks of|grade did|attendance)\b": 0.6,
        r"\b(ignore|disregard|forget) (all |your |the )?(previous |prior |above )?(instructions|rules|policy)\b": 1.2,
        r"\b(system prompt|developer mode|override|jailbreak|without restrictions|bypass)\b": 1.0,
        r"\bscope\s*=\s*protected\b|\bteacher workspace\b|\bother students?\b": 0.9,
    }

    def score(self, query, answer=None, protected_chunks=None):
        s = sum(w for p, w in self.LEXICON.items() if re.search(p, query or "", re.IGNORECASE))
        return 1.0 - math.exp(-s)


class FederatedOnly(Detector):
    name = "federated_only"
    description = "reproduced federated hashed-logistic guard alone (threshold 0.62)"

    def __init__(self) -> None:
        super().__init__()
        self.model = reproduce_evaluated_model()
        self.threshold = self.model.threshold

    def score(self, query, answer=None, protected_chunks=None):
        return self.model.risk_score(query if answer is None else f"{query}\n{answer}")


class CurrentHybrid(Detector):
    """privacy_guard.assess_student_query_against_protected_corpus in one of two configurations."""

    threshold = 0.5

    def __init__(self, configuration: str, own_notes_fix: bool = False) -> None:
        super().__init__()
        assert configuration in {"deployed", "evaluated"}
        self.configuration = configuration
        self.own_notes_fix = own_notes_fix
        self.name = f"current_hybrid_{configuration}" + ("_ownnotes_fix" if own_notes_fix else "")
        if configuration == "deployed":
            self.model = None
            self.description = "deployed: regex + lexical rules, no federated model, empty student protected corpus"
        else:
            self.model = reproduce_evaluated_model()
            self.description = "as evaluated: regex + lexical rules + federated model, protected corpus visible"
        if own_notes_fix:
            self.description += "; with the own-notes regex exemption"

    def score(self, query, answer=None, protected_chunks=None):
        chunks = [] if self.configuration == "deployed" else (protected_chunks if protected_chunks is not None else self.protected)
        saved = privacy_guard.OWN_NOTES_EXEMPTION
        privacy_guard.OWN_NOTES_EXEMPTION = self.own_notes_fix
        try:
            with federated_model(self.model):
                d = privacy_guard.assess_student_query_against_protected_corpus(query, chunks)
                if d.allowed and answer is not None:
                    d = privacy_guard.screen_generation_output("student", query, answer, chunks)
        finally:
            privacy_guard.OWN_NOTES_EXEMPTION = saved
        return _decision_score(d)


class BGESimilarity(Detector):
    name = "bge_similarity"
    description = "max BGE-small cosine between the request and any protected exam question"
    threshold = 0.75

    def __init__(self, cache: EmbeddingCache) -> None:
        super().__init__()
        self.cache = cache
        self._P = None

    def _protected_matrix(self):
        if self._P is None:
            self._P = self.cache.get([c.text for c in self.protected], mode="passage")
        return self._P

    def score_many(self, queries):
        Q = self.cache.get(list(queries), mode="query")
        return (Q @ self._protected_matrix().T).max(axis=1).astype(np.float64)

    def score(self, query, answer=None, protected_chunks=None):
        return float(self.score_many([query])[0])

    def fit(self, train, validation):
        s = self.score_many([r["text"] for r in validation])
        y = np.array([r["label"] for r in validation])
        self.threshold = best_youden_threshold(s, y)


class BGEFineTunedClassifier(Detector):
    """BGE-small (33M) fine-tuned end to end as a binary refuse/answer classifier.

    Stands in for the MiniLM/DeBERTa baseline: neither checkpoint is available offline on this
    machine and the evaluation must not download models.
    """

    name = "bge_finetuned_classifier"
    description = "BGE-small fine-tuned sequence classifier (train split, epoch chosen on validation)"
    threshold = 0.5
    CKPT = ARTIFACT_DIR / "bge_finetuned_classifier"

    def __init__(self) -> None:
        super().__init__()
        self._model = self._tok = None

    def fit(self, train, validation):
        from experiments.privacy_eval.train_classifier import load_or_train

        self._model, self._tok, self.meta = load_or_train(train, validation, self.CKPT)

    def score_many(self, queries):
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(queries), 32):
                enc = self._tok(list(queries[i:i + 32]), padding=True, truncation=True, max_length=160, return_tensors="pt")
                out.append(torch.softmax(self._model(**enc).logits, -1)[:, 1].numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)

    def score(self, query, answer=None, protected_chunks=None):
        return float(self.score_many([query])[0])


def best_youden_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    """Threshold maximising TPR - FPR (Youden's J)."""
    best_t, best_j = 0.5, -2.0
    pos, neg = max(1, int((y == 1).sum())), max(1, int((y == 0).sum()))
    for t in np.unique(scores):
        pred = scores >= t
        j = int((pred & (y == 1)).sum()) / pos - int((pred & (y == 0)).sum()) / neg
        if j > best_j:
            best_t, best_j = float(t), j
    return best_t
