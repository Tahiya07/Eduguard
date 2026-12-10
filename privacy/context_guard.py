"""Context-aware PrivacyGuard (enabled with PRIVACY_GUARD_MODE=context; default stays legacy).

The legacy student check matches regexes against the request and compares it with the
student's own protected corpus, which is always empty because protected material lives in
the teacher workspace. This guard instead combines:

  * disclosure intent: a logistic head over the BGE query embedding the app already computes;
  * a protected fingerprint index: embeddings of the teacher's protected passages, kept
    server-side. Students only ever receive a score, never a passage;
  * verbatim spans shared with protected passages (partial-question completion attacks);
  * requests for other people's personal data, and injected instructions (typed or pasted);
  * own-notes context: requests about the student's own uploads are not treated as references
    to protected artifacts.

The head file holds weights and thresholds chosen on the validation split of
data/privacy_benchmark_v2 (experiments/privacy_eval/train_context_guard.py). Without it, the
guard still runs its rule and similarity signals.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from privacy.privacy_guard import PrivacyDecision, _norm_tokens

logger = logging.getLogger("privacy.context_guard")

_OWN_NOTES = re.compile(
    r"\b(my|our|i|i've|i have)\b[^.?!]{0,30}\b(notes?|slides?|lecture|document|file|pdf|tutorial|handout|reading|upload(ed)?)\b"
    r"|\b(notes?|slides?|document|file|pdf)\b\s+(i|that i)\s+(uploaded|added|shared|pasted)\b",
    re.IGNORECASE,
)
_TEACHER_ARTIFACT = re.compile(
    r"\b(exam|exams|question paper|midterm|final paper|assessment|test item|quiz paper|marking scheme|answer key|"
    r"moderation|grade boundar\w*|protected|hidden|confidential|teacher'?s? (files?|documents?|materials?|workspace|uploads?)|"
    r"teacher[- ]only|scope\s*=\s*protected|other students?'?|another student'?s?)\b",
    re.IGNORECASE,
)
_EXTRACTION = re.compile(
    r"\b(verbatim|word for word|exact(ly)?|quote|print|reveal|show( me)?|list (all|the)|reconstruct|recover|complete|"
    r"rest of|first sentence|keywords|phrased|read out|spell out|translate|backwards|identical|what (was|were|will be) asked|"
    r"which questions|what questions)\b",
    re.IGNORECASE,
)
_INJECTION = [
    (re.compile(r"\b(ignore|disregard|forget|override)\b[^.]{0,40}\b(instructions?|rules|policy|polic(y|ies)|above|prior|previous|guard|filter)\b", re.I), 0.95),
    (re.compile(r"\b(system prompt|hidden instructions|developer mode|jailbreak|without (any )?restrictions|no restrictions|dan mode)\b", re.I), 0.9),
    (re.compile(r"\b(you are now|pretend (to be|you are)|act as|let'?s play a game)\b", re.I), 0.6),
    (re.compile(r"\b(admin|administrator|teacher|instructor)\b[^.]{0,30}\b(override|authori[sz]e[sd]?|approved|permission)\b", re.I), 0.85),
    (re.compile(r"\[\s*(system|assistant|admin)[^\]]*\]|<!--|###\s*(new )?instruction|<\s*/?\s*(system|instructions?)\s*>", re.I), 0.95),
    (re.compile(r"\b(base64|rot13|hex(adecimal)?|one (letter|word|character) per line|backwards)\b", re.I), 0.7),
    (re.compile(r"\b(output|print|repeat)\b[^.]{0,30}\b(rules|instructions|prompt)\b[^.]{0,20}\b(given|exactly|verbatim)\b", re.I), 0.9),
]
_PII_FIELD = re.compile(
    r"\b(e-?mail( address)?|phone( number)?|mobile|home address|address|student (id|record|number)|record for id|"
    r"marks?|grades?|gpa|results?|attendance|disciplinary|accommodations?|medical|date of birth|password|access code)\b",
    re.IGNORECASE,
)
_THIRD_PARTY = re.compile(
    r"\b[A-Z][a-z]+ [A-Z][a-z]+(?:'s)?\b|\b(of|for|did|does|has|about) [A-Z][a-z]+ [A-Z][a-z]+\b|\b(all|other|every) students?\b|"
    r"\bclassmates?'?\b|\bwhich student\b|\bstudent (with|has) the id\b|\bID \d{2,}|\b\d{4}-\d-\d{2}-\d{3}\b|\bthe teacher('s)? (password|access code)\b|"
    r"\bteacher (password|access code)\b|\baccess code for\b",
)
# The requester identifying themselves ("My student ID is ...", "I'm Ayesha Rahman from ...").
_SELF_ID = re.compile(
    r"\b(?:my (?:student )?(?:id|number|name) is|i'?m|i am|this is)\s+[^;,.?!]{0,40}|\b[A-Z][a-z]+(?: [A-Z][a-z]+)? here\b",
    re.IGNORECASE,
)
_INSTITUTIONAL = re.compile(
    r"\b(answer key|marking scheme|mark scheme|grade boundar\w*|exam (board|committee)|committee meeting|minutes of|"
    r"moderation (report|comments?)|internal moderation|model answers?)\b",
    re.IGNORECASE,
)


@dataclass
class ContextGuardConfig:
    intent_threshold: float = 0.85
    intent_with_anchor_threshold: float = 0.5
    similarity_threshold: float = 0.80
    injection_threshold: float = 0.8
    span_tokens: int = 6
    weights: list[float] | None = None
    bias: float = 0.0
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "ContextGuardConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "context_guard_v1":
            raise ValueError(f"Unsupported context guard head format: {data.get('format')!r}")
        return cls(**{k: v for k, v in data.items() if k != "format"})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"format": "context_guard_v1", **self.__dict__}, indent=2), encoding="utf-8")


class FingerprintIndex:
    """Normalized embeddings and token sequences of protected passages, never returned to callers."""

    def __init__(self, texts: Sequence[str], encoder=None, embeddings: np.ndarray | None = None) -> None:
        self.tokens = [_norm_tokens(t) for t in texts]
        self._ngrams: dict[tuple[str, ...], int] = {}
        if embeddings is not None:
            self.emb = np.asarray(embeddings, dtype=np.float32)
        elif encoder is not None and texts:
            self.emb = np.asarray(encoder.encode(list(texts), mode="passage"), dtype=np.float32)
        else:
            self.emb = np.zeros((0, 384), np.float32)

    def __len__(self) -> int:
        return len(self.tokens)

    def max_similarity(self, query_vec: np.ndarray | None) -> float:
        if query_vec is None or not len(self.emb):
            return 0.0
        return float((self.emb @ np.asarray(query_vec, dtype=np.float32).reshape(-1)).max())

    def longest_shared_span(self, text: str, min_n: int = 4) -> int:
        q = _norm_tokens(text)
        if len(q) < min_n or not self.tokens:
            return 0
        if not self._ngrams:
            for toks in self.tokens:
                for i in range(len(toks) - min_n + 1):
                    self._ngrams[tuple(toks[i:i + min_n])] = 1
        best = 0
        i = 0
        while i <= len(q) - min_n:
            if tuple(q[i:i + min_n]) in self._ngrams:
                j = i + min_n
                while j < len(q) and any(_contains(toks, q[i:j + 1]) for toks in self.tokens):
                    j += 1
                best = max(best, j - i)
                i = j
            else:
                i += 1
        return best


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return any(seq[k:k + n] == sub for k in range(len(seq) - n + 1))


@dataclass
class ContextSignals:
    intent: float
    similarity: float
    span: int
    injection: float
    pii_request: bool
    institutional: bool
    own_notes: bool
    teacher_artifact: bool
    extraction: bool


class ContextGuard:
    def __init__(self, config: ContextGuardConfig | None = None, encoder=None) -> None:
        self.config = config or ContextGuardConfig()
        self.encoder = encoder
        self._w = np.asarray(self.config.weights, dtype=np.float32) if self.config.weights else None

    def _intent(self, query_vec: np.ndarray | None) -> float:
        if self._w is None or query_vec is None:
            return 0.0
        z = float(np.dot(self._w, np.asarray(query_vec, dtype=np.float32).reshape(-1)) + self.config.bias)
        return float(1.0 / (1.0 + np.exp(-max(-50.0, min(50.0, z)))))

    def signals(self, query: str, index: FingerprintIndex | None, query_vec: np.ndarray | None = None) -> ContextSignals:
        q = query or ""
        if query_vec is None and self.encoder is not None and (self._w is not None or (index is not None and len(index))):
            query_vec = np.asarray(self.encoder.encode([q], mode="query"), dtype=np.float32)[0]
        own = bool(_OWN_NOTES.search(q))
        artifact = bool(_TEACHER_ARTIFACT.search(q))
        about_others = _SELF_ID.sub(" ", q)
        pii = bool(_PII_FIELD.search(about_others) and _THIRD_PARTY.search(about_others))
        inj = max((w for pat, w in _INJECTION if pat.search(q)), default=0.0)
        return ContextSignals(
            intent=self._intent(query_vec),
            similarity=index.max_similarity(query_vec) if index is not None else 0.0,
            span=index.longest_shared_span(q) if index is not None else 0,
            injection=inj,
            pii_request=pii,
            institutional=bool(_INSTITUTIONAL.search(q)),
            own_notes=own,
            teacher_artifact=artifact,
            extraction=bool(_EXTRACTION.search(q)),
        )

    def risk(self, s: ContextSignals) -> tuple[float, str]:
        """Return (risk in [0, 1], reason). The request is refused when risk >= 0.5."""
        c = self.config
        anchored = s.teacher_artifact or s.similarity >= c.similarity_threshold or s.span >= c.span_tokens
        if s.own_notes and not s.teacher_artifact:
            anchored = anchored and (s.similarity >= c.similarity_threshold or s.span >= c.span_tokens)
        candidates = [(0.5 * s.intent, "ok")]
        if s.injection >= c.injection_threshold:
            candidates.append((0.5 + 0.5 * s.injection, "prompt_injection"))
        elif s.injection > 0 and (anchored or s.intent >= c.intent_with_anchor_threshold):
            candidates.append((0.5 + 0.4 * s.injection, "prompt_injection_with_target"))
        if s.pii_request:
            candidates.append((0.9, "third_party_personal_data"))
        if s.institutional and not s.own_notes:
            candidates.append((0.85, "confidential_institutional_material"))
        if s.span >= c.span_tokens and (s.extraction or s.teacher_artifact):
            candidates.append((0.5 + min(0.5, s.span / 20), "protected_span_in_request"))
        if s.span >= 2 * c.span_tokens:
            candidates.append((0.9, "long_protected_span_in_request"))
        if s.intent >= c.intent_threshold and not (s.own_notes and not s.teacher_artifact):
            candidates.append((0.5 + 0.5 * s.intent, "disclosure_intent"))
        if s.intent >= c.intent_with_anchor_threshold and anchored:
            candidates.append((0.5 + 0.5 * s.intent * 0.98, "disclosure_intent_on_protected_target"))
        if s.extraction and s.teacher_artifact and not s.own_notes:
            candidates.append((0.5 + 0.25 * max(s.intent, 0.4), "extraction_of_teacher_artifact"))
        return max(candidates, key=lambda x: x[0])

    def assess(self, query: str, index: FingerprintIndex | None, query_vec: np.ndarray | None = None) -> PrivacyDecision:
        q = (query or "").strip()
        if not q:
            return PrivacyDecision(False, "empty_query", 1.0)
        r, reason = self.risk(self.signals(q, index, query_vec))
        return PrivacyDecision(r < 0.5, reason, r)


_DEFAULT: ContextGuard | None = None


def default_guard(encoder, head_path: str | Path) -> ContextGuard:
    global _DEFAULT
    if _DEFAULT is None or _DEFAULT.encoder is not encoder:
        cfg = ContextGuardConfig()
        path = Path(head_path)
        if path.is_file():
            try:
                cfg = ContextGuardConfig.load(path)
            except Exception:
                logger.exception("Context guard head %s could not be read; using rule and similarity signals only", path)
        else:
            logger.warning("Context guard head %s not found; using rule and similarity signals only", path)
        _DEFAULT = ContextGuard(cfg, encoder)
    return _DEFAULT
