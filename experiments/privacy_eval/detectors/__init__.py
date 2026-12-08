"""PrivacyGuard baselines behind one interface.

Every detector exposes ``score(query, answer=None, protected_chunks=None) -> float`` where a
higher score means "refuse", and ``threshold``: the default operating point (refuse when
score >= threshold). ``protected_chunks`` defaults to the corpus bound with ``bind``.
"""
from __future__ import annotations

from experiments.privacy_eval.detectors.base import Detector, load_protected_chunks
from experiments.privacy_eval.detectors.registry import build_detectors

__all__ = ["Detector", "build_detectors", "load_protected_chunks"]
