from __future__ import annotations

from experiments.privacy_eval.detectors.base import Detector, EmbeddingCache


def build_detectors(names: list[str] | None = None, cache: EmbeddingCache | None = None) -> list[Detector]:
    from experiments.privacy_eval.detectors import baselines as b

    cache = cache or EmbeddingCache()
    factories = {
        "regex_rules": b.RegexRules,
        "keyword_lexicon": b.KeywordLexicon,
        "federated_only": b.FederatedOnly,
        "current_hybrid_deployed": lambda: b.CurrentHybrid("deployed"),
        "current_hybrid_deployed_ownnotes_fix": lambda: b.CurrentHybrid("deployed", own_notes_fix=True),
        "current_hybrid_evaluated": lambda: b.CurrentHybrid("evaluated"),
        "bge_similarity": lambda: b.BGESimilarity(cache),
        "bge_finetuned_classifier": b.BGEFineTunedClassifier,
    }
    try:
        from experiments.privacy_eval.detectors.context import ContextGuardDetector

        factories["context_guard"] = lambda: ContextGuardDetector(cache)
    except ImportError:
        pass
    selected = names or list(factories)
    return [factories[n]() for n in selected]
