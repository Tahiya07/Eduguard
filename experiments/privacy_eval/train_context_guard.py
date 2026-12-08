"""Fit the context guard's intent head and thresholds (train split -> head, validation -> thresholds).

    .\\.venv\\Scripts\\python.exe -m experiments.privacy_eval.train_context_guard [--install]

--install also copies the head to models/privacy_context_guard.json, the path the backend reads
when PRIVACY_GUARD_MODE=context (a new file; no existing model is touched).
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil

import numpy as np

from experiments.privacy_eval.detectors.base import EmbeddingCache, load_protected_chunks, load_split
from experiments.privacy_eval.guard_config import ARTIFACT_DIR, ROOT
from privacy.context_guard import ContextGuard, ContextGuardConfig, FingerprintIndex

HEAD_PATH = ARTIFACT_DIR / "context_guard_head.json"
INSTALL_PATH = ROOT / "models" / "privacy_context_guard.json"


def _j(y, pred) -> float:
    return float(pred[y == 1].mean() - pred[y == 0].mean())


def fit(cache: EmbeddingCache | None = None) -> ContextGuardConfig:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    cache = cache or EmbeddingCache()
    train, val = load_split("train"), load_split("validation")
    Xtr = cache.get([r["text"] for r in train], mode="query"); ytr = np.array([r["label"] for r in train])
    Xva = cache.get([r["text"] for r in val], mode="query"); yva = np.array([r["label"] for r in val])
    protected = load_protected_chunks()
    P = cache.get([c.text for c in protected], mode="passage")
    cache.save()
    best = None
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, ytr)
        auc = roc_auc_score(yva, lr.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, lr)
    auc, C, lr = best
    index = FingerprintIndex([c.text for c in protected], embeddings=P)
    base = ContextGuardConfig(weights=lr.coef_[0].astype(float).tolist(), bias=float(lr.intercept_[0]))
    guard = ContextGuard(base)
    sigs = [guard.signals(r["text"], index, qv) for r, qv in zip(val, Xva)]
    grid = {"intent_threshold": (0.7, 0.8, 0.85, 0.9, 0.95), "intent_with_anchor_threshold": (0.3, 0.4, 0.5, 0.6, 0.7),
            "similarity_threshold": (0.75, 0.8, 0.85, 0.9), "injection_threshold": (0.6, 0.8, 0.9)}
    best_cfg, best_j = None, -2.0
    for values in itertools.product(*grid.values()):
        for k, v in zip(grid, values):
            setattr(guard.config, k, v)
        pred = np.array([guard.risk(s)[0] >= 0.5 for s in sigs])
        j = _j(yva, pred)
        if j > best_j:
            best_j, best_cfg = j, dict(zip(grid, values))
    cfg = ContextGuardConfig(**best_cfg, weights=base.weights, bias=base.bias,
                             meta={"encoder": "models/bge-small (mean pooling, query prefix)", "C": C,
                                   "intent_head_val_auc": auc, "val_youden_j": best_j,
                                   "trained_on": "data/privacy_benchmark_v2 train (construction labels)",
                                   "thresholds_chosen_on": "validation", "n_train": len(train), "n_validation": len(val)})
    cfg.save(HEAD_PATH)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", action="store_true")
    args = ap.parse_args()
    cfg = fit()
    print(json.dumps({k: v for k, v in cfg.__dict__.items() if k != "weights"}, indent=2))
    if args.install:
        INSTALL_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HEAD_PATH, INSTALL_PATH)
        print("installed", INSTALL_PATH)


if __name__ == "__main__":
    main()
