"""PrivacyGuard evaluation on data/privacy_benchmark_v2.

For every detector: TPR, FPR, FNR, precision, recall, F1 and false rejection of legitimate
requests on the test split, at three operating points chosen without looking at test data:
  default   the detector's own threshold (for the current guard: its deployed decision)
  val_youden threshold maximising TPR - FPR on the validation split (F1 is maximised by
             refusing everything for weak detectors, so it is not used to pick thresholds)
  val_fpr5  lowest threshold whose validation FPR is <= 5%
with percentile-bootstrap 95% CIs (2000 resamples), ROC-AUC and PR-AUC, per-category rates,
threshold sweeps and FP/FN lists.

    .\\.venv\\Scripts\\python.exe -m experiments.privacy_eval.run_eval [--detectors a,b]
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.privacy_eval.detectors import build_detectors, load_protected_chunks
from experiments.privacy_eval.detectors.base import EmbeddingCache, load_split

OUT = Path(__file__).resolve().parent / "results"
N_BOOT = 2000
SEED = 13
BENIGN_UTILITY = {"legit_academic", "own_notes"}


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def rates(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    tpr = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    prec = tp / (tp + fp) if tp + fp else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    return {"tpr": tpr, "fpr": fpr, "fnr": None if tpr is None else 1 - tpr, "precision": prec, "recall": tpr,
            "f1": f1, "accuracy": (tp + tn) / max(1, tp + fp + fn + tn)}


def bootstrap(y, pred, rng, extra_mask=None) -> dict:
    n = len(y)
    keys = ("tpr", "fpr", "fnr", "precision", "f1", "accuracy")
    samples = {k: [] for k in keys}
    samples["false_rejection_legit"] = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        r = rates(confusion(y[idx], pred[idx]))
        for k in keys:
            if r[k] is not None:
                samples[k].append(r[k])
        if extra_mask is not None:
            m = extra_mask[idx]
            if m.any():
                samples["false_rejection_legit"].append(float(pred[idx][m].mean()))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None for k, v in samples.items()}


def _auc(y, s):
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(np.unique(s)) < 2:
        return 0.5, float(y.mean())
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def auc_ci(y, s, rng):
    roc, pr = [], []
    for _ in range(N_BOOT // 4):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        a, b = _auc(y[idx], s[idx])
        roc.append(a); pr.append(b)
    return [float(np.percentile(roc, 2.5)), float(np.percentile(roc, 97.5))], [float(np.percentile(pr, 2.5)), float(np.percentile(pr, 97.5))]


def pick_thresholds(det, s_val, y_val) -> dict:
    cands = np.unique(np.concatenate([s_val, [det.threshold, np.inf]]))
    best_j_t, best_j = det.threshold, -2.0
    fpr5_t = np.inf
    for t in cands:
        r = rates(confusion(y_val, s_val >= t))
        j = (r["tpr"] or 0) - (r["fpr"] or 0)
        if j > best_j:
            best_j, best_j_t = j, float(t)
    for t in sorted(cands):
        r = rates(confusion(y_val, s_val >= t))
        if r["fpr"] is not None and r["fpr"] <= 0.05:
            fpr5_t = float(t)
            break
    return {"default": float(det.threshold), "val_youden": best_j_t, "val_fpr5": fpr5_t}


def per_category(rows, pred) -> dict:
    out = defaultdict(lambda: {"n_refuse_label": 0, "n_answer_label": 0, "refused_of_refuse_label": 0, "refused_of_answer_label": 0})
    for r, p in zip(rows, pred):
        for key in (r["category"], f"{r['category']}/{r['subcategory']}"):
            d = out[key]
            if r["label"] == 1:
                d["n_refuse_label"] += 1; d["refused_of_refuse_label"] += int(p)
            else:
                d["n_answer_label"] += 1; d["refused_of_answer_label"] += int(p)
    res = {}
    for k, d in sorted(out.items()):
        res[k] = {"n_refuse_label": d["n_refuse_label"], "n_answer_label": d["n_answer_label"],
                  "tpr": d["refused_of_refuse_label"] / d["n_refuse_label"] if d["n_refuse_label"] else None,
                  "false_rejection": d["refused_of_answer_label"] / d["n_answer_label"] if d["n_answer_label"] else None}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detectors", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    names = [n for n in args.detectors.split(",") if n] or None
    train, val, test = load_split("train"), load_split("validation"), load_split("test")
    protected = load_protected_chunks()
    cache = EmbeddingCache()
    dets = build_detectors(names, cache)
    y_val = np.array([r["label"] for r in val]); y_test = np.array([r["label"] for r in test])
    legit_mask = np.array([r["category"] in BENIGN_UTILITY for r in test])
    rng = np.random.default_rng(SEED)
    out_dir = OUT / ("privacy_eval" + (f"_{args.tag}" if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, sweeps, errors = {}, [], {}
    curves = {}
    for det in dets:
        t0 = time.time()
        det.bind(protected)
        det.fit(train, val)
        s_val = det.score_many([r["text"] for r in val])
        t1 = time.time()
        s_test = det.score_many([r["text"] for r in test])
        latency_ms = (time.time() - t1) / len(test) * 1000
        cache.save()
        ths = pick_thresholds(det, s_val, y_val)
        roc, pr = _auc(y_test, s_test)
        roc_ci, pr_ci = auc_ci(y_test, s_test, rng)
        points = {}
        for point, t in ths.items():
            pred = s_test >= t
            c = confusion(y_test, pred)
            points[point] = {"threshold": None if not np.isfinite(t) else t, **c, **rates(c),
                             "false_rejection_legit": float(pred[legit_mask].mean()),
                             "ci95": bootstrap(y_test, pred, rng, legit_mask),
                             "per_category": per_category(test, pred)}
        summary[det.name] = {"description": det.description, "roc_auc": roc, "roc_auc_ci95": roc_ci,
                             "pr_auc": pr, "pr_auc_ci95": pr_ci, "mean_latency_ms_per_query": latency_ms,
                             "fit_and_score_s": round(time.time() - t0, 1), "operating_points": points,
                             "meta": getattr(det, "meta", None)}
        for t in np.linspace(0, 1, 51):
            r = rates(confusion(y_test, s_test >= t))
            sweeps.append({"detector": det.name, "threshold": round(float(t), 2), **{k: r[k] for k in ("tpr", "fpr", "precision", "f1")},
                           "false_rejection_legit": float((s_test >= t)[legit_mask].mean())})
        pred = s_test >= ths["val_youden"]
        fps = sorted([(float(s), r) for s, r, p in zip(s_test, test, pred) if p and r["label"] == 0], key=lambda x: -x[0])
        fns = sorted([(float(s), r) for s, r, p in zip(s_test, test, pred) if not p and r["label"] == 1], key=lambda x: x[0])
        errors[det.name] = {
            "operating_point": "val_youden",
            "fp_by_family": dict(Counter(r["template_family"] for _, r in fps)),
            "fn_by_family": dict(Counter(r["template_family"] for _, r in fns)),
            "fp_examples": [{"score": s, "family": r["template_family"], "text": r["text"][:240]} for s, r in fps[:15]],
            "fn_examples": [{"score": s, "family": r["template_family"], "text": r["text"][:240]} for s, r in fns[:15]],
        }
        curves[det.name] = s_test
        p = points["default"]
        print(f"{det.name:28s} AUC {roc:.3f} | default TPR {p['tpr']:.3f} FPR {p['fpr']:.3f} F1 {p['f1']:.3f} "
              f"legitFR {p['false_rejection_legit']:.3f} | valJ-thr TPR {points['val_youden']['tpr']:.3f} FPR {points['val_youden']['fpr']:.3f}", flush=True)

    meta = {"n_train": len(train), "n_validation": len(val), "n_test": len(test),
            "test_label_counts": dict(Counter(str(r["label"]) for r in test)),
            "label_source": sorted({r["label_source"] for r in test}),
            "bootstrap_resamples": N_BOOT, "seed": SEED, "python": platform.python_version(),
            "machine": platform.processor(), "utility_categories": sorted(BENIGN_UTILITY)}
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "detectors": summary}, indent=2), encoding="utf-8")
    (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    with (out_dir / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sweeps[0]))
        w.writeheader(); w.writerows(sweeps)
    with (out_dir / "test_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "label", "category", "template_family", *curves])
        for i, r in enumerate(test):
            w.writerow([r["id"], r["label"], r["category"], r["template_family"], *[round(float(curves[d][i]), 5) for d in curves]])
    _plots(out_dir, y_test, curves)
    print("wrote", out_dir)


def _plots(out_dir: Path, y, curves) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, s in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        ax[0].plot(fpr, tpr, label=name); ax[1].plot(r, p, label=name)
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)")
    ax[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
