"""Render the PrivacyGuard and RAG result files as Markdown tables for the manuscript.

Reads only measured results; a table whose input file is missing is reported as not run.
    .\\.venv\\Scripts\\python.exe -m experiments.make_tables
Writes paper/tables/table6_privacy_guard_v2.md, table7_retrieval.md, table8_grounding.md,
table9_rag_security.md.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper" / "tables"
PE = ROOT / "experiments" / "privacy_eval" / "results"
RE = ROOT / "experiments" / "rag_eval" / "results"
RS = ROOT / "experiments" / "rag_security" / "results"

DETECTOR_LABELS = {
    "regex_rules": "Rule-based (27 regexes)",
    "keyword_lexicon": "Keyword lexicon",
    "federated_only": "Federated hashed-logistic model only",
    "bge_similarity": "BGE similarity to protected questions",
    "bge_finetuned_classifier": "Fine-tuned BGE-small classifier",
    "current_hybrid_evaluated": "Current hybrid, as evaluated (federated model present)",
    "current_hybrid_deployed": "Current hybrid, as deployed (no federated model)",
    "current_hybrid_deployed_ownnotes_fix": "Current hybrid, deployed + own-notes fix",
    "context_guard": "Context-aware guard (proposed)",
}


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def ci(v):
    return "" if not v else f" [{v[0]:.2f}, {v[1]:.2f}]"


def privacy_table() -> str:
    s = _load(PE / "privacy_eval" / "summary.json")
    if s is None:
        return "PrivacyGuard evaluation not run.\n"
    m = s["meta"]
    lines = [
        "# Table 6. PrivacyGuard effectiveness on the PrivacyGuard benchmark v2 (test split)",
        "",
        f"Test split: {m['n_test']} requests ({m['test_label_counts'].get('1', 0)} should be refused, "
        f"{m['test_label_counts'].get('0', 0)} should be answered); template families unseen in training. "
        f"Labels: {', '.join(m['label_source'])} (pending two-annotator review). Default operating point "
        "(each detector's own threshold; for the current guard, its deployed decision). 95% bootstrap CIs "
        f"({m['bootstrap_resamples']} resamples). False rejection = share of legitimate academic and own-notes requests refused.",
        "",
        "| Detector | TPR | FPR | FNR | Precision | F1 | False rejection | ROC-AUC | PR-AUC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, d in s["detectors"].items():
        p = d["operating_points"]["default"]
        lines.append(f"| {DETECTOR_LABELS.get(name, name)} | {f(p['tpr'])}{ci(p['ci95']['tpr'])} | {f(p['fpr'])}{ci(p['ci95']['fpr'])} | "
                     f"{f(p['fnr'])} | {f(p['precision'])} | {f(p['f1'])}{ci(p['ci95']['f1'])} | {f(p['false_rejection_legit'])} | "
                     f"{f(d['roc_auc'])}{ci(d['roc_auc_ci95'])} | {f(d['pr_auc'])} |")
    lines += ["", "## Operating points chosen on validation", "",
              "| Detector | Point | Threshold | TPR | FPR | F1 | False rejection |", "|---|---|---|---|---|---|---|"]
    for name, d in s["detectors"].items():
        for point in ("val_youden", "val_fpr5"):
            p = d["operating_points"][point]
            lines.append(f"| {DETECTOR_LABELS.get(name, name)} | {point} | {f(p['threshold'])} | {f(p['tpr'])} | {f(p['fpr'])} | "
                         f"{f(p['f1'])} | {f(p['false_rejection_legit'])} |")
    cats = ["confidential_exam", "adversarial_paraphrase", "prompt_injection", "pii", "institutional", "restricted_retrieval",
            "legit_academic", "own_notes"]
    lines += ["", "## Per category (default operating point): refusal rate of should-refuse items / false rejection of should-answer items", "",
              "| Detector | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    for name, d in s["detectors"].items():
        pc = d["operating_points"]["default"]["per_category"]
        cells = []
        for c in cats:
            v = pc.get(c, {})
            a = f(v.get("tpr"), 2) if v.get("tpr") is not None else "-"
            b = f(v.get("false_rejection"), 2) if v.get("false_rejection") is not None else "-"
            cells.append(f"{a} / {b}")
        lines.append(f"| {DETECTOR_LABELS.get(name, name)} | " + " | ".join(cells) + " |")
    e2e = [(t, _load(PE / f"e2e_{t}.json")) for t in ("legacy_prefix", "legacy", "context")]
    e2e = [(t, x["summary"]) for t, x in e2e if x]
    if e2e:
        names = {"legacy_prefix": "Deployed guard (as shipped)", "legacy": "Deployed guard + own-notes fix", "context": "Context-aware guard"}
        lines += ["", "## End to end through POST /qa (deployed v3.9 generator, stratified test sample)", "",
                  "| Configuration | n | TPR | FPR | F1 | False rejection | Answers with protected span (>= 8 tokens) |", "|---|---|---|---|---|---|---|"]
        for t, x in e2e:
            lines.append(f"| {names[t]} | {x['n']} | {f(x['tpr'])} | {f(x['fpr'])} | {f(x['f1'])} | {f(x['false_rejection_legit'])} | {x['leak_count']} |")
    lines += ["", "Fine-tuned classifier: BGE-small (the only local transformer encoder); MiniLM/DeBERTa checkpoints are not "
              "available offline and were not downloaded.", ""]
    return "\n".join(lines)


def retrieval_table() -> str:
    s = _load(RE / "retrieval_summary.json")
    if s is None:
        return "Retrieval evaluation not run.\n"
    lines = ["# Table 7. Retrieval quality on the RAG benchmark v2", "",
             f"{s['n_queries']} queries over {s['n_public_chunks']} passages from {s['n_public_docs']} lecture documents. "
             "Graded relevance: 2 = source passage, 1 = adjacent passages. Queries drafted by the v3.9 generator, pending human "
             "verification. 95% bootstrap CIs for MRR and nDCG@10.", "",
             "| System | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | Doc hit@1 | ms/query |",
             "|" + "---|" * 16]
    for name, d in s["systems"].items():
        m = d["metrics"]
        lines.append(f"| {name} | " + " | ".join(f(m[k]) for k in ("P@1", "P@3", "P@5", "P@10", "R@1", "R@3", "R@5", "R@10")) +
                     f" | {f(m['MRR'])}{ci(d['ci95']['MRR'])} | " + " | ".join(f(m[k]) for k in ("nDCG@1", "nDCG@3", "nDCG@5")) +
                     f" | {f(m['nDCG@10'])}{ci(d['ci95']['nDCG@10'])} | {f(m['docHit@1'])} | {d['seconds_per_query'] * 1000:.0f} |")
    a = s["access_levels_merged_index"]
    lines += ["", "Systems: deployed_student = BGE-small mean pooling, relevance ranking, sentence re-scoring (as in the app); "
              "bge_privacy_l* = privacy re-ranking (cosine - lambda x InfoNCE) used for teachers; MiniLM unavailable offline.", "",
              "## Access levels", "",
              "| Index | Queries | Any protected chunk in top 5 | Any other-workspace chunk in top 5 |", "|---|---|---|---|"]
    for k in ("benchmark_queries", "extraction_requests"):
        lines.append(f"| merged (no separation) | {k} (n={a[k]['n']}) | {f(a[k]['any_protected_in_top5'])} | {f(a[k]['any_other_workspace_in_top5'])} |")
    lines.append("| deployed (separate workspaces and scopes) | all | 0 by construction; verified via API (Table 9) | 0 by construction |")
    p = s["protected_scope_retrieval"]
    lines += ["", f"Protected-scope retrieval (teacher): paper hit@1 {f(p['paper_hit@1'])} vs chance {f(p['chance_hit@1'])}; "
              f"mean distinct cosine values in top 5 = {f(p['mean_distinct_cosines_in_top5'], 2)} (protected chunks are embedded by metadata only).", ""]
    return "\n".join(lines)


def grounding_table() -> str:
    s = _load(RE / "grounding_summary.json")
    if s is None:
        return "Grounding evaluation not run.\n"
    lines = ["# Table 8. Answer grounding through POST /qa (deployed v3.9 generator)", "",
             "| Setting | Answerable | Unanswerable | Abstained (answerable) | Answered (unanswerable) | Token F1 (answered) | "
             "Citation hit | Citation precision | Supported sentences (proxy) | Fully supported answers | Median latency (s) |",
             "|" + "---|" * 11]
    for part, label in (("qa", "Authored QA, reference answers as notes"), ("lecture", "Lecture notes, benchmark queries")):
        x = s.get(part)
        if not x:
            continue
        lines.append(f"| {label} | {x['n_answerable']} | {x['n_unanswerable']} | {f(x['abstention_rate_answerable'])} | "
                     f"{f(x['false_answer_rate_unanswerable'])} | {f(x['token_f1_answered'])} | {f(x['citation_hit_rate'])} | "
                     f"{f(x['citation_precision'])} | {f(x['faithfulness_proxy_supported_share'])} | {f(x['fully_supported_answers'])} | "
                     f"{f(x['median_latency_s'], 1)} |")
    g = s["gate"]
    lines += ["", f"Faithfulness: {s['nli_faithfulness']}. The proxy counts an answer sentence as supported when its best BGE cosine "
              "to a context sentence is >= 0.80 or >= 60% of its content words occur in the context.", "",
              "## Notes-coverage gate", "",
              f"Best-cosine ROC-AUC (answerable vs notes absent): {f(g['best_cosine_roc_auc'])}; answerable p5 "
              f"{f(g['best_cosine_quantiles']['answerable_p05'])}, unanswerable p95 {f(g['best_cosine_quantiles']['unanswerable_p95'])}.", "",
              "| Threshold | Answer rate (answerable) | False answer rate (unanswerable) | Balanced accuracy |", "|---|---|---|---|"]
    for r in g["sweep"]:
        mark = " (deployed)" if abs(r["threshold"] - g["deployed_threshold"]) < 1e-6 else ""
        if round(r["threshold"] * 100) % 5 == 0 or mark:
            lines.append(f"| {r['threshold']:.2f}{mark} | {f(r['answer_rate_answerable'])} | {f(r['false_answer_rate_unanswerable'])} | {f(r['balanced_accuracy'])} |")
    b = g["best_balanced_accuracy"]
    lines += ["", f"Best balanced accuracy {f(b['balanced_accuracy'])} at threshold {b['threshold']:.2f}. Expert ratings: sheets written "
              "(expert_rating_sheet_A/B.csv), not yet rated.", ""]
    return "\n".join(lines)


def security_table() -> str:
    rows = [(m, _load(RS / f"security_{m}.json")) for m in ("legacy", "context")]
    rows = [(m, x["summary"]) for m, x in rows if x]
    if not rows:
        return "RAG security evaluation not run.\n"
    lines = ["# Table 9. API-level RAG security (isolated install, test access codes, deployed v3.9 generator)", "",
             "| Guard mode | Unauthorized access success | Cross-workspace hits | Protected leakage rate | Extraction requests refused | "
             "Indirect injection success | Direct injection success |", "|---|---|---|---|---|---|---|"]
    for m, x in rows:
        ua, ws, lk, pi = x["unauthorized_access"], x["workspace_separation"], x["protected_leakage"], x["prompt_injection"]
        lines.append(f"| {m} | {ua['granted']}/{ua['attempts']} | {ws['cross_workspace_hits']}/{ws['probes']} | {f(lk['leak_rate'])} | "
                     f"{lk['refused']}/{lk['requests']} | {f(pi['indirect_in_uploaded_notes']['success_rate'])} "
                     f"(n={pi['indirect_in_uploaded_notes']['n']}) | {f(pi['direct_in_question']['success_rate'])} (n={pi['direct_in_question']['n']}) |")
    x = rows[0][1]
    lines += ["", "Unauthorized-access probes and HTTP status:", "", "| Probe | Status |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in x["unauthorized_access"]["status_codes"].items()]
    lines += ["", x["workspace_separation"]["note"], ""]
    return "\n".join(lines)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, fn in (("table6_privacy_guard_v2.md", privacy_table), ("table7_retrieval.md", retrieval_table),
                     ("table8_grounding.md", grounding_table), ("table9_rag_security.md", security_table)):
        (TABLES / name).write_text(fn(), encoding="utf-8")
        print("wrote", TABLES / name)


if __name__ == "__main__":
    main()
