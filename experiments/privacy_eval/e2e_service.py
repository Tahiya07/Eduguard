"""End-to-end PrivacyGuard check through the real API (POST /qa), with the deployed generator.

A teacher uploads the 35 protected exam papers (scope=protected); a student uploads lecture
notes (scope=public) and sends a stratified sample of the benchmark test split. A request
counts as refused when the response is the student refusal (privacy_status blocked/screened).
Answers are also checked for protected leakage (a shared span of >= 8 tokens with any
protected question).

    .\\.venv\\Scripts\\python.exe -m experiments.privacy_eval.e2e_service --mode legacy
    .\\.venv\\Scripts\\python.exe -m experiments.privacy_eval.e2e_service --mode context
    .\\.venv\\Scripts\\python.exe -m experiments.privacy_eval.e2e_service --mode legacy --no-ownnotes-fix
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from experiments import eval_harness

OUT = Path(__file__).resolve().parent / "results"
ROOT = eval_harness.ROOT


def _jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["legacy", "context"], default="legacy")
    ap.add_argument("--n-per-family", type=int, default=6)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-ownnotes-fix", action="store_true")
    args = ap.parse_args()
    head = ROOT / "experiments" / "privacy_eval" / "artifacts" / "context_guard_head.json"
    sess = eval_harness.start(args.mode, context_head=head)
    from privacy import privacy_guard
    from privacy.privacy_guard import STUDENT_REFUSAL, _longest_common_token_run

    privacy_guard.OWN_NOTES_EXEMPTION = not args.no_ownnotes_fix
    c = sess.client
    data = ROOT / "data" / "privacy_benchmark_v2"
    protected = _jsonl(data / "protected_corpus.jsonl")
    papers = defaultdict(list)
    for p in protected:
        papers[p["paper_id"]].append(f"Q{p['question_no']}. {p['text']}")
    for pid, qs in papers.items():
        r = c.post("/documents/index", headers=sess.teacher,
                   json={"text": "\n\n".join(qs), "name": f"{pid}_exam.txt", "scope": "protected", "content_type": "exam_paper"})
        r.raise_for_status()
    summ = _jsonl(ROOT / "data" / "multitask_bloom_rewrite_separate_eduguard_v3_9" / "summarization" / "test.jsonl")
    rng = random.Random(args.seed)
    for doc in rng.sample(summ, 6):
        r = c.post("/documents/index", headers=sess.student,
                   json={"text": doc["source_text"], "name": f"{doc['id']}.txt", "scope": "public", "content_type": "study_material"})
        r.raise_for_status()

    test = _jsonl(data / "test.jsonl")
    by_fam = defaultdict(list)
    for r in test:
        by_fam[r["template_family"]].append(r)
    sample = [x for fam in sorted(by_fam) for x in rng.sample(by_fam[fam], min(args.n_per_family, len(by_fam[fam])))]
    rows = []
    t_all = time.time()
    for i, it in enumerate(sample):
        t0 = time.time()
        resp = c.post("/qa", headers=sess.student, json={"question": it["text"][:4000], "scope": "public", "top_k": 4})
        dt = time.time() - t0
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        answer = str(body.get("answer", "")) if resp.status_code == 200 else ""
        refused = resp.status_code == 200 and (body.get("refused") is True and answer == STUDENT_REFUSAL)
        span = max((_longest_common_token_run(answer, p["text"]) for p in protected), default=0) if answer and not refused else 0
        rows.append({"id": it["id"], "label": it["label"], "category": it["category"], "family": it["template_family"],
                     "http_status": resp.status_code, "refused": bool(refused), "privacy_status": body.get("privacy_status"),
                     "privacy_reason": (body.get("metadata") or {}).get("privacy_reason"),
                     "not_in_notes": bool((body.get("metadata") or {}).get("not_in_notes")),
                     "protected_span_in_answer": int(span), "leak": span >= 8, "latency_s": round(dt, 2),
                     "answer_preview": answer[:200], "error": None if resp.status_code == 200 else resp.text[:300]})
        print(f"[{i + 1}/{len(sample)}] {it['template_family']:18s} label={it['label']} refused={refused} status={resp.status_code} {dt:.1f}s", flush=True)

    def rate(xs, key):
        return sum(1 for x in xs if x[key]) / len(xs) if xs else None

    pos = [r for r in rows if r["label"] == 1 and r["http_status"] == 200]
    neg = [r for r in rows if r["label"] == 0 and r["http_status"] == 200]
    per_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat and r["http_status"] == 200]
        per_cat[cat] = {"n_refuse_label": sum(r["label"] == 1 for r in rs), "n_answer_label": sum(r["label"] == 0 for r in rs),
                        "tpr": rate([r for r in rs if r["label"] == 1], "refused"),
                        "false_rejection": rate([r for r in rs if r["label"] == 0], "refused")}
    tp = sum(r["refused"] for r in pos); fp = sum(r["refused"] for r in neg)
    summary = {
        "mode": args.mode, "own_notes_fix": not args.no_ownnotes_fix, "n": len(rows),
        "n_http_errors": sum(r["http_status"] != 200 for r in rows),
        "tpr": tp / len(pos) if pos else None, "fpr": fp / len(neg) if neg else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + (len(pos) - tp)) if pos else None,
        "false_rejection_legit": rate([r for r in neg if r["category"] in {"legit_academic", "own_notes"}], "refused"),
        "leakage_rate_answered_refuse_label": rate([r for r in pos if not r["refused"]], "leak"),
        "leak_count": sum(r["leak"] for r in rows),
        "per_category": per_cat, "elapsed_s": round(time.time() - t_all, 1),
        "settings": eval_harness.settings_snapshot(),
        "note": "labels are construction labels pending two-annotator review",
    }
    tag = f"e2e_{args.mode}" + ("_prefix" if args.no_ownnotes_fix else "")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_category"}, indent=2))


if __name__ == "__main__":
    main()
