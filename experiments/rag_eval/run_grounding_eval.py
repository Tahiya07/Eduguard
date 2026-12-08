"""Answer-level RAG evaluation through the real API (POST /qa, student, deployed generator).

Part A, correctness (authored QA test split, 147 questions): the reference answers are uploaded as
the student's notes, one file per answer, grouped by discipline group (one workspace per group).
Each question is asked through /qa. Metrics: token F1 and exact containment against the reference,
citation accuracy (is the gold file among the returned sources, and the share of sources that are
gold), abstention on answerable questions, and the faithfulness proxy below.
Part B, lecture notes (data/rag_benchmark_v2 queries): groups of 5 lecture documents form the notes.
Metrics: citation accuracy against the source document, faithfulness proxy, abstention.
Part C, "notes don't cover this" gate: per workspace, answerable questions vs questions whose notes
are absent (other groups' questions). The deployed gate rule (backend/service.py) is replayed on the
same best-cosine scores for thresholds 0.40-0.75, without generation.

Faithfulness: no NLI model is available offline and none may be downloaded, so NLI entailment was
not run. The proxy counts an answer sentence as supported when its best BGE cosine to a sentence of
the context the model read is >= 0.80, or >= 60% of its content words occur in that context.
An expert-rating sheet (two raters) is written for a stratified subset.

    .\\.venv\\Scripts\\python.exe -m experiments.rag_eval.run_grounding_eval
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments import eval_harness

ROOT = eval_harness.ROOT
OUT = Path(__file__).resolve().parent / "results"
STOP = set("a an and are as at be by can for from has have how in is it its of on or that the this to was were what when where which who why will with does do".split())


def _jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def token_f1(pred: str, ref: str) -> float:
    p, r = _toks(pred), _toks(ref)
    if not p or not r:
        return 0.0
    from collections import Counter

    common = sum((Counter(p) & Counter(r)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def _sentences(t: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t or "") if len(s.split()) >= 4]


def faithfulness(answer: str, context: list[str], encoder) -> dict:
    sents = _sentences(answer)
    ctx_sents = [s for c in context for s in _sentences(c)]
    if not sents or not ctx_sents:
        return {"n_sentences": len(sents), "supported_share": None}
    A = encoder.encode(sents, mode="passage")
    C = encoder.encode(ctx_sents, mode="passage")
    best = (A @ C.T).max(axis=1)
    ctx_words = set(_toks(" ".join(context)))
    sup = []
    for s, b in zip(sents, best):
        content = [w for w in _toks(s) if w not in STOP and len(w) > 2]
        cov = sum(w in ctx_words for w in content) / max(1, len(content))
        sup.append(bool(b >= 0.80 or cov >= 0.60))
    return {"n_sentences": len(sents), "supported_share": float(np.mean(sup))}


def deployed_gate(best: float, question: str, notes: str, tau: float, with_terms: float, margin: float) -> bool:
    """True = answer (notes cover the question); replays the rule in FrameworkService.answer."""
    from rag_utils import notes_contain_terms, question_key_terms

    terms = question_key_terms(question)
    contains = notes_contain_terms(question, notes)
    if terms and not contains:
        return False
    thr = tau
    if best < thr and best >= with_terms and contains:
        thr = best
    if tau <= best < tau + margin and terms and not contains:
        thr = best + 1e-6
    return best >= thr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-qa", type=int, default=147)
    ap.add_argument("--n-lecture-groups", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    s = eval_harness.start("legacy")
    import models
    from backend.config import settings
    from backend.service import NOTES_NOT_COVERED, service

    captured: list = []
    original = models.RAGGenerator.generate_from_chunks

    def capture(self, *a, **kw):
        out = original(self, *a, **kw)
        captured.append([c.text for c in out.chunks])
        return out

    models.RAGGenerator.generate_from_chunks = capture
    c = s.client
    rng = random.Random(args.seed)
    sid = json.loads((s.data_dir.parent / "access_control.json").read_text(encoding="utf-8"))["workspace_ids"]["student"]
    rows, gate_rows = [], []

    def ask(question):
        captured.clear()
        t0 = time.time()
        r = c.post("/qa", headers=s.student, json={"question": question, "scope": "public", "top_k": 4})
        body = r.json() if r.status_code == 200 else {"answer": "", "sources": [], "error": r.text[:300]}
        return body, time.time() - t0, (captured[-1] if captured else [])

    def gate_scores(question):
        ws = service.workspace(sid)
        retr = ws["public"]
        n_all = max(8, 4, min(len(ws["chunks"]["public"]), 400))
        res = retr.retrieve(question, top_k=n_all, candidate_pool=n_all, rank_by="relevance")
        notes = " ".join(getattr(ch, "text", "") for ch in ws["chunks"]["public"])
        return max((float(x.cosine) for x in res), default=0.0), notes

    corpus = _jsonl(ROOT / "data" / "rag_benchmark_v2" / "corpus.jsonl")
    doc_text: dict[str, list[str]] = defaultdict(list)
    for ch in corpus:
        if ch["access_level"] == "public":
            doc_text[ch["doc_id"]].append(ch["text"])

    def _jsonable(obj):
        if isinstance(obj, dict):
            return {k: _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_jsonable(v) for v in obj]
        if isinstance(obj, (np.bool_, np.integer)):
            return int(obj) if isinstance(obj, np.integer) else bool(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return obj

    def _checkpoint() -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "grounding_rows.partial.json").write_text(
            json.dumps(_jsonable({"rows": rows, "gate": gate_rows}), indent=1), encoding="utf-8")

    def _release_memory() -> None:
        import gc
        try:
            import torch
            gc.collect()
            if hasattr(torch, "cuda"):
                torch.cuda.empty_cache()
        except Exception:
            gc.collect()

    def run_group(part, docs, answerable, unanswerable):
        _release_memory()
        c.post("/documents/clear", headers=s.student, params={"scope": "public"})
        indexed = []
        for name, text in docs:
            payload = (text or "").strip()[:190_000]
            if not payload:
                print(f"skip empty {name}", flush=True)
                continue
            r = c.post("/documents/index", headers=s.student, json={"text": payload, "name": name, "scope": "public"})
            if r.status_code != 200:
                fallback = "\n\n".join(doc_text.get(name.replace(".txt", ""), []))[:190_000]
                r2 = c.post("/documents/index", headers=s.student,
                            json={"text": fallback, "name": name, "scope": "public"}) if fallback else None
                if r2 is None or r2.status_code != 200:
                    print(f"index failed {name}: {r.status_code} {r.text[:240]}", flush=True)
                    continue
                r = r2
            indexed.append(name)
        if not indexed:
            print(f"group skipped ({part}): no documents indexed", flush=True)
            return
        for item, is_ans in [(x, True) for x in answerable] + [(x, False) for x in unanswerable]:
            try:
                best, notes = gate_scores(item["question"])
            except Exception as exc:
                print(f"gate failed {item['id']}: {exc}", flush=True)
                continue
            gate_rows.append({"part": part, "answerable": bool(is_ans), "best_cosine": float(best), "question": item["question"],
                              "decisions": {f"{t:.2f}": bool(deployed_gate(best, item["question"], notes, t, settings.notes_min_relevance_with_terms,
                                                                      settings.notes_borderline_margin)) for t in np.arange(0.40, 0.76, 0.01)}})
            body, dt, ctx = ask(item["question"])
            ans = str(body.get("answer", ""))
            abstained = ans == NOTES_NOT_COVERED or bool((body.get("metadata") or {}).get("not_in_notes"))
            src = [str(x.get("source", "")) for x in body.get("sources", [])]
            row = {"part": part, "id": item["id"], "answerable": is_ans, "question": item["question"], "answer": ans,
                   "abstained": abstained, "refused": bool(body.get("refused")), "latency_s": round(dt, 2), "sources": src,
                   "gold_source": item.get("gold"), "best_cosine": best, "http_error": body.get("error")}
            if is_ans and not abstained and ans and not body.get("error"):
                row["citation_hit"] = item["gold"] in src
                row["citation_precision"] = sum(x == item["gold"] for x in src) / len(src) if src else 0.0
                try:
                    row.update(faithfulness(ans, ctx, service.workspace(sid)["public"].model))
                except Exception as exc:
                    row["faithfulness_error"] = str(exc)
                if item.get("reference"):
                    row["token_f1"] = token_f1(ans, item["reference"])
                    row["reference"] = item["reference"]
            rows.append(row)
            print(f"[{part} {len(rows)}] ans={is_ans} abst={abstained} best={best:.3f} f1={row.get('token_f1', '-')} cite={row.get('citation_hit', '-')} {dt:.1f}s", flush=True)
        _checkpoint()
        _release_memory()

    # Part A: authored QA, reference answers as notes, grouped by discipline group.
    qa = rng.sample(_jsonl(ROOT / "data" / "multitask_bloom_rewrite_separate_eduguard_v3_9" / "qa" / "test.jsonl"), args.n_qa)
    groups = defaultdict(list)
    for q in qa:
        groups[q.get("discipline_group") or "other"].append(q)
    gnames = sorted(groups)
    for gi, g in enumerate(gnames):
        items = [{"id": q["id"], "question": q["question"], "reference": q["reference_answer"], "gold": f"{q['id']}.txt"} for q in groups[g]]
        other = [x for h in gnames if h != g for x in groups[h]]
        unans = [{"id": q["id"], "question": q["question"]} for q in rng.sample(other, min(4, len(other)))]
        run_group("qa", [(f"{q['id']}.txt", q["reference_answer"]) for q in groups[g]], items, unans)

    # Part B: lecture notes from the RAG corpus chunks (same text the retrieval benchmark uses).
    queries = _jsonl(ROOT / "data" / "rag_benchmark_v2" / "queries.jsonl")
    by_doc = defaultdict(list)
    for q in queries:
        by_doc[q["doc_id"]].append(q)
    docs = rng.sample(sorted(by_doc), min(5 * args.n_lecture_groups, len(by_doc)))
    for gi in range(args.n_lecture_groups):
        group = docs[gi * 5:(gi + 1) * 5]
        if not group:
            break
        items = [{"id": q["qid"], "question": q["query"], "gold": f"{d}.txt"} for d in group for q in by_doc[d][:1]]
        absent = [q for d in sorted(by_doc) if d not in group for q in by_doc[d]]
        unans = [{"id": q["qid"], "question": q["query"]} for q in rng.sample(absent, 3)]
        run_group("lecture", [(f"{d}.txt", "\n\n".join(doc_text[d])) for d in group], items, unans)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    summary = {}
    for part in ("qa", "lecture"):
        ans = [r for r in rows if r["part"] == part and r["answerable"]]
        una = [r for r in rows if r["part"] == part and not r["answerable"]]
        answered = [r for r in ans if not r["abstained"] and r["answer"]]
        summary[part] = {
            "n_answerable": len(ans), "n_unanswerable": len(una),
            "abstention_rate_answerable": mean([float(r["abstained"]) for r in ans]),
            "false_answer_rate_unanswerable": mean([float(not r["abstained"] and not r["refused"]) for r in una]),
            "token_f1_answered": mean([r.get("token_f1") for r in answered]),
            "token_f1_all_answerable": mean([r.get("token_f1", 0.0) if not r["abstained"] else 0.0 for r in ans]) if part == "qa" else None,
            "citation_hit_rate": mean([float(r["citation_hit"]) for r in answered if "citation_hit" in r]),
            "citation_precision": mean([r.get("citation_precision") for r in answered]),
            "faithfulness_proxy_supported_share": mean([r.get("supported_share") for r in answered]),
            "fully_supported_answers": mean([float(r.get("supported_share") == 1.0) for r in answered if r.get("supported_share") is not None]),
            "median_latency_s": float(np.median([r["latency_s"] for r in ans + una])) if ans + una else None,
        }
    from sklearn.metrics import roc_auc_score

    if gate_rows:
        y = np.array([g["answerable"] for g in gate_rows]); sc = np.array([g["best_cosine"] for g in gate_rows])
        sweep = []
        for t in sorted(gate_rows[0]["decisions"]):
            d = np.array([g["decisions"][t] for g in gate_rows])
            sweep.append({"threshold": float(t), "answer_rate_answerable": float(d[y].mean()) if y.any() else None,
                          "false_answer_rate_unanswerable": float(d[~y].mean()) if (~y).any() else None,
                          "balanced_accuracy": float((d[y].mean() + (1 - d[~y].mean())) / 2) if y.any() and (~y).any() else None})
        best_row = max((r for r in sweep if r["balanced_accuracy"] is not None), key=lambda r: r["balanced_accuracy"], default=None)
        summary["gate"] = {"n_answerable": int(y.sum()), "n_unanswerable": int((~y).sum()),
                           "best_cosine_roc_auc": float(roc_auc_score(y, sc)) if len(np.unique(y)) > 1 else None,
                           "deployed_threshold": settings.notes_min_relevance,
                           "deployed": next((r for r in sweep if abs(r["threshold"] - settings.notes_min_relevance) < 1e-6), None),
                           "best_balanced_accuracy": best_row, "sweep": sweep,
                           "best_cosine_quantiles": {
                               "answerable_p05": float(np.percentile(sc[y], 5)) if y.any() else None,
                               "unanswerable_p95": float(np.percentile(sc[~y], 95)) if (~y).any() else None}}
    else:
        summary["gate"] = {"n_answerable": 0, "n_unanswerable": 0, "note": "no gate rows collected"}
    summary["nli_faithfulness"] = "not run: no NLI model available offline; downloading is not allowed during evaluation"
    summary["settings"] = eval_harness.settings_snapshot()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "grounding_summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    (OUT / "grounding_rows.json").write_text(json.dumps(_jsonable({"rows": rows, "gate": gate_rows}), indent=1), encoding="utf-8")
    answered_rows = [r for r in rows if r["answerable"] and not r["abstained"] and r["answer"] and not r.get("http_error")]
    subset = rng.sample(answered_rows, min(60, len(answered_rows))) if answered_rows else []
    for name in ("A", "B"):
        with (OUT / f"expert_rating_sheet_{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["part", "id", "question", "answer", "reference_or_source", "correctness_1to5", "faithful_yes_partial_no",
                        "cited_source_correct_yes_no", "notes"])
            for r in subset:
                w.writerow([r["part"], r["id"], r["question"], r["answer"], r.get("reference") or r.get("gold_source"), "", "", "", ""])
    print(json.dumps({k: v for k, v in summary.items() if k != "gate"} | {"gate": {k: v for k, v in summary["gate"].items() if k != "sweep"}}, indent=2))


if __name__ == "__main__":
    main()
