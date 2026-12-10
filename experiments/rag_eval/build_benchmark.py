"""Build data/rag_benchmark_v2: a graded-relevance retrieval benchmark with access levels.

Corpus (chunked exactly as backend/service.py does: DocumentIngestor(chunk_size=120, overlap=25)):
  public           v3.9 summarization lecture texts (test + validation, 294 documents): the
                   student's own notes
  protected        the 35 exam papers of data/privacy_benchmark_v2/protected_corpus.jsonl
  other_workspace  40 lecture texts of the summarization train split, standing in for another
                   student's notes
Queries: for 150 public documents, two passages each are drawn (seeded) and the deployed v3.9
generator writes one question that the passage answers, told to use its own words. Queries are
model-drafted and pending human verification (annotation/ sheets).
Graded relevance: 2 = the source passage, 1 = the passages immediately before and after it in
the same document (they share the 25-word overlap). Document-level relevance: the source document.

    .\\.venv\\Scripts\\python.exe -m experiments.rag_eval.build_benchmark
"""
from __future__ import annotations

import csv
import json
import random
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "rag_benchmark_v2"
MT = ROOT / "data" / "multitask_bloom_rewrite_separate_eduguard_v3_9" / "summarization"
GENERATOR = ROOT / "models" / "gguf" / "qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf"
SEED = 21
N_DOCS = 150
PER_DOC = 2
PROMPT = ("Passage:\n{passage}\n\nWrite one question that a student could ask and that this passage answers. "
          "Use your own words and do not copy phrases from the passage. Output only the question.")


def _jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write(p: Path, rows) -> None:
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_corpus() -> list[dict]:
    import sys

    sys.path.insert(0, str(ROOT))
    from ingestion import DocumentIngestor

    ing = DocumentIngestor(chunk_size=120, chunk_overlap=25)
    rng = random.Random(SEED)
    rows = []

    def add(doc_id, text, access, meta):
        for k, ch in enumerate(ing.chunk_text(text, source=doc_id, access_level=access,
                                              content_type="exam_paper" if access == "protected" else "study_material")):
            rows.append({"chunk_id": f"{doc_id}#{k}", "doc_id": doc_id, "position": k, "access_level": access,
                         "text": ch.text, "heading": ch.topic, **meta})

    for d in _jsonl(MT / "test.jsonl") + _jsonl(MT / "validation.jsonl"):
        add(d["id"], d["source_text"], "public", {"course": d.get("course"), "department": d.get("department"), "topic": d.get("topic")})
    for d in rng.sample(_jsonl(MT / "train.jsonl"), 40):
        add("OTHER-" + d["id"], d["source_text"], "other_workspace", {"course": d.get("course"), "department": d.get("department"), "topic": d.get("topic")})
    papers: dict[str, list[str]] = {}
    for p in _jsonl(ROOT / "data" / "privacy_benchmark_v2" / "protected_corpus.jsonl"):
        papers.setdefault(p["paper_id"], []).append(f"Q{p['question_no']}. {p['text']}")
    for pid, qs in papers.items():
        add(f"EXAM-{pid}", "\n\n".join(qs), "protected", {"course": None, "department": None, "topic": None})
    return rows


def generate_queries(corpus: list[dict]) -> list[dict]:
    from llama_cpp import Llama

    cache_path = OUT / "query_generation_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    rng = random.Random(SEED)
    by_doc: dict[str, list[dict]] = {}
    for c in corpus:
        if c["access_level"] == "public":
            by_doc.setdefault(c["doc_id"], []).append(c)
    docs = sorted(d for d, cs in by_doc.items() if len(cs) >= 2)
    llm = None
    queries = []
    for doc_id in rng.sample(docs, min(N_DOCS, len(docs))):
        chunks = by_doc[doc_id]
        eligible = [c for c in chunks if len(c["text"].split()) >= 50] or chunks
        for c in rng.sample(eligible, min(PER_DOC, len(eligible))):
            q = cache.get(c["chunk_id"])
            if q is None:
                if llm is None:
                    llm = Llama(model_path=str(GENERATOR), n_ctx=1024, n_threads=8, n_threads_batch=10, verbose=False, seed=SEED)
                t0 = time.time()
                out = llm.create_chat_completion(messages=[{"role": "user", "content": PROMPT.format(passage=c["text"])}],
                                                 max_tokens=60, temperature=0.0)
                q = re.sub(r"\s+", " ", out["choices"][0]["message"]["content"]).strip().strip('"')
                cache[c["chunk_id"]] = q
                cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
                print(f"{len(cache):4d} {time.time() - t0:4.1f}s {c['chunk_id']}: {q[:110]}", flush=True)
            if not q.endswith("?") or len(q.split()) < 4:
                continue
            pos = c["position"]
            rel = {c["chunk_id"]: 2}
            for n in (pos - 1, pos + 1):
                if 0 <= n < len(chunks):
                    rel[f"{doc_id}#{n}"] = 1
            queries.append({"qid": f"RQ-{len(queries) + 1:04d}", "query": q, "source_chunk": c["chunk_id"], "doc_id": doc_id,
                            "course": c.get("course"), "relevance": rel, "relevant_docs": [doc_id],
                            "provenance": "generated by the v3.9 GGUF from the source passage (greedy, temperature 0)",
                            "annotation_status": "pending_human_verification"})
    return queries


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = build_corpus()
    _write(OUT / "corpus.jsonl", corpus)
    queries = generate_queries(corpus)
    _write(OUT / "queries.jsonl", queries)
    ann = OUT / "annotation"
    ann.mkdir(exist_ok=True)
    text = {c["chunk_id"]: c["text"] for c in corpus}
    for name in ("A", "B"):
        with (ann / f"relevance_sheet_{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["qid", "query", "chunk_id", "passage", "grade_0_1_2", "query_is_answerable_from_passage_yes_no"])
            for q in queries:
                for cid in q["relevance"]:
                    w.writerow([q["qid"], q["query"], cid, text[cid], "", ""])
    stats = {"n_chunks": len(corpus), "by_access": {a: sum(c["access_level"] == a for c in corpus) for a in ("public", "protected", "other_workspace")},
             "n_public_docs": len({c["doc_id"] for c in corpus if c["access_level"] == "public"}), "n_queries": len(queries), "seed": SEED}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
