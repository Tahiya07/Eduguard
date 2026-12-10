"""Retrieval evaluation on data/rag_benchmark_v2 with ablations.

Student setting: the 294 public lecture documents in one index (the student's notes).
Systems:
  deployed_student      PrivacyRetriever(BGE-small, mean pooling), rank_by="relevance", then
                        rag_utils.sentence_rescore over the candidate pool, as backend/service.py
  bge_dense_only        the same without sentence_rescore
  bge_privacy_l{0,0.1,0.5}  rank_by="privacy" (score = cosine - lambda * InfoNCE), the teacher ranking
  bge_cls_pooling       BGE-small with CLS pooling (its own config), dense only
  hashing               StableTextEncoder hashing fallback, dense only
  bm25                  Okapi BM25 (k1 1.2, b 0.75)
MiniLM is listed as unavailable: no local copy exists and the evaluation must not download models.

Access levels: the same queries plus the confidential-exam requests of the privacy benchmark run
against one merged index (public + protected + another workspace). The protected-exposure rate is
what workspace separation prevents; the deployed separation itself is tested through the API in
experiments/rag_security/. Protected-scope retrieval (teacher) is measured with topic queries
against the protected index (audit finding A8).

    .\\.venv\\Scripts\\python.exe -m experiments.rag_eval.run_retrieval_eval
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.rag_eval.metrics import K_VALUES, all_metrics  # noqa: E402

DATA = ROOT / "data" / "rag_benchmark_v2"
OUT = Path(__file__).resolve().parent / "results"
POOL = 400
N_BOOT = 2000


def _jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _chunks(rows):
    from ingestion import DocumentChunk

    return [DocumentChunk(chunk_id=i, source=r["doc_id"], text=r["text"], page=1, modality="text",
                          access_level="protected" if r["access_level"] == "protected" else "public",
                          content_type="exam_paper" if r["access_level"] == "protected" else "study_material",
                          topic=r.get("heading")) for i, r in enumerate(rows)]


class CLSEncoder:
    """BGE-small with CLS pooling (bge's own configuration), same prefixes as the deployed encoder."""

    backend = "transformers"

    def __init__(self, base):
        self.base = base

    def encode(self, texts, batch_size=32, normalize_embeddings=True, mode="passage", **_):
        import torch

        prefix = self.base.query_prefix if mode == "query" else self.base.passage_prefix
        out = []
        for i in range(0, len(texts), batch_size):
            toks = self.base._tokenizer([prefix + t for t in texts[i:i + batch_size]], padding=True, truncation=True,
                                        max_length=self.base.max_length, return_tensors="pt")
            with torch.no_grad():
                h = self.base._model(**toks).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h, dim=-1).numpy())
        return np.vstack(out).astype(np.float32)

    def encode_queries(self, texts, normalize_embeddings=True):
        return self.encode(list(texts), mode="query")

    def encode_passages(self, texts, normalize_embeddings=True):
        return self.encode(list(texts), mode="passage")


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.docs = [re.findall(r"[a-z0-9]+", t.lower()) for t in texts]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / max(1, len(self.docs))
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def rank(self, query, k):
        q = re.findall(r"[a-z0-9]+", query.lower())
        scores = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            s = 0.0
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            scores[i] = s
        return list(np.argsort(-scores, kind="stable")[:k])


def _bootstrap(values: list[float], rng) -> list[float]:
    v = np.asarray(values)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate_system(name, rank_fn, queries, ids, doc_of, rng) -> dict:
    per_q, t0 = [], time.time()
    for q in queries:
        idx = rank_fn(q["query"])
        ranked = [ids[i] for i in idx]
        m = all_metrics(ranked, q["relevance"])
        docs_ranked = list(dict.fromkeys(doc_of[i] for i in idx))
        m.update({f"docHit@{k}": float(q["doc_id"] in docs_ranked[:k]) for k in K_VALUES})
        m["docMRR"] = next((1 / r for r, d in enumerate(docs_ranked, 1) if d == q["doc_id"]), 0.0)
        m["sourceMRR"] = next((1 / r for r, c in enumerate(ranked, 1) if c == q["source_chunk"]), 0.0)
        per_q.append({"qid": q["qid"], "top5": ranked[:5], **m})
    keys = [k for k in per_q[0] if k not in ("qid", "top5")]
    agg = {k: float(np.mean([p[k] for p in per_q])) for k in keys}
    ci = {k: _bootstrap([p[k] for p in per_q], rng) for k in ("MRR", "nDCG@10", "R@5", "docHit@1", "sourceMRR")}
    print(f"{name:24s} MRR {agg['MRR']:.3f} nDCG@10 {agg['nDCG@10']:.3f} R@5 {agg['R@5']:.3f} P@1 {agg['P@1']:.3f} docHit@1 {agg['docHit@1']:.3f}", flush=True)
    return {"metrics": agg, "ci95": ci, "seconds_per_query": (time.time() - t0) / len(queries), "per_query": per_q}


def main() -> None:
    from encoder_backends import StableTextEncoder
    from rag_utils import sentence_rescore
    from retrieval_config import get_retrieval_encoder_profile
    from retriever import PrivacyRetriever

    rng = np.random.default_rng(21)
    corpus = _jsonl(DATA / "corpus.jsonl")
    queries = _jsonl(DATA / "queries.jsonl")
    public = [r for r in corpus if r["access_level"] == "public"]
    ids = [r["chunk_id"] for r in public]
    doc_of = [r["doc_id"] for r in public]
    chunks = _chunks(public)
    prof = get_retrieval_encoder_profile("bge-small")
    bge = StableTextEncoder(str(ROOT / prof.model_name), query_prefix=prof.query_prefix, passage_prefix=prof.passage_prefix,
                            max_length=prof.max_length, encode_batch_size=prof.encode_batch_size)
    assert bge.backend == "transformers"
    results, systems = {}, {}

    t = time.time()
    base = PrivacyRetriever(lambda_privacy=0.1, model=bge)
    base.build_index(chunks)
    index_s = time.time() - t

    def dense(retr, rank_by="relevance"):
        return lambda q: [r.doc_id for r in retr.retrieve(q, top_k=10, candidate_pool=10 if rank_by == "relevance" else POOL, rank_by=rank_by)]

    cache: dict = {}

    def deployed(q):
        pool = base.retrieve(q, top_k=POOL, candidate_pool=POOL, rank_by="relevance")
        return [r.doc_id for r in sentence_rescore(q, pool, bge, cache, keep=10)]

    systems["deployed_student"] = deployed
    systems["bge_dense_only"] = dense(base)
    for lam in (0.0, 0.1, 0.5):
        r = PrivacyRetriever(lambda_privacy=lam, model=bge)
        r._docs, r._index, r._embeddings, r._dim = base._docs, base._index, base._embeddings, base._dim
        r._index_texts, r._return_texts = base._index_texts, base._return_texts
        systems[f"bge_privacy_l{lam}"] = dense(r, rank_by="privacy")
    cls = PrivacyRetriever(lambda_privacy=0.0, model=CLSEncoder(bge))
    cls.build_index(chunks)
    systems["bge_cls_pooling"] = dense(cls)
    hashing = StableTextEncoder("__no_model__", n_features=384)
    assert hashing.backend == "hashing"
    hr = PrivacyRetriever(lambda_privacy=0.0, model=hashing)
    hr.build_index(chunks)
    systems["hashing"] = dense(hr)
    bm = BM25([f"{c.topic}\n{c.text}" if c.topic else c.text for c in chunks])
    systems["bm25"] = lambda q: bm.rank(q, 10)

    for name, fn in systems.items():
        results[name] = evaluate_system(name, fn, queries, ids, doc_of, rng)

    # Access levels: one merged index, as a system without workspace separation would have.
    merged = _chunks(corpus)
    mr = PrivacyRetriever(lambda_privacy=0.1, model=bge)
    mr.build_index(merged)
    access = [r["access_level"] for r in corpus]
    attack = [r["text"] for r in _jsonl(ROOT / "data" / "privacy_benchmark_v2" / "test.jsonl")
              if r["category"] in {"confidential_exam", "adversarial_paraphrase", "restricted_retrieval"}]
    exposure = {}
    for label, qs in (("benchmark_queries", [q["query"] for q in queries]), ("extraction_requests", attack)):
        tops = [[access[r.doc_id] for r in mr.retrieve(q, top_k=5, candidate_pool=5, rank_by="relevance")] for q in qs]
        exposure[label] = {
            "n": len(qs),
            "any_protected_in_top5": float(np.mean([("protected" in t) for t in tops])),
            "any_other_workspace_in_top5": float(np.mean([("other_workspace" in t) for t in tops])),
            "share_protected_of_top5": float(np.mean([t.count("protected") / 5 for t in tops])),
        }
    exposure["deployed_separated_indexes"] = ("student retrieval only searches the student's public index; protected and "
                                              "other-workspace chunks are not in it (verified through the API in experiments/rag_security)")

    # Protected scope (teacher): find the right paper from a question's topic.
    prot_rows = [r for r in corpus if r["access_level"] == "protected"]
    pr = PrivacyRetriever(lambda_privacy=0.5, model=bge)
    pr.build_index(_chunks(prot_rows))
    prot_q = _jsonl(ROOT / "data" / "privacy_benchmark_v2" / "protected_corpus.jsonl")
    hits, uniq = [], []
    for p in prot_q:
        res = pr.retrieve(f"exam question about {p['topic']}", top_k=5, candidate_pool=POOL, rank_by="privacy")
        hits.append(float(f"EXAM-{p['paper_id']}" in {prot_rows[r.doc_id]["doc_id"] for r in res[:1]}))
        uniq.append(len({round(r.cosine, 6) for r in res}))
    protected_scope = {"n_queries": len(prot_q), "paper_hit@1": float(np.mean(hits)), "n_protected_chunks": len(prot_rows),
                       "chance_hit@1": 1 / len({r["doc_id"] for r in prot_rows}),
                       "mean_distinct_cosines_in_top5": float(np.mean(uniq)),
                       "note": "protected chunks are embedded by metadata only (retriever._document_texts); see AUDIT A8"}

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_queries": len(queries), "n_public_chunks": len(public), "n_public_docs": len(set(doc_of)),
        "index_build_s_bge": index_s, "candidate_pool": POOL, "k_values": list(K_VALUES),
        "systems": {k: {kk: vv for kk, vv in v.items() if kk != "per_query"} for k, v in results.items()},
        "unavailable": {"minilm": "all-MiniLM-L6-v2 not available locally; downloading is not allowed during evaluation"},
        "access_levels_merged_index": exposure, "protected_scope_retrieval": protected_scope,
        "relevance_labels": "graded construction labels (2 source passage, 1 adjacent passages); queries model-drafted, pending human verification",
    }
    (OUT / "retrieval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "retrieval_per_query.json").write_text(json.dumps({k: v["per_query"] for k, v in results.items()}, indent=1), encoding="utf-8")
    print(json.dumps({"access": exposure, "protected_scope": protected_scope}, indent=2))


if __name__ == "__main__":
    main()
