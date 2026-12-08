"""Fixed benchmark inputs drawn from datasets already in the repository.

Selection is deterministic (file order). Warm-up and measured requests use different items so the
generator's KV-prefix reuse and prompt cache do not see repeated prompts. The manifest records item
IDs, lengths and SHA-256 hashes only; input text is never written to benchmark outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
V39 = REPO_ROOT / "data" / "multitask_bloom_rewrite_separate_eduguard_v3_9"

DATASETS = {
    "figshare_test": {
        "path": REPO_ROOT / "data" / "figshare_bloom_v1_test.csv",
        "sensitivity": "public dataset (Figshare Bloom taxonomy questions)",
    },
    "qa_test": {
        "path": V39 / "qa" / "test.jsonl",
        "sensitivity": "originally authored QA items; text kept out of reports",
    },
    "summarization_test": {
        "path": V39 / "summarization" / "test.jsonl",
        "sensitivity": "curriculum-derived lecture material (restricted): IDs and hashes only",
    },
    "rewrite_test": {
        "path": V39 / "bloom_rewrite" / "test.jsonl",
        "sensitivity": "exam-question-derived rewrite items (restricted): IDs and hashes only",
    },
}

# backend/schemas.py TextRequest.question max_length; also the API limit for /summarize.
MAX_REQUEST_CHARS = 4000
SUMMARY_MIN_SOURCE_WORDS = 30  # backend/service.py SUMMARY_MIN_SOURCE_WORDS


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            h.update(block)
    return h.hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@dataclass
class Item:
    item_id: str
    payload: dict[str, Any]  # texts used by the task; never serialized to outputs
    meta: dict[str, Any] = field(default_factory=dict)

    def manifest_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"item_id": self.item_id, **self.meta}
        for key, value in self.payload.items():
            if isinstance(value, str):
                row[f"{key}_chars"] = len(value)
                row[f"{key}_sha256"] = sha256_text(value)
            elif isinstance(value, list):
                row[f"{key}_count"] = len(value)
                row[f"{key}_sha256"] = sha256_text("\n\u241e\n".join(map(str, value)))
        return row


def classification_items() -> list[Item]:
    with DATASETS["figshare_test"]["path"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [Item(f"figshare_test_row_{i:04d}", {"question": r["question"]}, {"gold_level": r.get("bloom_level", "")})
            for i, r in enumerate(rows) if (r.get("question") or "").strip()]


def qa_rows() -> list[dict[str, Any]]:
    return _jsonl(DATASETS["qa_test"]["path"])


def qa_items() -> list[Item]:
    return [Item(str(r["id"]), {"question": r["question"]}, {"qa_type": r.get("qa_type_canonical", "")}) for r in qa_rows()]


def qa_notes_document() -> tuple[str, dict[str, Any]]:
    """All QA test items as one study-notes document, one headed section per item.

    Each section holds the item's question and reference answer, so the question's key terms occur in
    the notes and the production relevance gate lets generation run (the benchmark measures latency,
    not answer quality). Indexed through the production ``service.index_text`` path.
    """
    sections = []
    for r in qa_rows():
        heading = " ".join(str(r.get("topic") or r["id"]).split())[:80].rstrip(".:;?!")
        sections.append(f"{heading}\n{str(r['question']).strip()} {str(r['reference_answer']).strip()}")
    text = "\n\n".join(sections)
    return text, {"source": "qa_test question + reference_answer", "sections": len(sections), "chars": len(text),
                  "sha256": sha256_text(text)}


def passage_items(batch_size: int = 12) -> list[Item]:
    """Fixed batches of passages (QA reference answers, then reference summaries) for embedding throughput.

    12 = the BGE profile's encode_batch_size, so each request is exactly one production encoder batch.
    """
    answers = [(str(r["id"]), str(r["reference_answer"])) for r in qa_rows()]
    answers += [(str(r["id"]), str(r["summary"])) for r in _jsonl(DATASETS["summarization_test"]["path"])
                if str(r.get("summary") or "").strip()]
    items = []
    for start in range(0, len(answers) - batch_size + 1, batch_size):
        chunk = answers[start:start + batch_size]
        items.append(Item(f"qa_answers_{start:03d}_{start + batch_size - 1:03d}", {"passages": [t for _, t in chunk]},
                          {"source_ids": [i for i, _ in chunk]}))
    return items


def summarization_items() -> list[Item]:
    items = []
    for r in _jsonl(DATASETS["summarization_test"]["path"]):
        src = str(r.get("source_text") or "")
        if len(src) <= MAX_REQUEST_CHARS and len(src.split()) >= SUMMARY_MIN_SOURCE_WORDS:
            items.append(Item(str(r["id"]), {"source_text": src}, {"format": r.get("summarization_format", "")}))
    return items


def rewrite_items() -> list[Item]:
    return [Item(str(r["id"]), {"question": r["source_question"], "target_level": r["target_bloom_level"]},
                 {"source_level": r.get("source_bloom_level", ""), "target_level": r["target_bloom_level"]})
            for r in _jsonl(DATASETS["rewrite_test"]["path"])]


def integrated_items() -> list[Item]:
    """One integrated request = one classification, one QA, one summary and one rewrite."""
    c, q, s, r = classification_items(), qa_items(), summarization_items(), rewrite_items()
    n = min(len(c), len(q), len(s), len(r))
    return [Item(f"integrated_{i:03d}", {
        "classify_question": c[i].payload["question"], "qa_question": q[i].payload["question"],
        "source_text": s[i].payload["source_text"], "rewrite_question": r[i].payload["question"],
        "target_level": r[i].payload["target_level"],
    }, {"components": [c[i].item_id, q[i].item_id, s[i].item_id, r[i].item_id]}) for i in range(n)]


TASK_INPUTS = {
    "bloom_classification": ("figshare_test", classification_items),
    "academic_qa": ("qa_test", qa_items),
    "summarization": ("summarization_test", summarization_items),
    "bloom_transformation": ("rewrite_test", rewrite_items),
    "embedding_passages": ("qa_test+summarization_test", passage_items),
    "embedding_query": ("qa_test", qa_items),
    "faiss_search": ("qa_test", qa_items),
    "retrieval": ("qa_test", qa_items),
    "integrated_service": ("figshare_test+qa_test+summarization_test+rewrite_test", integrated_items),
}
TASK_INPUTS.update({f"api_{k}": TASK_INPUTS[k] for k in ("bloom_classification", "summarization",
                                                         "bloom_transformation", "academic_qa")})


def select(task: str, warmup: int, runs: int) -> dict[str, Any]:
    """Distinct warm-up and measured items; cycles (and says so) only if the pool is too small."""
    dataset_key, loader = TASK_INPUTS[task]
    pool = loader()
    if not pool:
        raise RuntimeError(f"no usable inputs for task {task}")
    need = warmup + runs
    repeated = need > len(pool)
    chosen = [pool[i % len(pool)] for i in range(need)]
    return {"dataset": dataset_key, "pool_size": len(pool), "repeated_inputs": repeated,
            "warmup": chosen[:warmup], "measured": chosen[warmup:]}


def manifest_for(task: str, warmup: int, runs: int) -> dict[str, Any]:
    sel = select(task, warmup, runs)
    datasets = []
    for key in sel["dataset"].split("+"):
        info = DATASETS[key]
        path = info["path"]
        datasets.append({"key": key, "path": str(path.relative_to(REPO_ROOT)), "sha256": sha256_file(path),
                         "sensitivity": info["sensitivity"]})
    out: dict[str, Any] = {
        "task": task, "datasets": datasets, "pool_size": sel["pool_size"], "repeated_inputs": sel["repeated_inputs"],
        "selection": "deterministic file order; first warm-up items, then measured items",
        "warmup_items": [i.manifest_row() for i in sel["warmup"]],
        "measured_items": [i.manifest_row() for i in sel["measured"]],
    }
    if task in {"academic_qa", "faiss_search", "retrieval", "integrated_service", "api_academic_qa"}:
        out["retrieval_corpus"] = qa_notes_document()[1]
    if task in {"summarization", "api_summarization"}:
        out["filter"] = f"source_text <= {MAX_REQUEST_CHARS} chars (API request limit) and >= {SUMMARY_MIN_SOURCE_WORDS} words"
    return out
