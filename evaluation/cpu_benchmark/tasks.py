"""Direct (in-process) benchmark tasks built on the production service functions.

Each task calls the same functions the FastAPI routes call (``backend.service.service``), with the
production model-loading paths and settings. The only instrumentation is ``LlamaRecorder``, a
transparent wrapper around the production ``Llama`` object that keeps the token ``usage`` that
llama-cpp-python already returns (``RAGGenerator._run_chatml`` discards it).
"""
from __future__ import annotations

import time
from typing import Any, Callable

from . import artifacts, device_guard
from .inputs import Item, qa_notes_document

STUDENT, TEACHER = "student", "teacher"


class LlamaRecorder:
    """Forwards every attribute and call to the wrapped ``Llama``; records per-call usage."""

    def __init__(self, llm: Any) -> None:
        object.__setattr__(self, "_wrapped", llm)
        object.__setattr__(self, "calls", [])
        object.__setattr__(self, "_timings", _timings_api())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        llm = self._wrapped
        ctx = _llama_ctx(llm) if self._timings else None
        if ctx is not None:
            try:
                self._timings[0](ctx)
            except Exception:
                ctx = None
        t0 = time.perf_counter()
        out = llm(*args, **kwargs)
        wall = time.perf_counter() - t0
        rec: dict[str, Any] = {"wall_s": wall, "max_tokens": kwargs.get("max_tokens")}
        if isinstance(out, dict):
            usage = out.get("usage") or {}
            rec["prompt_tokens"] = usage.get("prompt_tokens")
            rec["completion_tokens"] = usage.get("completion_tokens")
            try:
                rec["finish_reason"] = out["choices"][0].get("finish_reason")
            except (KeyError, IndexError, TypeError, AttributeError):
                pass
        else:
            rec["usage_na_reason"] = "streaming call; llama-cpp-python returns no usage block"
        if ctx is not None:
            try:
                t = self._timings[1](ctx)
                rec["prompt_eval_tokens"] = int(t.n_p_eval)
                rec["prompt_eval_ms"] = float(t.t_p_eval_ms)
                rec["decode_tokens"] = int(t.n_eval)
                rec["decode_ms"] = float(t.t_eval_ms)
            except Exception as exc:
                rec["timings_na_reason"] = f"llama.cpp performance counters failed: {exc}"
        self.calls.append(rec)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._wrapped, name, value)

    def drain(self) -> list[dict[str, Any]]:
        calls = list(self.calls)
        self.calls.clear()
        return calls


def _timings_api() -> tuple[Callable, Callable] | None:
    """(reset, read) per-context counters: llama_perf_context_* in 0.3.x, llama_*_timings in 0.2.x."""
    try:
        import llama_cpp

        if hasattr(llama_cpp, "llama_perf_context_reset") and hasattr(llama_cpp, "llama_perf_context"):
            return llama_cpp.llama_perf_context_reset, llama_cpp.llama_perf_context
        if hasattr(llama_cpp, "llama_reset_timings") and hasattr(llama_cpp, "llama_get_timings"):
            return llama_cpp.llama_reset_timings, llama_cpp.llama_get_timings
    except Exception:
        pass
    return None


def _llama_ctx(llm: Any) -> Any:
    try:
        return llm._ctx.ctx
    except AttributeError:
        return None


def summarize_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate generator calls of one request; token fields are None when not reported by llama.cpp."""
    out: dict[str, Any] = {"generator_calls": len(calls)}
    if not calls:
        return out

    def total(key: str) -> int | None:
        vals = [c.get(key) for c in calls]
        return None if any(v is None for v in vals) else int(sum(vals))

    out["prompt_tokens"] = total("prompt_tokens")
    out["completion_tokens"] = total("completion_tokens")
    out["prompt_eval_tokens"] = total("prompt_eval_tokens")
    out["decode_tokens"] = total("decode_tokens")
    llm_wall = sum(c["wall_s"] for c in calls)
    out["generator_wall_s"] = round(llm_wall, 4)
    if out["completion_tokens"] is not None and llm_wall > 0:
        out["completion_tokens_per_s"] = round(out["completion_tokens"] / llm_wall, 3)
    decode_ms = [c.get("decode_ms") for c in calls]
    if out["decode_tokens"] and all(v is not None for v in decode_ms) and sum(decode_ms) > 0:
        out["decode_tokens_per_s"] = round(out["decode_tokens"] / (sum(decode_ms) / 1000.0), 3)
    pe_ms = [c.get("prompt_eval_ms") for c in calls]
    if out["prompt_eval_tokens"] and all(v is not None for v in pe_ms) and sum(pe_ms) > 0:
        out["prompt_eval_tokens_per_s"] = round(out["prompt_eval_tokens"] / (sum(pe_ms) / 1000.0), 3)
    out["finish_reasons"] = [c.get("finish_reason") for c in calls]
    out["length_capped_calls"] = sum(1 for c in calls if c.get("finish_reason") == "length")
    return out


# --------------------------------------------------------------------------------------------
# Base task
# --------------------------------------------------------------------------------------------
class Task:
    name = ""
    models: list[str] = []
    uses_generator = False
    uses_classifier = False
    uses_encoder = False

    def __init__(self, device_mode: str, selection: dict[str, Any]) -> None:
        self.device_mode = device_mode
        self.selection = selection
        self.recorder: LlamaRecorder | None = None
        self.notes: list[str] = []
        self.static: dict[str, Any] = {}
        self.artifact_checks: list[dict[str, Any]] = []

    # Imported lazily so the worker can apply the CPU/offline environment first.
    @property
    def service(self) -> Any:
        from backend.service import service

        return service

    @property
    def settings(self) -> Any:
        from backend.config import settings

        return settings

    def load_stages(self) -> list[tuple[str, Callable[[], Any]]]:
        stages: list[tuple[str, Callable[[], Any]]] = []
        if self.uses_generator:
            stages.append(("generator_load_and_warmup", self._load_generator))
        if self.uses_classifier:
            stages.append(("bloom_classifier_load", self._load_classifier))
        if self.uses_encoder:
            stages.append(("bge_encoder_load", self._load_encoder))
        return stages

    def begin_request(self) -> None:
        if self.recorder is not None:
            self.recorder.drain()

    def run(self, item: Item) -> dict[str, Any]:
        raise NotImplementedError

    def after(self, item: Item, meta: dict[str, Any]) -> None:
        """Untimed post-processing (token counting, call aggregation)."""
        if self.recorder is not None:
            meta.update(summarize_calls(self.recorder.drain()))

    # ---- production loaders -------------------------------------------------------------
    def _load_generator(self) -> dict[str, Any]:
        report = self.service.warmup()  # production startup path: load GGUF, 1-token run, prime prompt cache
        if report.get("state") != "ready" or not report.get("generator"):
            raise RuntimeError(f"generator warmup failed: {report.get('generator_error') or report}")
        gen = self.service._generator
        self.artifact_checks.append(artifacts.assert_loaded("generator", gen.model_path))
        self.recorder = LlamaRecorder(gen.llm)
        gen.llm = self.recorder
        meta = dict(getattr(self.recorder._wrapped, "metadata", None) or {})
        self.static["gguf_metadata"] = {k: meta.get(k) for k in (
            "general.name", "general.architecture", "general.file_type", "general.quantization_version",
            "general.size_label", "qwen2.block_count", "qwen2.context_length") if k in meta}
        expected = artifacts.load_lock()["artifacts"]["generator"]["expected_gguf_metadata"]
        wrong = {k: meta.get(k) for k, v in expected.items() if str(meta.get(k)) != v}
        if wrong:
            raise artifacts.ArtifactError(f"GGUF metadata differs from the pinned v3.9 Q4_K_M generator: {wrong}")
        self.artifact_checks.append({"check": "generator_gguf_metadata", "value": {k: meta.get(k) for k in expected},
                                     "expected": expected, "passed": True})
        self.static["generator"] = {
            "model_path": str(gen.model_path), "n_ctx": gen.n_ctx, "n_threads": gen.n_threads,
            "n_threads_batch": self.settings.generator_batch_threads,
            "prompt_cache_mb": self.settings.generator_prompt_cache_mb,
            "n_gpu_layers_setting": self.settings.generator_gpu_layers,
            "primed_prompts": report.get("primed_prompts"),
            "rewrite_model": report.get("rewrite_model", "shared generator (blend disabled)"),
        }
        return {"primed_prompts": report.get("primed_prompts")}

    def _load_classifier(self) -> dict[str, Any]:
        info = self.service.load_bloom()
        pred = self.service._bloom
        self.artifact_checks.append(artifacts.assert_loaded("bloom_classifier", pred.model_dir))
        # predict_bloom._load_tokenizer falls back to the base model's tokenizer if the pinned one fails.
        tok_src = getattr(getattr(pred, "_tokenizer", None), "name_or_path", None)
        self.artifact_checks.append({**artifacts.assert_loaded("bloom_classifier", tok_src),
                                     "check": "bloom_classifier_tokenizer_from_pinned_path"})
        dtypes = sorted({str(p.dtype).replace("torch.", "") for p in pred._model.parameters()})
        expected_dtype = artifacts.load_lock()["artifacts"]["bloom_classifier"]["expected_runtime_dtype_cpu"]
        if self.device_mode == "cpu" and dtypes != [expected_dtype]:
            raise artifacts.ArtifactError(f"classifier runtime dtype {dtypes}; the deployed CPU path loads {expected_dtype}")
        self.artifact_checks.append({"check": "bloom_classifier_runtime_dtype", "value": dtypes,
                                     "expected": [expected_dtype] if self.device_mode == "cpu" else "not enforced",
                                     "passed": dtypes == [expected_dtype] if self.device_mode == "cpu" else None})
        self.static["bloom_classifier"] = {"checkpoint": info.get("checkpoint"), "model_dir": str(pred.model_dir),
                                           "quantized": bool(pred.quantized), "runtime_dtypes": dtypes,
                                           "tokenizer_source": str(tok_src)}
        return info

    def _encoder_retriever(self, sid: str) -> Any:
        return self.service.workspace(sid)["public"]

    def _load_encoder(self) -> dict[str, Any]:
        enc = self._encoder_retriever(self.sid).model
        if getattr(enc, "backend", "") != "transformers":
            raise RuntimeError("BGE encoder did not load; StableTextEncoder fell back to the hashing backend. "
                               "Hashing timings are not reported as BGE timings.")
        # StableTextEncoder would otherwise silently use a Hugging Face cache copy of BAAI/bge-small-en-v1.5.
        self.artifact_checks.append(artifacts.assert_loaded("retrieval_encoder", enc.model_ref))
        self.static["encoder"] = {"model_ref": str(enc.model_ref), "backend": enc.backend, "device": enc.device,
                                  "max_length": enc.max_length, "encode_batch_size": enc.encode_batch_size}
        return {"backend": enc.backend}

    def _index_notes(self) -> dict[str, Any]:
        text, meta = qa_notes_document()
        res = self.service.index_text(self.sid, STUDENT, text, "qa_benchmark_notes", "public", "study_material")
        retr = self._encoder_retriever(self.sid)
        self.static["retrieval_corpus"] = {**meta, "indexed_chunks": res.get("indexed_chunks"),
                                           "faiss_ntotal": int(retr._index.ntotal), "dim": int(retr._dim)}
        return {"indexed_chunks": res.get("indexed_chunks")}

    sid = "bench_session"

    # ---- verification -------------------------------------------------------------------
    def verify(self) -> dict[str, Any]:
        checks = device_guard.torch_checks(self.device_mode)
        if self.uses_generator and self.service._generator is not None:
            checks += device_guard.llama_checks("generator", self.service._generator.llm,
                                                self.settings.generator_gpu_layers, self.device_mode)
            rw = self.service._rewrite_llm
            if rw:
                checks += device_guard.llama_checks("rewrite_model", rw, 0, self.device_mode)
            else:
                checks.append({"check": "rewrite_model_separate_instance", "value": False, "passed": None,
                               "required": False, "note": "blended rewrite model disabled; rewrites use the shared generator"})
        if self.uses_classifier:
            pred = self.service._bloom
            checks += device_guard.module_device_check("bloom_classifier", getattr(pred, "_model", None), self.device_mode)
        if self.uses_encoder:
            enc = self._encoder_retriever(self.sid).model
            checks.append({"check": "bge_encoder_backend", "value": enc.backend, "passed": enc.backend == "transformers",
                           "required": True, "note": "hashing fallback would invalidate BGE measurements"})
            checks += device_guard.module_device_check("bge_encoder", getattr(enc, "_model", None), self.device_mode)
        libs = device_guard.loaded_gpu_libraries()
        if libs.get("libraries") is None:
            checks.append({"check": "gpu_runtime_libraries_loaded", "value": None, "passed": None, "required": False,
                           "note": libs.get("na_reason", "")})
        else:
            checks.append({"check": "gpu_runtime_libraries_loaded", "value": libs["libraries"],
                           "passed": (not libs["libraries"]) if self.device_mode == "cpu" else None, "required": True,
                           "note": "CUDA/ROCm/Vulkan/Metal runtime DLLs mapped into the process"})
        return device_guard.summarize_verification(checks, self.device_mode)


# --------------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------------
class BloomClassification(Task):
    name = "bloom_classification"
    models = ["Qwen2.5-0.5B Bloom classifier (transformers)"]
    uses_classifier = True

    def run(self, item: Item) -> dict[str, Any]:
        out = self.service.classify_teacher_question(item.payload["question"])
        return {"predicted_level": out.get("level"), "accepted": out.get("accepted"),
                "confidence": out.get("confidence")}

    def after(self, item: Item, meta: dict[str, Any]) -> None:
        from predict_bloom import build_prompt

        tok = self.service._bloom._tokenizer
        meta["input_tokens"] = len(tok(build_prompt(item.payload["question"]), truncation=True, max_length=256)["input_ids"])
        meta["matches_dataset_label"] = (meta.get("predicted_level") == item.meta.get("gold_level")) if meta.get("predicted_level") else None


class AcademicQA(Task):
    name = "academic_qa"
    models = ["Qwen2.5-1.5B multitask GGUF (llama.cpp)", "BGE-small-en-v1.5 + FAISS"]
    uses_generator = True
    uses_encoder = True
    sid = "bench_qa"

    def load_stages(self) -> list[tuple[str, Callable[[], Any]]]:
        return super().load_stages() + [("index_retrieval_corpus", self._index_notes)]

    def run(self, item: Item) -> dict[str, Any]:
        out = self.service.answer(self.sid, STUDENT, item.payload["question"], "public", 4)
        md = out.get("metadata") or {}
        return {"refused": out.get("refused"), "privacy_status": out.get("privacy_status"),
                "not_in_notes": bool(md.get("not_in_notes")), "context_chunks": md.get("context_chunks"),
                "mode": md.get("mode"), "answer_chars": len(out.get("answer") or ""), "sources": len(out.get("sources") or [])}

    def after(self, item: Item, meta: dict[str, Any]) -> None:
        super().after(item, meta)
        if meta.get("generator_wall_s") is not None and meta.get("latency_s") is not None:
            meta["non_generation_s"] = round(meta["latency_s"] - meta["generator_wall_s"], 4)


class Summarization(Task):
    name = "summarization"
    models = ["Qwen2.5-1.5B multitask GGUF (llama.cpp)"]
    uses_generator = True
    sid = "bench_summarization"  # empty corpus: production routes pasted text to _summarize_pasted

    def run(self, item: Item) -> dict[str, Any]:
        out = self.service.answer(self.sid, STUDENT, item.payload["source_text"], "public", 4, summary=True)
        md = out.get("metadata") or {}
        return {"task_mode": md.get("task_mode"), "finish_reason": md.get("finish_reason"),
                "completion_truncated": md.get("completion_truncated"), "missing_source": md.get("missing_source"),
                "sectioned_path": len(item.payload["source_text"]) > self.settings.generator_summary_sectioned_min_chars,
                "summary_chars": len(out.get("answer") or "")}


class BloomTransformation(Task):
    name = "bloom_transformation"
    models = ["Qwen2.5-1.5B multitask GGUF (llama.cpp)", "Qwen2.5-0.5B Bloom classifier (verification)"]
    uses_generator = True
    uses_classifier = True  # target_level_rewrite verifies each draft with the deployed classifier
    sid = "bench_rewrite"

    def run(self, item: Item) -> dict[str, Any]:
        target = item.payload["target_level"]
        out = self.service.target_level_rewrite(self.sid, item.payload["question"], target)
        return {"type": out.get("type"), "attempts": out.get("attempts"), "generator": out.get("generator"),
                "verified_level": out.get("verified_level"),
                "reached_target": (out.get("verified_level") == target) if out.get("verified_level") else None,
                "needs_review": out.get("needs_review"), "rewrite_chars": len(out.get("rewritten") or "")}


class EmbeddingPassages(Task):
    name = "embedding_passages"
    models = ["BGE-small-en-v1.5 (transformers, CPU)"]
    uses_encoder = True
    sid = "bench_embedding"

    def run(self, item: Item) -> dict[str, Any]:
        emb = self._encoder_retriever(self.sid)._encode_passages(item.payload["passages"])
        return {"texts": int(emb.shape[0]), "embedding_dim": int(emb.shape[1])}

    def after(self, item: Item, meta: dict[str, Any]) -> None:
        enc = self._encoder_retriever(self.sid).model
        toks = enc._tokenizer(enc._apply_prefix(item.payload["passages"], mode="passage"), truncation=True,
                              max_length=enc.max_length)["input_ids"]
        meta["input_tokens"] = int(sum(len(t) for t in toks))
        if meta.get("latency_s"):
            meta["texts_per_s"] = round(meta["texts"] / meta["latency_s"], 3)


class EmbeddingQuery(Task):
    name = "embedding_query"
    models = ["BGE-small-en-v1.5 (transformers, CPU)"]
    uses_encoder = True
    sid = "bench_embedding"

    def run(self, item: Item) -> dict[str, Any]:
        emb = self._encoder_retriever(self.sid)._encode_queries([item.payload["question"]])
        return {"texts": int(emb.shape[0]), "embedding_dim": int(emb.shape[1])}

    def after(self, item: Item, meta: dict[str, Any]) -> None:
        enc = self._encoder_retriever(self.sid).model
        toks = enc._tokenizer(enc._apply_prefix([item.payload["question"]], mode="query"), truncation=True,
                              max_length=enc.max_length)["input_ids"]
        meta["input_tokens"] = int(sum(len(t) for t in toks))
        if meta.get("latency_s"):
            meta["texts_per_s"] = round(meta["texts"] / meta["latency_s"], 3)


def _production_pool(n_chunks: int, top_k: int = 4) -> int:
    # backend/service.py answer(): n_all = max(8, top_k, min(len(chunks), 400))
    return max(8, top_k, min(n_chunks, 400))


class FaissSearch(Task):
    name = "faiss_search"
    models = ["FAISS IndexFlatL2 (search only; query embeddings precomputed outside timing)"]
    uses_encoder = True
    sid = "bench_faiss"

    def load_stages(self) -> list[tuple[str, Callable[[], Any]]]:
        return super().load_stages() + [("index_retrieval_corpus", self._index_notes),
                                        ("precompute_query_embeddings", self._precompute)]

    def _precompute(self) -> dict[str, Any]:
        retr = self._encoder_retriever(self.sid)
        self.q_emb = {}
        for item in self.selection["warmup"] + self.selection["measured"]:
            q = item.payload["question"]
            self.q_emb[item.item_id] = retr._perturb_query(q, retr._encode_queries([q]))
        self.pool = min(len(retr._docs), _production_pool(len(retr._docs)))
        saved = self.settings.data_dir / self.sid / "public" / "index.faiss"  # written by service.index_text
        self.static["faiss_index"] = {"type": type(retr._index).__name__, "ntotal": int(retr._index.ntotal),
                                      "dim": int(retr._index.d), "search_k": self.pool,
                                      "serialized_bytes": saved.stat().st_size if saved.is_file() else None,
                                      "embedding_matrix_bytes": int(retr._embeddings.nbytes)}
        return {"queries": len(self.q_emb)}

    def run(self, item: Item) -> dict[str, Any]:
        distances, indices = self._encoder_retriever(self.sid)._index.search(self.q_emb[item.item_id], self.pool)
        return {"returned": int((indices[0] >= 0).sum()), "k": self.pool}


class Retrieval(Task):
    name = "retrieval"
    models = ["BGE-small query encoding + FAISS search + privacy re-ranker (PrivacyRetriever.retrieve)"]
    uses_encoder = True
    sid = "bench_retrieval"

    def load_stages(self) -> list[tuple[str, Callable[[], Any]]]:
        return super().load_stages() + [("index_retrieval_corpus", self._index_notes)]

    def run(self, item: Item) -> dict[str, Any]:
        retr = self._encoder_retriever(self.sid)
        pool = _production_pool(len(retr._docs))
        res = retr.retrieve(item.payload["question"], top_k=pool, candidate_pool=pool, rank_by="relevance")
        return {"returned": len(res), "top_cosine": round(float(res[0].cosine), 4) if res else None}


class IntegratedService(Task):
    name = "integrated_service"
    models = ["all production models co-resident in one process (generator, classifier, BGE + FAISS)"]
    uses_generator = True
    uses_classifier = True
    uses_encoder = True
    sid = "bench_integrated"
    sid_sum = "bench_integrated_summary"

    def load_stages(self) -> list[tuple[str, Callable[[], Any]]]:
        return super().load_stages() + [("index_retrieval_corpus", self._index_notes)]

    def run(self, item: Item) -> dict[str, Any]:
        p, svc, sub = item.payload, self.service, {}

        failed: list[str] = []

        def timed(name: str, fn: Callable[[], Any]) -> None:
            calls_before = len(self.recorder.calls) if self.recorder is not None else 0
            t0 = time.perf_counter()
            try:
                fn()
            except Exception as exc:  # one failing step must not hide the others' timings
                failed.append(name)
                sub[f"{name}_error"] = type(exc).__name__
            finally:
                sub[f"{name}_s"] = round(time.perf_counter() - t0, 4)
                if self.recorder is not None:
                    sub[f"{name}_generator_calls"] = len(self.recorder.calls) - calls_before

        timed("classify", lambda: svc.classify_teacher_question(p["classify_question"]))
        timed("qa", lambda: svc.answer(self.sid, STUDENT, p["qa_question"], "public", 4))
        timed("summarize", lambda: svc.answer(self.sid_sum, STUDENT, p["source_text"], "public", 4, summary=True))
        timed("rewrite", lambda: svc.target_level_rewrite(self.sid, p["rewrite_question"], p["target_level"]))
        sub["failed_subops"] = failed
        return sub


TASKS: dict[str, type[Task]] = {t.name: t for t in (
    BloomClassification, AcademicQA, Summarization, BloomTransformation, EmbeddingPassages, EmbeddingQuery,
    FaissSearch, Retrieval, IntegratedService)}
