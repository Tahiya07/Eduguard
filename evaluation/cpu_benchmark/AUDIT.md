# Phase 1 audit: CPU benchmarking of EduGuard

Scope: code inspection only. No model, adapter, dataset, or application configuration was changed.

## 1. Relevant files and their purposes

| File | Purpose for benchmarking |
|---|---|
| `backend/config.py` | `Settings` (pydantic-settings, reads `.env`). Generator path `models/qwen.gguf`, `generator_gpu_layers=-1`, threads, context 4096, prompt cache 768 MB, token caps (answer 160, summary 384, rewrite 96). Environment variables override `.env`. |
| `backend/service.py` | `FrameworkService` singleton `service`: production entry points `classify_teacher_question`, `answer` (QA and summarization), `target_level_rewrite`, `index_text`, `workspace`, `warmup`, `load_bloom`. |
| `backend/main.py` | FastAPI routes: `/auth/session`, `/models/load-bloom`, `/bloom/classify`, `/qa`, `/summarize`, `/teacher/exam/target-rewrite`, `/documents/*`, `/health`, `/models/status`. |
| `backend/auth.py` | Role tokens issued by `/auth/session` from a hashed access code stored in `data/access_control.json`. Each role maps to a fixed persistent workspace id. |
| `models.py` | `RAGGenerator` (llama-cpp-python `Llama`, `use_mmap=True`, greedy decoding, `LlamaRAMCache`, KV prefix reuse); `_run_chatml`, `summarize_text`, `generate_from_chunks`. |
| `predict_bloom.py` | `QwenBloomPredictor` (transformers `AutoModelForSequenceClassification`, merged Qwen2.5-0.5B). |
| `bloom_prompt.py` | `rewrite_to_target_level`, `generate_v3_rewrite` (called by `target_level_rewrite`). |
| `retriever.py`, `encoder_backends.py`, `retrieval_config.py` | `PrivacyRetriever` (FAISS `IndexFlatL2`, privacy re-ranker) and `StableTextEncoder` (BGE-small via transformers, `device="cpu"`, mean pooling, hashing fallback). |
| `ingestion.py` | `DocumentIngestor.chunk_text` (120-word chunks, 25 overlap, heading aware). |
| `runtime_utils.py` | `measure_rss_mb`, `measure_uss_mb`, retrieval governor. |
| `multi_slm.py`, `qwen_gguf_cli.py` | Legacy `llama-cli` subprocess path (`-ngl 0`); not used by the backend. |

Deployed artifacts. Correction to the first version of this audit: the `Settings` defaults (`models/qwen.gguf`,
and `models/qwen_bloom_merged0.5B` from `FrameworkService._bloom_path()`) are **not** what the portable package
runs. `build_exe.bat`, `scripts/copy_runtime_models.bat`, `dist/EduGuard/.env` and `app_launcher.py` configure:
- generator `models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf` (v3.9 multitask, Q4_K_M) for every task;
- Bloom classifier `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged`, packaged as the FP16 export
  of the FP32 repository folder (`scripts/export_classifier_fp16.py`) and loaded as FP32 on CPU by
  `predict_bloom.load_model`;
- `models/bge-small` (BAAI/bge-small-en-v1.5; transformers weights, not ONNX);
- packaged `.env`: context 4096, 8 threads, token budgets 160/384/96/96, `GENERATOR_REWRITE_LORA_SCALE=0`.

The benchmark now pins these files (`artifacts.lock.json`); see `PORTABLE_EVALUATION_GUIDE.md`. Three silent
substitution paths in production code are guarded by post-load assertions: `_bloom_path()` prefers
`data/federated_local/active_bloom_model.json` over `BLOOM_MODEL_DIR`; `predict_bloom._load_tokenizer` falls back
to the base model's tokenizer; `StableTextEncoder` falls back to a Hugging Face cache copy of the encoder.
Smoke runs made before this change (results dated 2026-12-08 19:06–19:37) used the centralized classifier and
are not measurements of the deployed combination.

Fixed evaluation data in the repository:
- `data/figshare_bloom_v1_test.csv` (public Figshare Bloom questions).
- `data/multitask_bloom_rewrite_separate_eduguard_v3_9/{qa,summarization,bloom_rewrite}/test.jsonl`, with 147, 147, and 351 rows.
- `data/rag_benchmark/` (6 queries over 5 documents; too small for 13 distinct requests).

## 2. Existing benchmark functionality

- `experiments/multitask_bloom_rewrite/scripts/benchmark_gguf.py`:
  - Loads a GGUF with its own `Llama(...)` call: ctx 512 and the llama.cpp default for `n_gpu_layers`.
  - Uses synthetic prompts and reports p50/p95 latency and RSS/USS after load.
  - Does not use the production loader or settings, and does not verify the device.
- `experiments/bloom_rewrite/scripts/measure_rewrite_resources.py`:
  - Standalone `Llama(n_gpu_layers=0)` using test prompts.
  - Reports startup time, mean/min/max latency, first-token time, and RSS/USS before, after load, and at the end.
  - Bypasses the production rewrite path (no classifier verification, no retries, different context size).
- `runtime_utils.measure_rss_mb` / `measure_uss_mb` provide single-point memory readings.
- `service.status()` reports process RSS only.

None of these benchmarks the classifier, embedding, FAISS search, QA, or summarization through the application. None separates cold and warm requests, samples peak memory during inference, records CPU utilization, or verifies CPU execution.

## 3. Missing measurements

- Load time per model through the production loader.
- Cold request latency (first request after load) and warm request latency.
- Mean, median, std, and p95 latency.
- Per-request peak RSS and USS sampled during inference.
- Process-lifetime peak working set.
- Resident pages of the memory-mapped GGUF (as opposed to the file size).
- Process CPU utilization and system CPU utilization.
- Runtime token counts: llama.cpp `usage` is computed but discarded by `RAGGenerator._run_chatml`.
- Prompt tokens actually evaluated versus those restored from the prompt cache.
- Embedding throughput and dimension; FAISS index size and search-only latency.
- Number of generator calls per request (rewrite retries, sectioned summaries, QA short-circuits).
- API overhead relative to direct service calls.
- Hardware, software, and settings metadata.
- An integrity check that model files are unchanged.

## 4. Limitations that affect benchmark validity

1. **GPU offload default.** `generator_gpu_layers=-1` offloads every layer if the installed llama.cpp build supports a GPU. The installed `llama_cpp 0.2.89` reports `llama_supports_gpu_offload() == False`. CPU mode still forces `GENERATOR_GPU_LAYERS=0` (process environment only) and verifies the effective `model_params.n_gpu_layers`.
2. **Implicit classifier device.** `predict_bloom.load_model` moves the classifier to CUDA (and FP16) whenever `torch.cuda.is_available()`. The installed torch is `2.14.0+cpu`. CPU mode also sets `CUDA_VISIBLE_DEVICES=""` for the benchmark process and verifies parameter devices after load.
3. **Silent encoder fallback.** `StableTextEncoder` falls back to a hashing encoder if BGE cannot load. The benchmark treats `backend != "transformers"` as a failure instead of reporting hashing timings as BGE timings.
4. **Caching.** The generator reuses the KV-cache prefix and a 768 MB RAM prompt cache, and warmup pre-fills task prefixes. Repeating identical inputs would understate latency, so warm-up and measured requests use distinct items. The prompt cache stays enabled because it is production behaviour, and evaluated prompt tokens are recorded.
5. **Variable work per request.**
   - Bloom transformation runs up to three generations plus classifier checks.
   - Summaries longer than 3,500 characters are summarized section by section.
   - QA can return "notes don't cover this" without generating.
   - Calls and tokens per request are recorded so latency is not misread.
6. **Shared and separate generators.** QA, summarization, and rewrite share one `Llama` instance. The optional blended rewrite model (a second `Llama`) is disabled by default (`generator_rewrite_lora_scale=0`).
7. **Persistent writes.** `index_text` writes FAISS stores under `settings.data_dir`. Direct benchmarks set `DATA_DIR` to a temporary directory inside the run folder and delete it afterwards. API benchmarks would write to the role's persistent workspace, so API QA is off unless explicitly allowed and the workspace is empty.
8. **Request size limit.** `TextRequest.question` is capped at 4,000 characters, so summarization inputs are restricted to sources of at most 4,000 characters for both direct and API runs.
9. **Memory semantics.**
   - Windows RSS (working set) includes resident pages of the memory-mapped GGUF, which are shared and file-backed.
   - USS counts private pages only.
   - psutil's `vms` on Windows is private commit (pagefile usage), not address-space size.
   - Shared memory is not exposed by psutil on Windows.
   - The report labels each metric accordingly and never adds file sizes to memory.
10. **Sensitive inputs.** Summarization sources (`UAP-CURR-*`, review status "curriculum verification pending") and rewrite items are institutional or derived exam material. Reports contain only item IDs, lengths, and SHA-256 hashes, never input or output text.

## 5. Reuse versus new implementation

Reused as-is (called, never modified):
- `service.warmup`, `service.load_bloom`, `service.classify_teacher_question`, `service.answer`, `service.target_level_rewrite`, `service.index_text`, `service.workspace`.
- `PrivacyRetriever.retrieve`, `_encode_passages`, `_encode_queries`.
- The FAISS index built by production code.
- The existing API routes and the authentication flow.

New (benchmark-only, under `evaluation/cpu_benchmark/`):
- CPU-environment guard and verification.
- Offline network guard.
- Per-request resource sampler.
- Transparent call recorder around the production `Llama` object that reads the `usage` llama.cpp already returns.
- Fixed-input selection and manifest.
- Per-task subprocess workers for clean memory baselines.
- API client.
- Report generator.

The existing experiment scripts are not reused for measurement because they bypass production loading, settings, and decoding paths. Their RSS/USS approach (psutil `memory_info` / `memory_full_info`) is kept.
