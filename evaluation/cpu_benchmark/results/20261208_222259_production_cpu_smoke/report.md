# EduGuard CPU benchmark report

- Run: `20261208_222259_production_cpu_smoke` (started 2026-12-08T16:22:59Z, finished 2026-12-08T16:35:12Z)
- Configuration profile: `production`; device mode: `cpu`; protocol: 1 warm-up + 2 measured requests per operation, sequential, one fresh process per operation — **smoke test, not a full benchmark**
- Hardware: 12th Gen Intel(R) Core(TM) i5-1235U, 10 physical / 12 logical cores, 7903 MB RAM; OS: Windows-10-10.0.26300-SP0
- Command: `python.exe -m evaluation.cpu_benchmark.run_benchmark --smoke`

## Deployed model artifacts

- Evaluation root: `C:\Users\tahiy\AppData\Local\Temp\EduGuardBench_test`; expected identities from `evaluation\cpu_benchmark\artifacts.lock.json` (SHA-256 `43d169b3a78f4849cf687f77b0265e1cec9404a000761a829a561ae8523719f2`)
- Verified before the run: **True** (SHA-256 + size); after the run: **True**

| Role | Identifier | Path | Format / quantization | Bytes | SHA-256 | Status |
|---|---|---|---|---:|---|---|
| generator | multitask_eduguard_v3_9_q4_k_m | `models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf` | GGUF Q4_K_M | 986,048,160 | `9cab3f45e50387f1e83db1504fb1c08efa69daaa31b0916eba62db38eba1bcc2` | verified |
| bloom_classifier | fedprox_iid_r20_best_r20_merged | `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged/model.safetensors` | safetensors, FP16 storage (loaded as FP32 on CPU) | 988,108,376 | `4b1944ae590843610e45c66d4a46460b3584f5fac6bec87fb99cddb4ef7c3772` | verified |
| bloom_classifier | (other files) | `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged` | — | — | see `artifact_verification.json` | 4/4 verified |
| retrieval_encoder | BAAI/bge-small-en-v1.5 | `models/bge-small/model.safetensors` | safetensors (transformers) | 133,466,304 | `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad` | verified |
| retrieval_encoder | (other files) | `models/bge-small` | — | — | see `artifact_verification.json` | 9/9 verified |

| Dataset | Path | SHA-256 (this copy) | Status |
|---|---|---|---|
| figshare_test | `data/figshare_bloom_v1_test.csv` | `7ee161c5f006a8e939df97d7528a1ec64e877701ac74c56e1afd63d0a262eb97` | verified |
| qa_test | `data/multitask_bloom_rewrite_separate_eduguard_v3_9/qa/test.jsonl` | `ef4cd4dcac99b470e933af38c05be1e0d30ceab94ed230828ae281317b764f31` | verified |
| summarization_test | `data/multitask_bloom_rewrite_separate_eduguard_v3_9/summarization/test.jsonl` | `88c0badf63e36ccb6571927ba2ec59c41c0e982427a5b010b77b32c627d3b8ae` | verified |
| rewrite_test | `data/multitask_bloom_rewrite_separate_eduguard_v3_9/bloom_rewrite/test.jsonl` | `e912dba92954c7b7629e4825cbbbf5ab06471ee53fcec97abdd67fd925e3ffaf` | verified |

Loaded-path checks (direct operations: the production loaders must have used the pinned files; API operations: SHA-256 of the files the server process maps or is configured with):

| Operation | Checks | Result |
|---|---|---|
| bloom_classification | bloom_classifier_loaded_from_pinned_path, bloom_classifier_tokenizer_from_pinned_path, bloom_classifier_runtime_dtype | all passed |
| academic_qa | generator_loaded_from_pinned_path, generator_gguf_metadata, retrieval_encoder_loaded_from_pinned_path | all passed |
| embedding_query | retrieval_encoder_loaded_from_pinned_path | all passed |
| faiss_search | retrieval_encoder_loaded_from_pinned_path | all passed |

## Configuration

- Profile: `production` — packaged production configuration (dist/EduGuard/.env and app_launcher.py)
- Applied to worker processes only (environment variables; `.env` and production files are untouched): `OFFLINE_MODE=true`, `BLOOM_MODEL_SIZE=0.5b`, `BLOOM_USE_QUANTIZED=false`, `GENERATOR_REWRITE_LORA_SCALE=0`, `RETRIEVAL_ENCODER=bge-small`, `GENERATOR_THREADS=8`, `GENERATOR_CONTEXT_TOKENS=4096`, `GENERATOR_ANSWER_TOKENS=160`, `GENERATOR_SUMMARY_TOKENS=384`, `GENERATOR_MODERATION_TOKENS=96`, `GENERATOR_REWRITE_TOKENS=96`
- Effective settings in the workers: `generator_model_path=C:\Users\tahiy\AppData\Local\Temp\EduGuardBench_test\models\gguf\qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf`, `bloom_model_dir=C:\Users\tahiy\AppData\Local\Temp\EduGuardBench_test\models\qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged`, `generator_context_tokens=4096`, `generator_threads=8`, `generator_batch_threads=10`, `generator_gpu_layers=0`, `generator_prompt_cache_mb=768`, `retrieval_encoder=bge-small`
- `generator_batch_threads` is not set by the packaged configuration; it defaults to the number of physical cores of the machine that runs the benchmark.
- Preflight: **passed**; warnings: resources/available_ram_gb
- Python PASS (3.10.11); packages vs packaged reference: PASS (all match)
- PyTorch: PASS (2.13.0+cpu (cuda=None)); llama.cpp: PASS (supports_gpu_offload=False); llama.cpp libraries identical to the package: PASS (identical)

## CPU execution verification

| Operation | Status | Failed checks |
|---|---|---|
| bloom_classification | verified_cpu | — |
| academic_qa | verified_cpu | — |
| embedding_query | verified_cpu | — |
| faiss_search | verified_cpu | — |

`verified_cpu` means every required check passed: no CUDA in the process, model parameters on `cpu`, llama.cpp `n_gpu_layers` = 0 (or a CPU-only build), and no GPU runtime library mapped into the process. Any other status means CPU-only execution is **not** claimed for that operation.

## Summary per operation

| Operation | Status | Load (s) | Cold (s) | Warm mean (s) | Median (s) | Std (s) | p95 (s) | Min (s) | Max (s) | Peak RSS (MB) | Peak USS (MB) | Throughput | OK / measured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | completed | 10.619 | 6.767 | 3.148 | 3.148 | 0.649 | 3.561 | 2.689 | 3.607 | 2155.2 | 1460.6 | 0.32 req/s | 2 / 2 |
| academic_qa | completed | 71.296 | 45.994 | 78.341 | 78.341 | 34.153 | 100.075 | 54.191 | 102.490 | 2101.8 | 1356.2 | 5.1 decode tok/s; 0.98 end-to-end tok/s | 2 / 2 |
| embedding_query | completed | 1.291 | 2.270 | 0.417 | 0.417 | 0.098 | 0.480 | 0.348 | 0.487 | 344.2 | 255.4 | 2.40 texts/s | 2 / 2 |
| faiss_search | completed | 7.222 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 610.4 | 433.9 | 5007.51 req/s | 2 / 2 |

Warm statistics use successful measured requests only. Peak RSS/USS are the maximum sampled values during loading and requests in that operation's process. API rows report the server process.

## Memory detail (direct operations)

| Operation | Baseline RSS | After import RSS | After load RSS | After load USS | RSS − USS after load | GGUF mapped resident | Inference peak RSS | Inference peak USS | Lifetime peak RSS | VMS after load | Min. system RAM available | Page faults / request |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | 19.5 | 389.9 | 555.5 | 549.6 | 5.9 | — | 1418.1 | 1414.7 | 2162.2 | 5750.3 | 261.3 | 99611 |
| academic_qa | 19.6 | 305.5 | 173.5 | 34.9 | 138.6 | 940.4 | 1716.0 | 1340.6 | 2104.0 | 4803.9 | 120.1 | 677224 |
| embedding_query | 19.2 | 273.4 | 291.5 | 251.9 | 39.6 | — | 344.2 | 255.4 | 347.2 | 2642.7 | 452.1 | 528 |
| faiss_search | 19.4 | 387.0 | 541.3 | 371.0 | 170.3 | — | 547.0 | 376.2 | 613.9 | 2803.5 | 1889.5 | 0 |

All values in MB, measured with psutil. RSS (Windows: working set) includes resident pages of the memory-mapped GGUF file, which are file-backed and shareable; USS counts only pages private to the process. `GGUF mapped resident` is the resident portion of the GGUF mapping, not the file size. Model file sizes are never added to memory figures. VMS on Windows is psutil's private commit (pagefile usage), not virtual address-space size. USS during inference is sampled less often than RSS (see `uss_sample_interval_s`). After-load values can understate the working footprint when weights are memory-mapped and paged in on first use; the inference peak columns are the operative footprint. `Min. system RAM available` is the lowest machine-wide available memory seen at request boundaries; `Page faults / request` (Windows: soft + hard faults) rising together with falling CPU utilization indicates memory pressure, which slows inference on machines with little free RAM.

## CPU utilization and throughput

| Operation | Process CPU % (100 = 1 core) | Process CPU % of machine | System CPU % | Gen. calls / req | Prompt tok / req | Prompt tok evaluated / req | Completion tok / req | Completion tok/s | Decode tok/s | Prefill tok/s | Input tok / req | Embedding dim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | 380.7 | 31.7 | 100.0 | — | — | — | — | — | — | — | 165.5 | — |
| academic_qa | 322.7 | 26.9 | 86.8 | 1.0 | 1227.5 | 905.0 | 52.0 | 1.0 | 5.1 | 29.4 | — | — |
| embedding_query | N/A[1] | N/A[2] | 100.0 | — | — | — | — | — | — | — | 33.5 | 384 |
| faiss_search | N/A[3] | N/A[4] | N/A[5] | — | — | — | — | — | — | — | — | — |

Token counts come from llama.cpp's own `usage` and timing counters for each generator call; nothing is estimated. `Prompt tok evaluated` is lower than `Prompt tok` when the production prompt cache or KV-prefix reuse restored part of the prompt.

Legend for all tables: `—` = metric does not apply to this operation (e.g. tokens for FAISS search); `N/A[k]` = applicable but not measured, with the reason listed under *N/A reasons*.

## Operation-specific observations

- academic_qa: 0 of 2 measured answers were the production "notes don't cover this" response. Median latency with generation 78.341 s (n=2), without generation N/A s (n=0).
- faiss_search: FAISS IndexFlatL2 with 77 vectors × 384 dims, search k=77, serialized index 118,317 bytes.

## Failures

- None recorded.
- Outbound network connections blocked by the offline guard: 0

## Integrity

- Model weights, adapters and configuration unchanged: **True** (SHA-256 + size + mtime); changed: none

## Method notes

- Every operation calls the production service functions (`backend.service.service`) with production loaders and settings; API operations call the existing FastAPI routes with normal authentication.
- CPU mode sets `CUDA_VISIBLE_DEVICES=''` and `GENERATOR_GPU_LAYERS=0` in the benchmark process environment only; `.env` and installed packages are untouched.
- Warm-up and measured requests use different fixed inputs, so the generator's KV-prefix reuse and prompt cache (production behaviour, left enabled) never see a repeated prompt. Inputs are identified in `input_manifest.json` by ID and SHA-256 only.
- Requests run one at a time; throughput is sequential single-client throughput, not concurrent capacity.
- p95 from 10 requests is interpolated near the maximum and is indicative only.

## N/A reasons

1. embedding_query / process_cpu_util_pct_mean: measured requests total 0.83 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
2. embedding_query / process_cpu_util_pct_of_machine_mean: measured requests total 0.83 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
3. faiss_search / process_cpu_util_pct_mean: measured requests total 0.00 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
4. faiss_search / process_cpu_util_pct_of_machine_mean: measured requests total 0.00 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
5. faiss_search / system_cpu_util_pct_mean: no monitor sample fell inside the requests (requests shorter than the sampling interval)
