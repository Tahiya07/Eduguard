# EduGuard CPU benchmark report

- Run: `20261208_190638_cpu_smoke` (started 2026-12-08T13:06:38Z, finished 2026-12-08T13:09:57Z)
- Device mode: `cpu`; protocol: 1 warm-up + 2 measured requests per operation, sequential, one fresh process per operation — **smoke test, not a full benchmark**
- Hardware: 12th Gen Intel(R) Core(TM) i5-1235U, 10 physical / 12 logical cores, 7903 MB RAM; OS: Windows-10-10.0.26300-SP0
- Command: `python.exe -m evaluation.cpu_benchmark.run_benchmark --smoke`

## CPU execution verification

| Operation | Status | Failed checks |
|---|---|---|
| bloom_classification | verified_cpu | — |
| academic_qa | verified_cpu | — |
| embedding_query | verified_cpu | — |
| faiss_search | not_verified | — |

`verified_cpu` means every required check passed: no CUDA in the process, model parameters on `cpu`, llama.cpp `n_gpu_layers` = 0 (or a CPU-only build), and no GPU runtime library mapped into the process. Any other status means CPU-only execution is **not** claimed for that operation.

## Summary per operation

| Operation | Status | Load (s) | Cold (s) | Warm mean (s) | Median (s) | Std (s) | p95 (s) | Min (s) | Max (s) | Peak RSS (MB) | Peak USS (MB) | Throughput | OK / measured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | completed | 8.040 | 2.252 | 1.116 | 1.116 | 0.290 | 1.301 | 0.911 | 1.321 | 1420.2 | 1405.7 | 0.90 req/s | 2 / 2 |
| academic_qa | completed | 39.974 | 2.309 | 19.809 | 19.809 | 10.071 | 26.218 | 12.688 | 26.931 | 2394.7 | 1382.0 | 1.88 completion tok/s | 2 / 2 |
| embedding_query | completed | 1.242 | 0.141 | 0.026 | 0.026 | 0.000 | 0.026 | 0.026 | 0.026 | 544.0 | 479.7 | 38.11 texts/s | 2 / 2 |
| faiss_search | failed | 3.778 | N/A[1] | N/A[2] | N/A[3] | N/A[4] | N/A[5] | N/A[6] | N/A[7] | 646.7 | 575.9 | N/A | 0 / 0 |

Warm statistics use successful measured requests only. Peak RSS/USS are the maximum sampled values during loading and requests in that operation's process. API rows report the server process.

## Memory detail (direct operations)

| Operation | Baseline RSS | After import RSS | After load RSS | After load USS | RSS − USS after load | GGUF mapped resident | Inference peak RSS | Inference peak USS | Lifetime peak RSS | VMS after load |
|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | 22.4 | 386.2 | 448.6 | 442.2 | 6.5 | — | 1420.2 | 1405.7 | 1436.2 | 4490.1 |
| academic_qa | 22.1 | 385.2 | 1886.3 | 903.6 | 982.7 | 940.4 | 2000.4 | 1063.4 | 2401.0 | 6606.2 |
| embedding_query | 22.3 | 386.8 | 531.4 | 470.2 | 61.2 | — | 544.0 | 479.7 | 546.2 | 2646.7 |
| faiss_search | 22.5 | 385.4 | — | N/A[8] | — | — | — | — | — | — |

All values in MB, measured with psutil. RSS (Windows: working set) includes resident pages of the memory-mapped GGUF file, which are file-backed and shareable; USS counts only pages private to the process. `GGUF mapped resident` is the resident portion of the GGUF mapping, not the file size. Model file sizes are never added to memory figures. VMS on Windows is psutil's private commit (pagefile usage), not virtual address-space size. USS during inference is sampled less often than RSS (see `uss_sample_interval_s`).

## CPU utilization and throughput

| Operation | Process CPU % (100 = 1 core) | Process CPU % of machine | System CPU % | Gen. calls / req | Prompt tok / req | Prompt tok evaluated / req | Completion tok / req | Completion tok/s | Decode tok/s | Prefill tok/s | Input tok / req | Embedding dim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | 659.0 | 55.0 | 96.7 | — | — | — | — | — | — | — | 165.5 | — |
| academic_qa | 370.4 | 30.9 | 56.2 | 0.5 | 725.0 | 720.0 | 43.0 | 1.9 | 16.4 | 38.5 | — | — |
| embedding_query | 1399.1 | 116.6 | 100.0 | — | — | — | — | — | — | — | 33.5 | 384 |
| faiss_search | N/A[9] | — | — | — | — | — | — | — | — | — | — | — |

Token counts come from llama.cpp's own `usage` and timing counters for each generator call; nothing is estimated. `Prompt tok evaluated` is lower than `Prompt tok` when the production prompt cache or KV-prefix reuse restored part of the prompt.

Legend for all tables: `—` = metric does not apply to this operation (e.g. tokens for FAISS search); `N/A[k]` = applicable but not measured, with the reason listed under *N/A reasons*.

## Operation-specific observations

- academic_qa: 1 of 2 measured answers were the production "notes don't cover this" response (no generation call).

## Failures

- faiss_search: rejected 0, errors 0, partial 0, error-log entries 1 — operation failed before completing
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

1. faiss_search / cold_latency_s: first request failed or no requests ran
2. faiss_search / warm_mean_s: no successful measured requests
3. faiss_search / warm_median_s: no successful measured requests
4. faiss_search / warm_std_s: no successful measured requests
5. faiss_search / warm_p95_s: no successful measured requests
6. faiss_search / warm_min_s: no successful measured requests
7. faiss_search / warm_max_s: no successful measured requests
8. faiss_search / after_load_uss_mb: no after-load snapshot (loading failed)
9. faiss_search / process_cpu_util_pct_mean: no successful measured requests
