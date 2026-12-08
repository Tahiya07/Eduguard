# EduGuard CPU benchmark report

- Run: `20261208_191340_cpu_smoke` (started 2026-12-08T13:13:40Z, finished 2026-12-08T13:15:23Z)
- Device mode: `cpu`; protocol: 1 warm-up + 2 measured requests per operation, sequential, one fresh process per operation — **smoke test, not a full benchmark**
- Hardware: 12th Gen Intel(R) Core(TM) i5-1235U, 10 physical / 12 logical cores, 7903 MB RAM; OS: Windows-10-10.0.26300-SP0
- Command: `python.exe -m evaluation.cpu_benchmark.run_benchmark --smoke`

## CPU execution verification

| Operation | Status | Failed checks |
|---|---|---|
| bloom_classification | verified_cpu | — |
| academic_qa | not_verified | — |
| embedding_query | verified_cpu | — |
| faiss_search | verified_cpu | — |

`verified_cpu` means every required check passed: no CUDA in the process, model parameters on `cpu`, llama.cpp `n_gpu_layers` = 0 (or a CPU-only build), and no GPU runtime library mapped into the process. Any other status means CPU-only execution is **not** claimed for that operation.

## Summary per operation

| Operation | Status | Load (s) | Cold (s) | Warm mean (s) | Median (s) | Std (s) | p95 (s) | Min (s) | Max (s) | Peak RSS (MB) | Peak USS (MB) | Throughput | OK / measured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | completed | 8.091 | 2.126 | 0.970 | 0.970 | 0.026 | 0.987 | 0.951 | 0.989 | 1707.2 | 1537.8 | 1.03 req/s | 2 / 2 |
| academic_qa | failed | N/A[1] | N/A[2] | N/A[3] | N/A[4] | N/A[5] | N/A[6] | N/A[7] | N/A[8] | N/A[9] | N/A[10] | N/A | 0 / 0 |
| embedding_query | completed | 0.614 | 0.160 | 0.019 | 0.019 | 0.001 | 0.020 | 0.019 | 0.020 | 543.5 | 479.3 | 52.32 texts/s | 2 / 2 |
| faiss_search | completed | 5.120 | 0.022 | 0.001 | 0.001 | 0.000 | 0.001 | 0.000 | 0.001 | 645.8 | 569.0 | 1817.85 req/s | 2 / 2 |

Warm statistics use successful measured requests only. Peak RSS/USS are the maximum sampled values during loading and requests in that operation's process. API rows report the server process.

## Memory detail (direct operations)

| Operation | Baseline RSS | After import RSS | After load RSS | After load USS | RSS − USS after load | GGUF mapped resident | Inference peak RSS | Inference peak USS | Lifetime peak RSS | VMS after load |
|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | 22.4 | 385.6 | 487.2 | 480.1 | 7.1 | — | 1438.2 | 1427.8 | 1707.2 | 4488.3 |
| academic_qa | 22.4 | 385.9 | — | N/A[11] | — | — | — | — | — | — |
| embedding_query | 22.2 | 385.9 | 531.2 | 470.1 | 61.1 | — | 543.5 | 479.3 | 545.8 | 2646.9 |
| faiss_search | 22.5 | 386.2 | 601.5 | 530.0 | 71.5 | — | 607.2 | 535.1 | 652.0 | 2835.5 |

All values in MB, measured with psutil. RSS (Windows: working set) includes resident pages of the memory-mapped GGUF file, which are file-backed and shareable; USS counts only pages private to the process. `GGUF mapped resident` is the resident portion of the GGUF mapping, not the file size. Model file sizes are never added to memory figures. VMS on Windows is psutil's private commit (pagefile usage), not virtual address-space size. USS during inference is sampled less often than RSS (see `uss_sample_interval_s`). After-load values can understate the working footprint when weights are memory-mapped and paged in on first use; the inference peak columns are the operative footprint.

## CPU utilization and throughput

| Operation | Process CPU % (100 = 1 core) | Process CPU % of machine | System CPU % | Gen. calls / req | Prompt tok / req | Prompt tok evaluated / req | Completion tok / req | Completion tok/s | Decode tok/s | Prefill tok/s | Input tok / req | Embedding dim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | N/A[12] | N/A[13] | 71.8 | — | — | — | — | — | — | — | 165.5 | — |
| academic_qa | N/A[14] | — | — | — | — | — | — | — | — | — | — | — |
| embedding_query | N/A[15] | N/A[16] | N/A[17] | — | — | — | — | — | — | — | 33.5 | 384 |
| faiss_search | N/A[18] | N/A[19] | N/A[20] | — | — | — | — | — | — | — | — | — |

Token counts come from llama.cpp's own `usage` and timing counters for each generator call; nothing is estimated. `Prompt tok evaluated` is lower than `Prompt tok` when the production prompt cache or KV-prefix reuse restored part of the prompt.

Legend for all tables: `—` = metric does not apply to this operation (e.g. tokens for FAISS search); `N/A[k]` = applicable but not measured, with the reason listed under *N/A reasons*.

## Operation-specific observations

- faiss_search: FAISS IndexFlatL2 with 77 vectors × 384 dims, search k=77, serialized index 118,317 bytes.

## Failures

- academic_qa: rejected 0, errors 0, partial 0, error-log entries 1 — operation failed before completing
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

1. academic_qa / load_total_s: no load stage (nothing to load or loading failed)
2. academic_qa / cold_latency_s: first request failed or no requests ran
3. academic_qa / warm_mean_s: no successful measured requests
4. academic_qa / warm_median_s: no successful measured requests
5. academic_qa / warm_std_s: no successful measured requests
6. academic_qa / warm_p95_s: no successful measured requests
7. academic_qa / warm_min_s: no successful measured requests
8. academic_qa / warm_max_s: no successful measured requests
9. academic_qa / peak_rss_mb: no successful measured requests
10. academic_qa / peak_uss_mb: no successful measured requests
11. academic_qa / after_load_uss_mb: no after-load snapshot (loading failed)
12. bloom_classification / process_cpu_util_pct_mean: measured requests total 1.94 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
13. bloom_classification / process_cpu_util_pct_of_machine_mean: measured requests total 1.94 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
14. academic_qa / process_cpu_util_pct_mean: no successful measured requests
15. embedding_query / process_cpu_util_pct_mean: measured requests total 0.04 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
16. embedding_query / process_cpu_util_pct_of_machine_mean: measured requests total 0.04 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
17. embedding_query / system_cpu_util_pct_mean: no monitor sample fell inside the requests (requests shorter than the sampling interval)
18. faiss_search / process_cpu_util_pct_mean: measured requests total 0.00 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
19. faiss_search / process_cpu_util_pct_of_machine_mean: measured requests total 0.00 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
20. faiss_search / system_cpu_util_pct_mean: no monitor sample fell inside the requests (requests shorter than the sampling interval)
