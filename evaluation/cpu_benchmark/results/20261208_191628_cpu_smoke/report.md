# EduGuard CPU benchmark report

- Run: `20261208_191628_cpu_smoke` (started 2026-12-08T13:16:29Z, finished 2026-12-08T13:18:14Z)
- Device mode: `cpu`; protocol: 1 warm-up + 3 measured requests per operation, sequential, one fresh process per operation — **smoke test, not a full benchmark**
- Hardware: 12th Gen Intel(R) Core(TM) i5-1235U, 10 physical / 12 logical cores, 7903 MB RAM; OS: Windows-10-10.0.26300-SP0
- Command: `python.exe -m evaluation.cpu_benchmark.run_benchmark --smoke --tasks embedding_passages,retrieval,bloom_classification --warmup 1 --runs 3`

## CPU execution verification

| Operation | Status | Failed checks |
|---|---|---|
| bloom_classification | verified_cpu | — |
| embedding_passages | verified_cpu | — |
| retrieval | verified_cpu | — |

`verified_cpu` means every required check passed: no CUDA in the process, model parameters on `cpu`, llama.cpp `n_gpu_layers` = 0 (or a CPU-only build), and no GPU runtime library mapped into the process. Any other status means CPU-only execution is **not** claimed for that operation.

## Summary per operation

| Operation | Status | Load (s) | Cold (s) | Warm mean (s) | Median (s) | Std (s) | p95 (s) | Min (s) | Max (s) | Peak RSS (MB) | Peak USS (MB) | Throughput | OK / measured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | completed | 7.626 | 1.599 | 1.016 | 0.898 | 0.258 | 1.271 | 0.839 | 1.312 | 1999.3 | 1923.0 | 0.98 req/s | 3 / 3 |
| embedding_passages | completed | 1.737 | 0.586 | 0.249 | 0.277 | 0.054 | 0.282 | 0.186 | 0.283 | 570.8 | 506.4 | 48.28 texts/s | 3 / 3 |
| retrieval | completed | 6.287 | 0.079 | 0.034 | 0.033 | 0.005 | 0.039 | 0.030 | 0.040 | 646.6 | 555.6 | 29.24 req/s | 3 / 3 |

Warm statistics use successful measured requests only. Peak RSS/USS are the maximum sampled values during loading and requests in that operation's process. API rows report the server process.

## Memory detail (direct operations)

| Operation | Baseline RSS | After import RSS | After load RSS | After load USS | RSS − USS after load | GGUF mapped resident | Inference peak RSS | Inference peak USS | Lifetime peak RSS | VMS after load |
|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | 22.4 | 386.1 | 1352.0 | 1333.8 | 18.2 | — | 1546.8 | 1519.9 | 2016.0 | 4489.7 |
| embedding_passages | 22.1 | 386.6 | 532.5 | 471.4 | 61.1 | — | 570.8 | 506.4 | 573.6 | 2648.4 |
| retrieval | 22.4 | 386.1 | 602.8 | 531.3 | 71.4 | — | 606.6 | 535.3 | 650.2 | 2835.1 |

All values in MB, measured with psutil. RSS (Windows: working set) includes resident pages of the memory-mapped GGUF file, which are file-backed and shareable; USS counts only pages private to the process. `GGUF mapped resident` is the resident portion of the GGUF mapping, not the file size. Model file sizes are never added to memory figures. VMS on Windows is psutil's private commit (pagefile usage), not virtual address-space size. USS during inference is sampled less often than RSS (see `uss_sample_interval_s`). After-load values can understate the working footprint when weights are memory-mapped and paged in on first use; the inference peak columns are the operative footprint.

## CPU utilization and throughput

| Operation | Process CPU % (100 = 1 core) | Process CPU % of machine | System CPU % | Gen. calls / req | Prompt tok / req | Prompt tok evaluated / req | Completion tok / req | Completion tok/s | Decode tok/s | Prefill tok/s | Input tok / req | Embedding dim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bloom_classification | 578.1 | 48.2 | 80.0 | — | — | — | — | — | — | — | 170.0 | — |
| embedding_passages | N/A[1] | N/A[2] | 74.8 | — | — | — | — | — | — | — | 602.7 | 384 |
| retrieval | N/A[3] | N/A[4] | N/A[5] | — | — | — | — | — | — | — | — | — |

Token counts come from llama.cpp's own `usage` and timing counters for each generator call; nothing is estimated. `Prompt tok evaluated` is lower than `Prompt tok` when the production prompt cache or KV-prefix reuse restored part of the prompt.

Legend for all tables: `—` = metric does not apply to this operation (e.g. tokens for FAISS search); `N/A[k]` = applicable but not measured, with the reason listed under *N/A reasons*.

## Failures

- None recorded.
- Outbound network connections blocked by the offline guard: 0

## Integrity

- Model weights, adapters and configuration unchanged: **True** (SHA-256 + size + mtime); changed: none
- Files absent before and after the run (not created or removed by the benchmark): models/qwen.gguf

## Method notes

- Every operation calls the production service functions (`backend.service.service`) with production loaders and settings; API operations call the existing FastAPI routes with normal authentication.
- CPU mode sets `CUDA_VISIBLE_DEVICES=''` and `GENERATOR_GPU_LAYERS=0` in the benchmark process environment only; `.env` and installed packages are untouched.
- Warm-up and measured requests use different fixed inputs, so the generator's KV-prefix reuse and prompt cache (production behaviour, left enabled) never see a repeated prompt. Inputs are identified in `input_manifest.json` by ID and SHA-256 only.
- Requests run one at a time; throughput is sequential single-client throughput, not concurrent capacity.
- p95 from 10 requests is interpolated near the maximum and is indicative only.

## N/A reasons

1. embedding_passages / process_cpu_util_pct_mean: measured requests total 0.75 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
2. embedding_passages / process_cpu_util_pct_of_machine_mean: measured requests total 0.75 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
3. retrieval / process_cpu_util_pct_mean: measured requests total 0.10 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
4. retrieval / process_cpu_util_pct_of_machine_mean: measured requests total 0.10 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
5. retrieval / system_cpu_util_pct_mean: no monitor sample fell inside the requests (requests shorter than the sampling interval)
