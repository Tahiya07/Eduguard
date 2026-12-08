# EduGuard CPU benchmark report

- Run: `20261208_193736_cpu_smoke` (started 2026-12-08T13:37:37Z, finished 2026-12-08T13:43:06Z)
- Configuration profile: `N/A (run predates profiles)`; device mode: `cpu`; protocol: 1 warm-up + 2 measured requests per operation, sequential, one fresh process per operation — **smoke test, not a full benchmark**
- Hardware: 12th Gen Intel(R) Core(TM) i5-1235U, 10 physical / 12 logical cores, 7903 MB RAM; OS: Windows-10-10.0.26300-SP0
- Command: `python.exe -m evaluation.cpu_benchmark.run_benchmark --smoke --tasks embedding_query,academic_qa --warmup 1 --runs 2`
- **Settings overridden from the shell environment** (results describe these artifacts, not the configured defaults): `GENERATOR_MODEL_PATH=models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf`

## Deployed model artifacts

- N/A: this run predates pinned-artifact verification.

## CPU execution verification

| Operation | Status | Failed checks |
|---|---|---|
| academic_qa | verified_cpu | — |
| embedding_query | verified_cpu | — |

`verified_cpu` means every required check passed: no CUDA in the process, model parameters on `cpu`, llama.cpp `n_gpu_layers` = 0 (or a CPU-only build), and no GPU runtime library mapped into the process. Any other status means CPU-only execution is **not** claimed for that operation.

## Summary per operation

| Operation | Status | Load (s) | Cold (s) | Warm mean (s) | Median (s) | Std (s) | p95 (s) | Min (s) | Max (s) | Peak RSS (MB) | Peak USS (MB) | Throughput | OK / measured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| academic_qa | completed | 84.231 | 56.090 | 68.068 | 68.068 | 56.290 | 103.891 | 28.266 | 107.871 | 2682.4 | 1733.2 | 10.7 decode tok/s; 0.80 end-to-end tok/s | 2 / 2 |
| embedding_query | completed | 0.677 | 0.135 | 0.020 | 0.020 | 0.000 | 0.020 | 0.020 | 0.020 | 543.2 | 479.4 | 49.31 texts/s | 2 / 2 |

Warm statistics use successful measured requests only. Peak RSS/USS are the maximum sampled values during loading and requests in that operation's process. API rows report the server process.

## Memory detail (direct operations)

| Operation | Baseline RSS | After import RSS | After load RSS | After load USS | RSS − USS after load | GGUF mapped resident | Inference peak RSS | Inference peak USS | Lifetime peak RSS | VMS after load | Min. system RAM available | Page faults / request |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| academic_qa | 22.1 | 385.4 | 1850.0 | 846.1 | 1004.0 | 940.4 | 2682.4 | 1733.2 | 2683.5 | 6583.6 | 279.4 | 455616 |
| embedding_query | 21.9 | 385.8 | 531.0 | 470.3 | 60.8 | — | 543.2 | 479.4 | 545.5 | 2647.2 | 1802.8 | 30 |

All values in MB, measured with psutil. RSS (Windows: working set) includes resident pages of the memory-mapped GGUF file, which are file-backed and shareable; USS counts only pages private to the process. `GGUF mapped resident` is the resident portion of the GGUF mapping, not the file size. Model file sizes are never added to memory figures. VMS on Windows is psutil's private commit (pagefile usage), not virtual address-space size. USS during inference is sampled less often than RSS (see `uss_sample_interval_s`). After-load values can understate the working footprint when weights are memory-mapped and paged in on first use; the inference peak columns are the operative footprint. `Min. system RAM available` is the lowest machine-wide available memory seen at request boundaries; `Page faults / request` (Windows: soft + hard faults) rising together with falling CPU utilization indicates memory pressure, which slows inference on machines with little free RAM.

## CPU utilization and throughput

| Operation | Process CPU % (100 = 1 core) | Process CPU % of machine | System CPU % | Gen. calls / req | Prompt tok / req | Prompt tok evaluated / req | Completion tok / req | Completion tok/s | Decode tok/s | Prefill tok/s | Input tok / req | Embedding dim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| academic_qa | 827.0 | 68.9 | 90.4 | 1.0 | 1227.5 | 905.0 | 52.0 | 0.8 | 10.7 | 23.1 | — | — |
| embedding_query | N/A[1] | N/A[2] | N/A[3] | — | — | — | — | — | — | — | 33.5 | 384 |

Token counts come from llama.cpp's own `usage` and timing counters for each generator call; nothing is estimated. `Prompt tok evaluated` is lower than `Prompt tok` when the production prompt cache or KV-prefix reuse restored part of the prompt.

Legend for all tables: `—` = metric does not apply to this operation (e.g. tokens for FAISS search); `N/A[k]` = applicable but not measured, with the reason listed under *N/A reasons*.

## Operation-specific observations

- academic_qa: 0 of 2 measured answers were the production "notes don't cover this" response. Median latency with generation 68.068 s (n=2), without generation N/A s (n=0).

## Failures

- None recorded.
- Outbound network connections blocked by the offline guard: 0

## Integrity

- Model weights, adapters and configuration unchanged: **True** (SHA-256 + size + mtime); changed: none
- Files present before the run but missing afterwards: models/qwen.gguf

## Method notes

- Every operation calls the production service functions (`backend.service.service`) with production loaders and settings; API operations call the existing FastAPI routes with normal authentication.
- CPU mode sets `CUDA_VISIBLE_DEVICES=''` and `GENERATOR_GPU_LAYERS=0` in the benchmark process environment only; `.env` and installed packages are untouched.
- Warm-up and measured requests use different fixed inputs, so the generator's KV-prefix reuse and prompt cache (production behaviour, left enabled) never see a repeated prompt. Inputs are identified in `input_manifest.json` by ID and SHA-256 only.
- Requests run one at a time; throughput is sequential single-client throughput, not concurrent capacity.
- p95 from 10 requests is interpolated near the maximum and is indicative only.

## N/A reasons

1. embedding_query / process_cpu_util_pct_mean: measured requests total 0.04 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
2. embedding_query / process_cpu_util_pct_of_machine_mean: measured requests total 0.04 s (< 2 s); OS CPU-time counters advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests
3. embedding_query / system_cpu_util_pct_mean: no monitor sample fell inside the requests (requests shorter than the sampling interval)
