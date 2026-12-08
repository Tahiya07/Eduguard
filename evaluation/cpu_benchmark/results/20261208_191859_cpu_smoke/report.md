# EduGuard CPU benchmark report

- Run: `20261208_191859_cpu_smoke` (started 2026-12-08T13:18:59Z, finished 2026-12-08T13:36:18Z)
- Device mode: `cpu`; protocol: 1 warm-up + 1 measured requests per operation, sequential, one fresh process per operation — **smoke test, not a full benchmark**
- Hardware: 12th Gen Intel(R) Core(TM) i5-1235U, 10 physical / 12 logical cores, 7903 MB RAM; OS: Windows-10-10.0.26300-SP0
- Command: `python.exe -m evaluation.cpu_benchmark.run_benchmark --smoke --tasks academic_qa,summarization,bloom_transformation,integrated_service --warmup 1 --runs 1`
- **Settings overridden from the shell environment** (results describe these artifacts, not the configured defaults): `GENERATOR_MODEL_PATH=models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf`

## CPU execution verification

| Operation | Status | Failed checks |
|---|---|---|
| academic_qa | verified_cpu | — |
| summarization | verified_cpu | — |
| bloom_transformation | verified_cpu | — |
| integrated_service | verified_cpu | — |

`verified_cpu` means every required check passed: no CUDA in the process, model parameters on `cpu`, llama.cpp `n_gpu_layers` = 0 (or a CPU-only build), and no GPU runtime library mapped into the process. Any other status means CPU-only execution is **not** claimed for that operation.

## Summary per operation

| Operation | Status | Load (s) | Cold (s) | Warm mean (s) | Median (s) | Std (s) | p95 (s) | Min (s) | Max (s) | Peak RSS (MB) | Peak USS (MB) | Throughput | OK / measured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| academic_qa | completed | 57.204 | 35.121 | 33.981 | 33.981 | N/A[1] | N/A[2] | 33.981 | 33.981 | 2388.8 | 1455.8 | 14.8 decode tok/s; 1.74 end-to-end tok/s | 1 / 1 |
| summarization | completed | 44.041 | 31.239 | 20.171 | 20.171 | N/A[3] | N/A[4] | 20.171 | 20.171 | 2315.2 | 1837.4 | 14.3 decode tok/s; 4.56 end-to-end tok/s | 1 / 1 |
| bloom_transformation | completed | 46.198 | 56.531 | 111.856 | 111.856 | N/A[5] | N/A[6] | 111.856 | 111.856 | 2693.6 | 2136.0 | 4.3 decode tok/s; 0.40 end-to-end tok/s | 1 / 1 |
| integrated_service | completed | 83.589 | 238.477 | 147.135 | 147.135 | N/A[7] | N/A[8] | 147.135 | 147.135 | 3118.6 | 2769.1 | 13.0 decode tok/s; 1.42 end-to-end tok/s | 1 / 1 |

Warm statistics use successful measured requests only. Peak RSS/USS are the maximum sampled values during loading and requests in that operation's process. API rows report the server process.

## Memory detail (direct operations)

| Operation | Baseline RSS | After import RSS | After load RSS | After load USS | RSS − USS after load | GGUF mapped resident | Inference peak RSS | Inference peak USS | Lifetime peak RSS | VMS after load | Min. system RAM available | Page faults / request |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| academic_qa | 22.3 | 385.2 | 1703.9 | 774.9 | 929.0 | 940.4 | 2388.8 | 1455.8 | 2420.6 | 6612.5 | — | N/A[9] |
| summarization | 22.0 | 385.2 | 1494.0 | 559.7 | 934.3 | 940.4 | 2296.8 | 1837.4 | 2322.5 | 6281.9 | — | N/A[10] |
| bloom_transformation | 22.0 | 385.9 | 2396.2 | 1851.4 | 544.8 | 940.4 | 2225.2 | 2136.0 | 2695.2 | 8266.0 | — | N/A[11] |
| integrated_service | 22.0 | 385.5 | 487.2 | 143.8 | 343.4 | 940.4 | 3118.6 | 2769.1 | 3122.4 | 8558.6 | — | N/A[12] |

All values in MB, measured with psutil. RSS (Windows: working set) includes resident pages of the memory-mapped GGUF file, which are file-backed and shareable; USS counts only pages private to the process. `GGUF mapped resident` is the resident portion of the GGUF mapping, not the file size. Model file sizes are never added to memory figures. VMS on Windows is psutil's private commit (pagefile usage), not virtual address-space size. USS during inference is sampled less often than RSS (see `uss_sample_interval_s`). After-load values can understate the working footprint when weights are memory-mapped and paged in on first use; the inference peak columns are the operative footprint. `Min. system RAM available` is the lowest machine-wide available memory seen at request boundaries; `Page faults / request` (Windows: soft + hard faults) rising together with falling CPU utilization indicates memory pressure, which slows inference on machines with little free RAM.

## CPU utilization and throughput

| Operation | Process CPU % (100 = 1 core) | Process CPU % of machine | System CPU % | Gen. calls / req | Prompt tok / req | Prompt tok evaluated / req | Completion tok / req | Completion tok/s | Decode tok/s | Prefill tok/s | Input tok / req | Embedding dim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| academic_qa | 797.1 | 66.4 | 90.2 | 1.0 | 1165.0 | 758.0 | 53.0 | 1.7 | 14.8 | 30.9 | — | — |
| summarization | 858.8 | 71.6 | 86.6 | 1.0 | 464.0 | 392.0 | 92.0 | 4.6 | 14.3 | 31.3 | — | — |
| bloom_transformation | 454.3 | 37.9 | 58.4 | 2.0 | 1902.0 | 586.0 | 34.0 | 0.4 | 4.3 | 10.2 | — | — |
| integrated_service | 640.3 | 53.4 | 84.7 | 4.0 | 3531.0 | 1736.0 | 179.0 | 1.4 | 13.0 | 19.5 | — | — |

Token counts come from llama.cpp's own `usage` and timing counters for each generator call; nothing is estimated. `Prompt tok evaluated` is lower than `Prompt tok` when the production prompt cache or KV-prefix reuse restored part of the prompt.

Legend for all tables: `—` = metric does not apply to this operation (e.g. tokens for FAISS search); `N/A[k]` = applicable but not measured, with the reason listed under *N/A reasons*.

## Operation-specific observations

- academic_qa: 0 of 1 measured answers were the production "notes don't cover this" response. Median latency with generation 33.981 s (n=1), without generation N/A s (n=0).
- bloom_transformation: mean 2.00 generation attempts per rewrite (production verify-and-retry); classifier-verified target level reached in 0 of 1 requests.
- integrated_service: mean sub-step latency classify 0.810 s, QA 31.341 s, summarize 24.243 s, rewrite 90.737 s (all models co-resident).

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

1. academic_qa / warm_std_s: std and p95 need at least 2 successful measured requests
2. academic_qa / warm_p95_s: std and p95 need at least 2 successful measured requests
3. summarization / warm_std_s: std and p95 need at least 2 successful measured requests
4. summarization / warm_p95_s: std and p95 need at least 2 successful measured requests
5. bloom_transformation / warm_std_s: std and p95 need at least 2 successful measured requests
6. bloom_transformation / warm_p95_s: std and p95 need at least 2 successful measured requests
7. integrated_service / warm_std_s: std and p95 need at least 2 successful measured requests
8. integrated_service / warm_p95_s: std and p95 need at least 2 successful measured requests
9. academic_qa / page_faults_per_request_mean: page-fault counter not recorded (not exposed by psutil on this OS)
10. summarization / page_faults_per_request_mean: page-fault counter not recorded (not exposed by psutil on this OS)
11. bloom_transformation / page_faults_per_request_mean: page-fault counter not recorded (not exposed by psutil on this OS)
12. integrated_service / page_faults_per_request_mean: page-fault counter not recorded (not exposed by psutil on this OS)
