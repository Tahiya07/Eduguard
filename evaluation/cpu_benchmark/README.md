# EduGuard CPU benchmark suite

Measures load time, latency, memory, CPU utilization and throughput of EduGuard's production inference
paths on the CPU, and verifies that execution actually happened on the CPU. See `AUDIT.md` for the code
audit this suite is based on.

## Pinned deployed artifacts

The benchmark evaluates only the model combination the portable package deploys, recorded in
`artifacts.lock.json` (paths, identifiers, format, sizes, SHA-256):

- generator `models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf` (Qwen2.5-1.5B multitask v3.9, GGUF Q4_K_M)
- Bloom classifier `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged/` (FedProx IID r20 best,
  merged; the packaged FP16 export, loaded as FP32 on CPU)
- retrieval encoder `models/bge-small/` (BAAI/bge-small-en-v1.5)
- the packaged `.env` and the four benchmark datasets

Every run verifies all of them first and stops on any missing or altered file; workers then assert that
the production loaders used exactly these files. There is no fallback. Because the repository's
classifier folder holds the FP32 training output and the repository `.env` is not the packaged one,
**the benchmark runs from a transfer bundle**, not from the repository checkout. See
[PORTABLE_EVALUATION_GUIDE.md](PORTABLE_EVALUATION_GUIDE.md) for building the bundle, setting up a clean
Windows computer, the preflight, and the commands.

## Quick start

From the evaluation root (the transfer bundle), with its virtual environment:

```powershell
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.preflight

# Smoke test (4 fast operations, 1 warm-up + 2 measured requests each)
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.run_benchmark --smoke

# Full benchmark: packaged production configuration, then the experimental 2048-token context
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.run_benchmark --profile production --warmup 3 --runs 10
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.run_benchmark --profile ctx2048 --warmup 3 --runs 10
```

Results go to `evaluation/cpu_benchmark/results/<YYYYMMDD_HHMMSS>_<profile>_<device>/`; open `report.md` there.

### Before a full run

- **Run the preflight.** It must print `PREFLIGHT PASSED`; the orchestrator repeats it and refuses to start otherwise.
- **Reduce competing memory use.** Close other memory-heavy applications. On an 8 GB machine, operations
  that keep the 2 GB FP32 classifier and the 1 GB GGUF resident together run with very little free RAM.
  Smoke runs showed hundreds of thousands of page faults per request and large latency swings. The report
  records the minimum available RAM and page faults per request so this is visible.
- **Keep power settings constant.** On a laptop, stay on mains power with the same power plan for the
  whole run, because sustained load can throttle U-series CPUs.
- **Allow time.** Expect roughly 1.5 to 2 hours for the full default run on a 10-core laptop.
  Generation-heavy operations dominate: `integrated_service`, `bloom_transformation`, `academic_qa`.
  Run subsets with `--tasks` if needed.

## Operations

| Task | Production call | Models loaded in the worker |
|---|---|---|
| `bloom_classification` | `service.classify_teacher_question` | Qwen2.5-0.5B classifier |
| `embedding_passages` | `PrivacyRetriever._encode_passages` (batch of 12) | BGE-small |
| `embedding_query` | `PrivacyRetriever._encode_queries` | BGE-small |
| `faiss_search` | FAISS `index.search` on the production index (query embeddings precomputed) | BGE-small (for indexing) |
| `retrieval` | `PrivacyRetriever.retrieve` (encode + search + re-rank) | BGE-small |
| `academic_qa` | `service.answer` (student, public notes, `top_k=4`) | Qwen GGUF + BGE-small |
| `summarization` | `service.answer(..., summary=True)` on pasted text | Qwen GGUF |
| `bloom_transformation` | `service.target_level_rewrite` (with classifier verify-and-retry) | Qwen GGUF + classifier |
| `integrated_service` | one classify + QA + summary + rewrite per request | all models co-resident |
| `api_*` (optional) | existing FastAPI routes on a running local server | server process |

Each operation runs in its own fresh process, sequentially, so memory is attributable and processes do
not compete for cores.

During requests, RSS, USS and system CPU are sampled by a separate monitor process watching the
worker's PID. In-process psutil sampling was measured to slow concurrent Python code, so it isn't used.
The worker itself reads only cheap counters (CPU time, page faults, available RAM) and memory snapshots
at request boundaries, outside the timed region.

## CPU-only mode (`--device cpu`, default)

The worker sets these variables **in its own process only** before importing any ML library:
`CUDA_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`, `GGML_VK_VISIBLE_DEVICES=""`, `GENERATOR_GPU_LAYERS=0`.
The production default is `generator_gpu_layers=-1`, which offloads all layers on GPU-enabled llama.cpp
builds. After loading, the worker verifies:

- `torch.cuda.is_available()` is False and CUDA was never initialized.
- Every classifier and BGE parameter is on `cpu`.
- The loaded `Llama` has `model_params.n_gpu_layers == 0`, or the llama.cpp build cannot offload.
- No CUDA/ROCm/Vulkan/Metal runtime library is mapped into the process.

An operation is reported as `verified_cpu` only if every required check passes.
`--device production` leaves settings untouched and only reports which device was used.

## Offline guarantee

Workers set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, and install a socket
guard that refuses any non-loopback connection. Blocked attempts are counted in the report. Only local
model files are used.

## Inputs

Inputs are fixed and deterministic (file order), taken from datasets already in the repository:

- Figshare Bloom test set.
- v3.9 QA, summarization and rewrite test splits.
- The QA test reference answers, indexed as one notes document for retrieval and QA.

Warm-up and measured requests use different items, so the production prompt cache and KV-prefix reuse
never see a repeated prompt. Summarization sources are limited to 4,000 characters, the API's request
limit. `input_manifest.json` records only item IDs, lengths and SHA-256 hashes; no input or output text
is written anywhere.

## Isolation and integrity

- Direct runs point `DATA_DIR` at `results/<run>/_workspace/`, which is deleted afterwards. The user's
  `data/web_sessions` is never touched.
- Every pinned model file, `.env`, `backend/config.py`, `data/access_control.json` and the federated label
  store are hashed before and after the run (`integrity.json`, `artifact_verification*.json`).

## Optional API benchmark

1. Start the server as you normally would. For a CPU-only claim, start it with `GENERATOR_GPU_LAYERS=0`
   (and `CUDA_VISIBLE_DEVICES=` on GPU machines), or use the CPU-only builds installed here.
2. Provide existing access codes through environment variables. No account is created or reset:

   ```powershell
   $env:EDUGUARD_BENCH_TEACHER_CODE = "<teacher code>"
   $env:EDUGUARD_BENCH_STUDENT_CODE = "<student code>"
   .\.venv\Scripts\python.exe -m evaluation.cpu_benchmark.run_benchmark --api --api-url http://127.0.0.1:8000
   ```

3. Check the results:
   - Server memory and CPU are sampled from the listening process.
   - API overhead is reported as the difference of medians against the direct run on the same inputs.
   - Without credentials, the API tasks are recorded as skipped with the reason.
   - `api_academic_qa` writes into the student's persistent workspace, so it runs only with
     `--api-allow-workspace-writes` and only if that workspace is empty.

## Options

| Option | Purpose |
|---|---|
| `--tasks a,b` | Run a subset of operations. |
| `--warmup N`, `--runs N` | Number of warm-up and measured requests (defaults 3 and 10). |
| `--sample-interval`, `--uss-interval` | RSS/CPU and USS sampling periods (0.1 s and 1.0 s). |
| `--task-timeout` | Per-operation time limit. |
| `--profile production\|ctx2048` | Packaged configuration (default) or the experimental 2048-token context. |
| `--allow-version-mismatch` | Run although Python/packages/llama.cpp build differ from the packaged reference (recorded as WARN). |
| `--keep-workspace` | Keep the temporary FAISS stores. |
| `--report-only RUN_DIR` | Regenerate reports from existing raw files. |
