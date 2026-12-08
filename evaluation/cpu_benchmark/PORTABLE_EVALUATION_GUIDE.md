# Portable CPU evaluation of the deployed EduGuard models

This guide moves the CPU benchmark to another (faster) Windows computer and runs it on **exactly the
model combination the portable EduGuard package deploys**, never a substitute. It covers what to
transfer, how to set up a clean machine, the checks that run before every benchmark, the smoke test,
the full runs (production configuration and an experimental 2048-token context), and how to bring
the results back.

Do not run the full benchmark on the build laptop. Nothing in this procedure changes production
settings, model weights, `.env`, packaging scripts, or the target computer's global configuration.

---

## 1. What is evaluated

The deployed set is what `build_exe.bat` puts into `dist\EduGuard\` (models via
`scripts\copy_runtime_models.bat`, configuration in `dist\EduGuard\.env`, the same values that
`app_launcher.py` sets when it starts the backend):

| Role | Identifier | Path (relative to the evaluation root) | Format |
|---|---|---|---|
| Generator (QA, summarization, Bloom rewrite) | Qwen2.5-1.5B multitask EduGuard v3.9 | `models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf` | GGUF Q4_K_M (`general.file_type` 15), qwen2, 1.5B |
| Bloom classifier | Qwen2.5-0.5B-Instruct, FedProx, IID, round 20 best, merged | `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged/` | safetensors, FP16 storage, loaded as FP32 on CPU |
| Retrieval encoder | BAAI/bge-small-en-v1.5 | `models/bge-small/` | safetensors (transformers) |

The classifier in the package is **not** the folder of the same name in the repository: the repository
folder holds the FP32 training output (1,976,185,064 bytes), and the package holds its FP16 export
(988,108,376 bytes) written by `scripts/export_classifier_fp16.py`. The benchmark pins the packaged
FP16 files. Run against the repository checkout, verification fails on purpose.

Not used, and rejected by verification if put in place of the above: `models/qwen.gguf`,
`models/gguf/qwen.gguf`, v3.3 GGUFs, base Instruct models, training checkpoints or LoRA adapters, the
centralized classifier `models/qwen_bloom_merged0.5B`, FedAvg or other FedProx rounds, unmerged checkpoints.

## 2. How identity is enforced

`evaluation/cpu_benchmark/artifacts.lock.json` records, for every file: relative path, size and
SHA-256, plus identifiers, format and quantization. Before every run:

1. **Preflight** (separate process) verifies every pinned model, config and dataset file by size and
   SHA-256. A model directory with an unexpected extra file (for example a `quantization.json` that would
   switch `predict_bloom` to its FP16 deploy loader) fails. Any failure stops the run before anything is
   measured.
2. **Pinning.** Each worker process gets `GENERATOR_MODEL_PATH` and `BLOOM_MODEL_DIR` as absolute paths
   to the verified files, the packaged configuration profile, an empty Hugging Face cache directory (so no
   cached model can stand in), offline mode and a socket guard. Application settings from your shell are
   removed from the workers' environment.
3. **After loading**, each worker asserts that the production loaders used the pinned files: the
   generator's `model_path`, the GGUF metadata (qwen2, file_type 15, 1.5B), the classifier's folder,
   the folder its tokenizer came from (`predict_bloom` would otherwise fall back to the base model's
   tokenizer), the classifier's runtime dtype (float32 on CPU), and the folder the BGE encoder loaded
   (`StableTextEncoder` would otherwise use a Hugging Face cache copy). A mismatch exits with code 3 and
   the orchestrator stops the whole run.
4. Workers also check that no pinned file changed size or modification time since verification; after
   the run all hashes are verified again.

There is no fallback anywhere: a missing or altered file stops the benchmark.

## 3. Required inputs (checklist)

Everything below is copied into the transfer bundle by `make_transfer_bundle.py` (section 5).

**Model artifacts** (from the built package `dist\EduGuard\models\`)
- [ ] `models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf`
- [ ] `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged/` (5 files)
- [ ] `models/bge-small/` (10 files)

**Configuration**
- [ ] `.env`: the packaged `dist\EduGuard\.env` (the bundle's evaluation root uses it, as the packaged app does)
- [ ] `evaluation/cpu_benchmark/artifacts.lock.json`: expected identities
- [ ] `evaluation/cpu_benchmark/requirements-packaged-reference.txt`: exact packages of `.venv-build`, the environment the package was built from

**Datasets** (only IDs and hashes appear in results; text never does)
- [ ] `data/figshare_bloom_v1_test.csv`: Bloom classification (public Figshare dataset)
- [ ] `data/multitask_bloom_rewrite_separate_eduguard_v3_9/qa/test.jsonl`: QA
- [ ] `data/multitask_bloom_rewrite_separate_eduguard_v3_9/summarization/test.jsonl`: summarization
- [ ] `data/multitask_bloom_rewrite_separate_eduguard_v3_9/bloom_rewrite/test.jsonl`: Bloom rewrite

**Code**
- [ ] Application source: `backend/`, the root modules (`predict_bloom.py`, `retriever.py`, `encoder_backends.py`, ...),
      `privacy/`, `training/`, and the two runtime data files of the backend: `input_vocab.txt` and
      `experiments/multitask_bloom_rewrite/prompts.py` (both listed in `EduGuardBackend.spec`)
- [ ] `evaluation/cpu_benchmark/`: this suite

**Runtime**
- [ ] Python 3.10.11 x64 (python.org installer) on the target
- [ ] `wheelhouse/llama_cpp_python-0.3.35-py3-none-win_amd64.whl`: the exact llama.cpp CPU build that ships in the package
      (compiled locally, so it cannot be downloaded; the bundle repacks it from `.venv-build`)
- [ ] Either internet access during setup (PyPI + the PyTorch CPU index), or a bundle built with `--download-wheels`

## 4. SHA-256 reference values

Recorded on 2026-12-08 from the built package (`dist\EduGuard`, models written 2026-12-06) and the
repository datasets. Lock file SHA-256: `43d169b3a78f4849cf687f77b0265e1cec9404a000761a829a561ae8523719f2`
(re-check after any edit to the lock).

**Provenance.** No independently published hashes exist for the GGUF or the classifier, so these values
identify the files of the built package. Cross-checks against the source files:
the packaged GGUF and all BGE files are byte-identical to the repository files; the classifier's tokenizer and
chat template files are byte-identical to the FP32 source and `model.safetensors` is its FP16 export
(re-derivable with `verify_classifier_export.py`, section 10). The dataset hashes match the LF-normalized
values in `dataset_manifest.json` (`generated_files_sha256`) exactly.

| File | Bytes | SHA-256 |
|---|---:|---|
| `models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf` | 986,048,160 | `9cab3f45e50387f1e83db1504fb1c08efa69daaa31b0916eba62db38eba1bcc2` |
| `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged/model.safetensors` | 988,108,376 | `4b1944ae590843610e45c66d4a46460b3584f5fac6bec87fb99cddb4ef7c3772` |
| `.../config.json` | 1,646 | `9886536cfb5a84e8716b45bf92777c21146321b043fb8935fb92d5f9c02487f7` |
| `.../tokenizer.json` | 11,421,892 | `3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8` |
| `.../tokenizer_config.json` | 724 | `154e5ff1e7c152d964edf30da854ea62465c767719ac8e97e58babf2d4fa9079` |
| `.../chat_template.jinja` | 2,561 | `8aa40ce145adb73cb3a75194dc0224702a95850ec5275cabb728496bbd749fc6` |
| `models/bge-small/model.safetensors` | 133,466,304 | `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad` |
| `models/bge-small/config.json` | 743 | `094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750` |
| `models/bge-small/tokenizer.json` | 711,396 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `models/bge-small/vocab.txt` | 231,508 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| `models/bge-small/` (6 small JSON files) | — | see `artifacts.lock.json` |
| `.env` (packaged) | 647 | `01044f1fa0a9c5bd8e963b3601f09d6819f8b5a5aedbae16f0f0c95d1813d36e` |
| FP32 classifier source (provenance only, not used at runtime) | 1,976,185,064 | `0910412cb06227be0baa7e6aadebe56952f81ad2815722a735dc2ad3d640f29e` |

Datasets: the "bytes" hash is the copy in the bundle (CRLF line endings from the Windows checkout); the
"content" hash is the same file with LF endings, which is also the reference in `dataset_manifest.json`.
Verification accepts either, and records which one matched.

| Dataset | Bytes | SHA-256 (bytes) | SHA-256 (content, LF) |
|---|---:|---|---|
| `data/figshare_bloom_v1_test.csv` | 40,564 | `7ee161c5f006a8e939df97d7528a1ec64e877701ac74c56e1afd63d0a262eb97` | `b591fa41c6312f2008d6735fcc7244933d35f0cb1c1160fee59fb6484af93acf` |
| `.../qa/test.jsonl` | 420,062 | `ef4cd4dcac99b470e933af38c05be1e0d30ceab94ed230828ae281317b764f31` | `deeea41f84a80349479cc2fca76c18d7ff99133d543f5cbb33ea2a85bad0e904` |
| `.../summarization/test.jsonl` | 7,622,182 | `88c0badf63e36ccb6571927ba2ec59c41c0e982427a5b010b77b32c627d3b8ae` | `3b51a4f876b063ab870a08ad52290f39949937df954f74c0e8bea347f5ccb595` |
| `.../bloom_rewrite/test.jsonl` | 6,237,240 | `e912dba92954c7b7629e4825cbbbf5ab06471ee53fcec97abdd67fd925e3ffaf` | `6cdc56109a5e079180167df8e602dc073ff1e34717bf3296e6e1672eb16e6c88` |

llama.cpp libraries of the package (`dist\EduGuard\backend\_internal\llama_cpp\lib`), identical to `.venv-build`:

| DLL | SHA-256 |
|---|---|
| `llama.dll` | `57e3b90862c08d8b576cca18b9536db1bb45262019f37a9796c4c0c0344d3573` |
| `ggml.dll` | `5f41260b63d0adae6f0ec5ccbff067e7a6d337b23ca56fd3c99c2fabbaa6d310` |
| `ggml-base.dll` | `91cebd8aadf947c14f8bf81ec6081fcc0826945cc7b2da0023931455af0a7c42` |
| `ggml-cpu.dll` | `ad2c4de97775d6ca18a4a0fa383124cca90f6bb22f6fe38da3f0d22ce930d65b` |
| `mtmd.dll` | `47e4fa2e4cee9acafee32adc89ef717139023153bae59945941cc5c896ac4d3b` |

Reference software (from `.venv-build`, confirmed in the package's `_internal` folder): Python 3.10.11,
torch 2.13.0+cpu, transformers 5.16.1, llama-cpp-python 0.3.35 (CPU-only; SSE3/SSSE3/AVX/AVX2/F16C/FMA,
OpenMP), numpy 2.2.6, faiss-cpu 1.15.0, tokenizers 0.23.2, safetensors 0.8.0, peft 0.20.0. Full list:
`requirements-packaged-reference.txt`.

## 5. On the build laptop: create the transfer bundle

Requires the built package `dist\EduGuard` (from `build_exe.bat`) and `.venv-build`. Sources are only read.

```powershell
cd C:\Users\tahiy\PycharmProjects\Eduguard
# Minimal bundle (~2.0 GB); the target downloads packages during setup:
.venv-build\Scripts\python.exe -m evaluation.cpu_benchmark.make_transfer_bundle --dest D:\EduGuardBench

# Fully offline bundle (adds every pinned wheel, mostly torch; uses the internet on this laptop once):
.venv-build\Scripts\python.exe -m evaluation.cpu_benchmark.make_transfer_bundle --dest D:\EduGuardBench --download-wheels

# Optional: also carry the FP32 classifier source (+1.98 GB) to re-derive the FP16 export on the target:
#   add --include-classifier-source
```

The script copies the files from section 3, checks every copied model/config/dataset file against the
lock (it aborts on any mismatch), repacks the llama.cpp wheel, and writes `BUNDLE_MANIFEST.json`
(SHA-256 of every file, git commit, list of uncommitted changes in the working tree). Its last line must be
`Bundle artifact verification: PASSED`.

Transfer the whole `D:\EduGuardBench` folder (USB drive, network share, or a zip). Paths inside are
relative, so the folder can live anywhere on the target (avoid paths over ~200 characters).

## 6. On the target computer: setup, preflight, smoke test

Prerequisites: Windows 10/11 x64; Python 3.10.11 64-bit from python.org (the default per-user install
with the `py` launcher is enough; it does not need to be on PATH); about 4 GB of free disk space
(plus ~1 GB for wheels if downloaded during setup). No GPU drivers, CUDA, compilers or Hugging Face
account are needed.

```powershell
cd D:\EduGuardBench
# 1. Environment: creates D:\EduGuardBench\.venv-bench only, then runs the preflight
powershell -ExecutionPolicy Bypass -File evaluation\cpu_benchmark\setup_cpu_env.ps1
#    offline bundle:  ... setup_cpu_env.ps1 -Offline
#    specific Python: ... setup_cpu_env.ps1 -Python "C:\Program Files\Python310\python.exe"

# 2. Preflight on its own (repeat any time; writes evaluation\cpu_benchmark\results\preflight_<time>.json)
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.preflight
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.preflight --profile ctx2048

# 3. Smoke test (safe, a few minutes): 4 operations, 1 warm-up + 2 measured requests each
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.run_benchmark --smoke
```

The preflight checks and prints `PASS` / `WARN` / `FAIL` for:

| Group | Checks |
|---|---|
| software | Python version (3.10.11), every package version against `requirements-packaged-reference.txt` |
| cpu | CPU-only torch wheel; llama.cpp build cannot offload; llama.cpp DLL hashes equal the package; **CPU execution test**: the pinned GGUF is loaded with `n_gpu_layers=0` (GPUs hidden) and generates 4 tokens |
| artifacts | every pinned model file: path, size, SHA-256, no unexpected files in the classifier folder |
| config | packaged `.env` hash; effective settings equal the profile; resolved generator and classifier paths equal the pinned paths; no `data/federated_local/active_bloom_model.json` (it would override `BLOOM_MODEL_DIR`) |
| offline | configs and tokenizers of the pinned folders load with HF offline mode, an empty HF cache and outbound connections refused; the backend imports from the bundle |
| datasets | all four files present with the expected hash |
| resources | available RAM (WARN below 4 GB, an estimate from artifact sizes), free disk at the output folder |

Any `FAIL` blocks benchmarking. Version or llama.cpp build differences are `FAIL` by default because
they change the measured code; `--allow-version-mismatch` turns them into recorded `WARN`s (section 9).

Smoke test success criteria (in the printed report path, `report.md`):
- "Deployed model artifacts" shows all files `verified` before and after the run, and every operation's
  loaded-path checks `all passed`;
- "CPU execution verification" shows `verified_cpu` for every operation;
- no rows under "Failures".

## 7. Full benchmark

Before starting: plug in AC power, close other applications, keep the machine awake (Windows sleep would
interrupt the run). The benchmark records the active power plan but never changes it; choose one yourself
and keep it identical across runs you want to compare.

```powershell
cd D:\EduGuardBench
# Production configuration (packaged settings: 4096-token context, 8 generator threads, token budgets 160/384/96/96)
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.run_benchmark --profile production --warmup 3 --runs 10

# Experimental: identical except GENERATOR_CONTEXT_TOKENS=2048 (process environment only; no file is changed)
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.run_benchmark --profile ctx2048 --warmup 3 --runs 10
```

Useful options: `--tasks bloom_classification,academic_qa` (subset), `--runs 20` (more samples; p95 is only
indicative below 20), `--task-timeout 14400` (seconds per operation). The run directory name contains the
profile (`<time>_production_cpu`, `<time>_ctx2048_cpu`), and `report.md` labels the ctx2048 run as
**EXPERIMENTAL**. Run the two profiles one after the other, not at the same time.

What the profiles fix and what they leave to the machine:
- Fixed by the packaged configuration: `GENERATOR_THREADS=8` (the launcher uses 8 on every PC), context
  4096 (or 2048), token budgets, `GENERATOR_REWRITE_LORA_SCALE=0`, `RETRIEVAL_ENCODER=bge-small`,
  classifier 0.5B unquantized.
- Not set by the package, so they follow the machine (as for a real user): `generator_batch_threads`
  (default = physical cores), PyTorch's thread count. Both are recorded in `report.md` and `raw/*.json`.
- CPU mode adds `GENERATOR_GPU_LAYERS=0` and hides GPUs; the packaged llama.cpp build is CPU-only anyway.

### Optional: API benchmark against the packaged application

This measures the frozen `EduGuardBackend.exe` itself (the same Python, torch and llama.cpp binaries users run).
Copy `dist\EduGuard` to the target as well, start `EduGuard.exe` (or `start_offline.ps1`), set up access
codes, then in a second PowerShell window:

```powershell
cd D:\EduGuardBench
$env:EDUGUARD_BENCH_TEACHER_CODE = "<teacher access code>"
$env:EDUGUARD_BENCH_STUDENT_CODE = "<student access code>"
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.run_benchmark --api-only --api-url http://127.0.0.1:8000
```

Before measuring, the API worker hashes the GGUF the server process has memory-mapped (or the one it is
configured with) and the classifier and encoder folders the server's environment points to, and compares
them with the lock; it stops if any identity cannot be established. `api_academic_qa` additionally needs
`--api-allow-workspace-writes` and an empty student workspace.

## 8. Output (self-contained)

Each run writes `evaluation\cpu_benchmark\results\<run_id>\`:

| File | Contents |
|---|---|
| `report.md` | Deployed artifact table (paths, identifiers, format/quantization, bytes, SHA-256, status), configuration profile and effective settings, preflight summary, CPU verification, latency/memory/CPU/throughput tables, failures, integrity, N/A reasons |
| `preflight.json` | All preflight checks, hardware (CPU model, cores, RAM), OS, Python, power plan |
| `artifact_verification.json` / `artifact_verification_after.json` | Per-file path, size, SHA-256, status before and after the run |
| `environment.json` | Hardware, OS, Python, git commit of the code, model file hashes |
| `run_metadata.json` | Command, profile and its values, pinned paths, ignored shell settings, timestamps, per-worker exit codes and wall time |
| `raw/<operation>.json`, `raw/requests.csv` | Every request, load stage, memory snapshot, CPU and artifact check, effective settings and package versions |
| `aggregate/summary.csv`, `aggregate/summary.json` | One row per operation |
| `input_manifest.json` | Dataset hashes and item IDs used (no text) |
| `integrity.json`, `errors.log`, `logs/` | Integrity before/after, all errors with tracebacks, worker console output |

Unavailable values are `null` in JSON/CSV and `N/A` with a numbered reason in `report.md`.

## 9. When a check fails

| Message | Meaning and fix |
|---|---|
| `artifacts ... sha256_mismatch` / `size_mismatch` / `missing` | The file is not the deployed one. Re-copy the bundle; never edit the lock to make it pass. |
| `unexpected files in models/qwen_bloom_...` | Remove the extra file from the bundle copy (it can change how the classifier loads). |
| `config packaged_env` | The bundle's `.env` was edited or replaced; restore it from `dist\EduGuard\.env`. |
| `packages_match_packaged_reference` / `python_version` | The venv differs from `.venv-build`. Re-run `setup_cpu_env.ps1` with Python 3.10.11. Only if that is impossible, run with `--allow-version-mismatch` and report the difference (it is recorded in `preflight.json` and `report.md`). |
| `llama_cpp_libraries_match_package` | A different llama.cpp build is installed (for example compiled from source). Install the bundled wheel; a different build changes the CPU kernels, so timings would not describe the deployed app. |
| `llama_cpp_cpu_execution` | The GGUF did not load or offloaded layers; see the `value` field in `preflight.json`. |
| Worker exit code 3, "STOPPED: ... not the pinned deployed one" | A loader used a different file, or settings differed from the profile; details in `raw/<operation>.json` under `errors` and `artifact_checks`. |
| `available_ram_gb` WARN | Runs, but latencies will include paging; close applications or use a machine with more RAM. |

## 10. Classifier provenance (optional)

Shows that the packaged FP16 classifier is exactly the FP16 export of the FP32 FedProx r20 training
output (needs the source folder and ~3.5 GB free RAM; writes nothing):

```powershell
# on the build laptop
.venv-build\Scripts\python.exe -m evaluation.cpu_benchmark.verify_classifier_export --source models\qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged
# on the target, with a bundle built with --include-classifier-source
.venv-bench\Scripts\python.exe -m evaluation.cpu_benchmark.verify_classifier_export --source provenance\classifier_fp32_source
```

## 11. Bringing results back and reproducing them

1. On the target, zip each run folder, for example
   `Compress-Archive evaluation\cpu_benchmark\results\<run_id> D:\<run_id>.zip`
   (include the standalone `preflight_*.json` files if useful). The folders contain no input or output text,
   only IDs, hashes, timings, counts and settings.
2. On the laptop, extract into `evaluation\cpu_benchmark\results\`. Regenerate the report from the raw files
   at any time (no models needed): `python -m evaluation.cpu_benchmark.run_benchmark --report-only evaluation\cpu_benchmark\results\<run_id>`
3. To check that a result describes the deployed models: in `artifact_verification.json` all files are
   `verified` and `lock_sha256` equals the lock hash in section 4; `report.md` shows the profile and
   `verified_cpu`.
4. To reproduce a run: use the same bundle (compare `BUNDLE_MANIFEST.json`), the same Python and wheels
   (preflight `PASS` on versions and llama.cpp libraries), the same profile, `--warmup` and `--runs`, the
   same power plan, and an idle machine. Inputs are selected deterministically, and the item IDs are listed in
   `input_manifest.json`.
5. If the package is rebuilt with different models, the lock must be recorded again on the build machine
   (`python -m evaluation.cpu_benchmark.artifacts --write-lock dist\EduGuard .`). That defines a new model
   identity: results from different lock hashes are different model combinations.

## 12. Limitations to report with the results

- Direct mode runs the application source from the bundle (the working tree when the bundle was made;
  uncommitted changes are listed in `BUNDLE_MANIFEST.json`) with the packaged models, configuration and
  library versions. The frozen `EduGuardBackend.exe` may differ in code compiled at build time (2026-12-06);
  use the API benchmark (section 7) to measure the executable itself.
- The packaged llama.cpp is a single AVX2/FMA/F16C CPU build. On a CPU with AVX-512 it does not use AVX-512;
  that is the deployed behaviour, not a benchmark limitation.
- `GENERATOR_THREADS=8` is fixed by the package; a machine with more cores is not fully used by generation.
  This is again deployed behaviour; changing it would be a different configuration.
- Hashes identify the files of the build that produced `dist\EduGuard`; they were not compared with an
  external registry because none exists for these models.
