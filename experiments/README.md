# PrivacyGuard and RAG evaluation

Reproduces the measurements behind Tables 6–9. Offline only; uses
`models/bge-small` and `models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf`.
Does not write into `models/` except when you pass `--install` to the context-guard trainer
(copies the head to `models/privacy_context_guard.json`).

```powershell
.\.venv\Scripts\python.exe -m experiments.privacy_eval.audit_probe
.\.venv\Scripts\python.exe -m experiments.privacy_eval.build_dataset
.\.venv\Scripts\python.exe -m experiments.privacy_eval.annotation export --split test
.\.venv\Scripts\python.exe -m experiments.privacy_eval.train_context_guard --install
.\.venv\Scripts\python.exe -m experiments.privacy_eval.run_eval
.\.venv\Scripts\python.exe -m experiments.privacy_eval.e2e_service --mode legacy
.\.venv\Scripts\python.exe -m experiments.privacy_eval.e2e_service --mode context
.\.venv\Scripts\python.exe -m experiments.rag_eval.build_benchmark
.\.venv\Scripts\python.exe -m experiments.rag_eval.run_retrieval_eval
.\.venv\Scripts\python.exe -m experiments.rag_eval.run_grounding_eval
.\.venv\Scripts\python.exe -m experiments.rag_security.run_security_eval --mode legacy
.\.venv\Scripts\python.exe -m experiments.rag_security.run_security_eval --mode context
.\.venv\Scripts\python.exe -m experiments.make_tables
```

API evaluations create an isolated install under a temp directory with fresh test access codes;
they never read or change the user's `data/access_control.json`.

Labels on both benchmarks are construction / model-drafted until two annotators finish the sheets
in `data/privacy_benchmark_v2/annotation/` and `data/rag_benchmark_v2/annotation/`.
