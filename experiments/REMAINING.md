# What still needs to be run

Already finished and on disk: PrivacyGuard audit + benchmark v2 + detectors + metrics,
context guard, RAG retrieval benchmark + ablations, security (legacy + context), e2e privacy
(legacy + context), manuscript Table 6–9 drafts. Generator path:
`models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf`.

## 1. Full grounding eval (stopped early / OOM)

Partial results are in `experiments/rag_eval/results/grounding_*.json` (note in the summary).
For a clean full run (close other apps; needs free RAM):

```powershell
.\experiments\run_remaining.ps1 -Step grounding
```

Same as:

```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
$env:GENERATOR_MODEL_PATH="models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf"
.\.venv\Scripts\python.exe -m experiments.rag_eval.run_grounding_eval --n-qa 80 --n-lecture-groups 4
.\.venv\Scripts\python.exe -m experiments.make_tables
```

## 2. Human annotation (cannot be automated)

Sheets are already exported:

- Privacy: `data/privacy_benchmark_v2/annotation/sheet_{A,B}.csv` + `GUIDELINES.md`
- RAG relevance: `data/rag_benchmark_v2/annotation/relevance_sheet_{A,B}.csv`
- Expert answer ratings: `experiments/rag_eval/results/expert_rating_sheet_{A,B}.csv`

After both privacy annotators label:

```powershell
.\experiments\run_remaining.ps1 -Step annotation
```

## 3. Optional: install context-guard head into `models/`

```powershell
.\experiments\run_remaining.ps1 -Step context-install
```

Then set `PRIVACY_GUARD_MODE=context` in `.env` to use it in the app.

## 4. Refresh tables only

```powershell
.\experiments\run_remaining.ps1 -Step tables
```

## Not available offline (do not download during eval)

- MiniLM / DeBERTa privacy baselines
- NLI faithfulness model

Report those as unavailable, as in the current tables.
