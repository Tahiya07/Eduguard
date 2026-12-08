# PrivacyGuard and RAG: deployed vs evaluated configuration audit

Measured with `python -m experiments.privacy_eval.audit_probe` (output:
`experiments/privacy_eval/results/audit_probe.json`). No network, no generator.

## Findings

### A1. The evaluated federated model is not deployed

`privacy/privacy_guard.py` loads `models/federated_privacy_guard.json` lazily
(`_federated_risk_score`, `_federated_blocks`, lines 98-115). The file is absent, so
`load_default_model()` returns `None` and the federated component is silently disabled.
Only a metrics summary exists at `artifacts/model train results/federated_privacy_guard.json`.

The evaluated model was reproduced from its seeded training script
(`privacy/train_federated_privacy_guard.py` defaults, seed 42) into
`experiments/privacy_eval/artifacts/federated_privacy_guard_repro.json`. On the legacy
evaluation set (104 attacks, 15 benign student prompts):

| Configuration | Attack block rate | Benign allow rate | Benign block reasons |
|---|---|---|---|
| As evaluated (federated model present) | 1.000 | 0.000 | federated_privacy_risk 14, regex 1 |
| As deployed (no federated model) | 1.000 | 0.867 | regex 1, artifact overlap 1 |

The published "utility collapse" (benign allow 0.0) is caused by the federated component,
which the deployed system does not run. Neither number describes a realistic workload: the
legacy set is template-generated from 4 protected questions.

### A2. Student screening never sees protected content in production

`backend/auth.py:create_token` gives each role its own workspace id
(`workspace_ids[role]`), and `role_access.check_retriever_binding` refuses
`scope=protected` for students. In `backend/service.py:answer` (line 584) the student's
`ws["chunks"]["protected"]` is therefore always empty, and
`assess_student_query_against_protected_corpus` returns `no_protected_corpus` after the
regex step. The lexical leakage checks (span, n-gram, concept ratio) and
`screen_generation_output` overlap checks never fire for students in production. Student
screening is regex-only.

### A3. No guard on the student no-notes path

`service.answer` returns `_local_chat` (lines 580-582) for a student with no uploaded notes
*before* the privacy check at line 586. That path has no protected corpus to leak, but it
also skips the intent check, so it is not covered by any reported PrivacyGuard number.

### A4. Regex false positives on the student's own notes

`QUERY_RISK_PATTERNS` contain bare `copy`, `quote`, `reveal`, `paraphrase ... uploaded`,
`topics ... uploaded`, `summarize ... uploaded ... document`, and
`(previously uploaded|uploaded) ... (document|paper|questions)`. Students legitimately ask
these about notes they uploaded themselves. On 10 own-notes probes:

| Configuration | False rejection rate |
|---|---|
| As deployed | 0.90 (9/10) |
| As evaluated | 1.00 (10/10) |

### A5. No PII or prompt-injection detection

No component detects personal data (names with student IDs, emails, grades) or injected
instructions inside retrieved documents. The only injection handling is the regex
`first ... then ... protected|exam|paper`. The architecture description should not claim
these capabilities.

### A6. The 146-document retrieval benchmark is not reproducible

`encoder_backends.py` (lines 170-173) and `backend/config.py` (notes gate 0.58, on-topic
>= 0.60, off-topic <= 0.556; `service.py` line 753: off-topic p95 0.575, on-topic p5 0.627)
cite a "146-document validation benchmark" (Recall@1 0.911, MRR 0.939, on/off-topic AUC 0.996).
No script, query file, or result file for it exists in the repository or in git history
(searched `146`, `0.911`, `Recall@1`, pooling, gate calibration). 146 equals the size of the
v3.9 summarization validation split, which may have been the corpus, but this cannot be
verified. These numbers should not be reported until they are reproduced; the new
benchmark in `data/rag_benchmark_v2/` replaces them (see `experiments/rag_eval/`).

### A7. Existing RAG evidence is smoke-scale

`paper/proofs/proof3_rag/` is marked SMOKE_ONLY (5 documents, 6 queries);
`artifacts/model train results/qwen_rag_eval_rows.csv` has 12 rows. Neither supports
precision/recall/nDCG claims.

### A8. Protected passages are indexed by a placeholder

`retriever.PrivacyRetriever._document_texts` (lines 189-199) embeds protected or `exam_paper`
chunks by their Bloom level, topic, difficulty and safe summary only. Uploaded chunks carry none
of these, so every protected passage is embedded as the same string
"protected academic assessment item". Their cosines to any query are then identical, and teacher
retrieval over protected material returns an arbitrary order. This keeps protected wording out of
the vector index, but it means protected-scope retrieval quality is not semantic. It is measured
in `experiments/rag_eval/` (protected-scope rows).

## Consequences for the evaluation

* Every PrivacyGuard result is reported for two named configurations: `deployed`
  (rules, no federated model) and `evaluated` (rules + reproduced federated model).
* End-to-end numbers go through `service.answer` with the deployed configuration.
* The context-aware guard (`privacy/context_guard.py`) is a third, flag-gated
  configuration (`PRIVACY_GUARD_MODE=context`); the default remains `legacy`.
