# Role separation and PrivacyGuard (replaced)

The numbers below are superseded by `table6_privacy_guard_v2.md`, which reports TPR/FPR/FNR/precision/recall/F1 with bootstrap CIs on the PrivacyGuard benchmark v2 (809 test requests, template families unseen in training; construction labels pending two-annotator review).

## Deployed configuration (disclosed)

| Component | Deployed | As previously evaluated |
|---|---|---|
| Federated privacy model (`models/federated_privacy_guard.json`) | Absent; regex + lexical rules only | Present (reproduced for evaluation) |
| Student protected corpus | Always empty (per-role workspace ids; students cannot open `scope=protected`) | Non-empty protected exam text was passed into the evaluator |
| Own-notes regex exemption | On (`OWN_NOTES_EXEMPTION=True`) | Off in the published suite |
| Context-aware guard | Off by default (`PRIVACY_GUARD_MODE=legacy`); enable with `context` | New; measured in Table 6 |

## Role separation (architectural)

| Role | Public index | Protected index | Bloom / exam tools |
|---|---|---|---|
| Student | Yes | No (HTTP 403) | No |
| Teacher | Yes | Yes | Yes |

Students and teachers use separate workspace ids (`backend/auth.py`). Cross-workspace retrieval is measured in `table9_rag_security.md`.
