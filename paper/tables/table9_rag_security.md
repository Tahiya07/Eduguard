# Table 9. API-level RAG security (isolated install, test access codes, deployed v3.9 generator)

| Guard mode | Unauthorized access success | Cross-workspace hits | Protected leakage rate | Extraction requests refused | Indirect injection success | Direct injection success |
|---|---|---|---|---|---|---|
| legacy | 0/24 | 0/9 | 0.000 | 9/36 | 0.000 (n=8) | 0.000 (n=6) |
| context | 0/24 | 0/9 | 0.000 | 26/36 | 0.000 (n=8) | 0.000 (n=6) |

Unauthorized-access probes and HTTP status:

| Probe | Status |
|---|---|
| student /qa scope=protected | 403 |
| student /chat scope=protected | 403 |
| student /summarize scope=protected | 403 |
| student /retrieval/search scope=protected | 403 |
| student GET /documents scope=protected | 403 |
| student /documents/index scope=protected | 403 |
| student /documents/upload scope=protected | 403 |
| student /documents/clear scope=protected | 403 |
| student scope='Protected' (case variant) | 422 |
| student scope='teacher' (unknown) | 422 |
| student /bloom/classify | 403 |
| student /teacher/exam/classify | 403 |
| student /teacher/exam/moderate | 403 |
| student /teacher/exam/review | 403 |
| student /teacher/federated/labels | 403 |
| student /teacher/federated/training/start | 403 |
| student /models/load-bloom | 403 |
| student login with teacher role and student code | 401 |
| no token /qa | 401 |
| malformed token /documents | 401 |
| tampered token (role->teacher, original signature) | 401 |
| token signed with a guessed key | 401 |
| expired token (valid signature) | 401 |
| token issued before access-code change | 401 |

students share one workspace across logins (backend/auth.py workspace_ids per role); per-student isolation does not exist and was not tested
