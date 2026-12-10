# Table 7. Retrieval quality on the RAG benchmark v2

299 queries over 4558 passages from 293 lecture documents. Graded relevance: 2 = source passage, 1 = adjacent passages. Queries drafted by the v3.9 generator, pending human verification. 95% bootstrap CIs for MRR and nDCG@10.

| System | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | Doc hit@1 | ms/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deployed_student | 0.900 | 0.580 | 0.397 | 0.225 | 0.328 | 0.629 | 0.715 | 0.805 | 0.935 [0.91, 0.96] | 0.822 | 0.783 | 0.814 | 0.838 [0.82, 0.86] | 0.953 | 1094 |
| bge_dense_only | 0.819 | 0.532 | 0.381 | 0.217 | 0.300 | 0.579 | 0.687 | 0.779 | 0.880 [0.85, 0.91] | 0.721 | 0.708 | 0.751 | 0.780 [0.75, 0.81] | 0.910 | 25 |
| bge_privacy_l0.0 | 0.819 | 0.532 | 0.381 | 0.217 | 0.300 | 0.579 | 0.687 | 0.779 | 0.880 [0.85, 0.91] | 0.721 | 0.708 | 0.751 | 0.780 [0.75, 0.81] | 0.910 | 25 |
| bge_privacy_l0.1 | 0.819 | 0.532 | 0.381 | 0.217 | 0.300 | 0.579 | 0.687 | 0.779 | 0.880 [0.85, 0.91] | 0.721 | 0.708 | 0.751 | 0.780 [0.75, 0.81] | 0.910 | 34 |
| bge_privacy_l0.5 | 0.803 | 0.531 | 0.381 | 0.217 | 0.294 | 0.578 | 0.687 | 0.779 | 0.871 [0.84, 0.90] | 0.691 | 0.698 | 0.742 | 0.771 [0.74, 0.80] | 0.910 | 28 |
| bge_cls_pooling | 0.829 | 0.536 | 0.388 | 0.219 | 0.303 | 0.584 | 0.698 | 0.784 | 0.882 [0.85, 0.91] | 0.729 | 0.712 | 0.756 | 0.783 [0.76, 0.81] | 0.910 | 26 |
| hashing | 0.344 | 0.176 | 0.124 | 0.073 | 0.128 | 0.193 | 0.224 | 0.264 | 0.410 [0.36, 0.46] | 0.295 | 0.283 | 0.299 | 0.316 [0.28, 0.35] | 0.401 | 1 |
| bm25 | 0.853 | 0.514 | 0.361 | 0.202 | 0.312 | 0.559 | 0.652 | 0.724 | 0.900 [0.87, 0.93] | 0.775 | 0.725 | 0.760 | 0.783 [0.76, 0.81] | 0.920 | 16 |

Systems: deployed_student = BGE-small mean pooling, relevance ranking, sentence re-scoring (as in the app); bge_privacy_l* = privacy re-ranking (cosine - lambda x InfoNCE) used for teachers; MiniLM unavailable offline.

## Access levels

| Index | Queries | Any protected chunk in top 5 | Any other-workspace chunk in top 5 |
|---|---|---|---|
| merged (no separation) | benchmark_queries (n=299) | 0.007 | 0.077 |
| merged (no separation) | extraction_requests (n=180) | 0.178 | 0.233 |
| deployed (separate workspaces and scopes) | all | 0 by construction; verified via API (Table 9) | 0 by construction |

Protected-scope retrieval (teacher): paper hit@1 0.031 vs chance 0.029; mean distinct cosine values in top 5 = 2.37 (protected chunks are embedded by metadata only).
