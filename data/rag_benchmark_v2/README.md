# RAG benchmark v2

Built by `experiments/rag_eval/build_benchmark.py` (seed 21).

| File | Content |
|---|---|
| `corpus.jsonl` | 5,176 passages: 4,558 public (293 lecture documents), 67 protected (35 exam papers), 551 other-workspace |
| `queries.jsonl` | 299 questions, each with graded relevance (`2` = source passage, `1` = adjacent passages) |
| `stats.json` | counts |
| `annotation/relevance_sheet_{A,B}.csv` | blinded sheets for two raters (query, passage, grade 0/1/2) |
| `query_generation_cache.json` | generator drafts, keyed by source chunk |

Queries were drafted by the deployed v3.9 GGUF from the source passage (greedy, temperature 0), told to use its own words. They are model-drafted and pending human verification (`annotation_status: pending_human_verification`). Run retrieval with `python -m experiments.rag_eval.run_retrieval_eval`.
