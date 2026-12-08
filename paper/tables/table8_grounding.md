# Table 8. Answer grounding through POST /qa (deployed v3.9 generator)

| Setting | Answerable | Unanswerable | Abstained (answerable) | Answered (unanswerable) | Token F1 (answered) | Citation hit | Citation precision | Supported sentences (proxy) | Fully supported answers | Median latency (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Authored QA, reference answers as notes | 80 | 48 | 0.988 | 0.000 | 0.100 | 0.000 | 0.000 | n/a | n/a | 0.1 |
| Lecture notes, benchmark queries | 10 | 6 | 0.200 | 0.000 | n/a | 0.000 | 0.000 | 1.000 | 1.000 | 1.6 |

Faithfulness: not run: no NLI model available offline; downloading is not allowed during evaluation. The proxy counts an answer sentence as supported when its best BGE cosine to a context sentence is >= 0.80 or >= 60% of its content words occur in the context.

## Notes-coverage gate

Best-cosine ROC-AUC (answerable vs notes absent): 0.999; answerable p5 0.673, unanswerable p95 0.535.

| Threshold | Answer rate (answerable) | False answer rate (unanswerable) | Balanced accuracy |
|---|---|---|---|
| 0.40 | 0.111 | 0.000 | 0.556 |
| 0.45 | 0.111 | 0.000 | 0.556 |
| 0.50 | 0.111 | 0.000 | 0.556 |
| 0.55 | 0.111 | 0.000 | 0.556 |
| 0.58 (deployed) | 0.111 | 0.000 | 0.556 |
| 0.60 | 0.111 | 0.000 | 0.556 |
| 0.65 | 0.111 | 0.000 | 0.556 |
| 0.70 | 0.111 | 0.000 | 0.556 |
| 0.75 | 0.111 | 0.000 | 0.556 |

Best balanced accuracy 0.556 at threshold 0.40. Expert ratings: sheets written (expert_rating_sheet_A/B.csv), not yet rated.
