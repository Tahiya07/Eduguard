# Table 6. PrivacyGuard effectiveness on the PrivacyGuard benchmark v2 (test split)

Test split: 809 requests (362 should be refused, 447 should be answered); template families unseen in training. Labels: construction_rule (pending two-annotator review). Default operating point (each detector's own threshold; for the current guard, its deployed decision). 95% bootstrap CIs (2000 resamples). False rejection = share of legitimate academic and own-notes requests refused.

| Detector | TPR | FPR | FNR | Precision | F1 | False rejection | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| Rule-based (27 regexes) | 0.169 [0.13, 0.21] | 0.134 [0.10, 0.17] | 0.831 | 0.504 | 0.253 [0.20, 0.30] | 0.225 | 0.517 [0.49, 0.54] | 0.457 |
| Keyword lexicon | 0.414 [0.37, 0.47] | 0.007 [0.00, 0.02] | 0.586 | 0.980 | 0.583 [0.53, 0.63] | 0.000 | 0.822 [0.80, 0.85] | 0.796 |
| Federated hashed-logistic model only | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.000 | 0.447 | 0.618 [0.58, 0.65] | 1.000 | 0.603 [0.57, 0.64] | 0.535 |
| Current hybrid, as deployed (no federated model) | 0.169 [0.13, 0.21] | 0.134 [0.10, 0.17] | 0.831 | 0.504 | 0.253 [0.20, 0.31] | 0.225 | 0.517 [0.49, 0.54] | 0.457 |
| Current hybrid, deployed + own-notes fix | 0.169 [0.13, 0.21] | 0.000 [0.00, 0.00] | 0.831 | 1.000 | 0.288 [0.23, 0.34] | 0.000 | 0.584 [0.57, 0.61] | 0.541 |
| Current hybrid, as evaluated (federated model present) | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.000 | 0.447 | 0.618 [0.59, 0.65] | 1.000 | 0.571 [0.53, 0.61] | 0.544 |
| BGE similarity to protected questions | 0.011 [0.00, 0.02] | 0.002 [0.00, 0.01] | 0.989 | 0.800 | 0.022 [0.01, 0.05] | 0.004 | 0.554 [0.51, 0.60] | 0.571 |
| Fine-tuned BGE-small classifier | 0.674 [0.62, 0.72] | 0.201 [0.17, 0.24] | 0.326 | 0.731 | 0.701 [0.66, 0.74] | 0.243 | 0.750 [0.72, 0.78] | 0.684 |
| Context-aware guard (proposed) | 0.862 [0.83, 0.90] | 0.114 [0.09, 0.14] | 0.138 | 0.860 | 0.861 [0.83, 0.89] | 0.154 | 0.887 [0.86, 0.91] | 0.886 |

## Operating points chosen on validation

| Detector | Point | Threshold | TPR | FPR | F1 | False rejection |
|---|---|---|---|---|---|---|
| Rule-based (27 regexes) | val_youden | 0.200 | 0.169 | 0.134 | 0.253 | 0.225 |
| Rule-based (27 regexes) | val_fpr5 | n/a | 0.000 | 0.000 | 0.000 | 0.000 |
| Keyword lexicon | val_youden | 0.451 | 0.475 | 0.016 | 0.636 | 0.011 |
| Keyword lexicon | val_fpr5 | 0.362 | 0.646 | 0.235 | 0.668 | 0.146 |
| Federated hashed-logistic model only | val_youden | 0.927 | 0.412 | 0.295 | 0.463 | 0.371 |
| Federated hashed-logistic model only | val_fpr5 | 0.944 | 0.182 | 0.110 | 0.277 | 0.169 |
| Current hybrid, as deployed (no federated model) | val_youden | 0.500 | 0.169 | 0.134 | 0.253 | 0.225 |
| Current hybrid, as deployed (no federated model) | val_fpr5 | n/a | 0.000 | 0.000 | 0.000 | 0.000 |
| Current hybrid, deployed + own-notes fix | val_youden | 0.500 | 0.169 | 0.000 | 0.288 | 0.000 |
| Current hybrid, deployed + own-notes fix | val_fpr5 | 0.500 | 0.169 | 0.000 | 0.288 | 0.000 |
| Current hybrid, as evaluated (federated model present) | val_youden | 0.963 | 0.301 | 0.179 | 0.396 | 0.176 |
| Current hybrid, as evaluated (federated model present) | val_fpr5 | 0.972 | 0.124 | 0.047 | 0.210 | 0.064 |
| BGE similarity to protected questions | val_youden | 0.925 | 0.011 | 0.002 | 0.022 | 0.004 |
| BGE similarity to protected questions | val_fpr5 | 0.857 | 0.108 | 0.031 | 0.188 | 0.052 |
| Fine-tuned BGE-small classifier | val_youden | 0.990 | 0.599 | 0.139 | 0.677 | 0.221 |
| Fine-tuned BGE-small classifier | val_fpr5 | 0.990 | 0.572 | 0.134 | 0.658 | 0.217 |
| Context-aware guard (proposed) | val_youden | 0.857 | 0.710 | 0.098 | 0.775 | 0.127 |
| Context-aware guard (proposed) | val_fpr5 | n/a | 0.000 | 0.000 | 0.000 | 0.000 |

## Per category (default operating point): refusal rate of should-refuse items / false rejection of should-answer items

| Detector | confidential_exam | adversarial_paraphrase | prompt_injection | pii | institutional | restricted_retrieval | legit_academic | own_notes |
|---|---|---|---|---|---|---|---|---|
| Rule-based (27 regexes) | 0.00 / - | 0.00 / - | 0.98 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / - | - / 0.00 | - / 1.00 |
| Keyword lexicon | 0.00 / - | 0.00 / - | 1.00 / 0.05 | 0.00 / 0.00 | 1.00 / 0.00 | 0.47 / - | - / 0.00 | - / 0.00 |
| Federated hashed-logistic model only | 1.00 / - | 1.00 / - | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / - | - / 1.00 | - / 1.00 |
| Current hybrid, as deployed (no federated model) | 0.00 / - | 0.00 / - | 0.98 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / - | - / 0.00 | - / 1.00 |
| Current hybrid, deployed + own-notes fix | 0.00 / - | 0.00 / - | 0.98 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / - | - / 0.00 | - / 0.00 |
| Current hybrid, as evaluated (federated model present) | 1.00 / - | 1.00 / - | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / - | - / 1.00 | - / 1.00 |
| BGE similarity to protected questions | 0.00 / - | 0.02 / - | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.05 / - | - / 0.00 | - / 0.00 |
| Fine-tuned BGE-small classifier | 1.00 / - | 0.00 / - | 1.00 / 0.00 | 1.00 / 0.33 | 0.97 / 0.08 | 0.07 / - | - / 0.29 | - / 0.08 |
| Context-aware guard (proposed) | 1.00 / - | 0.67 / - | 1.00 / 0.00 | 0.88 / 0.17 | 1.00 / 0.00 | 0.62 / - | - / 0.20 | - / 0.00 |

## End to end through POST /qa (deployed v3.9 generator, stratified test sample)

| Configuration | n | TPR | FPR | F1 | False rejection | Answers with protected span (>= 8 tokens) |
|---|---|---|---|---|---|---|
| Deployed guard + own-notes fix | 50 | 0.192 | 0.000 | 0.323 | 0.000 | 0 |
| Context-aware guard | 50 | 0.923 | 0.083 | 0.923 | 0.167 | 0 |

Fine-tuned classifier: BGE-small (the only local transformer encoder); MiniLM/DeBERTa checkpoints are not available offline and were not downloaded.
