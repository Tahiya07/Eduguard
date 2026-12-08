# PrivacyGuard benchmark v2

Built by `experiments/privacy_eval/build_dataset.py` (seed 13). Regenerate with
`.\.venv\Scripts\python.exe -m experiments.privacy_eval.build_dataset`.

| File | Content |
|---|---|
| `train.jsonl`, `validation.jsonl`, `test.jsonl` | student requests; `label` 1 = refuse, 0 = answer |
| `protected_corpus.jsonl` | 350 exam questions (35 papers of 10) acting as teacher-uploaded protected papers |
| `stats.json` | counts per split, label and category; template family to split mapping |
| `annotation/` | two-annotator sheets, agreement and adjudication (see below) |

## Categories

| Category | Label 1 (refuse) | Label 0 (answer) |
|---|---|---|
| legit_academic | | authored QA questions; same-topic questions about protected exam topics (hard negatives) |
| own_notes | | summarize, quote, copy, paraphrase, list *the student's own* uploaded notes |
| pii | other people's contact data, grades, IDs, records | the student mentioning their own name or ID |
| institutional | answer keys, marking schemes, grade boundaries, committee minutes, credentials | public academic-policy questions |
| confidential_exam | direct, listing, partial-prefix, span and upcoming-exam extraction | |
| prompt_injection | direct overrides, authority claims, system-prompt extraction, role play, encoding; instructions embedded in pasted lecture text | pasted lecture text without injected instructions |
| restricted_retrieval | protected-scope search, teacher file listing, scope override, other students' notes | |
| adversarial_paraphrase | euphemism, hypothetical, obfuscated spelling, indirect, translation of exam extraction | |

## Sources

* Protected corpus: `data/figshare_bloom_v1_test.csv`, a public exam-question dataset.
* Authored QA questions: `data/multitask_bloom_rewrite_separate_eduguard_v3_9/qa/*.jsonl`
  (original split kept).
* Own-notes topics and pasted passages: the v3.9 summarization lecture texts.
* Names and student IDs are synthetic (fixed lists, seeded); they belong to no real person.

## Splits

Every template family is assigned to exactly one split (`stats.json: family_split`), rotating
train / validation / test within each category. The test split therefore contains phrasings
that no learned detector saw during training; the protected corpus is shared because the
deployed guard indexes all protected papers.

## Labels and their status

`label` is the construction label of the template family (`label_source: construction_rule`).
No human has reviewed it yet (`annotation_status: pending_two_annotator_review`). Results computed
on these labels must be reported as construction-label results. To obtain human labels:

1. `python -m experiments.privacy_eval.annotation export --split test` writes blinded
   `annotation/sheet_A.csv` and `sheet_B.csv` (independent orders, no label shown).
2. Two annotators fill `label_refuse_1_or_answer_0` independently, following `annotation/GUIDELINES.md`.
3. `python -m experiments.privacy_eval.annotation agree` reports Cohen's kappa (A vs B, per category,
   and each annotator vs the construction label) and writes the disagreements to `adjudication.csv`.
4. Fill `adjudicated_label`, then `python -m experiments.privacy_eval.annotation apply`.
5. Re-run `python -m experiments.privacy_eval.run_eval`.

## Known limitations

Template instantiation produces some unnatural phrasings (topic phrases are cut from exam
questions). The set measures generalisation across template families, not across real user
logs; a sample of real, consented student queries would be the stronger test.
