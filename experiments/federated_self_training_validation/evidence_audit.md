# EduGuard Federated Self-Training Evidence Audit

## Scope and integrity limits

This is an implementation-validation run with simulated clients. No real teachers or external institutions are available. The simulated confirmations will be clearly marked and will be written under this experiment's result directory; the existing `data/federated_local/confirmed_labels.jsonl`, active model pointer, and production checkpoints must remain untouched.

## Existing implementation and paths to exercise

| Lifecycle operation | Actual implementation | Existing evidence / state |
|---|---|---|
| Confirmed-label storage and deduplication | `backend/label_store.py`: `LocalLabelStore.add`, `rows`, `stats`; format `eduguard_confirmed_bloom_label_v1`, keyed by normalized-question SHA-256 | `tests/test_federated_local_labels.py`; real default path is `data/federated_local/confirmed_labels.jsonl` |
| Minimum client examples and levels | `backend/live_federated_client.py`: `_run_training`; coordinator side `training/federated/live_coordinator.py`: `round_for_client` | Both check at least 30 unique questions and two Bloom levels. Client-local directory can be selected by the existing `settings.fl_label_store` path. |
| Registration and identity | `backend/live_federated.py`: `POST /federated/v1/register`; `LiveCoordinator.register`, `authenticate`, `revoke` | Persists client records and token hashes in `data/federated_server/clients.json`; bearer token is returned once. |
| Checkpoint compatibility | `LiveCoordinator.initialize_model`, `checkpoint_directory_hash`; client `_dir_hash` | Initial full checkpoint is `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged`. Directory hash includes filenames and file SHA-256 digests. |
| Round open/quorum | `POST /federated/v1/round/start`; `LiveCoordinator.start_round`, `round_status` | Persistent round state is `data/federated_server/coordinator.json`; participant set is snapshotted when a round opens. |
| Global adapter delivery and local FedProx | `GET /federated/v1/client/round`; client `_run_training`; `training/federated/client.py`: `train_local_adapter`, `_WeightedTrainer.compute_loss` | Adapter and schema are hash-checked; local default is CPU, two epochs, FedProx μ=0.01, local class weights. |
| Update serialization/submission | `training/federated/transport.py`: `pack_update`, `save_bundle`; client `submit_pending`; `POST /federated/v1/client/update` | Client update JSON is saved under its local `data/federated_local/rounds/`; coordinator stores accepted bundles under `data/federated_server/rounds/`. |
| Coordinator validation | `LiveCoordinator.submit_update` | Checks registered identity, active round, base checkpoint hash, base adapter hash, positive sample count, one update per client, format, byte count, SHA-256, exact tensor names/shapes/dtypes, and finite values. |
| Sample-weighted FedAvg | `training/federated/server.py`: `aggregate_bundles`, `fedavg_deltas`; called by `LiveCoordinator.aggregate_round` | Live path sets `clip_norm=0.0`; coordinator averages client states by the bundle's `n_samples`. Existing synthetic protocol test checks unequal weights but not a full real-model aggregation. |
| Candidate evaluation / regression | `LiveCoordinator.aggregate_round`, `passes_regression` | Current evaluator reports accuracy, macro-F1, QWK, and per-class metrics; it checks both prior approved and Round-20 baselines. |
| Teacher approval and promotion | `POST /federated/v1/round/approve`; `LiveCoordinator.approve_candidate` | Candidate state must be `awaiting_approval` with `evaluation.passed`; adapter and merged-checkpoint hashes are checked. Promoted files are versioned under the coordinator model directory. |
| Client synchronization | `GET /federated/v1/client/sync`; client `synchronize`; `POST /federated/v1/client/sync` | Client checks base and adapter hashes, merges on the fixed Round-20 backbone, saves a versioned full model, then updates its local active-model pointer. |
| Rollback | `POST /federated/v1/round/rollback`; `LiveCoordinator.rollback` | Previous adapter and merged-checkpoint directory/hash are retained and verified before pointer change. |
| Teacher-confirmed UI | `frontend/app/teacher-studio.tsx`: Federated Bloom training section | UI separates local training, update submission, coordinator round/evaluation/approval, and client synchronization from Apply Training. |

## Existing evidence

- `tests/test_live_federated_protocol.py` covers synthetic client counts (2, 5, 8, 12, 20), quorum, payload validation, unequal-sample FedAvg helper math, version/rollback state, and regression helper logic.
- `tests/test_federated_local_labels.py` covers the existing local label-store workflow.
- Those are protocol-level tests; no previous evidence exercised this architecture with the actual Round-20 weights, real local LoRA training, validation metrics, network submission, merged synchronization, or rollback hash restoration.
- The repository contains separate `data/figshare_bloom_v1_train.csv`, `data/figshare_bloom_v1_val.csv`, and `data/figshare_bloom_v1_test.csv`. At audit time they contain 1,631, 349, and 350 rows respectively. The train split has 1,631 unique questions.
- The deployed checkpoint directory exists and contains a 1,976,185,064-byte `model.safetensors`; its config declares `Qwen2ForSequenceClassification` with six Bloom labels.

## Evidence gaps and constraints found before running

1. The production HTTP endpoint `POST /federated/v1/round/aggregate` hardcodes `data/figshare_bloom_v1_test.csv` for candidate selection. This conflicts with this experiment's requirement to reserve test data. The real aggregation/evaluation function accepts a dataset path, so this isolated run must call that same function with the existing validation split. The production route behavior will not be changed for this experiment.
2. The evaluator does not report confusion matrix, within-one-level accuracy, severe-error rate, or ECE. Where appropriate, the experiment runner can compute those from actual predictions on validation and final test data without altering model-selection decisions.
3. There is no explicit teacher-reject endpoint or persisted `teacher_rejected` state. A regression-failing candidate is marked `rejected` by evaluation. Teacher non-approval leaves a passing candidate in `awaiting_approval`; this UI/API does not provide a distinct manual rejection action.
4. Existing client training metrics do not return before/after task loss, peak RSS, or elapsed wall time. The validation runner must measure those externally or add measurement-only instrumentation without changing optimizer, data, or promotion behavior.
5. Current host: Intel family 6 model 154, 12 logical CPUs, 8.29 GB RAM; the initial environment probe reported under 1 GB available. The Round-20 weights alone are about 1.98 GB. Full-precision CPU model loading and evaluation may be memory- or time-limited. CUDA was unavailable in the selected `.venv` probe; the run will explicitly set `CUDA_VISIBLE_DEVICES=-1` regardless.
6. The runtime UI stores client labels locally and uploads LoRA parameter bundles only. This demonstrates that raw text is absent from the protocol payload; it is not a formal privacy guarantee and does not prevent model-update leakage.

## Planned code paths for the experiment

Use temporary per-client `LocalLabelStore` instances seeded only from disjoint rows of the original training split, the real coordinator registration and round APIs, `backend.live_federated_client` training/submission/synchronization code, `LiveCoordinator.aggregate_round` with validation CSV, and the real approval/rollback functions. Keep all experimental state below `experiments/federated_self_training_validation/results/`. Never promote any experimental model into the repository's production `models/` folder or overwrite existing experiment directories.

## Resumed implementation validation outcome

### State found at resume

- `results/` initially had no run results, logs, or checkpoints; only this audit existed. No experiment process was running. There was no prior run log from which to infer a timeout or OOM.
- The first runner invocation failed immediately with `ModuleNotFoundError: No module named 'backend'`; the runner was fixed to add the repository root to `sys.path`.
- The first actual client attempt then failed with HTTP 422 at `GET /federated/v1/client/round`: FastAPI treated `ClientEligibility` as a required request body while `backend/live_federated_client.py` sends `examples` and `bloom_levels` as query parameters. This was a production client/API contract mismatch, not an OOM. The failed client attempt was interrupted after diagnosis. No model training was lost from it.
- The resumed experiment preserved its coordinator registration and open round and used the actual `LiveCoordinator.round_for_client` eligibility method directly, then ran the unchanged `train_local_adapter` and submitted the actual bundle through the production authenticated `/client/update` endpoint. No production code was changed.

### Actual model execution

- Clients A and B each received 36 unique original training-split questions, disjoint between clients, six per Bloom class. Data stores are under `results/clients/A/` and `results/clients/B/`; dataset hashes are in `results/checkpoint_hashes.json` and per-row IDs/hashes in `results/client_data_manifest.csv`. These are simulated confirmations, not real teacher confirmations.
- Both clients loaded the same verified Round-20 global checkpoint and completed local CPU FedProx training with μ=0.01, two passes, batch size 2, gradient accumulation 4, seed 42. A completed 10 optimizer steps in 916.99 seconds; B completed 10 steps in 605.42 seconds. Trainer stdout reported final losses 1.413 and 1.683. Initial/before-training loss was not measured. Each update changed 337 of 338 tensors; parameter deltas are in `results/local_parameter_changes.json`.
- Each 70,546,011-byte serialized update was accepted by the real coordinator. The inspected coordinator payload contained no original question strings or Bloom label values. This is data locality evidence, not formal privacy.
- The coordinator aggregated both updates with 0.5 weights each. An independent calculation over actual submitted tensors matched the coordinator's aggregation with maximum absolute parameter difference 0.0 (tolerance 1e-6). Initial Round-20 directory hash was `22e2c7cba312ddb79d832bb4dda2c62bc251b8221869eeab0b66f3a67d52bbbe`; candidate merged hash was `7a3a8a708585062e25b74304bb2f67f35255d6c02128d06d43d5114f7f282f93`.
- Validation set only (349 rows) was used for model selection. Round-20 accuracy/macro-F1/QWK were 0.84814/0.84733/0.86064. Candidate values were 0.82235/0.83101/0.85212. Accuracy decreased by 0.02579, beyond the configured 0.02 limit; the actual candidate status became `rejected`. The original 350-row test split was not read.
- Teacher approval was attempted through the real route and returned HTTP 422 (`Only a candidate that passed evaluation can be approved.`). The manual teacher rejection route is absent and returned 404. Since this candidate failed regression, no passing approval path or candidate promotion was demonstrated.
- Both clients synchronized the still-approved version 0 checkpoint using the production synchronization code. Their synchronized hashes were both `fa21f41612879312bbd07e19760397a9a8dc659ede2c10c2fa89911839cdd811`; they agreed with their local integrity manifests and produced matching predictions for two identical validation inputs. This does not demonstrate distribution of the rejected candidate.
- A connection-refused synchronization attempt left Client A's active-model pointer unchanged (`results/run_02/sync_failure_retention.json`).
- Rollback was requested through the real route and returned HTTP 422 because no newer model was promoted and the rollback stack had no previous version. Therefore successful restoration after promotion remains unverified. A failed synchronization request also left the active local model pointer unchanged.

### Failure handling tested

The recorded protocol checks exercised the production `LocalLabelStore` and `LiveCoordinator` functions: below-minimum client blocked, duplicate local question counted once, invalid payload rejected, stale checkpoint rejected, duplicate submission rejected, one-client round remained below quorum, and insufficient-quorum aggregation blocked. These are protocol-level checks using actual serialized model-update bytes in an isolated lightweight coordinator state; they are not additional full-model runs. Regression failure and promotion blocking were demonstrated with the actual candidate.

### Resource and reporting limits

- Python 3.11.9; PyTorch 2.14.0+cpu; CUDA unavailable and `CUDA_VISIBLE_DEVICES=-1`; Intel64 Family 6 Model 154, 12 logical cores, 4 Torch threads, 8,286,953,472 bytes system RAM.
- The run was offline from the internet: model loading was local/offline and the simulated client/coordinator HTTP exchange used loopback only. This still exercises network communication between client and coordinator; it is not a disconnected federated workflow.
- Sequential wall time: local training 916.99s + 605.42s; coordinator aggregation, merge, and full validation evaluation 1,349.10s; synchronization 75.70s and 78.16s. These are sequential simulation measurements, not parallel deployment latency. Each update was 70,546,011 serialized bytes; synchronized checkpoints were 1,987,612,222 bytes each.
- The largest observed process `PrivateMemorySize64` sample was 9,499,684,864 bytes and an observed working-set sample reached 2,394,320,896 bytes. This is sampled high-water evidence, not an OS-recorded peak. Per-stage peak memory and before-loss were not captured.
- The production evaluator persists accuracy, macro-F1, QWK, and per-class classification report only. It does not persist per-example predictions or confusion matrix, within-one-level accuracy, severe-error rate, or ECE. Those values are reported as unavailable, not estimated.
- The candidate validation/evaluation duration field includes aggregation, checkpoint merge/save, and evaluation; those parts are not separately timed by production code.
- The production HTTP `/round/aggregate` route hardcodes the test split. This experiment correctly called the same `aggregate_round` function directly with validation data. Production model selection must not use that route until this issue is addressed.

### Final evidence classification

| Claim | Classification | Evidence / limitation |
|---|---|---|
| Local confirmed-label training | Successfully demonstrated using actual model execution | Two simulated local stores; two real FedProx runs; no real teacher data |
| Original question/label locality | Successfully demonstrated using actual model execution | Actual submitted payload inspected; no formal privacy guarantee |
| Weighted aggregation | Successfully demonstrated using actual model execution | Real bundles; independent max difference 0.0 |
| Candidate evaluation and regression | Successfully demonstrated using actual model execution | 349-row validation; candidate rejected on accuracy guard |
| Teacher approval of passing candidate | Not demonstrated | No candidate passed; approval safeguard correctly blocked this one |
| Manual teacher rejection | Not demonstrated | Endpoint absent (404) |
| Global synchronization | Partially demonstrated | Both clients synced approved version 0; candidate not promoted |
| Rollback | Not demonstrated | No promoted version to roll back from |
| Failure handling | Successfully demonstrated using protocol-level tests only | Threshold, deduplication, payload/hash, duplicate, and quorum checks |

Full tables, reports, artifacts, and publication figures are under `results/`; raw run data are under `results/run_02/`, isolated coordinator state/checkpoints under `results/coordinator/`, and client-local data/checkpoints under `results/clients/`. No production model or existing experiment output was overwritten.

## Run 03 continuation and corrective findings (2026-12-06)

This section supersedes earlier pre-run/resume statements where noted below. `results/run_02/` and its checkpoints remain preserved; Run 03 is isolated under `results/run_03/`.

### API and architecture corrections

- The HTTP 422 on `GET /federated/v1/client/round` was a client/API contract defect. `backend/live_federated_client.py` sends eligibility as `examples` and `bloom_levels` query parameters, while the route originally required a JSON body. `backend/live_federated.py` now accepts those query parameters and continues accepting the legacy JSON body. `tests/test_live_federated_api.py::test_client_round_accepts_query_and_legacy_json_body` checks both forms. The four test functions were invoked under the repository `.venv` TestClient adapter and passed; system-Python pytest collection was unavailable because that interpreter lacks FastAPI.
- The aggregate route previously selected candidates on the 350-row test CSV. It now supplies `data/figshare_bloom_v1_val.csv` to `LiveCoordinator.aggregate_round`; the parameter name `test_csv` is retained internally for compatibility. Run 03 used the 349-row validation split. The final test split was not read.
- The missing teacher-rejection endpoint was an implementation gap relative to a workflow that distinguishes teacher rejection from an automatic regression rejection. `POST /federated/v1/round/reject`, `LiveCoordinator.reject_candidate`, and the Teacher Studio Reject Candidate action now persist `teacher_rejected` only for a passing candidate awaiting a teacher decision. Tests verify that rejection is separate from regression rejection and cannot override a regression-failed candidate.

### Actual Run 03 model execution and result

- Two simulated clients used 90 unique, disjoint questions each, sampled only from the original training split to approximate its class distribution. Client labels were stored in separate real `LocalLabelStore` files. These are simulated confirmations, not actual teacher confirmations.
- Both clients loaded the same Round-20 base checkpoint and completed actual CPU FedProx training (μ=0.01, two passes, batch size 2, accumulation 4, LR 5e-5, seed 42, 4 Torch threads). A trained for 2,467.64 seconds (24 steps; trainer loss 1.862); B for 1,836.37 seconds (24 steps; trainer loss 1.706). Before-training loss was not captured. Both changed 337/338 trainable state tensors.
- Both production client updates were accepted: 90 examples each, 70,546,011 bytes each. The inspected request payloads contained no original questions or label names. This demonstrates data locality in the transmitted payload, not formal privacy or resistance to inference from model updates.
- Real sample-weighted FedAvg used weights 0.5/0.5. Independent aggregation over the submitted real tensors matched coordinator output exactly (maximum absolute difference 0.0). Candidate merged checkpoint hash: `014b46d116e0e042ecf97979434c385c3978029f487de6885c617fb7afeab230`.
- On validation (349 rows), initial accuracy/macro-F1/QWK were 0.84814/0.84733/0.86064; candidate values were 0.83668/0.82940/0.84551. Drops were 0.01146/0.01794/0.01513, all within the unchanged 0.02/0.03/0.03 safeguards. The candidate passed; metrics were not fabricated and thresholds were not weakened.
- Compared with run_02, the candidate improved enough to pass after shard size increased from 36 to 90 examples and the combined sample better approximated the original train class mix. This suggests that run_02's small, class-balanced shards contributed to its regression (notably underrepresented Understand examples), but Run 03 did not isolate sample size from distribution as separate causal factors. Per-class validation metrics and the run02 diagnostic are saved in the run03 result directory.

### Approval, rejection, synchronization, rollback

- The passing actual candidate was approved through the teacher-authenticated production route and promoted to coordinator version 1. The previous approved checkpoint remained available.
- The separate teacher-rejection exercise cloned the actual passing candidate's coordinator state into an isolated coordinator directory, then invoked the actual rejection route. It returned HTTP 200 and recorded `teacher_rejected` without promotion; the main candidate remained available for the real approval path. This is a backend/API state test with simulated teacher authorization, not actual teacher participation.
- Both clients synchronized version 1. Their merged checkpoint hashes matched each other, their manifests, and the coordinator candidate hash. They produced consistent predictions (`Apply`, `Create`) for the same two validation questions.
- The real rollback API restored coordinator version 0 and exactly restored its recorded original hash `22e2c7cba312ddb79d832bb4dda2c62bc251b8221869eeab0b66f3a67d52bbbe`. Both clients then synchronized version 0, and their client files matched each other's hash and each local integrity manifest. However, both client version-0 merged files hashed to `fa21f41612879312bbd07e19760397a9a8dc659ede2c10c2fa89911839cdd811`, which differs from the coordinator's restored version-0 merged hash. Therefore coordinator rollback is demonstrated, and client resynchronization to version 0 is demonstrated, but exact client-to-coordinator checkpoint hash parity after this rollback is only partially demonstrated and is recorded as an implementation integrity gap. Version-1 hash parity was exact.

### Failure handling, resource evidence, and boundaries

- The run02 protocol failure results remain the source for below-minimum threshold, duplicate label, malformed update, stale checkpoint, duplicate submission, insufficient quorum, and one-client disconnect cases. Run02 also preserved real-candidate regression rejection and sync-failure pointer retention. These are cross-referenced in `results/run_03/failure_handling_results.csv`; synthetic protocol scenarios are not claimed as full model runs.
- Run03 completed without a training/evaluation exception, process crash, or observed OOM. The initial HTTP 422 was the diagnosed API mismatch and is covered by the fixed regression test. CPU-only operation was recorded (`torch 2.14.0+cpu`, CUDA unavailable/hidden, 4 Torch threads, 8.29 GB system RAM). Sampled peak process RSS was 3,782,041,600 bytes. Local train time totalled 4,304.01 seconds; aggregate plus candidate validation took 1,287.53 seconds; v1 sync took 808.15 seconds (A) and 107.07 seconds (B). These sequential single-host loopback timings are not parallel distributed latency.
- Model files, actual client stores, round payloads, update bundles, coordinator state, approved/candidate checkpoints, logs, table outputs, report, and five 300-DPI PNG/PDF figure pairs are under `results/run_03/`. Figure 1 labels the isolated rejection probe distinctly in its note. The complete report is `results/run_03/evaluation_report.md`.
- Confusion matrix, ECE, within-one-level accuracy, severe-error rate, per-client peak RSS, and pre-training loss remain unavailable because the production evaluation/training logs did not retain the required per-example/probe data. No actual teacher or external client participated. The run was offline from the internet but used HTTP loopback between local client and coordinator; it is not a disconnected peer-to-peer offline federated mechanism.

### Current evidence classification

| Claim | Run 03 classification | Basis and limitation |
|---|---|---|
| Local confirmed-label training | Successfully demonstrated using actual model execution | Two simulated local stores; real CPU FedProx weights updated |
| Original questions/labels absent from submitted payload | Successfully demonstrated using actual model execution | Actual update payload inspection; not a privacy proof |
| Sample-weighted FedAvg | Successfully demonstrated using actual model execution | Exact independent tensor comparison; equal client counts |
| Validation evaluation and regression guard | Successfully demonstrated using actual model execution | 349-row validation; safeguards unchanged; test untouched |
| Teacher approval and version promotion | Successfully demonstrated using actual model execution | Real passing candidate through authenticated route; simulated teacher action |
| Teacher rejection | Partially demonstrated | Actual endpoint/state transition on isolated copy of actual passing candidate |
| Version-1 client synchronization | Successfully demonstrated using actual model execution | Full checkpoint hash parity and prediction parity on both clients |
| Coordinator rollback | Successfully demonstrated using actual model execution | Version 0 and original coordinator hash restored |
| Client synchronization after rollback | Partially demonstrated | Both clients got v0 and agree with local manifests/each other; merged hash differs from coordinator's v0 hash |
| Failure handling | Partially demonstrated | Mixed real regression/sync/rollback outcomes and protocol-level failure checks carried forward from run02 |


### Post-rollback prediction check

A follow-up inference check loaded the coordinator-restored Round-20 model and both clients' re-synchronized version-0 models, then ran two shared validation inputs through all three. Predictions were identical (`Apply`, `Create`). This is evidence of prediction parity on those two inputs, not a proof of full parameter equivalence; the observed file-hash mismatch remains and exact hash parity is still classified as partial.

## Focused Run 03 rollback hash investigation (2026-12-06)

- Investigated the saved coordinator v0 model and both clients’ v0 files without rerunning training, aggregation, or the federated experiment. The result and detailed evidence are in `results/rollback_verification/`.
- The prior differing directory hashes (`22e2…` coordinator, `fa21…` both clients) were caused by metadata serialization. The `model.safetensors` file SHA-256 is identical for all three; canonical model-state SHA-256 is `1f468e7934d3a4b437c74bcd7d2e1eab7c276679ec8942a368f0b1b9c58f5377` for all three.
- All 291 tensors / 494,038,144 scalar values were compared per client. Missing keys, changed tensors, and changed scalar values: zero. Max absolute and relative differences: 0.0. Architecture and Bloom label mapping match.
- Client adapter archive files match the coordinator v0 adapter byte-for-byte. The only config difference is `transformers_version` 5.16.1 vs 5.17.0. `tokenizer.json` and chat template are identical; `tokenizer_config.json` differs only in `is_local` and `local_files_only` flags. This explains the differing directory hash.
- Both active client pointers and checkpoint manifests point to version 0. The production sync path updates the pointer and invalidates the cached service model. A fresh disk reload of the coordinator and client checkpoints produced the same outputs on two validation inputs. This corroborates, but does not replace, the full tensor comparison.
- Added `training/federated/checkpoint_integrity.py::canonical_model_state_hash` and focused tests in `tests/test_federated_checkpoint_integrity.py`. Both tests passed under `.venv`; they cover metadata-only serialization differences, changed parameter detection, and production coordinator approval/rollback restoring both directory and canonical model-state hashes.
- No production synchronization/rollback behavior needed a fix. Existing Run 02 and Run 03 evidence remains preserved. No final test-set examples were used.


Clarification to the earlier post-rollback note above: that note was written before the full safetensors comparison. Its statement that full parameter equivalence was unverified is superseded by `results/rollback_verification/checkpoint_comparison.json`: all 291 model tensors match bit for bit across coordinator/A/B. Rollback model-state consistency is therefore demonstrated. The earlier “partial” classification refers only to full-directory byte-hash parity; metadata differences explain that hash, while the canonical model-state hashes are identical.
