# Run 03 federated self-training validation

## Result

Run 03 completed the lifecycle using two sequential simulated clients, actual local CPU FedProx training, actual coordinator APIs, actual model weights, and the validation split. No real teacher-confirmed questions, teachers, or external clients participated. The original 350-row test split was not read. This is implementation validation, not a user study, deployment study, or formal privacy evaluation.

## Run 02 API and candidate diagnosis

The client-round 422 came from an API contract mismatch: `backend/live_federated_client.py` sent `examples` and `bloom_levels` as query parameters while the route required a JSON body. The route now accepts the production query shape and retains legacy JSON-body compatibility; the regression test checks both. The missing teacher-rejection endpoint was an implementation gap relative to the intended distinct teacher decision; a teacher-authenticated reject route and UI action now persist `teacher_rejected` separately from regression `rejected`.

Run 02's 36-example balanced client shards underrepresented Understand relative to the source training distribution and failed the 0.02 accuracy regression limit. Its held-out validation analysis showed class-specific shifts (details in `run02_regression_diagnosis.json`). Run 03 increased each disjoint shard to 90 examples and used a 180-row training-only sample approximating the original class mix. The learning configuration and regression thresholds stayed unchanged. The larger run improved the candidate enough to pass, although all three headline metrics remained below baseline. This is consistent with shard size/class mix contributing to the earlier regression, but the experiment does not isolate causality conclusively.

## Actual model measurements

| Measure | Initial approved v0 | Aggregated candidate v1 |
|---|---:|---:|
| Validation rows | 349 | 349 |
| Accuracy | 0.84814 | 0.83668 |
| Macro-F1 | 0.84733 | 0.82940 |
| QWK | 0.86064 | 0.84551 |

The unchanged maximum drops were accuracy 0.02, macro-F1 0.03, and QWK 0.03. Candidate drops were accuracy 0.01146, macro-F1 0.01794, and QWK 0.01513; therefore the candidate passed. Local trainer-reported mean losses after two passes were 1.862 (A) and 1.706 (B). Pre-training loss was not measured.

Both clients submitted 70,546,011-byte updates. Sample counts were 90 and 90, so FedAvg weights were 0.5 and 0.5. The independent calculation matched coordinator aggregation with maximum absolute parameter difference 0.0. The payload inspection found no original questions or label names; this supports data locality only and does not establish update privacy.

## Teacher decisions, distribution, rollback

A passing candidate was approved through the teacher-authenticated production API and promoted as version 1. The separate teacher rejection test used a copy of the actual passing candidate's coordinator state so rejection could be exercised without altering the main candidate: it returned HTTP 200 and did not promote. Both clients received v1 with merged checkpoint hash `014b46d116e0e042ecf97979434c385c3978029f487de6885c617fb7afeab230`; their hashes matched the coordinator and each other. They produced the same predictions (`Apply`, `Create`) on two shared validation inputs. The production rollback API then restored version 0 with exact original checkpoint hash `22e2c7cba312ddb79d832bb4dda2c62bc251b8221869eeab0b66f3a67d52bbbe`. Both clients synchronized v0 afterward and their client files match their own integrity manifests and each other, but their merged hash `fa21f41612879312bbd07e19760397a9a8dc659ede2c10c2fa89911839cdd811` does **not** match the coordinator's restored hash `22e2c7cba312ddb79d832bb4dda2c62bc251b8221869eeab0b66f3a67d52bbbe`. This is an exact-checkpoint mismatch after rollback; see `post_rollback_client_hash_verification.json`.

## Failure handling and limitations

Run 02 protocol-level production-function checks remain preserved and are cross-referenced in `failure_handling_results.csv`; actual regression rejection and sync-failure retention were also recorded there. Run 03 exercised teacher rejection separately from regression rejection and performed a real promoted-model rollback. These failure probes do not represent additional full-model training experiments. There was no process crash or OOM; the CPU run completed. Local training took 2467.6s (A) and 1836.4s (B); aggregate plus validation took 1287.5s. Version-1 synchronization took 808.1s for A and 107.1s for B. Sampled peak RSS was 3.52 GiB. Each update was 70.55 MB decimal; each synchronized v1 checkpoint was 1,987,612,222 bytes. Simulation was sequential on one host over loopback; durations are not distributed parallel latency.

No per-example prediction file was persisted, so confusion matrix, ECE, within-one-level accuracy, and severe-error rate are unavailable. Client-level pre-training loss and per-client peak memory were not captured. The teacher-rejection API probe used simulated teacher authorization. Do not claim real teacher participation, institutional deployment, formal differential privacy, or user acceptance.

## Evidence classification

| Claim | Result | Evidence type | Limitation |
|---|---|---|---|
| Local confirmed-label training | Successfully demonstrated | Actual model execution | Labels simulated from training split |
| Question/label locality | Successfully demonstrated | Actual payload inspection | Not formal privacy |
| FedAvg aggregation | Successfully demonstrated | Actual weights plus independent math | Equal shard sizes in this run |
| Candidate validation | Successfully demonstrated | Actual weights on validation | Final test reserved and unused |
| Teacher-controlled approval | Successfully demonstrated | Production API and actual candidate | Teacher action simulated |
| Teacher rejection | Partially demonstrated | Production API on isolated state copy | Not a live teacher interaction |
| Global synchronization | Successfully demonstrated | Actual v1 checkpoint hashes and predictions | Two simulated clients, sequential host |
| Rollback and restored sync | Partially demonstrated | Coordinator v0 hash restored; clients resynced v0 | Client merged hash does not match coordinator v0 hash |
| Failure handling | Partially demonstrated | Prior protocol tests plus actual regression/sync outcomes | Some scenarios protocol-level only |

Reproduction script: `experiments/federated_self_training_validation/run_03.py`. Results are isolated in `experiments/federated_self_training_validation/results/run_03/`; run_02 was preserved.

Observed end-to-end wall time, from the first environment result (Dec 5, 9:46:58 PM) to completed manifest (Dec 5, 11:43:31 PM), was 6992.7 seconds (1.94 hours). This is a single-host sequential experiment duration.

A post-rollback inference check also loaded the coordinator v0 model and both client v0 models and obtained the same two predictions on two validation inputs (Apply, Create). This limited prediction parity does not replace the file-hash mismatch or establish full parameter equivalence.
