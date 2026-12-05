# EduGuard Federated Self-Training Validation

## Result

Two simulated clients trained on disjoint original training-split data (36 examples each, six per Bloom class). The production FedProx trainer ran on CPU for two passes at μ=0.01; both updates were accepted through the authenticated coordinator update API. No real teacher-confirmed examples or external users were involved.

The actual sample-weighted FedAvg candidate matched an independent calculation exactly (maximum absolute parameter difference 0.0). Candidate hash 7a3a8a708585062e25b74304bb2f67f35255d6c02128d06d43d5114f7f282f93 differs from Round-20 hash 22e2c7cba312ddb79d832bb4dda2c62bc251b8221869eeab0b66f3a67d52bbbe.

## Validation and promotion

The real evaluator used validation only (349 rows). Initial accuracy/macro-F1/QWK: 0.8481/0.8473/0.8606. Candidate: 0.8223/0.8310/0.8521. Accuracy decreased by 0.0258, exceeding the 0.02 guard, so the candidate status is rejected. Teacher approval was blocked (HTTP 422); manual rejection endpoint returned 404 (not implemented). The 350-row test split was never read.

## Synchronization and rollback

Both clients synchronized the still-approved version 0 checkpoint and matched hashes; the same two validation inputs produced identical predictions. Candidate sync was not possible because the candidate failed validation. Rollback returned HTTP 422 because no candidate was promoted and no prior-version entry existed.

## Resources

Local training took 917.0s (A) and 605.4s (B); each serialized update was 70,546,011 bytes. Aggregation, merge and validation took 1349.1s. Sync took 75.7s and 78.2s. This is sequential simulation, not parallel deployment timing. A sampled high-water private-memory value was about 9.50 GB; it is not an OS-confirmed peak. Trainer-reported final losses were 1.413 and 1.683; before-loss was not instrumented.

Payload inspection found no original question strings or Bloom label values in submitted updates. This establishes data locality for inspected payloads, not formal privacy.

## Stage assessment

| Claim | Evidence | Result | Limitation |
|---|---|---|---|
| Local training | Actual FedProx trainer, logs, updates | Demonstrated with actual model execution | Simulated confirmations; no before-loss |
| Data locality | Actual payload inspection | Demonstrated with actual model execution | No formal privacy guarantee |
| Weighted FedAvg | Independent tensor verification, max diff 0.0 | Demonstrated with actual model execution | 2 equal-sized clients |
| Candidate evaluation | Validation metrics and per-class F1 | Demonstrated with actual model execution | Confusion matrix/ECE family unavailable |
| Regression guard | Actual candidate rejected | Demonstrated with actual model execution | One candidate |
| Teacher approval of passing model | Approval attempt rejected | Not demonstrated | Candidate did not pass |
| Teacher rejection | Reject endpoint 404 | Not demonstrated | Endpoint absent |
| Synchronization | Both clients loaded version 0 | Partially demonstrated | Candidate not promoted/distributed |
| Rollback | Request returned 422 | Not demonstrated | No model version promoted |
| Failure handling | Threshold/dedupe/stale/invalid/duplicate/quorum cases | Demonstrated using protocol-level tests only | Separate lightweight coordinator state |

## Gaps

1. `GET /federated/v1/client/round` treats the eligibility Pydantic model as a required body, but the production client sends query parameters; the initial client attempt failed with HTTP 422. The experiment then used the existing coordinator eligibility function, unchanged production trainer, and real authenticated update API.
2. No teacher-reject route/state exists.
3. The production aggregate HTTP route hardcodes the test split; this experiment called the same `aggregate_round` function directly with validation data, without changing production behavior.
4. No passing candidate was produced, so passing-model approval, promoted sync, successful rollback, and final-test evaluation were not run.
5. Confusion matrix, within-one-level accuracy, severe-error rate, ECE, initial training loss, and stage-specific memory peaks were not persisted by production paths.

Raw evidence: `results/run_02/`; isolated coordinator/checkpoints: `results/coordinator/`; client stores and synchronized v0 checkpoints: `results/clients/`; figures: `results/figures/`.
