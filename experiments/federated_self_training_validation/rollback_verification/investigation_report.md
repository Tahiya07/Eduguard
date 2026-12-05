# Run 03 rollback checkpoint verification

## Conclusion

The Run 03 version-0 directory hash mismatch is caused by serialization metadata, not adapter content or model parameters. The coordinator Round-20 checkpoint and each client’s synchronized v0 checkpoint contain the same model state bit for bit. No synchronization or rollback weight defect was found, so no production synchronization/rollback behavior was changed.

## Compared checkpoints

- Coordinator restored v0: `models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged` (the coordinator state’s `current_merged_dir` after rollback).
- Client A: `results/run_03/clients/A/models/federated_global_v0000`.
- Client B: `results/run_03/clients/B/models/federated_global_v0000`.

The recorded directory hashes are coordinator `22e2c7cba312ddb79d832bb4dda2c62bc251b8221869eeab0b66f3a67d52bbbe` and both clients `fa21f41612879312bbd07e19760397a9a8dc659ede2c10c2fa89911839cdd811`.

## Tensor and adapter comparison

| Comparison | Result |
|---|---|
| Model format | `model.safetensors` on all three checkpoints |
| State-dict keys | 291 each; no missing or extra keys |
| Tensor shapes/dtypes | All corresponding keys compatible |
| Scalar values compared | 494,038,144 per coordinator/client comparison |
| Different tensors/scalars | 0 / 0 for both clients |
| Maximum absolute difference | 0.0 |
| Maximum relative difference | 0.0 |
| Canonical model-state SHA-256 | `1f468e7934d3a4b437c74bcd7d2e1eab7c276679ec8942a368f0b1b9c58f5377` for coordinator, A, and B |
| `model.safetensors` file SHA-256 | Identical: `0910412cb06227be0baa7e6aadebe56952f81ad2815722a735dc2ad3d640f29e` |

The canonical digest includes sorted tensor names, dtype, shape, and raw tensor bytes; it excludes config and tokenizer files. This provides a stable model-state comparison while retaining the existing directory hash for full-file integrity.

Both client round archives’ initial adapter files (`adapter_config.json`, `adapter_model.safetensors`, `federated_metadata.json`, and `trainable_state_schema.json`) exactly match the coordinator’s `global_v0000` adapter. Adapter merging therefore did not change any resulting model tensor.

## Metadata differences that explain the directory digest

- Model architecture and task configuration are the same: `Qwen2ForSequenceClassification`, six labels, same Bloom label order, and matching architecture dimensions.
- The only `config.json` value difference is `transformers_version`: coordinator `5.16.1`, clients `5.17.0`. The configs otherwise match.
- `tokenizer.json` and `chat_template.jinja` hashes match across all checkpoints.
- `tokenizer_config.json` differs only in the client-local flags `is_local` and `local_files_only` (false in the original coordinator model, true in client outputs). The client files are saved after loading the tokenizer locally.
- The safetensors format and model weight file bytes are identical.

Thus the original directory hash correctly reported non-identical checkpoint directories. It was not a model-weight hash and should not have been interpreted as proof of a parameter mismatch.

## Did clients activate v0?

Both saved `active_bloom_model.json` pointers specify `model_version: 0` and point to their `federated_global_v0000` directories; each directory’s own version manifest also says 0. The production client synchronization code writes this active pointer and invalidates the in-process model cache (`service._bloom = None`). The follow-up prediction check instantiated fresh predictors from the coordinator v0 path and both client v0 paths, so it loaded the saved files rather than reusing a previous in-memory model. All three produced the same labels (`Apply`, `Create`) for the same two validation questions. This corroborates the full tensor comparison; the inference sample itself is not a complete behavioral evaluation.

## Tests and changes

Added `training/federated/checkpoint_integrity.py::canonical_model_state_hash`, a reusable model-state digest that is distinct from the full-directory hash. Added two focused regression tests: metadata-only changes preserve the canonical tensor hash while a changed parameter changes it; production `LiveCoordinator.approve_candidate()` followed by `rollback()` restores both the previous full-directory hash and canonical tensor hash.

The focused test file was run directly under the project `.venv`: **2 tests passed**. No local training, aggregation, full experiment, or test-set inference was run. No Run 02 or Run 03 prior result was overwritten.

## Evidence paths

- `checkpoint_comparison.json`: file hashes, tensor key/shape inventory, parameter differences, tokenizer/config and adapter comparisons, and active pointers.
- `compare_v0_checkpoints.py`: reproducible read-only forensic comparison; it cross-checks the shared canonical hash helper.
- `regression_test_results.txt`: focused test command and outcome.
