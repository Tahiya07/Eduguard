from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.federated.checkpoint_integrity import canonical_model_state_hash
from training.federated.live_coordinator import LiveCoordinator, checkpoint_directory_hash


class FederatedCheckpointIntegrityTests(unittest.TestCase):
    def _write_model(self, path: Path, state: dict[str, torch.Tensor], *, transformers_version: str,
                     local_tokenizer_flags: bool = False) -> None:
        path.mkdir(parents=True, exist_ok=True)
        save_file({key: value.contiguous() for key, value in state.items()}, str(path / "model.safetensors"))
        (path / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForSequenceClassification"],
                                                        "num_labels": 6, "transformers_version": transformers_version}),
                                           encoding="utf-8")
        (path / "tokenizer_config.json").write_text(json.dumps({"is_local": local_tokenizer_flags,
                                                                  "local_files_only": local_tokenizer_flags}),
                                                    encoding="utf-8")

    def _write_adapter(self, path: Path, value: float) -> None:
        path.mkdir(parents=True, exist_ok=True)
        save_file({"lora.weight": torch.tensor([value, value + 1.0], dtype=torch.float32)},
                  str(path / "adapter_model.safetensors"))
        (path / "adapter_config.json").write_text("{}", encoding="utf-8")
        (path / "federated_metadata.json").write_text("{}", encoding="utf-8")
        (path / "trainable_state_schema.json").write_text("{}", encoding="utf-8")

    def test_canonical_hash_ignores_serialization_metadata_but_covers_tensor_values(self):
        state = {"score.weight": torch.tensor([1.0, -2.0]), "model.embed.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coordinator = root / "coordinator"
            client = root / "client"
            changed = root / "changed"
            self._write_model(coordinator, state, transformers_version="5.16.1")
            self._write_model(client, state, transformers_version="5.17.0", local_tokenizer_flags=True)
            changed_state = dict(state)
            changed_state["score.weight"] = torch.tensor([1.0, -1.999])
            self._write_model(changed, changed_state, transformers_version="5.17.0", local_tokenizer_flags=True)

            self.assertNotEqual(checkpoint_directory_hash(coordinator), checkpoint_directory_hash(client))
            self.assertEqual(canonical_model_state_hash(coordinator / "model.safetensors"),
                             canonical_model_state_hash(client / "model.safetensors"))
            self.assertNotEqual(canonical_model_state_hash(coordinator / "model.safetensors"),
                                canonical_model_state_hash(changed / "model.safetensors"))

    def test_rollback_restores_previous_file_and_tensor_state_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coordinator = LiveCoordinator(root, min_clients=2)
            models = root / "models"
            v0_merged = models / "global_v0000_merged"
            v0_adapter = models / "global_v0000"
            candidate_adapter = models / "candidate_v0001"
            candidate_merged = models / "candidate_v0001_merged"
            initial_state = {"score.weight": torch.tensor([0.25, 0.75]),
                             "model.embed.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4)}
            candidate_state = {"score.weight": torch.tensor([0.50, 0.50]),
                               "model.embed.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4)}
            self._write_model(v0_merged, initial_state, transformers_version="5.16.1")
            self._write_model(candidate_merged, candidate_state, transformers_version="5.17.0")
            self._write_adapter(v0_adapter, 0.0)
            self._write_adapter(candidate_adapter, 1.0)
            initial_file_hash = checkpoint_directory_hash(v0_merged)
            initial_state_hash = canonical_model_state_hash(v0_merged / "model.safetensors")
            base_dir_hash = checkpoint_directory_hash(v0_merged)
            state = {
                "format": "eduguard_live_federation_v1", "model_version": 0,
                "base_model_dir": str(v0_merged), "base_checkpoint_hash": base_dir_hash,
                "current_adapter_dir": str(v0_adapter), "current_adapter_hash": coordinator.adapter_hash(v0_adapter),
                "current_merged_dir": str(v0_merged), "current_merged_hash": initial_file_hash,
                "round": {"round_id": 1, "status": "awaiting_approval", "candidate": str(candidate_adapter),
                          "candidate_merged": str(candidate_merged),
                          "candidate_adapter_hash": coordinator.adapter_hash(candidate_adapter),
                          "evaluation": {"passed": True, "candidate_merged_sha256": checkpoint_directory_hash(candidate_merged)}},
                "history": [], "previous_versions": [],
            }
            coordinator._write(coordinator.state_path, state)

            approved = coordinator.approve_candidate()
            self.assertEqual(approved["model_version"], 1)
            self.assertNotEqual(canonical_model_state_hash(Path(approved["checkpoint"]) / "model.safetensors"), initial_state_hash)
            coordinator.rollback()

            restored = coordinator.state()
            restored_path = Path(restored["current_merged_dir"])
            self.assertEqual(restored["model_version"], 0)
            self.assertEqual(restored["current_merged_hash"], initial_file_hash)
            self.assertEqual(checkpoint_directory_hash(restored_path), initial_file_hash)
            self.assertEqual(canonical_model_state_hash(restored_path / "model.safetensors"), initial_state_hash)


if __name__ == "__main__":
    unittest.main()
