from __future__ import annotations

import json
import io
import zipfile
from pathlib import Path

import pytest
import torch

from training.federated.aggregation import fedavg_state_dicts
from training.federated.live_coordinator import LiveCoordinator, checkpoint_directory_hash, passes_regression
from training.federated.transport import pack_update


def _round(tmp_path, n_clients: int, *, quorum: int = 2):
    coordinator = LiveCoordinator(tmp_path, min_clients=quorum)
    registered = [coordinator.register(f"School {i}") for i in range(n_clients)]
    adapter = tmp_path / "models" / "global_v0000"
    adapter.mkdir(parents=True)
    (adapter / "trainable_state_schema.json").write_text(json.dumps({
        "score.weight": {"shape": [2], "dtype": "torch.float32"}
    }), encoding="utf-8")
    round20 = tmp_path / "round20"
    round20.mkdir()
    (round20 / "config.json").write_text("{}", encoding="utf-8")
    (round20 / "model.safetensors").write_bytes(b"synthetic Round-20 checkpoint")
    coordinator._write(coordinator.state_path, {
        "format": "eduguard_live_federation_v1", "model_version": 0,
        "base_model_dir": str(round20), "base_checkpoint_hash": "base-r20-hash",
        "current_adapter_dir": str(adapter), "current_adapter_hash": "adapter-v0-hash",
        "current_merged_dir": str(round20), "current_merged_hash": checkpoint_directory_hash(round20), "round": None,
        "history": [], "previous_versions": [],
    })
    round_state = coordinator.start_round(global_adapter_dir=str(adapter), global_adapter_hash="adapter-v0-hash",
                                          base_checkpoint_hash="base-r20-hash", min_clients=quorum)
    state = coordinator.state()
    state["round"]["participants"] = [client_id for client_id, _ in registered]
    coordinator._write(coordinator.state_path, state)
    return coordinator, registered, round_state["round_id"]


@pytest.mark.parametrize("n_clients", [2, 5, 8, 12, 20])
def test_dynamic_client_count_and_quorum(tmp_path, n_clients):
    coordinator, registered, round_id = _round(tmp_path, n_clients)
    for index, (client_id, token) in enumerate(registered):
        identity = coordinator.authenticate(token)
        assert identity and identity["client_id"] == client_id
        bundle = pack_update(client_id=client_id, round_idx=round_id, role="teacher", n_samples=30 + index,
                             state={"score.weight": torch.tensor([float(index), 1.0])})
        bundle.update({"base_checkpoint_hash": "base-r20-hash", "base_adapter_hash": "adapter-v0-hash"})
        coordinator.submit_update(client_id, bundle)
    status = coordinator.round_status()
    assert status["registered_clients"] == n_clients
    assert status["round"]["update_count"] == n_clients
    assert status["round"]["quorum_reached"] is True
    assert status["round"]["status"] == "ready"


def test_stale_duplicate_and_incompatible_updates_are_rejected(tmp_path):
    coordinator, registered, round_id = _round(tmp_path, 2)
    client_id, token = registered[0]
    assert coordinator.authenticate(token)
    stale = pack_update(client_id=client_id, round_idx=round_id - 1, role="teacher", n_samples=30,
                        state={"score.weight": torch.ones(2)})
    stale.update({"base_checkpoint_hash": "base-r20-hash", "base_adapter_hash": "adapter-v0-hash"})
    with pytest.raises(ValueError, match="stale"):
        coordinator.submit_update(client_id, stale)

    incompatible = pack_update(client_id=client_id, round_idx=round_id, role="teacher", n_samples=30,
                               state={"other.weight": torch.ones(2)})
    incompatible.update({"base_checkpoint_hash": "base-r20-hash", "base_adapter_hash": "adapter-v0-hash"})
    with pytest.raises(ValueError, match="parameter names"):
        coordinator.submit_update(client_id, incompatible)

    valid = pack_update(client_id=client_id, round_idx=round_id, role="teacher", n_samples=30,
                        state={"score.weight": torch.ones(2)})
    valid.update({"base_checkpoint_hash": "base-r20-hash", "base_adapter_hash": "adapter-v0-hash"})
    coordinator.submit_update(client_id, valid)
    with pytest.raises(ValueError, match="Duplicate"):
        coordinator.submit_update(client_id, valid)


def test_corrupted_update_payload_is_rejected(tmp_path):
    coordinator, registered, round_id = _round(tmp_path, 2)
    client_id, _token = registered[0]
    damaged = pack_update(client_id=client_id, round_idx=round_id, role="teacher", n_samples=30,
                          state={"score.weight": torch.ones(2)})
    damaged.update({"base_checkpoint_hash": "base-r20-hash", "base_adapter_hash": "adapter-v0-hash"})
    damaged["payload_b64"] = "YWJj"
    with pytest.raises(ValueError, match="integrity"):
        coordinator.submit_update(client_id, damaged)


def test_fedavg_respects_unequal_client_dataset_sizes():
    aggregated = fedavg_state_dicts([
        (10, {"weight": torch.tensor([0.0, 2.0])}),
        (30, {"weight": torch.tensor([4.0, 6.0])}),
    ])
    assert torch.allclose(aggregated["weight"], torch.tensor([3.0, 5.0]))


def test_round_timeout_keeps_updates_only_when_quorum_was_met(tmp_path):
    coordinator, registered, _ = _round(tmp_path, 3, quorum=2)
    state = coordinator.state()
    state["round"]["deadline"] = 0
    coordinator._write(coordinator.state_path, state)
    assert coordinator.round_status()["round"]["status"] == "timed_out"
    assert coordinator.round_status()["round"]["quorum_reached"] is False


def test_disconnected_clients_remain_registered_but_not_connected_or_eligible(tmp_path):
    coordinator, _registered, _round_id = _round(tmp_path, 5, quorum=3)
    clients = coordinator.clients()
    for client in clients.values():
        client["last_seen"] = 0
    coordinator._write(coordinator.clients_path, clients)
    status = coordinator.round_status()
    assert status["registered_clients"] == 5
    assert status["connected_clients"] == 0
    assert status["eligible_clients"] == 0


def test_global_model_distribution_contains_adapter_and_schema_only(tmp_path):
    coordinator, _registered, _round_id = _round(tmp_path, 2)
    adapter = Path(coordinator.state()["current_adapter_dir"])
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"synthetic adapter weights")
    (adapter / "federated_metadata.json").write_text("{}", encoding="utf-8")
    (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
    with zipfile.ZipFile(io.BytesIO(coordinator.adapter_archive())) as package:
        names = set(package.namelist())
    assert "adapter_model.safetensors" in names
    assert "trainable_state_schema.json" in names
    assert "tokenizer.json" not in names


def test_global_candidate_approval_versions_and_rollback(tmp_path):
    coordinator, _registered, _round_id = _round(tmp_path, 2)
    candidate = tmp_path / "models" / "candidate_v0001"
    candidate.mkdir()
    (candidate / "adapter_config.json").write_text("{}", encoding="utf-8")
    (candidate / "adapter_model.safetensors").write_bytes(b"synthetic adapter")
    merged = tmp_path / "models" / "candidate_v0001_merged"
    merged.mkdir()
    (merged / "model.safetensors").write_bytes(b"synthetic merged model")
    (merged / "config.json").write_text("{}", encoding="utf-8")
    current = coordinator.state()
    current["round"].update({"status": "awaiting_approval", "candidate": str(candidate),
                             "candidate_merged": str(merged), "candidate_adapter_hash": coordinator.adapter_hash(candidate), "evaluation": {
                                 "passed": True, "candidate_merged_sha256": checkpoint_directory_hash(merged)}})
    coordinator._write(coordinator.state_path, current)

    approved = coordinator.approve_candidate()
    assert approved["model_version"] == 1
    assert Path(approved["checkpoint"]).is_dir()
    rolled_back = coordinator.rollback()
    assert rolled_back["model_version"] == 0
    assert coordinator.state()["current_merged_dir"].endswith("round20")


def test_candidate_must_stay_within_regression_limits_of_both_baselines():
    limits = {"accuracy": 0.02, "macro_f1": 0.03, "qwk": 0.03}
    baseline = {"accuracy": 0.9, "macro_f1": 0.85, "qwk": 0.8}
    assert passes_regression({"accuracy": 0.88, "macro_f1": 0.82, "qwk": 0.77}, [baseline], limits)
    assert not passes_regression({"accuracy": 0.87, "macro_f1": 0.82, "qwk": 0.77}, [baseline], limits)
    worse_previous = {"accuracy": 0.94, "macro_f1": 0.9, "qwk": 0.85}
    assert not passes_regression({"accuracy": 0.91, "macro_f1": 0.9, "qwk": 0.85},
                                 [baseline, worse_previous], limits)

