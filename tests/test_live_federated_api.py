from __future__ import annotations

import base64

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import live_federated
from training.federated.live_coordinator import LiveCoordinator

app = FastAPI()
app.include_router(live_federated.router)


class _FakeCoordinator:
    def __init__(self):
        self.received = []

    def authenticate(self, token):
        return {"client_id": "client-test"} if token == "client-token" else None

    def round_for_client(self, client_id, *, examples, bloom_levels):
        self.received.append((client_id, examples, bloom_levels))
        return {"round_id": 4, "base_checkpoint_hash": "base-hash", "base_adapter_hash": "adapter-hash"}

    def adapter_archive(self):
        return b"adapter-zip-bytes"

    def state(self):
        return {"model_version": 2}


def test_client_round_accepts_query_and_legacy_json_body(monkeypatch):
    fake = _FakeCoordinator()
    monkeypatch.setattr(live_federated, "coordinator", fake)
    monkeypatch.setattr(live_federated, "_ensure_initialized", lambda: {})
    headers = {"Authorization": "Bearer client-token"}

    with TestClient(app) as client:
        query = client.get("/federated/v1/client/round?examples=37&bloom_levels=4", headers=headers)
        legacy = client.request("GET", "/federated/v1/client/round", headers=headers,
                                json={"examples": 38, "bloom_levels": 3})

    assert query.status_code == 200
    assert legacy.status_code == 200
    assert query.json()["adapter_archive_b64"] == base64.b64encode(b"adapter-zip-bytes").decode("ascii")
    assert fake.received == [("client-test", 37, 4), ("client-test", 38, 3)]


def test_teacher_rejection_is_distinct_from_regression_rejection(tmp_path, monkeypatch):
    coordinator = LiveCoordinator(tmp_path / "teacher-reject", min_clients=2)
    state = coordinator.state()
    state["round"] = {"round_id": 8, "status": "awaiting_approval", "evaluation": {"passed": True}}
    coordinator._write(coordinator.state_path, state)
    monkeypatch.setattr(live_federated, "coordinator", coordinator)

    with TestClient(app) as client:
        response = client.post("/federated/v1/round/reject", headers={"Authorization": "Bearer demo-teacher"},
                               json={"reason": "Teacher review declined promotion."})

    assert response.status_code == 200
    assert response.json()["rejected"] is True
    assert coordinator.state()["round"]["status"] == "teacher_rejected"
    assert coordinator.state()["model_version"] == 0


def test_teacher_cannot_override_regression_rejection(tmp_path):
    coordinator = LiveCoordinator(tmp_path / "regression-reject", min_clients=2)
    state = coordinator.state()
    state["round"] = {"round_id": 9, "status": "rejected", "evaluation": {"passed": False}}
    coordinator._write(coordinator.state_path, state)

    try:
        coordinator.reject_candidate("separate teacher rejection test")
    except ValueError as exc:
        assert "awaiting teacher approval" in str(exc)
    else:
        raise AssertionError("A regression-rejected candidate must not enter teacher rejection flow.")


def test_aggregate_endpoint_selects_on_validation_split(monkeypatch):
    class _AggregateCoordinator:
        def aggregate_round(self, *, test_csv, thresholds):
            return {"evaluation_path": str(test_csv), "thresholds": thresholds}

    monkeypatch.setattr(live_federated, "coordinator", _AggregateCoordinator())
    with TestClient(app) as client:
        response = client.post("/federated/v1/round/aggregate",
                               headers={"Authorization": "Bearer demo-teacher"})
    assert response.status_code == 200
    assert response.json()["evaluation_path"].endswith("figshare_bloom_v1_val.csv")
