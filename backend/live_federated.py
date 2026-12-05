"""HTTP endpoints for the optional live Federated Bloom capability.

The existing local Apply Training routes are intentionally left independent.
Deploy the coordinating backend behind an HTTPS reverse proxy before allowing
remote clients to connect.
"""
from __future__ import annotations

import hmac
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field

from .auth import require_teacher
from .config import ROOT, settings
from training.federated.live_coordinator import LiveCoordinator

router = APIRouter(prefix="/federated/v1", tags=["federated-learning"])
coordinator = LiveCoordinator(settings.fl_server_dir, min_clients=settings.fl_min_clients,
                              timeout_seconds=settings.fl_round_timeout_seconds)


class RegisterRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)
    invitation_key: str = Field(min_length=12, max_length=256)


class StartRoundRequest(BaseModel):
    min_clients: int | None = Field(default=None, ge=2, le=1000)
    timeout_seconds: int | None = Field(default=None, ge=60, le=604800)


class ClientUpdateRequest(BaseModel):
    bundle: dict[str, Any]


class ClientTrainingRequest(BaseModel):
    coordinator_url: str | None = Field(default=None, min_length=8, max_length=500)
    client_id: str | None = Field(default=None, min_length=3, max_length=100)
    client_token: str | None = Field(default=None, min_length=20, max_length=256)


class ClientEligibility(BaseModel):
    examples: int = Field(ge=0)
    bloom_levels: int = Field(ge=0, le=6)


class RejectCandidateRequest(BaseModel):
    reason: str = Field(default="Teacher declined promotion after review.", max_length=500)


def _client(authorization: str | None) -> dict[str, Any]:
    token = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    record = coordinator.authenticate(token)
    if not record:
        raise HTTPException(401, "A valid federated client token is required.")
    return record


def _ensure_initialized() -> dict[str, Any]:
    base_model = ROOT / "models" / "qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged"
    try:
        return coordinator.initialize_model(base_model)
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(503, f"Could not initialize the approved Round-20 Bloom checkpoint: {exc}") from exc


@router.get("/status")
def status(_session: dict = Depends(require_teacher)):
    state = coordinator.state()
    result = coordinator.round_status()
    result["initialized"] = bool(state.get("base_checkpoint_hash"))
    result["server_enabled"] = bool(settings.fl_registration_key)
    result["privacy_note"] = "Questions and labels stay on client computers. Model updates may still reveal information; federated learning alone does not guarantee privacy."
    return result


@router.post("/register")
def register(body: RegisterRequest):
    expected = settings.fl_registration_key
    if not expected:
        raise HTTPException(503, "Federated registration is disabled until FL_REGISTRATION_KEY is set on the coordinator.")
    if not hmac.compare_digest(body.invitation_key, expected):
        raise HTTPException(401, "Invitation key is incorrect.")
    client_id, token = coordinator.register(body.display_name)
    return {"client_id": client_id, "client_token": token,
            "message": "Save this token securely; it is shown only once."}


@router.delete("/clients/{client_id}")
def revoke_client(client_id: str, _session: dict = Depends(require_teacher)):
    try:
        coordinator.revoke(client_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"revoked": True, "client_id": client_id}


@router.post("/round/start")
def start_round(body: StartRoundRequest, _session: dict = Depends(require_teacher)):
    _ensure_initialized()
    minimum = int(body.min_clients or settings.fl_min_clients)
    timeout = int(body.timeout_seconds or settings.fl_round_timeout_seconds)
    count = coordinator.round_status()["registered_clients"]
    if count < minimum:
        raise HTTPException(422, f"At least {minimum} clients must register before opening a round; {count} are registered.")
    state = coordinator.state()
    participants = [c["client_id"] for c in coordinator.clients().values() if not c.get("revoked")]
    round_state = coordinator.start_round(
        global_adapter_dir=state["current_adapter_dir"], global_adapter_hash=state["current_adapter_hash"],
        base_checkpoint_hash=state["base_checkpoint_hash"], min_clients=minimum,
        timeout_seconds=timeout,
    )
    # Snapshot the participant set for this round; later registrations wait for the next round.
    all_state = coordinator.state()
    all_state["round"]["participants"] = participants
    coordinator._write(coordinator.state_path, all_state)
    return round_state | {"participants": participants}


@router.post("/round/aggregate")
def aggregate(_session: dict = Depends(require_teacher)):
    validation_csv = ROOT / "data" / "figshare_bloom_v1_val.csv"
    if not validation_csv.is_file():
        raise HTTPException(503, "The Bloom validation set is not available on this coordinator.")
    limits = {"accuracy": settings.fl_accuracy_max_regression,
              "macro_f1": settings.fl_macro_f1_max_regression, "qwk": settings.fl_qwk_max_regression}
    try:
        # Candidate selection must use validation data; the 350-row test split is
        # reserved for final reporting after promotion decisions are complete.
        return coordinator.aggregate_round(test_csv=validation_csv, thresholds=limits)
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/round/approve")
def approve(_session: dict = Depends(require_teacher)):
    try:
        result = coordinator.approve_candidate()
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    # Point this coordinator installation at the approved merged global version.
    active_record = settings.fl_label_store.parent / "active_bloom_model.json"
    active_record.parent.mkdir(parents=True, exist_ok=True)
    temporary = active_record.with_suffix(".tmp")
    temporary.write_text(json.dumps({"model_dir": result["checkpoint"], "updated_at": int(time.time()),
                                    "source": "approved_federated_global", "model_version": result["model_version"]}, indent=2), encoding="utf-8")
    os.replace(temporary, active_record)
    from .service import service
    service._bloom = None
    return result


@router.post("/round/reject")
def reject(body: RejectCandidateRequest = Body(default=RejectCandidateRequest()),
           _session: dict = Depends(require_teacher)):
    """Record an explicit teacher rejection of an evaluated, passing candidate."""
    try:
        return coordinator.reject_candidate(body.reason)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/round/rollback")
def rollback(_session: dict = Depends(require_teacher)):
    try:
        result = coordinator.rollback()
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    active = coordinator.state().get("current_merged_dir")
    if active:
        active_record = settings.fl_label_store.parent / "active_bloom_model.json"
        active_record.parent.mkdir(parents=True, exist_ok=True)
        temporary = active_record.with_suffix(".tmp")
        temporary.write_text(json.dumps({"model_dir": active, "updated_at": int(time.time()),
                                         "source": "federated_global_rollback"}, indent=2), encoding="utf-8")
        os.replace(temporary, active_record)
        from .service import service
        service._bloom = None
    return result


@router.get("/client/round")
def client_round(
    eligibility: ClientEligibility | None = Body(default=None),
    examples: int | None = Query(default=None, ge=0),
    bloom_levels: int | None = Query(default=None, ge=0, le=6),
    authorization: str | None = Header(default=None),
):
    identity = _client(authorization)
    _ensure_initialized()
    # New/live clients send query parameters. Continue accepting the legacy JSON
    # body so deployments using either request shape remain compatible.
    example_count = examples if examples is not None else (eligibility.examples if eligibility else None)
    level_count = bloom_levels if bloom_levels is not None else (eligibility.bloom_levels if eligibility else None)
    if example_count is None or level_count is None:
        raise HTTPException(422, "Provide examples and bloom_levels as query parameters or in the request body.")
    try:
        details = coordinator.round_for_client(identity["client_id"], examples=example_count,
                                               bloom_levels=level_count)
        import base64
        archive = coordinator.adapter_archive()
        return details | {"adapter_archive_b64": base64.b64encode(archive).decode("ascii"),
                          "model_version": coordinator.state()["model_version"]}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/client/sync")
def client_sync(authorization: str | None = Header(default=None)):
    _client(authorization)
    state = _ensure_initialized()
    import base64
    archive = coordinator.adapter_archive()
    return {"model_version": state["model_version"], "base_checkpoint_hash": state["base_checkpoint_hash"],
            "adapter_hash": state["current_adapter_hash"], "adapter_archive_b64": base64.b64encode(archive).decode("ascii")}


@router.get("/client/status")
def client_status(authorization: str | None = Header(default=None)):
    _client(authorization)
    return coordinator.round_status()


@router.post("/client/train")
def client_train(body: ClientTrainingRequest, _session: dict = Depends(require_teacher)):
    from .live_federated_client import start_training
    try:
        return start_training(body.coordinator_url, body.client_id, body.client_token)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/client/config")
def configure_local_client(body: ClientTrainingRequest, _session: dict = Depends(require_teacher)):
    from .live_federated_client import configure_client
    try:
        if not (body.coordinator_url and body.client_id and body.client_token):
            raise ValueError("Coordinator URL, client ID, and client token are required.")
        return configure_client(body.coordinator_url, body.client_id, body.client_token)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/client/training")
def client_training_status(_session: dict = Depends(require_teacher)):
    from .live_federated_client import status
    return status()


@router.post("/client/submit")
def submit_client_update(body: ClientTrainingRequest, _session: dict = Depends(require_teacher)):
    from .live_federated_client import submit_pending
    try:
        return submit_pending(body.coordinator_url, body.client_id, body.client_token)
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/client/remote-status")
def client_remote_status(_session: dict = Depends(require_teacher)):
    from .live_federated_client import remote_status
    try:
        return remote_status()
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/client/sync")
def sync_client(body: ClientTrainingRequest, _session: dict = Depends(require_teacher)):
    from .live_federated_client import synchronize
    try:
        return synchronize(body.coordinator_url, body.client_id, body.client_token)
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/client/update")
def client_update(body: ClientUpdateRequest, authorization: str | None = Header(default=None)):
    identity = _client(authorization)
    try:
        return coordinator.submit_update(identity["client_id"], body.bundle)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc

