"""Background local client for authenticated live federated Bloom rounds."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

from .config import ROOT, settings
from .service import service

_lock = threading.RLock()
_state: dict[str, Any] = {"state": "idle", "message": ""}


def _base_checkpoint() -> Path:
    return (ROOT / "models" / "qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged").resolve()


def _dir_hash(path: Path, *, exclude: tuple[str, ...] = ()) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in Path(path).iterdir() if p.is_file() and p.name not in exclude):
        digest.update(item.name.encode())
        file_digest = hashlib.sha256()
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                file_digest.update(block)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def _adapter_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in Path(path).iterdir() if p.is_file() and
                       (p.name.startswith("adapter_") or p.name in {"federated_metadata.json", "trainable_state_schema.json"})):
        digest.update(item.name.encode())
        digest.update(hashlib.sha256(item.read_bytes()).digest())
    return digest.hexdigest()


def _request(url: str, token: str, *, payload: dict | None = None, timeout: int = 60) -> dict:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=body, method="POST" if payload is not None else "GET",
                                     headers={"Authorization": f"Bearer {token}",
                                              "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            message = json.loads(exc.read().decode("utf-8")).get("detail", str(exc))
        except (ValueError, OSError):
            message = str(exc)
        raise RuntimeError(str(message)) from exc


def _validate_server_url(value: str) -> str:
    parsed = urllib.parse.urlparse(value.strip())
    local_http = parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    if parsed.scheme != "https" and not local_http:
        raise ValueError("Use an HTTPS coordinator URL for remote federated communication.")
    if not parsed.netloc:
        raise ValueError("Enter a valid coordinator URL.")
    return value.strip().rstrip("/")


def configure_client(server_url: str, client_id: str, token: str) -> dict[str, str]:
    url = _validate_server_url(server_url)
    if not client_id or not token:
        raise ValueError("Coordinator registration did not return a client identity and token.")
    path = settings.fl_label_store.parent / "federated_client.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"coordinator_url": url, "client_id": client_id,
                                     "client_token": token, "saved_at": int(time.time())}, indent=2), encoding="utf-8")
    try:
        os.chmod(temporary, 0o600)
    except OSError:
        pass
    os.replace(temporary, path)
    return {"coordinator_url": url, "client_id": client_id}


def _credentials(server_url: str | None, client_id: str | None, token: str | None) -> tuple[str, str, str]:
    stored = {}
    path = settings.fl_label_store.parent / "federated_client.json"
    try:
        stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        stored = {}
    return (
        _validate_server_url(server_url or stored.get("coordinator_url", "")),
        client_id or stored.get("client_id", ""),
        token or stored.get("client_token", ""),
    )


def remote_status() -> dict[str, Any]:
    url, client_id, token = _credentials(None, None, None)
    if not client_id or not token:
        raise ValueError("Register this installation with a coordinator first.")
    return _request(f"{url}/federated/v1/client/status", token, timeout=30)


def status() -> dict[str, Any]:
    with _lock:
        if _state.get("state") == "idle":
            manifest = settings.fl_label_store.parent / "pending_federated_update.json"
            try:
                recovered = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
                if recovered and Path(recovered.get("pending_update", "")).is_file():
                    _state.update(recovered | {"state": "update_ready", "message": "A locally saved update is waiting for submission."})
            except (OSError, json.JSONDecodeError):
                pass
        current = dict(_state)
    started = current.get("started_at")
    current["elapsed_seconds"] = max(0, int(time.time() - started)) if started else 0
    return current


def start_training(server_url: str, client_id: str, token: str) -> dict[str, Any]:
    global _state
    url, client_id, token = _credentials(server_url, client_id, token)
    if not client_id or not token:
        raise ValueError("Register this installation and enter its client token first.")
    with _lock:
        if _state.get("state") in {"running", "submitting", "update_ready"}:
            return status()
        _state = {"state": "running", "started_at": time.time(), "message": "Checking local confirmed labels…",
                  "client_id": client_id, "round_id": None, "error": None, "result": None}
        threading.Thread(target=_run_training, args=(url, client_id, token),
                         name="eduguard-live-federated-client", daemon=True).start()
        return status()


def _set(**updates: Any) -> None:
    with _lock:
        _state.update(updates)


def _run_training(url: str, client_id: str, token: str) -> None:
    work: Path | None = None
    try:
        rows = service.label_store().rows()
        levels = len({row["bloom_level"] for row in rows})
        if len(rows) < 30 or levels < 2:
            raise ValueError(f"Federated training needs 30 unique confirmed questions across two Bloom levels; found {len(rows)} questions across {levels} levels.")
        base_model = _base_checkpoint()
        if not base_model.is_dir():
            raise ValueError(f"The approved Round-20 Bloom checkpoint is missing: {base_model}")
        base_hash = _dir_hash(base_model)
        query = urllib.parse.urlencode({"examples": len(rows), "bloom_levels": levels})
        round_payload = _request(f"{url}/federated/v1/client/round?{query}", token, timeout=180)
        if round_payload.get("base_checkpoint_hash") != base_hash:
            raise ValueError("This installation's Round-20 checkpoint does not match the coordinator. No training was started.")
        round_id = int(round_payload["round_id"])
        _set(round_id=round_id, message=f"Training locally for round {round_id}; questions and labels remain on this computer…")
        work = settings.fl_label_store.parent / "rounds" / f"live_round_{round_id:04d}_{uuid.uuid4().hex[:8]}"
        work.mkdir(parents=True, exist_ok=False)
        archive_bytes = base64.b64decode(round_payload["adapter_archive_b64"], validate=True)
        zip_path = work / "global_adapter.zip"
        zip_path.write_bytes(archive_bytes)
        adapter = work / "global_adapter"
        adapter.mkdir()
        with zipfile.ZipFile(zip_path) as package:
            for entry in package.infolist():
                target = (adapter / entry.filename).resolve()
                if not target.is_relative_to(adapter.resolve()) or not entry.filename or entry.is_dir():
                    raise ValueError("Coordinator adapter archive contains an unsafe path.")
                with package.open(entry) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
        expected_hash = round_payload["base_adapter_hash"]
        if _adapter_hash(adapter) != expected_hash:
            raise ValueError("The downloaded global adapter failed its hash check.")
        _set(message=f"Local CPU FedProx training is running for round {round_id}; questions and labels stay on this computer…",
             step=0, total=0)
        import pandas as pd
        from training.federated.client import train_local_adapter
        from training.federated.communication import attach_client_communication_metadata
        from training.federated.config import FederatedLoraConfig, TEACHER_ROLE
        from training.federated.transport import pack_update, save_bundle

        frame = pd.DataFrame([{"question": r["question"], "bloom_level": r["bloom_level"]} for r in rows])
        config = FederatedLoraConfig(base_model=str(base_model), algorithm="fedprox", prox_mu=0.01,
                                     local_epochs=2.0, batch_size=2, grad_accum=4,
                                     finetune_learning_rate=5e-5, class_weight_source="local",
                                     use_class_weights=True, seed=42)

        def progress(step: int, total: int, message: str) -> None:
            _set(step=step, total=total, message=f"{message}: step {step} of {total}")

        local_state, sample_count, stats = train_local_adapter(
            frame, config, adapter, force_cpu=True, progress_callback=progress
        )
        bundle = pack_update(client_id=client_id, round_idx=round_id, role=TEACHER_ROLE,
                             n_samples=sample_count, state=local_state)
        bundle = attach_client_communication_metadata(bundle, local_state)
        bundle.update({"base_checkpoint_hash": base_hash, "base_adapter_hash": expected_hash,
                       "prox_mu": float(stats["prox_mu"]), "algorithm": "fedprox",
                       "update_sha256": bundle["sha256_plaintext"]})
        bundle_path = work / "update.json"
        save_bundle(bundle_path, bundle)
        _set(state="update_ready", finished_at=time.time(), message="Local training finished. Review the update details, then submit it to the coordinator.",
             pending_update=str(bundle_path), pending_server=url, pending_client_id=client_id,
             result={"round_id": round_id, "examples": len(rows), "update_sha256": bundle["sha256_plaintext"],
                     "update_bytes": bundle["serialized_update_bytes"]})
        manifest = settings.fl_label_store.parent / "pending_federated_update.json"
        manifest.write_text(json.dumps({"pending_update": str(bundle_path), "pending_server": url,
             "pending_client_id": client_id, "result": _state["result"]}, indent=2), encoding="utf-8")
    except Exception as exc:
        _set(state="failed", finished_at=time.time(), message="Federated training or synchronization failed.", error=str(exc))


def submit_pending(server_url: str | None = None, client_id: str | None = None,
                   token: str | None = None) -> dict[str, Any]:
    global _state
    url, resolved_id, resolved_token = _credentials(server_url, client_id, token)
    with _lock:
        bundle_path = Path(_state.get("pending_update") or "")
        if _state.get("state") != "update_ready" or not bundle_path.is_file():
            raise ValueError("There is no locally trained model update waiting to submit.")
        expected_id = _state.get("pending_client_id")
        if expected_id != resolved_id:
            raise ValueError("Pending update belongs to a different registered client.")
        _state["state"] = "submitting"
        _state["message"] = "Uploading only the verified LoRA model update over HTTPS…"
    try:
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        response = _request(f"{url}/federated/v1/client/update", resolved_token,
                            payload={"bundle": bundle}, timeout=300)
        _set(state="complete", finished_at=time.time(), message="Update accepted by the coordinator.",
             result={**(_state.get("result") or {}), "submission": response})
        (settings.fl_label_store.parent / "pending_federated_update.json").unlink(missing_ok=True)
    except Exception:
        with _lock:
            _state["state"] = "update_ready"
            _state["message"] = "Submission failed; this update remains available to retry."
        raise
    return status()


def synchronize(server_url: str, client_id: str, token: str) -> dict[str, Any]:
    """Download an approved adapter, merge it into the local Round-20 model, then activate it."""
    import zipfile
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch

    url, client_id, token = _credentials(server_url, client_id, token)
    if not client_id or not token:
        raise ValueError("Register this installation and enter its client token first.")
    import urllib.request
    payload = _request(f"{url}/federated/v1/client/sync", token, timeout=180)
    base_model = _base_checkpoint()
    if _dir_hash(base_model) != payload.get("base_checkpoint_hash"):
        raise ValueError("This installation's Round-20 checkpoint does not match the coordinator.")
    root = settings.fl_label_store.parent / "models"
    version = int(payload["model_version"])
    output = root / f"federated_global_v{version:04d}"
    if output.exists():
        if (output / "federated_version.json").is_file():
            meta = json.loads((output / "federated_version.json").read_text(encoding="utf-8"))
            intact = _dir_hash(output, exclude=("federated_version.json",)) == meta.get("merged_checkpoint_sha256")
            if meta.get("adapter_hash") == payload["adapter_hash"] and intact:
                return {"model_version": version, "model_dir": str(output), "already_current": True}
            if meta.get("adapter_hash") == payload["adapter_hash"] and not intact:
                raise ValueError("The previously synchronized local checkpoint failed its integrity check.")
        raise ValueError("A different local checkpoint already uses this version number; refusing to overwrite it.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    temp.mkdir()
    try:
        archive_bytes = base64.b64decode(payload["adapter_archive_b64"], validate=True)
        with zipfile.ZipFile(__import__("io").BytesIO(archive_bytes)) as package:
            adapter = temp / "adapter"
            adapter.mkdir()
            for entry in package.infolist():
                target = (adapter / entry.filename).resolve()
                if not target.is_relative_to(adapter.resolve()) or not entry.filename or entry.is_dir():
                    raise ValueError("Coordinator adapter archive contains an unsafe path.")
                with package.open(entry) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
        if _adapter_hash(temp / "adapter") != payload["adapter_hash"]:
            raise ValueError("Downloaded global adapter failed its integrity check.")
        tokenizer = AutoTokenizer.from_pretrained(str(base_model), local_files_only=True, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(base_model), local_files_only=True,
                                                                    trust_remote_code=True, torch_dtype=torch.float32)
        merged = PeftModel.from_pretrained(model, str(temp / "adapter"), is_trainable=False).merge_and_unload()
        merged.save_pretrained(temp, safe_serialization=True)
        tokenizer.save_pretrained(temp)
        if not (temp / "config.json").is_file() or not (temp / "model.safetensors").is_file():
            raise ValueError("The synchronized merged Bloom checkpoint is incomplete.")
        merged_hash = _dir_hash(temp)
        (temp / "federated_version.json").write_text(json.dumps({"model_version": version,
             "adapter_hash": payload["adapter_hash"], "base_checkpoint_hash": payload["base_checkpoint_hash"],
             "merged_checkpoint_sha256": merged_hash, "synchronized_at": int(time.time())}, indent=2), encoding="utf-8")
        shutil.rmtree(temp / "adapter")
        os.replace(temp, output)
        active = settings.fl_label_store.parent / "active_bloom_model.json"
        active.parent.mkdir(parents=True, exist_ok=True)
        temporary = active.with_suffix(".tmp")
        temporary.write_text(json.dumps({"model_dir": str(output), "updated_at": int(time.time()),
                                         "source": "approved_federated_global", "model_version": version}, indent=2), encoding="utf-8")
        os.replace(temporary, active)
        service._bloom = None
        return {"model_version": version, "model_dir": str(output), "activated": True}
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
