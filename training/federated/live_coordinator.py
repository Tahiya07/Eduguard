"""Persistent coordinator state for live EduGuard Bloom federated rounds.

This module deliberately contains no model or web-framework imports so the
round protocol can be tested with small synthetic updates.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
import uuid
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def passes_regression(candidate: dict[str, float], baselines: list[dict[str, float]],
                      maximum_drop: dict[str, float]) -> bool:
    """Require every monitored score to stay within limits of every approved baseline."""
    return bool(baselines) and all(
        metric in candidate and metric in baseline
        and float(candidate[metric]) + float(limit) >= float(baseline[metric])
        for metric, limit in maximum_drop.items()
        for baseline in baselines
    )


def checkpoint_directory_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in Path(path).iterdir() if p.is_file()):
        digest.update(item.name.encode())
        digest.update(bytes.fromhex(sha256_file(item)))
    return digest.hexdigest()


class LiveCoordinator:
    """Filesystem-backed registration, round, and update state machine."""

    def __init__(self, root: Path, *, min_clients: int = 2, timeout_seconds: int = 86400):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.clients_path = self.root / "clients.json"
        self.rounds_path = self.root / "rounds"
        self.rounds_path.mkdir(exist_ok=True)
        self.state_path = self.root / "coordinator.json"
        self.min_clients = max(2, int(min_clients))
        self.timeout_seconds = max(60, int(timeout_seconds))
        self._lock = threading.RLock()

    def _read(self, path: Path, default: Any) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default
        except (OSError, json.JSONDecodeError):
            return default

    def _write(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(temporary, path)

    def state(self) -> dict[str, Any]:
        return self._read(self.state_path, {
            "format": "eduguard_live_federation_v1", "model_version": 0,
            "base_model_dir": None, "base_checkpoint_hash": None,
            "current_adapter_dir": None, "current_adapter_hash": None, "current_merged_dir": None,
            "current_merged_hash": None,
            "round": None, "history": [], "previous_versions": [],
        })

    def initialize_model(self, base_model_dir: Path) -> dict[str, Any]:
        """Create the shared round-zero adapter over the shipped Round-20 model once."""
        import torch
        from peft import get_peft_model
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from training.federated.aggregation import extract_trainable_state
        from training.federated.config import FederatedLoraConfig, make_peft_lora_config
        from training.federated.server import _save_global_adapter

        base_model_dir = Path(base_model_dir).resolve()
        weights = base_model_dir / "model.safetensors"
        if not weights.is_file() or not (base_model_dir / "config.json").is_file():
            raise ValueError(f"Round-20 Bloom checkpoint is missing or incomplete: {base_model_dir}")
        # Hash all model files in stable order, including the config that fixes label order/architecture.
        base_hash = checkpoint_directory_hash(base_model_dir)
        with self._lock:
            current = self.state()
            if current.get("base_checkpoint_hash"):
                if current["base_checkpoint_hash"] != base_hash:
                    raise ValueError("This coordinator is already tied to a different Round-20 base checkpoint.")
                return current
            config = FederatedLoraConfig(base_model=str(base_model_dir), algorithm="fedprox", prox_mu=0.01)
            tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            torch.manual_seed(config.seed)
            base = AutoModelForSequenceClassification.from_pretrained(
                str(base_model_dir), local_files_only=True, trust_remote_code=True, torch_dtype=torch.float32
            )
            base.config.pad_token_id = tokenizer.pad_token_id
            model = get_peft_model(base, make_peft_lora_config(config))
            initial_state = extract_trainable_state(model)
            version_dir = self.root / "models" / "global_v0000"
            _save_global_adapter(config, initial_state, version_dir)
            self.write_schema(version_dir, initial_state)
            tokenizer.save_pretrained(version_dir)
            adapter_hash = self.adapter_hash(version_dir)
            current.update({"base_model_dir": str(base_model_dir), "base_checkpoint_hash": base_hash,
                            "current_adapter_dir": str(version_dir), "current_adapter_hash": adapter_hash,
                            "current_merged_dir": str(base_model_dir),
                            "current_merged_hash": base_hash,
                            "model_version": 0, "initialized_at": int(time.time())})
            self._write(self.state_path, current)
            return current

    @staticmethod
    def adapter_hash(adapter_dir: Path) -> str:
        digest = hashlib.sha256()
        for item in sorted(p for p in Path(adapter_dir).iterdir() if p.is_file()):
            if item.name.startswith("adapter_") or item.name in {"federated_metadata.json", "trainable_state_schema.json"}:
                digest.update(item.name.encode())
                digest.update(bytes.fromhex(sha256_file(item)))
        return digest.hexdigest()

    @staticmethod
    def write_schema(adapter_dir: Path, state: dict[str, Any]) -> None:
        schema = {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(state.items())}
        (Path(adapter_dir) / "trainable_state_schema.json").write_text(json.dumps(schema, sort_keys=True, indent=2), encoding="utf-8")

    def adapter_archive(self) -> bytes:
        import io
        import zipfile

        current = self.state()
        adapter_dir = Path(current.get("current_adapter_dir") or "")
        if not adapter_dir.is_dir():
            raise ValueError("No approved global adapter is available yet.")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for item in adapter_dir.iterdir():
                if item.is_file() and (item.name.startswith("adapter_") or item.name in {"federated_metadata.json", "trainable_state_schema.json"}):
                    archive.write(item, item.name)
        return buf.getvalue()

    def aggregate_round(self, *, test_csv: Path, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
        """Build a versioned candidate and evaluate it on the caller-supplied selection split.

        The legacy ``test_csv`` parameter name is retained for call compatibility. Production
        candidate selection must pass the validation split; the final test split stays reserved.
        """
        import pandas as pd
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score

        from training.federated.config import FederatedLoraConfig
        from training.federated.server import aggregate_bundles, _save_global_adapter

        with self._lock:
            current = self.state()
            rs = current.get("round") or {}
            updates = list(rs.get("updates", []))
            if len(updates) < int(rs.get("min_clients", self.min_clients)):
                raise ValueError("Round quorum was not reached; candidate aggregation is blocked.")
            if rs.get("status") not in {"collecting", "ready", "timed_out"}:
                raise ValueError("This round is not available for aggregation.")
            if len({u["client_id"] for u in updates}) != len(updates):
                raise ValueError("Duplicate client updates are present; refusing aggregation.")
            rs["status"] = "aggregating"
            rs["aggregation_started_at"] = int(time.time())
            self._write(self.state_path, current)

        # Live aggregation follows sample-weighted FedAvg over client states exactly;
        # the research simulator's optional norm clipping is disabled for this protocol.
        config = FederatedLoraConfig(base_model=str(current["base_model_dir"]), algorithm="fedprox",
                                     prox_mu=0.01, clip_norm=0.0)
        round_dir = self.rounds_path / f"round_{int(rs['round_id']):04d}"
        bundles = [round_dir / "updates" / update["file"] for update in updates]
        try:
            new_state, comm = aggregate_bundles(bundles, config, Path(rs["base_adapter_dir"]))
            candidate_version = int(current["model_version"]) + 1
            candidate_dir = self.root / "models" / f"candidate_v{candidate_version:04d}"
            _save_global_adapter(config, new_state, candidate_dir)
            self.write_schema(candidate_dir, new_state)
            tokenizer = AutoTokenizer.from_pretrained(config.base_model, local_files_only=True, trust_remote_code=True)
            tokenizer.save_pretrained(candidate_dir)
            merged_dir = self.root / "models" / f"candidate_v{candidate_version:04d}_merged"
            base_model = AutoModelForSequenceClassification.from_pretrained(
                config.base_model, local_files_only=True, trust_remote_code=True, torch_dtype=torch.float32
            )
            merged = PeftModel.from_pretrained(base_model, str(candidate_dir), is_trainable=False).merge_and_unload()
            merged.save_pretrained(merged_dir, safe_serialization=True)
            tokenizer.save_pretrained(merged_dir)

            frame = pd.read_csv(test_csv).dropna(subset=["question", "bloom_level"])
            from predict_bloom import QwenBloomPredictor
            labels = [str(v) for v in frame["bloom_level"]]
            pred = QwenBloomPredictor(model_dir=str(merged_dir), model_size="0.5b")
            predictions = [pred.predict(str(q))["prediction"] for q in frame["question"]]
            levels = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
            metrics = {
                "n": len(labels), "accuracy": float(accuracy_score(labels, predictions)),
                "macro_f1": float(f1_score(labels, predictions, labels=levels, average="macro", zero_division=0)),
                "qwk": float(cohen_kappa_score(labels, predictions, labels=levels, weights="quadratic")),
                "per_class": classification_report(labels, predictions, labels=levels, output_dict=True, zero_division=0),
            }
            def measure(model_dir: str) -> dict[str, Any]:
                predictor = QwenBloomPredictor(model_dir=model_dir, model_size="0.5b")
                predictions = [predictor.predict(str(q))["prediction"] for q in frame["question"]]
                return {
                    "n": len(labels), "accuracy": float(accuracy_score(labels, predictions)),
                    "macro_f1": float(f1_score(labels, predictions, labels=levels, average="macro", zero_division=0)),
                    "qwk": float(cohen_kappa_score(labels, predictions, labels=levels, weights="quadratic")),
                    "per_class": classification_report(labels, predictions, labels=levels, output_dict=True, zero_division=0),
                }
            baseline = measure(str(current["current_merged_dir"]))
            original_baseline = baseline if str(current["current_merged_dir"]) == str(current["base_model_dir"]) else measure(str(current["base_model_dir"]))
            limits = {"accuracy": 0.02, "macro_f1": 0.03, "qwk": 0.03} | (thresholds or {})
            passed = passes_regression(metrics, [baseline, original_baseline], limits)
            report = {"round_id": rs["round_id"], "candidate_version": candidate_version,
                      "baseline_previous_approved": baseline, "baseline_round20": original_baseline,
                      "candidate": metrics, "max_regression": limits,
                      "candidate_merged_sha256": checkpoint_directory_hash(merged_dir),
                      "passed": passed, "evaluation_set": Path(test_csv).name, "evaluated_at": int(time.time()),
                      "catastrophic_forgetting_check": "fixed held-out test regression thresholds"}
            report_path = round_dir / "evaluation.json"
            self._write(report_path, report)
            with self._lock:
                current = self.state()
                current["round"]["status"] = "awaiting_approval" if passed else "rejected"
                current["round"]["candidate"] = str(candidate_dir)
                current["round"]["candidate_merged"] = str(merged_dir)
                current["round"]["candidate_adapter_hash"] = self.adapter_hash(candidate_dir)
                current["round"]["evaluation"] = report
                self._write(self.state_path, current)
            return report | {"communication": comm}
        except Exception:
            with self._lock:
                current = self.state()
                current["round"]["status"] = "ready"
                self._write(self.state_path, current)
            raise

    def reject_candidate(self, reason: str = "Teacher declined promotion after review.") -> dict[str, Any]:
        """Record a teacher's rejection of a passing candidate awaiting approval."""
        reason = " ".join(str(reason).split())[:500]
        with self._lock:
            current = self.state()
            rs = current.get("round") or {}
            if rs.get("status") != "awaiting_approval" or not (rs.get("evaluation") or {}).get("passed"):
                raise ValueError("Only a candidate that passed evaluation and is awaiting teacher approval can be rejected by a teacher.")
            rs["status"] = "teacher_rejected"
            rs["teacher_decision"] = "rejected"
            rs["teacher_rejection_reason"] = reason or "Teacher declined promotion after review."
            rs["teacher_rejected_at"] = int(time.time())
            current["round"] = rs
            self._write(self.state_path, current)
            return {"rejected": True, "round_id": rs["round_id"],
                    "model_version": int(current["model_version"]),
                    "reason": rs["teacher_rejection_reason"]}

    def approve_candidate(self) -> dict[str, Any]:
        with self._lock:
            current = self.state()
            rs = current.get("round") or {}
            if rs.get("status") != "awaiting_approval" or not (rs.get("evaluation") or {}).get("passed"):
                raise ValueError("Only a candidate that passed evaluation can be approved.")
            previous = {"model_version": current["model_version"], "adapter_dir": current["current_adapter_dir"],
                        "adapter_hash": current["current_adapter_hash"],
                        "merged_dir": current["current_merged_dir"],
                        "merged_hash": current.get("current_merged_hash")}
            version = int(current["model_version"]) + 1
            approved_dir = self.root / "models" / f"global_v{version:04d}"
            candidate_dir = Path(rs["candidate"])
            merged_candidate = Path(rs["candidate_merged"])
            expected_checkpoint_hash = (rs.get("evaluation") or {}).get("candidate_merged_sha256")
            if not rs.get("candidate_adapter_hash") or self.adapter_hash(candidate_dir) != rs["candidate_adapter_hash"]:
                raise ValueError("Candidate LoRA adapter failed its integrity check.")
            if (not (merged_candidate / "config.json").is_file()
                    or not (merged_candidate / "model.safetensors").is_file()
                    or not expected_checkpoint_hash
                    or checkpoint_directory_hash(merged_candidate) != expected_checkpoint_hash):
                raise ValueError("Candidate merged checkpoint is missing required weights or failed its integrity check.")
            if approved_dir.exists():
                raise ValueError("Approved checkpoint path already exists; refusing to overwrite it.")
            os.replace(candidate_dir, approved_dir)
            approved_merged = self.root / "models" / f"global_v{version:04d}_merged"
            os.replace(merged_candidate, approved_merged)
            current["previous_versions"] = [previous, *current.get("previous_versions", [])]
            current["model_version"] = version
            current["current_adapter_dir"] = str(approved_dir)
            current["current_adapter_hash"] = self.adapter_hash(approved_dir)
            current["current_merged_dir"] = str(approved_merged)
            current["current_merged_hash"] = expected_checkpoint_hash
            rs["status"] = "approved"
            rs["approved_at"] = int(time.time())
            rs["approved_merged_checkpoint"] = str(approved_merged)
            current["round"] = rs
            self._write(self.state_path, current)
            return {"model_version": version, "adapter_hash": current["current_adapter_hash"],
                    "checkpoint": str(approved_merged), "rollback_available": True}

    def rollback(self) -> dict[str, Any]:
        with self._lock:
            current = self.state()
            versions = current.get("previous_versions", [])
            if not versions:
                raise ValueError("There is no previous approved version to restore.")
            previous = versions.pop(0)
            if not Path(previous["adapter_dir"]).is_dir():
                raise ValueError("Previous adapter files are missing; rollback was not applied.")
            merged_dir = Path(previous["merged_dir"])
            if (not merged_dir.is_dir() or checkpoint_directory_hash(merged_dir) != previous.get("merged_hash")):
                raise ValueError("Previous merged checkpoint is missing or failed its integrity check.")
            current["previous_versions"] = versions
            current["model_version"] = int(previous["model_version"])
            current["current_adapter_dir"] = previous["adapter_dir"]
            current["current_adapter_hash"] = previous["adapter_hash"]
            current["current_merged_dir"] = previous["merged_dir"]
            current["current_merged_hash"] = previous["merged_hash"]
            self._write(self.state_path, current)
            return {"model_version": current["model_version"], "adapter_hash": current["current_adapter_hash"]}

    def clients(self) -> dict[str, dict[str, Any]]:
        return self._read(self.clients_path, {})

    def register(self, display_name: str, *, minimum_examples: int = 30,
                 levels_required: int = 2) -> tuple[str, str]:
        display_name = " ".join(str(display_name).split())[:80]
        if not display_name:
            raise ValueError("A client display name is required.")
        token = secrets.token_urlsafe(32)
        client_id = f"eg-{uuid.uuid4().hex[:16]}"
        now = int(time.time())
        with self._lock:
            clients = self.clients()
            clients[client_id] = {
                "client_id": client_id, "display_name": display_name,
                "token_hash": sha256_bytes(token.encode()), "registered_at": now,
                "last_seen": now, "minimum_examples": max(30, int(minimum_examples)),
                "levels_required": max(2, int(levels_required)), "revoked": False,
            }
            self._write(self.clients_path, clients)
        return client_id, token

    def authenticate(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        digest = sha256_bytes(token.encode())
        with self._lock:
            clients = self.clients()
            for client in clients.values():
                if secrets.compare_digest(client.get("token_hash", ""), digest) and not client.get("revoked"):
                    client["last_seen"] = int(time.time())
                    self._write(self.clients_path, clients)
                    return dict(client)
        return None

    def revoke(self, client_id: str) -> None:
        with self._lock:
            clients = self.clients()
            if client_id not in clients:
                raise ValueError("Unknown client ID.")
            clients[client_id]["revoked"] = True
            self._write(self.clients_path, clients)

    def start_round(self, *, global_adapter_dir: str, global_adapter_hash: str,
                    base_checkpoint_hash: str, min_clients: int | None = None,
                    timeout_seconds: int | None = None) -> dict[str, Any]:
        required = max(2, int(min_clients or self.min_clients))
        with self._lock:
            current = self.state()
            old_round = current.get("round") or {}
            if old_round.get("status") in {"collecting", "aggregating", "evaluating"}:
                raise ValueError("A federated round is already in progress.")
            now = int(time.time())
            rid = int(old_round.get("round_id", 0)) + 1
            new_round = {
                "round_id": rid, "status": "collecting", "created_at": now,
                "deadline": now + max(60, int(timeout_seconds or self.timeout_seconds)),
                "min_clients": required, "participants": [], "updates": [],
                "base_checkpoint_hash": base_checkpoint_hash,
                "base_adapter_hash": global_adapter_hash,
                "base_adapter_dir": str(global_adapter_dir),
                "candidate": None, "evaluation": None,
            }
            current["round"] = new_round
            self._write(self.state_path, current)
            return dict(new_round)

    def round_status(self) -> dict[str, Any]:
        current = self.state()
        round_state = current.get("round")
        now = int(time.time())
        if round_state and round_state.get("status") == "collecting" and now > int(round_state["deadline"]):
            with self._lock:
                current = self.state()
                rs = current.get("round") or {}
                if rs.get("status") == "collecting" and now > int(rs["deadline"]):
                    rs["status"] = "timed_out" if len(rs.get("updates", [])) < int(rs["min_clients"]) else "ready"
                    self._write(self.state_path, current)
                    round_state = rs
        if round_state and round_state.get("status") == "aggregating" and now > int(round_state.get("aggregation_started_at", now)) + 12 * 60 * 60:
            with self._lock:
                current = self.state()
                rs = current.get("round") or {}
                if rs.get("status") == "aggregating" and now > int(rs.get("aggregation_started_at", now)) + 12 * 60 * 60:
                    rs["status"] = "ready" if len(rs.get("updates", [])) >= int(rs.get("min_clients", self.min_clients)) else "timed_out"
                    rs["recovery_note"] = "Recovered an interrupted aggregation after its 12-hour worker limit."
                    self._write(self.state_path, current)
                    round_state = rs
        clients = self.clients()
        if not round_state:
            round_state = {"round_id": 0, "status": "idle", "participants": [], "updates": []}
        connected_cutoff = now - 300
        connected = [c for c in clients.values() if not c.get("revoked") and int(c.get("last_seen", 0)) >= connected_cutoff]
        return {
            "model_version": int(current.get("model_version", 0)),
            "global_model_hash": current.get("current_adapter_hash"),
            "base_checkpoint_hash": current.get("base_checkpoint_hash"),
            "registered_clients": len([c for c in clients.values() if not c.get("revoked")]),
            "connected_clients": len(connected),
            "eligible_clients": len([c for c in connected if int(c.get("eligible_examples", 0)) >= int(c.get("minimum_examples", 30)) and int(c.get("eligible_levels", 0)) >= int(c.get("levels_required", 2))]),
            "clients": [{"client_id": c["client_id"], "display_name": c.get("display_name"),
                         "connected": int(c.get("last_seen", 0)) >= connected_cutoff,
                         "eligible": int(c.get("eligible_examples", 0)) >= int(c.get("minimum_examples", 30))
                                     and int(c.get("eligible_levels", 0)) >= int(c.get("levels_required", 2)),
                         "last_seen": c.get("last_seen"), "revoked": bool(c.get("revoked"))}
                        for c in clients.values()],
            "round": {k: v for k, v in round_state.items() if k not in {"updates", "base_adapter_dir", "candidate", "candidate_merged"}} | {
                "update_count": len(round_state.get("updates", [])),
                "quorum_reached": len(round_state.get("updates", [])) >= int(round_state.get("min_clients", self.min_clients)),
                "participating_clients": [u.get("client_id") for u in round_state.get("updates", [])],
            },
            "evaluation": round_state.get("evaluation"),
        }

    def round_for_client(self, client_id: str, *, examples: int, bloom_levels: int) -> dict[str, Any]:
        with self._lock:
            current = self.state()
            rs = current.get("round") or {}
            if rs.get("status") != "collecting":
                raise ValueError("There is no open federated round.")
            if int(time.time()) > int(rs["deadline"]):
                raise ValueError("This federated round has expired.")
            clients = self.clients()
            client = clients.get(client_id)
            if not client or client.get("revoked"):
                raise ValueError("Client registration is no longer active.")
            if examples < int(client.get("minimum_examples", 30)):
                raise ValueError(f"This client needs at least {client['minimum_examples']} unique confirmed examples.")
            if bloom_levels < int(client.get("levels_required", 2)):
                raise ValueError(f"This client needs examples from at least {client['levels_required']} Bloom levels.")
            prior = next((u for u in rs.get("updates", []) if u.get("client_id") == client_id), None)
            if prior:
                raise ValueError("This client has already submitted an update for this round.")
            if rs.get("participants") and client_id not in rs["participants"]:
                raise ValueError("This client was not selected for the current round.")
            clients[client_id]["eligible_examples"] = int(examples)
            clients[client_id]["eligible_levels"] = int(bloom_levels)
            clients[client_id]["last_seen"] = int(time.time())
            self._write(self.clients_path, clients)
            return {k: rs[k] for k in ("round_id", "deadline", "base_checkpoint_hash", "base_adapter_hash")}

    def submit_update(self, client_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self.state()
            rs = current.get("round") or {}
            if rs.get("status") != "collecting":
                raise ValueError("This federated round is not accepting updates.")
            if int(time.time()) > int(rs["deadline"]):
                raise ValueError("This federated round has expired.")
            if bundle.get("client_id") != client_id:
                raise ValueError("Update client ID does not match its authenticated identity.")
            if int(bundle.get("round", -1)) != int(rs["round_id"]):
                raise ValueError("Update is for a stale or different round.")
            if bundle.get("base_checkpoint_hash") != rs.get("base_checkpoint_hash"):
                raise ValueError("Update was trained against a different base checkpoint.")
            if bundle.get("base_adapter_hash") != rs.get("base_adapter_hash"):
                raise ValueError("Update was trained against a different global adapter.")
            if not isinstance(bundle.get("n_samples"), int) or bundle["n_samples"] <= 0:
                raise ValueError("Update example count must be a positive integer.")
            updates = rs.setdefault("updates", [])
            if any(update.get("client_id") == client_id for update in updates):
                raise ValueError("Duplicate update from this client was rejected.")
            if bundle.get("format") != "federated_lora_update_v2":
                raise ValueError("Unsupported update format.")
            payload = bundle.get("payload_b64")
            digest = bundle.get("sha256_plaintext")
            if not isinstance(payload, str) or len(payload) > 150_000_000 or not isinstance(digest, str):
                raise ValueError("Update payload is missing or exceeds the upload limit.")
            # Authenticate the encoded payload now; aggregation rechecks and validates tensor keys.
            import base64
            try:
                raw = base64.b64decode(payload, validate=True)
            except (ValueError, TypeError) as exc:
                raise ValueError("Update payload is not valid base64.") from exc
            if not secrets.compare_digest(sha256_bytes(raw), digest):
                raise ValueError("Update payload integrity check failed.")
            if int(bundle.get("serialized_update_bytes", -1)) != len(raw):
                raise ValueError("Update payload length does not match its declared size.")
            schema_path = Path(rs["base_adapter_dir"]) / "trainable_state_schema.json"
            if not schema_path.is_file():
                raise ValueError("Current global adapter is missing its trainable-state schema.")
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            from training.federated.transport import unpack_update
            try:
                state = unpack_update(bundle)
            except (KeyError, TypeError, RuntimeError, ValueError) as exc:
                raise ValueError(f"Update parameter payload is invalid: {exc}") from exc
            if set(state) != set(schema):
                raise ValueError("Update has incompatible trainable parameter names.")
            for key, tensor in state.items():
                if (list(tensor.shape) != schema[key]["shape"] or not tensor.is_floating_point()
                        or str(tensor.dtype) != schema[key]["dtype"]):
                    raise ValueError(f"Update has incompatible parameter shape or type for {key}.")
                if not tensor.isfinite().all().item():
                    raise ValueError(f"Update contains non-finite values in {key}.")
            round_dir = self.rounds_path / f"round_{int(rs['round_id']):04d}" / "updates"
            round_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{client_id}.json"
            self._write(round_dir / filename, bundle)
            updates.append({"client_id": client_id, "n_samples": bundle["n_samples"], "file": filename,
                            "submitted_at": int(time.time()), "sha256": digest})
            expected = set(rs.get("participants", []))
            received = {update.get("client_id") for update in updates}
            rs["status"] = "ready" if expected and expected.issubset(received) else "collecting"
            current["round"] = rs
            self._write(self.state_path, current)
            return {"accepted": True, "round_id": rs["round_id"], "update_count": len(updates),
                    "quorum": int(rs["min_clients"]), "round_status": rs["status"]}
