"""Packaged-app federated self-training matching eduguard_federated_architecture.pdf.

Architecture (n participating clients; the PDF's 8-client figure is an example):
  1. Global model w(t) = deployed FedProx IID r20 Bloom classifier
  2. Coordinator broadcasts a shared LoRA adapter (round 0)
  3. Each client k trains locally on n_k >= 30 verified Bloom labels with FedProx
  4. Clients upload ONLY LoRA/weight deltas (raw questions stay local)
  5. Coordinator aggregates with sample-weighted FedAvg: sum_k (n_k / n) w_k
  6. Promote / redeploy the merged checkpoint as w(t+1)

This module is intentionally importable without pandas so PyInstaller can ship it.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from backend.label_store import BLOOM_LEVELS, LocalLabelStore

MIN_LABELS = 30
DEFAULT_ALGORITHM = "fedprox"
DEFAULT_PROX_MU = 0.01
DEFAULT_MIN_SITES = 2
SEED = 42


class _LabelFrame:
    """Minimal DataFrame stand-in for ``train_local_adapter`` (no pandas)."""

    def __init__(self, rows: Sequence[dict[str, Any]], *, text_col: str, label_col: str):
        self._rows = list(rows)
        self.text_col = text_col
        self.label_col = label_col

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, key: str):
        return [row[key] for row in self._rows]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _app_root() -> Path:
    return Path(os.environ.get("EDUGUARD_ROOT") or Path(__file__).resolve().parent)


def resolve_paths(
    *,
    site_dir: Path | None = None,
    live_dir: Path | None = None,
) -> dict[str, Path]:
    root = _app_root()
    site = Path(site_dir or os.environ.get("EDUGUARD_FL_SITE_DIR") or (root / "data" / "federated_local"))
    live = Path(live_dir or os.environ.get("EDUGUARD_FL_LIVE_DIR") or (root / "artifacts" / "federated" / "live"))
    return {
        "root": root,
        "site_dir": site,
        "live_dir": live,
        "labels": site / "confirmed_labels.jsonl",
        "global_adapter": live / "global_adapter",
        "outgoing": site / "outgoing",
        "incoming": live / "incoming",
        "active_record": site / "active_bloom_model.json",
        "cycle_state": live / "cycle_state.json",
        "heldout_csv": root / "data" / "figshare_bloom_v1_val.csv",
        "default_base": root / "models" / "qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged",
    }


def _read_cycle(global_adapter: Path) -> dict[str, Any]:
    path = global_adapter / "cycle.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing cycle metadata at {path}; run coordinator init first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_cycle(global_adapter: Path, payload: dict[str, Any]) -> None:
    global_adapter.mkdir(parents=True, exist_ok=True)
    (global_adapter / "cycle.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _client_config(base_model: Path, out: Path) -> Path:
    cfg = {
        "base_model": str(base_model),
        "local_epochs": 2.0,
        "batch_size": 2,
        "grad_accum": 4,
        "finetune_learning_rate": 5e-5,
        "class_weight_source": "local",
        "use_class_weights": True,
        "seed": SEED,
        "algorithm": DEFAULT_ALGORITHM,
        "prox_mu": DEFAULT_PROX_MU,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return out


def label_stats(labels_path: Path, site_id: str) -> dict[str, Any]:
    return LocalLabelStore(labels_path, site_id).stats()


def init_global_adapter(
    *,
    base_model: Path,
    global_adapter: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Coordinator: create shared LoRA adapter on the deployed FedProx checkpoint."""
    import torch
    from peft import get_peft_model
    from transformers import AutoModelForSequenceClassification

    from training.federated.aggregation import extract_trainable_state
    from training.federated.config import BLOOM_LABELS, FederatedLoraConfig, make_peft_lora_config
    from training.federated.server import _save_global_adapter

    base = Path(base_model)
    out = Path(global_adapter)
    if (out / "adapter_config.json").is_file() and not force:
        cycle = _read_cycle(out) if (out / "cycle.json").is_file() else {"round": 0}
        return {
            "status": "exists",
            "global_adapter": str(out),
            "base_model": str(base),
            "round": int(cycle.get("round", 0)),
            "message": "Shared global adapter already exists. Pass force=True to recreate round 0.",
        }
    if not (base / "config.json").is_file():
        raise FileNotFoundError(f"Deployed Bloom classifier not found at {base}")

    torch.manual_seed(SEED)
    cfg = FederatedLoraConfig(base_model=str(base), seed=SEED, algorithm=DEFAULT_ALGORITHM, prox_mu=DEFAULT_PROX_MU)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(base), num_labels=len(BLOOM_LABELS), torch_dtype=torch.float32, local_files_only=True
    )
    model = get_peft_model(model, make_peft_lora_config(cfg))
    if out.exists() and force:
        import shutil

        shutil.rmtree(out)
    _save_global_adapter(cfg, extract_trainable_state(model), out)
    cycle = {
        "base_model": str(base.resolve()),
        "round": 0,
        "algorithm": DEFAULT_ALGORITHM,
        "prox_mu": DEFAULT_PROX_MU,
        "created": _now(),
        "architecture": "eduguard_federated_architecture_fedprox_broadcast_fedavg_aggregate",
    }
    _write_cycle(out, cycle)
    return {
        "status": "initialized",
        "global_adapter": str(out),
        "base_model": str(base.resolve()),
        "round": 0,
        "message": "Round-0 adapter ready. Copy this folder to every participating client before training.",
    }


def train_client_update(
    *,
    site_id: str,
    labels_path: Path,
    global_adapter: Path,
    round_idx: int,
    out_bundle: Path | None = None,
    min_labels: int = MIN_LABELS,
    algorithm: str = DEFAULT_ALGORITHM,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Client: FedProx local training on confirmed labels; emit weight-only bundle."""
    from training.federated.client import train_local_adapter
    from training.federated.communication import attach_client_communication_metadata, require_bundle_communication
    from training.federated.config import FederatedLoraConfig, TEACHER_ROLE, effective_prox_mu
    from training.federated.transport import pack_update, save_bundle

    store = LocalLabelStore(Path(labels_path), site_id)
    rows = store.rows()
    stats = store.stats()
    if len(rows) < min_labels:
        raise ValueError(
            f"Only {len(rows)} confirmed labels on this machine (need >= {min_labels}). "
            "Teachers confirm levels in Teacher Studio."
        )
    present = [lvl for lvl, n in stats["per_level"].items() if n]
    if len(present) < 2:
        raise ValueError(f"Labels cover only {present}; a federated round needs at least two Bloom levels.")

    global_dir = Path(global_adapter)
    cycle = _read_cycle(global_dir)
    base = Path(cycle["base_model"])
    if not (global_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No shared adapter in {global_dir}; coordinator must run init first.")

    work = Path(labels_path).parent / "rounds" / f"round_{int(round_idx):02d}"
    work.mkdir(parents=True, exist_ok=True)
    cfg_path = _client_config(base, work / "client_config.json")
    cfg = FederatedLoraConfig()
    for key, value in json.loads(cfg_path.read_text(encoding="utf-8")).items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    cfg.algorithm = algorithm
    cfg.prox_mu = effective_prox_mu(cfg.algorithm, float(getattr(cfg, "prox_mu", DEFAULT_PROX_MU)))
    cfg.seed = SEED

    frame = _LabelFrame(rows, text_col=cfg.text_col, label_col=cfg.label_col)
    if progress:
        progress(0, 1, "Starting FedProx local update on confirmed Bloom labels...")

    local_state, n_samples, train_stats = train_local_adapter(frame, cfg, global_dir)
    if progress:
        progress(1, 1, "Packing weight-only update bundle...")

    bundle_path = Path(out_bundle or (work / f"{site_id}_round{int(round_idx):02d}.json"))
    bundle = pack_update(
        client_id=site_id,
        round_idx=int(round_idx),
        role=TEACHER_ROLE,
        n_samples=n_samples,
        state=local_state,
    )
    bundle = attach_client_communication_metadata(bundle, local_state)
    bundle["prox_mu"] = train_stats.get("prox_mu", cfg.prox_mu)
    bundle["algorithm"] = train_stats.get("algorithm", cfg.algorithm)
    bundle["execution"] = {
        "optimizer_steps_completed": train_stats.get("optimizer_steps_completed"),
        "epochs_completed": train_stats.get("epochs_completed"),
        "max_steps": train_stats.get("max_steps"),
        "source": "trainer.state.global_step",
    }
    require_bundle_communication(bundle, context=f"client {site_id} round {round_idx}")
    save_bundle(bundle_path, bundle)

    summary = {
        "site_id": site_id,
        "round": int(round_idx),
        "n_samples": n_samples,
        "labels": stats,
        "bundle": str(bundle_path),
        "algorithm": cfg.algorithm,
        "prox_mu": cfg.prox_mu,
        "finished": _now(),
        "privacy_note": "Bundle contains adapter weights only. Raw questions stay on this PC.",
    }
    (work / "round_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "status": "trained",
        "promoted": False,
        "bundle_path": str(bundle_path),
        "round": int(round_idx),
        "n_samples": n_samples,
        "algorithm": cfg.algorithm,
        "message": (
            f"FedProx client update ready ({n_samples} labels). "
            "Send ONLY the bundle JSON to the coordinator; keep questions on this PC."
        ),
        "summary": summary,
    }


def list_bundles(folder: Path) -> list[dict[str, Any]]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("format") not in {"federated_lora_update_v2", "federated_lora_update_v1"}:
            continue
        out.append(
            {
                "path": str(path),
                "name": path.name,
                "client_id": payload.get("client_id"),
                "round": payload.get("round"),
                "n_samples": payload.get("n_samples"),
                "algorithm": payload.get("algorithm"),
            }
        )
    return out


def _select_round_bundles(
    bundle_paths: Sequence[Path],
    *,
    round_idx: int,
    min_sites: int,
) -> list[Path]:
    """Keep one bundle per client for the target round (newest file wins)."""
    by_client: dict[str, tuple[float, Path, dict[str, Any]]] = {}
    skipped_wrong_round = 0
    for path in bundle_paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing client bundle: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unreadable client bundle {path}: {exc}") from exc
        if payload.get("format") not in {"federated_lora_update_v2", "federated_lora_update_v1"}:
            raise ValueError(f"Not a federated LoRA update bundle: {path}")
        bundle_round = int(payload.get("round") or -1)
        if bundle_round != int(round_idx):
            skipped_wrong_round += 1
            continue
        client_id = str(payload.get("client_id") or path.stem)
        mtime = path.stat().st_mtime
        prev = by_client.get(client_id)
        if prev is None or mtime >= prev[0]:
            by_client[client_id] = (mtime, path, payload)
    paths = [item[1] for item in by_client.values()]
    if len(paths) < int(min_sites):
        detail = (
            f"{len(paths)} round-{round_idx} client bundle(s) after filtering"
            + (f" ({skipped_wrong_round} wrong-round skipped)" if skipped_wrong_round else "")
        )
        raise ValueError(f"{detail}; need >= {min_sites} distinct client sites for a round.")
    return paths


def aggregate_updates(
    *,
    global_adapter: Path,
    bundle_paths: Sequence[Path],
    round_idx: int,
    min_sites: int = DEFAULT_MIN_SITES,
    algorithm: str = DEFAULT_ALGORITHM,
) -> dict[str, Any]:
    """Coordinator: sample-weighted FedAvg over client LoRA deltas."""
    from training.federated.config import FederatedLoraConfig, effective_prox_mu
    from training.federated.server import _save_global_adapter, aggregate_bundles

    paths = _select_round_bundles(bundle_paths, round_idx=int(round_idx), min_sites=int(min_sites))

    global_dir = Path(global_adapter)
    cycle = _read_cycle(global_dir)
    cfg = FederatedLoraConfig(
        base_model=str(cycle["base_model"]),
        algorithm=algorithm,
        prox_mu=effective_prox_mu(algorithm, DEFAULT_PROX_MU),
        clip_norm=1.0,
    )
    new_state, comm = aggregate_bundles(paths, cfg, global_dir)
    _save_global_adapter(cfg, new_state, global_dir)
    cycle.update(
        {
            "round": int(round_idx),
            "aggregated": _now(),
            "sites": [p.name for p in paths],
            "n_sites": len(paths),
            "algorithm": algorithm,
            "aggregation": "fedavg_weighted",
        }
    )
    _write_cycle(global_dir, cycle)
    live = global_dir.parent
    live.mkdir(parents=True, exist_ok=True)
    (live / f"round_{int(round_idx):02d}_comm.json").write_text(json.dumps(comm, indent=2), encoding="utf-8")
    return {
        "status": "aggregated",
        "round": int(round_idx),
        "n_sites": len(paths),
        "sites": [p.name for p in paths],
        "global_adapter": str(global_dir),
        "communication": {
            "upload_bytes_total": comm.get("upload_bytes_total"),
            "download_bytes_total": comm.get("download_bytes_total"),
            "trainable_parameters": comm.get("trainable_parameters"),
        },
        "message": f"Aggregated {len(paths)} client updates with sample-weighted FedAvg.",
    }


def _accuracy_csv(model_dir: Path, csv_path: Path, limit: int = 0) -> tuple[float, int]:
    from predict_bloom import QwenBloomPredictor

    rows: list[tuple[str, str]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            q = (row.get("question") or "").strip()
            y = (row.get("bloom_level") or "").strip()
            if q and y:
                rows.append((q, y))
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No evaluation rows in {csv_path}")
    pred = QwenBloomPredictor(model_dir=str(model_dir), model_size="0.5b")
    hits = sum(pred.predict(q)["prediction"] == y for q, y in rows)
    return hits / len(rows), len(rows)


def promote_global_adapter(
    *,
    global_adapter: Path,
    heldout_csv: Path,
    out_dir: Path,
    tolerance: float = 0.01,
    limit: int = 0,
    active_record: Path | None = None,
) -> dict[str, Any]:
    """Coordinator: merge LoRA into a deployable checkpoint and gate on held-out accuracy."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch

    from training.federated.peft_compat import load_peft_model

    global_dir = Path(global_adapter)
    cycle = _read_cycle(global_dir)
    base = Path(cycle["base_model"])
    out = Path(out_dir)
    held = Path(heldout_csv)
    if not held.is_file():
        raise FileNotFoundError(
            f"Held-out evaluation CSV missing: {held}. "
            "Ship data/figshare_bloom_v1_val.csv with the package for promotion gating."
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(base), torch_dtype=torch.float32, local_files_only=True
    )
    merged = load_peft_model(model, global_dir, is_trainable=False).merge_and_unload()
    if out.exists():
        import shutil

        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    # Compact on disk; predict_bloom loads fp32 on CPU.
    merged.to(dtype=torch.float16)
    merged.config.torch_dtype = torch.float16
    merged.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(base), local_files_only=True).save_pretrained(str(out))

    old_acc, n_eval = _accuracy_csv(base, held, limit)
    new_acc, _ = _accuracy_csv(out, held, limit)
    accepted = new_acc + float(tolerance) >= old_acc
    report = {
        "round": cycle.get("round"),
        "sites": cycle.get("sites"),
        "heldout_csv": str(held),
        "n_eval": n_eval,
        "accuracy_current": round(old_acc, 4),
        "accuracy_candidate": round(new_acc, 4),
        "tolerance": float(tolerance),
        "accepted": accepted,
        "candidate_dir": str(out),
        "evaluated": _now(),
        "promoted": accepted,
    }
    live = global_dir.parent
    live.mkdir(parents=True, exist_ok=True)
    (live / f"round_{int(cycle.get('round') or 0):02d}_promotion.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if accepted and active_record is not None:
        activate_model(out, Path(active_record), labels_used=None, round_idx=cycle.get("round"))
        report["active_record"] = str(active_record)
        report["message"] = (
            f"Promoted round {cycle.get('round')} checkpoint. "
            "Redeploy this merged model to all clients as w(t+1)."
        )
    elif accepted:
        report["message"] = (
            f"Accepted. On each client set BLOOM_MODEL_DIR to {out} "
            "(or copy into the active model pointer)."
        )
    else:
        report["message"] = "Rejected: held-out accuracy dropped beyond tolerance; keep the current classifier."
    return report


def activate_model(
    model_dir: Path,
    active_record: Path,
    *,
    labels_used: int | None,
    round_idx: Any = None,
) -> None:
    active_record.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_dir": str(Path(model_dir).resolve()),
        "updated_at": int(datetime.now(timezone.utc).timestamp()),
        "labels_used": labels_used,
        "round": round_idx,
        "source": "federated_live_promote",
    }
    tmp = active_record.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, active_record)


def ingest_bundle(src: Path, incoming_dir: Path) -> dict[str, Any]:
    """Coordinator: copy a client bundle into the incoming inbox."""
    import shutil

    src = Path(src)
    incoming_dir = Path(incoming_dir)
    incoming_dir.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(src)
    payload = json.loads(src.read_text(encoding="utf-8"))
    if payload.get("format") not in {"federated_lora_update_v2", "federated_lora_update_v1"}:
        raise ValueError("Not a federated LoRA update bundle")
    dest = incoming_dir / src.name
    shutil.copy2(src, dest)
    return {"path": str(dest), "client_id": payload.get("client_id"), "n_samples": payload.get("n_samples")}


def cycle_status(paths: dict[str, Path], *, site_id: str) -> dict[str, Any]:
    global_dir = paths["global_adapter"]
    cycle = None
    if (global_dir / "cycle.json").is_file():
        cycle = _read_cycle(global_dir)
    return {
        "architecture": "broadcast FedProx checkpoint -> client FedProx updates -> FedAvg aggregate -> redeploy",
        "site_id": site_id,
        "labels": label_stats(paths["labels"], site_id),
        "global_adapter_ready": (global_dir / "adapter_config.json").is_file(),
        "cycle": cycle,
        "outgoing_bundles": list_bundles(paths["outgoing"]),
        "incoming_bundles": list_bundles(paths["incoming"]),
        "heldout_csv_ready": paths["heldout_csv"].is_file(),
        "active_record": str(paths["active_record"]) if paths["active_record"].is_file() else None,
        "min_labels": MIN_LABELS,
        "min_sites": int(os.environ.get("FL_MIN_SITES") or DEFAULT_MIN_SITES),
        "algorithm": str(os.environ.get("FL_ALGORITHM") or DEFAULT_ALGORITHM),
    }
