"""Read-only tensor/config/tokenizer comparison for saved Run 03 v0 models."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))

import torch
from safetensors import safe_open
from training.federated.checkpoint_integrity import canonical_model_state_hash

RUN = ROOT / "results" / "run_03"
COORD = RUN / "coordinator" / "models"
CLIENTS = RUN / "clients"
BASE = REPO / "models" / "qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged"
OUT = ROOT / "rollback_verification"
OUT.mkdir(parents=True, exist_ok=True)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dir_sha(path: Path, excluded=()) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in path.iterdir() if x.is_file() and x.name not in excluded):
        h.update(p.name.encode())
        h.update(bytes.fromhex(file_sha(p)))
    return h.hexdigest()


def canonical_tensor_hash(path: Path) -> tuple[str, dict]:
    h = hashlib.sha256()
    shape_map = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in sorted(f.keys()):
            tensor = f.get_tensor(key).detach().contiguous()
            shape = list(tensor.shape)
            dtype = str(tensor.dtype)
            shape_map[key] = {"shape": shape, "dtype": dtype}
            h.update(key.encode("utf-8") + b"\0")
            h.update(dtype.encode("ascii") + b"\0")
            h.update(json.dumps(shape, separators=(",", ":")).encode("ascii") + b"\0")
            raw = tensor.view(torch.uint8).numpy().tobytes(order="C")
            h.update(raw)
            del tensor, raw
    return h.hexdigest(), shape_map


def compare_tensors(left_path: Path, right_path: Path) -> dict:
    result = {"left": str(left_path), "right": str(right_path)}
    with safe_open(str(left_path), framework="pt", device="cpu") as a, safe_open(str(right_path), framework="pt", device="cpu") as b:
        ka, kb = set(a.keys()), set(b.keys())
        result["left_tensor_count"] = len(ka)
        result["right_tensor_count"] = len(kb)
        result["missing_on_right"] = sorted(ka - kb)
        result["missing_on_left"] = sorted(kb - ka)
        max_abs = 0.0
        max_rel = 0.0
        changed_tensors = 0
        differing_values = 0
        compared = 0
        incompatible = []
        largest = []
        for key in sorted(ka & kb):
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                incompatible.append({"key": key, "left_shape": list(x.shape), "right_shape": list(y.shape),
                                     "left_dtype": str(x.dtype), "right_dtype": str(y.dtype)})
                del x, y
                continue
            changed = False
            key_abs = 0.0
            key_rel = 0.0
            flat_x, flat_y = x.reshape(-1), y.reshape(-1)
            chunk = 1_000_000
            for start in range(0, flat_x.numel(), chunk):
                xx = flat_x[start:start + chunk].to(torch.float64)
                yy = flat_y[start:start + chunk].to(torch.float64)
                diff = (xx - yy).abs()
                local_abs = float(diff.max().item()) if diff.numel() else 0.0
                denom = torch.maximum(xx.abs(), yy.abs()).clamp_min(1e-12)
                local_rel = float((diff / denom).max().item()) if diff.numel() else 0.0
                count = int(torch.count_nonzero(diff).item())
                compared += diff.numel()
                differing_values += count
                key_abs = max(key_abs, local_abs)
                key_rel = max(key_rel, local_rel)
                changed |= count > 0
                del xx, yy, diff, denom
            if changed:
                changed_tensors += 1
                largest.append({"key": key, "max_abs": key_abs, "max_relative": key_rel,
                                "shape": list(x.shape), "dtype": str(x.dtype)})
            max_abs = max(max_abs, key_abs)
            max_rel = max(max_rel, key_rel)
            del x, y, flat_x, flat_y
    result.update({"compared_tensor_count": len(ka & kb) - len(incompatible), "incompatible_tensors": incompatible,
                   "compared_scalar_count": compared, "changed_tensor_count": changed_tensors,
                   "differing_scalar_count": differing_values, "bitwise_tensor_equivalent": not (changed_tensors or incompatible or ka != kb),
                   "maximum_absolute_difference": max_abs, "maximum_relative_difference": max_rel,
                   "largest_changed_tensors": sorted(largest, key=lambda r: r["max_abs"], reverse=True)[:25]})
    return result


def file_inventory(model_dir: Path) -> dict:
    out = {}
    for path in sorted(p for p in model_dir.iterdir() if p.is_file()):
        out[path.name] = {"bytes": path.stat().st_size, "sha256": file_sha(path)}
    return out


def config_snapshot(path: Path) -> dict:
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return {"sha256": file_sha(path / "config.json"), "config": cfg}


def compare_adapter_archive(client: str, global_adapter: Path) -> dict:
    archive_path = next((CLIENTS / client / "rounds").glob("**/global_adapter.zip"))
    with zipfile.ZipFile(archive_path) as zf:
        entries = {Path(n).name: hashlib.sha256(zf.read(n)).hexdigest() for n in zf.namelist() if not n.endswith("/")}
    server = {p.name: file_sha(p) for p in global_adapter.iterdir() if p.is_file() and
              (p.name.startswith("adapter_") or p.name in {"federated_metadata.json", "trainable_state_schema.json"})}
    return {"client_archive": str(archive_path), "archive_members_sha256": entries,
            "coordinator_adapter_sha256": server, "adapter_files_match": all(entries.get(n) == v for n, v in server.items()) and
            all(n in server for n in entries if n.startswith("adapter_") or n in {"federated_metadata.json", "trainable_state_schema.json"})}


def main():
    torch.set_num_threads(2)
    candidates = {"coordinator_restored_v0": BASE,
                  "client_A_synced_v0": CLIENTS / "A" / "models" / "federated_global_v0000",
                  "client_B_synced_v0": CLIENTS / "B" / "models" / "federated_global_v0000"}
    reports = {"run": "run_03 rollback v0 forensic comparison", "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
               "checkpoint_directories": {name: str(path) for name, path in candidates.items()},
               "directory_hashes": {name: dir_sha(path, excluded=("federated_version.json",)) for name, path in candidates.items()},
               "files": {name: file_inventory(path) for name, path in candidates.items()},
               "configurations": {name: config_snapshot(path) for name, path in candidates.items()},
               "canonical_model_state_hashes": {}, "tensor_comparisons": {}, "tokenizer_file_hash_comparisons": {},
               "adapter_archive_comparisons": {}}
    state_paths = {name: path / "model.safetensors" for name, path in candidates.items()}
    for name, path in state_paths.items():
        digest, shapes = canonical_tensor_hash(path)
        production_digest = canonical_model_state_hash(path)
        if digest != production_digest:
            raise RuntimeError(f"Forensic and shared canonical hashes disagree for {name}.")
        reports["canonical_model_state_hashes"][name] = {"sha256": digest, "tensor_count": len(shapes), "key_shapes_dtypes": shapes}
    for client in ("A", "B"):
        name = f"client_{client}_synced_v0"
        reports["tensor_comparisons"][f"coordinator_vs_{client}"] = compare_tensors(state_paths["coordinator_restored_v0"], state_paths[name])
    tokenizer_files = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    for filename in tokenizer_files:
        reports["tokenizer_file_hash_comparisons"][filename] = {
            name: file_sha(path / filename) if (path / filename).is_file() else None for name, path in candidates.items()}
    reports["adapter_archive_comparisons"] = {
        client: compare_adapter_archive(client, COORD / "global_v0000") for client in ("A", "B")}
    reports["active_pointer_verification"] = {}
    for client in ("A", "B"):
        root = CLIENTS / client
        pointer = json.loads((root / "active_bloom_model.json").read_text(encoding="utf-8"))
        reports["active_pointer_verification"][client] = {
            "pointer": pointer,
            "points_to_saved_v0_checkpoint": Path(pointer["model_dir"]).resolve() == (root / "models" / "federated_global_v0000").resolve(),
            "pointer_version": pointer.get("model_version"),
            "saved_checkpoint_version": json.loads((Path(pointer["model_dir"]) / "federated_version.json").read_text(encoding="utf-8")).get("model_version"),
            "checkpoint_directory_hash": dir_sha(Path(pointer["model_dir"]), excluded=("federated_version.json",))}
    reports["inference_corroboration"] = json.loads((RUN / "post_rollback_prediction_consistency.json").read_text(encoding="utf-8"))
    reports["canonical_hash_implementation"] = "training.federated.checkpoint_integrity.canonical_model_state_hash; independently cross-checked against the forensic streaming implementation"
    reports["interpretation"] = "Canonical hash covers sorted state-dict tensor names, dtype, shape, and raw tensor bytes. File hash may differ from canonical state hash because config/tokenizer/serialization files differ."
    (OUT / "checkpoint_comparison.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"directory_hashes": reports["directory_hashes"],
                      "canonical_hashes": {k: v["sha256"] for k, v in reports["canonical_model_state_hashes"].items()},
                      "tensor_comparisons": {k: {a: b for a, b in v.items() if a not in {"left", "right", "largest_changed_tensors"}} for k, v in reports["tensor_comparisons"].items()},
                      "configs_identical": len({json.dumps(v["config"], sort_keys=True) for v in reports["configurations"].values()}) == 1,
                      "tokenizer_hashes": reports["tokenizer_file_hash_comparisons"],
                      "active_pointers": reports["active_pointer_verification"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
